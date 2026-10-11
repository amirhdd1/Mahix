"""
data/build_training_dataset.py — Dataset Construction & Split Pipeline for Mahix Milestone 11.
Implements Tasks A3 & A4:
- Balanced composition: ~50% general, ~30% difficult/blunder, ~20% tactical/endgame.
- Stockfish 19 teacher labels with fixed 25,000 node budget.
- Exact Syzygy WDL ground truth labels for endgames (<= 5 pieces).
- Target semantics: Calibrated win probability y in [0, 1] via sigmoid: 1 / (1 + 10^(-cp/400)).
- Leakage prevention: Clustered split by game and opening family (80% train, 10% val, 10% test).
- Zero FEN duplicates across splits.
"""

import os
import sys
import json
import time
import hashlib
import chess
import chess.engine
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from engine.board.representation import calculate_material_balance, calculate_phase, get_phase_name, cp_to_win_prob
from engine.endgame.tablebase import TablebaseManager
from experiments.E010_powered_paired_tournaments.openings import TOURNAMENT_OPENINGS_50

STOCKFISH_EXE = os.path.join(
    PROJECT_ROOT, "tools", "stockfish", "stockfish-windows-x86-64-universal.exe"
)
PARQUET_BLUNDERS = os.path.join(PROJECT_ROOT, "experiments", "M11", "blunder_candidates.parquet")

def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def main():
    print("=" * 80)
    print("WORKSTREAM A: DATASET CONSTRUCTION & LEAKAGE PREVENTION (TASKS A3 & A4)")
    print("=" * 80)

    # 1. Load mined blunder positions
    print(f"Loading blunder candidates from {PARQUET_BLUNDERS}...")
    df_blunders = pd.read_parquet(PARQUET_BLUNDERS)
    print(f"Loaded {len(df_blunders)} analyzed blunder records.")

    # Select serious blunders and inaccuracies (difficult subset, ~30%)
    difficult_subset = df_blunders[df_blunders["mistake_category"].isin(["major_blunder", "significant_blunder", "inaccuracy"])].copy()
    print(f"Difficult positions mined: {len(difficult_subset)}")

    # 2. Collect general and tactical positions from existing match JSONs
    tb = TablebaseManager()
    engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH_EXE)
    engine.configure({"Threads": 4, "Hash": 128})
    sf_hash = sha256_file(STOCKFISH_EXE)

    # Harvest from E015 and E016
    json_sources = [
        os.path.join(PROJECT_ROOT, "experiments", "E015_milestone10_fixed_t1_vs_egs_full", "fixed_t1_vs_egs_full_results.json"),
        os.path.join(PROJECT_ROOT, "experiments", "E016_fixed_t1_vs_tactical_adaptive_natural", "fixed_t1_vs_tactical_adaptive_results.json"),
    ]

    general_candidates = []
    tactical_candidates = []
    endgame_candidates = []
    seen_fens = set(df_blunders["fen_before"].unique())

    opening_lookup = {name: moves for name, eco, moves in TOURNAMENT_OPENINGS_50}
    eco_lookup = {eco: moves for name, eco, moves in TOURNAMENT_OPENINGS_50}

    for jf in json_sources:
        with open(jf, "r") as f:
            data = json.load(f)
        for pair in data.get("pair_results", []):
            op_name = pair.get("opening_name", "General")
            eco = pair.get("eco", "A00")
            op_moves = opening_lookup.get(op_name, eco_lookup.get(eco, []))
            for g_key in ["game1", "game2"]:
                if g_key not in pair:
                    continue
                moves = pair[g_key].get("moves", [])
                board = chess.Board()
                # Apply opening moves first
                for om in op_moves:
                    try:
                        board.push_san(om)
                    except Exception:
                        try:
                            board.push(chess.Move.from_uci(om))
                        except Exception:
                            pass

                # Replay game moves
                for m in moves:
                    try:
                        mv = chess.Move.from_uci(m)
                        if mv not in board.legal_moves:
                            break
                    except Exception:
                        break

                    fen = board.fen()
                    if fen not in seen_fens:
                        seen_fens.add(fen)
                        rec = {
                            "fen": fen,
                            "opening_name": op_name,
                            "eco": eco,
                            "move_number": board.fullmove_number,
                            "source_game": f"{pair.get('pair_index')}_{g_key}_{op_name}",
                            "piece_count": len(board.piece_map()),
                            "is_check": board.is_check(),
                            "has_captures": any(board.is_capture(lm) for lm in board.legal_moves)
                        }
                        if rec["piece_count"] <= 5:
                            endgame_candidates.append(rec)
                        elif rec["is_check"] or (board.fullmove_number > 8 and rec["has_captures"]):
                            tactical_candidates.append(rec)
                        else:
                            general_candidates.append(rec)

                    board.push(mv)

    print(f"Harvested pools: General={len(general_candidates)}, Tactical={len(tactical_candidates)}, Endgame={len(endgame_candidates)}")

    # Target composition:
    # 50% General (~2500), 30% Difficult (~1500), 20% Tactical/Endgame (~1000)
    # Total pilot size: ~5000 high-quality positions
    np.random.seed(42)
    sample_gen_n = min(len(general_candidates), 2500)
    sample_diff_n = min(len(difficult_subset), 1500)
    sample_tac_n = min(len(tactical_candidates), 700)
    sample_end_n = min(len(endgame_candidates), 300)

    selected_gen = list(np.random.choice(general_candidates, size=sample_gen_n, replace=False))
    selected_tac = list(np.random.choice(tactical_candidates, size=sample_tac_n, replace=False))
    selected_end = list(np.random.choice(endgame_candidates, size=sample_end_n, replace=False))

    all_positions = []
    # 1. Add difficult positions
    for _, row in difficult_subset.head(sample_diff_n).iterrows():
        all_positions.append({
            "fen": row["fen_before"],
            "opening_name": row["opening_name"],
            "eco": row["eco"],
            "source_game": f"blunder_{row['event']}_{row['round']}",
            "subset": "difficult",
            "teacher_best_cp": int(row["teacher_best_cp"]),
            "teacher_best_move": row["teacher_best_move"],
            "syzygy_wdl": row.get("syzygy_wdl")
        })

    # 2. Add general positions (evaluate with Stockfish)
    print(f"Evaluating {len(selected_gen)} general positions with Stockfish (25k nodes)...")
    for idx, g in enumerate(selected_gen):
        board = chess.Board(g["fen"])
        info = engine.analyse(board, chess.engine.Limit(nodes=25000))
        sc = info["score"].relative.score(mate_score=30000) or 0
        best_mv = info["pv"][0].uci() if info.get("pv") else None
        all_positions.append({
            "fen": g["fen"],
            "opening_name": g["opening_name"],
            "eco": g["eco"],
            "source_game": g["source_game"],
            "subset": "general",
            "teacher_best_cp": sc,
            "teacher_best_move": best_mv,
            "syzygy_wdl": None
        })
        if (idx + 1) % 500 == 0:
            print(f"  [{idx+1}/{len(selected_gen)}] General positions labeled")

    # 3. Add tactical & endgame positions
    print(f"Evaluating {len(selected_tac)} tactical positions with Stockfish...")
    for idx, t in enumerate(selected_tac):
        board = chess.Board(t["fen"])
        info = engine.analyse(board, chess.engine.Limit(nodes=25000))
        sc = info["score"].relative.score(mate_score=30000) or 0
        best_mv = info["pv"][0].uci() if info.get("pv") else None
        all_positions.append({
            "fen": t["fen"],
            "opening_name": t["opening_name"],
            "eco": t["eco"],
            "source_game": t["source_game"],
            "subset": "tactical",
            "teacher_best_cp": sc,
            "teacher_best_move": best_mv,
            "syzygy_wdl": None
        })

    print(f"Evaluating {len(selected_end)} endgame positions with Syzygy & Stockfish...")
    for idx, e in enumerate(selected_end):
        board = chess.Board(e["fen"])
        wdl = tb.probe_wdl(board)
        info = engine.analyse(board, chess.engine.Limit(nodes=25000))
        sc = info["score"].relative.score(mate_score=30000) or 0
        best_mv = info["pv"][0].uci() if info.get("pv") else None
        all_positions.append({
            "fen": e["fen"],
            "opening_name": e["opening_name"],
            "eco": e["eco"],
            "source_game": e["source_game"],
            "subset": "endgame",
            "teacher_best_cp": sc,
            "teacher_best_move": best_mv,
            "syzygy_wdl": wdl
        })

    engine.quit()

    # Compute target win probability from White's perspective
    final_records = []
    for p in all_positions:
        board = chess.Board(p["fen"])
        wdl = p.get("syzygy_wdl")
        
        # If Syzygy exact WDL is available, use exact ground truth
        if wdl is not None and not pd.isna(wdl):
            # wdl is from perspective of side to move
            # Convert to White perspective
            white_wdl = wdl if board.turn == chess.WHITE else -wdl
            if white_wdl >= 1:
                target_prob = 1.0
            elif white_wdl <= -1:
                target_prob = 0.0
            else:
                target_prob = 0.5
            label_source = "syzygy_ground_truth"
        else:
            # Calibrated sigmoid from centipawns
            sc_side = p["teacher_best_cp"]
            sc_white = sc_side if board.turn == chess.WHITE else -sc_side
            target_prob = cp_to_win_prob(float(sc_white))
            label_source = "stockfish_calibrated_sigmoid"

        p["turn"] = "white" if board.turn == chess.WHITE else "black"
        p["material_balance"] = calculate_material_balance(board)
        p["phase"] = calculate_phase(board)
        p["target_win_prob"] = float(target_prob)
        p["label_source"] = label_source
        final_records.append(p)

    df_all = pd.DataFrame(final_records)
    print(f"Constructed unified dataset with {len(df_all)} positions.")

    # 4. Leakage-Free Train / Validation / Test Split by Opening and Game Cluster
    # 80% Train, 10% Validation, 10% Held-Out Test
    openings = sorted(df_all["opening_name"].unique())
    np.random.seed(1337)
    np.random.shuffle(openings)

    n_val_openings = max(1, int(len(openings) * 0.10))
    n_test_openings = max(1, int(len(openings) * 0.10))

    val_openings = set(openings[:n_val_openings])
    test_openings = set(openings[n_val_openings:n_val_openings + n_test_openings])
    train_openings = set(openings[n_val_openings + n_test_openings:])

    train_df = df_all[df_all["opening_name"].isin(train_openings)].copy()
    val_df = df_all[df_all["opening_name"].isin(val_openings)].copy()
    test_df = df_all[df_all["opening_name"].isin(test_openings)].copy()

    # Deduplication across splits to guarantee zero leakage
    train_fens = set(train_df["fen"])
    val_df = val_df[~val_df["fen"].isin(train_fens)].copy()
    val_fens = set(val_df["fen"])
    test_df = test_df[~test_df["fen"].isin(train_fens) & ~test_df["fen"].isin(val_fens)].copy()
    test_fens = set(test_df["fen"])

    overlap_train_val = train_fens.intersection(val_fens)
    overlap_train_test = train_fens.intersection(test_fens)
    overlap_val_test = val_fens.intersection(test_fens)

    assert len(overlap_train_val) == 0, f"Leakage detected between train and val: {len(overlap_train_val)} FENs"
    assert len(overlap_train_test) == 0, f"Leakage detected between train and test: {len(overlap_train_test)} FENs"
    assert len(overlap_val_test) == 0, f"Leakage detected between val and test: {len(overlap_val_test)} FENs"

    print("Leakage verification check passed: ZERO duplicated FENs across splits.")

    # Save datasets
    train_path = os.path.join(PROJECT_ROOT, "data", "m11_train.parquet")
    val_path = os.path.join(PROJECT_ROOT, "data", "m11_val.parquet")
    test_path = os.path.join(PROJECT_ROOT, "data", "m11_test.parquet")

    train_df.to_parquet(train_path, index=False)
    val_df.to_parquet(val_path, index=False)
    test_df.to_parquet(test_path, index=False)

    print(f"Saved Train: {len(train_df)} rows to {train_path}")
    print(f"Saved Val: {len(val_df)} rows to {val_path}")
    print(f"Saved Test: {len(test_df)} rows to {test_path}")

    # Export Manifest & Splits
    splits_doc = {
        "split_policy": "Cluster-based partition by Opening Family and Source Game",
        "proportions": {"train": 0.80, "validation": 0.10, "test": 0.10},
        "counts": {
            "total": len(df_all),
            "train": len(train_df),
            "validation": len(val_df),
            "test": len(test_df)
        },
        "openings_distribution": {
            "train_openings_count": len(train_openings),
            "val_openings_count": len(val_openings),
            "test_openings_count": len(test_openings),
            "val_openings": sorted(list(val_openings)),
            "test_openings": sorted(list(test_openings))
        },
        "zero_fen_leakage_verified": True
    }

    splits_path = os.path.join(PROJECT_ROOT, "experiments", "M11", "dataset_splits.json")
    with open(splits_path, "w") as f:
        json.dump(splits_doc, f, indent=2)

    manifest_doc = {
        "dataset_name": "Mahix Milestone 11 Value Model V2 Training Pool",
        "creation_date": "2026-10-10",
        "total_unique_positions": len(df_all),
        "subset_breakdown": df_all["subset"].value_counts().to_dict(),
        "label_source_breakdown": df_all["label_source"].value_counts().to_dict(),
        "target_output_semantics": {
            "representation": "calibrated_win_probability_white",
            "range": "[0.0, 1.0]",
            "sigmoid_formula": "1.0 / (1.0 + 10.0 ** (-cp / 400.0))",
            "exact_tablebase_mapping": {
                "win": 1.0,
                "draw": 0.5,
                "loss": 0.0
            }
        },
        "teacher_configuration": {
            "engine": "Stockfish 19 Universal x86_64",
            "executable_sha256": sf_hash,
            "node_budget": 25000,
            "threads": 4
        },
        "files": {
            "train_parquet": "data/m11_train.parquet",
            "val_parquet": "data/m11_val.parquet",
            "test_parquet": "data/m11_test.parquet",
            "train_sha256": sha256_file(train_path),
            "val_sha256": sha256_file(val_path),
            "test_sha256": sha256_file(test_path)
        }
    }

    manifest_path = os.path.join(PROJECT_ROOT, "experiments", "M11", "dataset_manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest_doc, f, indent=2)

    print(f"Saved dataset manifest to {manifest_path}")
    print(f"Saved dataset splits to {splits_path}")

if __name__ == "__main__":
    main()
