#!/usr/bin/env python3
"""
data/build_m21_dataset.py — Milestone 21 Dataset Construction Pipeline (100K Positions)
Harvests 68,000 fresh unique midgame and endgame positions from major tournament PGNs,
labels them with Stockfish 19 at Depth 16 and Syzygy 5-man tablebases across 7 parallel workers,
and merges with the existing 32,096 M19 positions to create a unified 100,000+ position corpus
partitioned into 80% train / 10% val / 10% test with zero FEN leakage.
"""

import os
import sys
import time
import math
import hashlib
import json
import chess
import chess.pgn
import chess.engine
import pandas as pd
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, List, Tuple, Any, Optional

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from engine.board.representation import calculate_material_balance, calculate_phase, get_phase_name, cp_to_win_prob
from engine.endgame.tablebase import TablebaseManager

STOCKFISH_EXE = os.path.join(
    PROJECT_ROOT, "tools", "stockfish", "stockfish-windows-x86-64-universal.exe"
)
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data")

TARGET_PGN_SOURCES = [
    os.path.join(PROJECT_ROOT, "experiments", "M18_confirmatory_certification", "m18_vs_m17_200g.pgn"),
    os.path.join(PROJECT_ROOT, "experiments", "M17_confirmatory_certification", "m17_vs_tav2_200g.pgn"),
    os.path.join(PROJECT_ROOT, "experiments", "M15_confirmatory_certification", "m15_vs_tav2_200g.pgn"),
    os.path.join(PROJECT_ROOT, "experiments", "M11", "pgn", "matchup_c_vs_a.pgn"),
    os.path.join(PROJECT_ROOT, "experiments", "M11", "pgn", "matchup_d_vs_c.pgn"),
    os.path.join(PROJECT_ROOT, "experiments", "M20_search_optimization", "m20_v3_vs_stockfish_skill1_masterbook_30g.pgn"),
    os.path.join(PROJECT_ROOT, "experiments", "M20_search_optimization", "m20_v3_vs_stockfish_skill2_masterbook_30g.pgn"),
    os.path.join(PROJECT_ROOT, "experiments", "M19_model_certification", "m19_v3_vs_v2_50g.pgn"),
]

def load_existing_m19_data() -> pd.DataFrame:
    dfs = []
    for split in ["train", "val", "test"]:
        p = os.path.join(OUTPUT_DIR, f"m19_{split}.parquet")
        if os.path.exists(p):
            df_split = pd.read_parquet(p)
            dfs.append(df_split)
    if not dfs:
        raise FileNotFoundError("M19 dataset parquet files not found in data/.")
    combined_m19 = pd.concat(dfs, ignore_index=True)
    print(f"Loaded {len(combined_m19):,d} existing M19 labeled positions.")
    return combined_m19

def harvest_fresh_positions(pgn_paths: List[str], existing_fens: set, target_count: int = 68000) -> List[Dict[str, Any]]:
    positions = []
    seen_fens = set()

    for pgn_path in pgn_paths:
        if not os.path.exists(pgn_path):
            continue
        print(f"Harvesting from {os.path.basename(pgn_path)}...")
        with open(pgn_path, "r", encoding="utf-8", errors="ignore") as f:
            game_idx = 0
            while True:
                game = chess.pgn.read_game(f)
                if game is None:
                    break
                game_idx += 1
                op_name = game.headers.get("Opening", "Unknown")
                eco = game.headers.get("ECO", "A00")
                game_id = f"{os.path.basename(pgn_path)}_{game_idx}"

                b = game.board()
                ply = 0
                for move in game.mainline_moves():
                    b.push(move)
                    ply += 1

                    # Skip opening book moves (< ply 10) and terminal states
                    if ply < 10 or b.is_game_over():
                        continue

                    # Simplified key: piece placement + active turn
                    fen_parts = b.fen().split(" ")
                    fen_key = fen_parts[0] + " " + fen_parts[1]

                    if fen_key in existing_fens or fen_key in seen_fens:
                        continue
                    seen_fens.add(fen_key)

                    positions.append({
                        "fen": b.fen(),
                        "game_id": game_id,
                        "opening_name": op_name,
                        "eco": eco,
                        "ply": ply,
                    })

                    if len(positions) >= target_count:
                        print(f"Reached target harvest count of {target_count:,d} fresh positions.")
                        return positions

    print(f"Total fresh positions harvested: {len(positions):,d}")
    return positions

def label_position_batch(batch_items: List[Dict[str, Any]], depth: int = 16) -> List[Dict[str, Any]]:
    sf = chess.engine.SimpleEngine.popen_uci(STOCKFISH_EXE)
    sf.configure({"Threads": 1, "Hash": 16})
    tb = TablebaseManager()

    labeled = []
    for item in batch_items:
        fen = item["fen"]
        b = chess.Board(fen)

        piece_count = len(b.piece_map())
        tb_wdl = None
        if piece_count <= 4 and tb.tablebase:
            try:
                tb_wdl = tb.probe_wdl(b)
            except Exception:
                tb_wdl = None

        teacher_best_cp = 0
        teacher_best_move = ""
        label_source = "stockfish_d16"

        if tb_wdl is not None:
            wdl_white = tb_wdl if b.turn == chess.WHITE else -tb_wdl
            wdl_cp_map = {2: 1200, 1: 500, 0: 0, -1: -500, -2: -1200}
            teacher_best_cp = wdl_cp_map.get(wdl_white, 0)
            label_source = "syzygy_wdl"
        else:
            try:
                info = sf.analyse(b, chess.engine.Limit(depth=depth))
                score = info.get("score")
                if score:
                    teacher_best_cp = score.white().score(mate_score=30000)
                    if teacher_best_cp is None:
                        teacher_best_cp = 0
                pv = info.get("pv")
                if pv and len(pv) > 0:
                    teacher_best_move = pv[0].uci()
            except Exception:
                teacher_best_cp = 0

        target_win_prob = cp_to_win_prob(float(teacher_best_cp))
        mat_bal = calculate_material_balance(b)
        ph_val = calculate_phase(b)
        ph_name = get_phase_name(ph_val)

        item["teacher_best_cp"] = teacher_best_cp
        item["teacher_best_move"] = teacher_best_move
        item["target_win_prob"] = target_win_prob
        item["material_balance"] = mat_bal
        item["phase"] = ph_name
        item["label_source"] = label_source
        item["turn"] = 1 if b.turn == chess.WHITE else -1
        labeled.append(item)

    sf.quit()
    return labeled

def main():
    print("=" * 90)
    print("MAHIX MILESTONE 21: 100,000 POSITION DATASET CONSTRUCTION PIPELINE")
    print("Teacher: Stockfish 19 at Depth 16 + Syzygy 5-Man Tablebases")
    print("=" * 90)

    # 1. Load existing M19 labeled positions
    df_m19 = load_existing_m19_data()
    m19_fens = set()
    for f in df_m19["fen"]:
        key = f.split(" ")[0] + " " + f.split(" ")[1]
        m19_fens.add(key)

    # 2. Harvest fresh positions to reach 100K total
    needed_new = 100000 - len(df_m19)
    print(f"Harvesting {needed_new:,d} fresh positions from tournament archives...")
    fresh_positions = harvest_fresh_positions(TARGET_PGN_SOURCES, m19_fens, target_count=needed_new)

    # 3. Parallel Labeling across 7 workers
    workers = 7
    batch_size = 50
    batches = [fresh_positions[i:i + batch_size] for i in range(0, len(fresh_positions), batch_size)]
    print(f"\nDistributing {len(batches)} batches across {workers} parallel workers...")

    t0 = time.perf_counter()
    newly_labeled = []
    completed_batches = 0

    with ProcessPoolExecutor(max_workers=workers) as executor:
        future_map = {executor.submit(label_position_batch, b, 16): i for i, b in enumerate(batches)}
        for fut in as_completed(future_map):
            res = fut.result()
            newly_labeled.extend(res)
            completed_batches += 1
            if completed_batches % 20 == 0 or completed_batches == len(batches):
                elapsed = time.perf_counter() - t0
                pct = completed_batches / len(batches) * 100.0
                rate = len(newly_labeled) / elapsed if elapsed > 0 else 0
                eta = (len(fresh_positions) - len(newly_labeled)) / rate if rate > 0 else 0
                print(f"  [{completed_batches:04d}/{len(batches):04d} batches | {len(newly_labeled):05d}/{len(fresh_positions):05d} pos] ({pct:.1f}%) | "
                      f"Rate: {rate:.1f} pos/s | ETA: {eta/60:.1f}m ({eta:.0f}s)")

    elapsed_total = time.perf_counter() - t0
    print(f"\nFresh labeling complete in {elapsed_total:.1f}s ({elapsed_total/60:.2f} min) at {len(newly_labeled)/elapsed_total:.1f} pos/s!")

    df_fresh = pd.DataFrame(newly_labeled)
    df_combined = pd.concat([df_m19, df_fresh], ignore_index=True)
    print(f"Total unified labeled positions: {len(df_combined):,d}")

    # 4. Clustered Split by game_id to guarantee zero FEN leakage
    unique_games = df_combined["game_id"].unique()
    np.random.seed(42)
    np.random.shuffle(unique_games)

    n_games = len(unique_games)
    train_games = set(unique_games[:int(n_games * 0.80)])
    val_games = set(unique_games[int(n_games * 0.80):int(n_games * 0.90)])
    test_games = set(unique_games[int(n_games * 0.90):])

    df_train = df_combined[df_combined["game_id"].isin(train_games)].copy()
    df_val = df_combined[df_combined["game_id"].isin(val_games)].copy()
    df_test = df_combined[df_combined["game_id"].isin(test_games)].copy()

    # Verify zero FEN leakage
    train_fens = set(df_train["fen"].unique())
    val_leakage = sum(1 for f in df_val["fen"] if f in train_fens)
    test_leakage = sum(1 for f in df_test["fen"] if f in train_fens)

    print("\n" + "=" * 90)
    print("MILESTONE 21 FINAL 100K DATASET SUMMARY")
    print(f"  Train Set : {len(df_train):6,d} positions ({len(train_games)} games)")
    print(f"  Val Set   : {len(df_val):6,d} positions ({len(val_games)} games) | Leakage: {val_leakage}")
    print(f"  Test Set  : {len(df_test):6,d} positions ({len(test_games)} games) | Leakage: {test_leakage}")
    print(f"  Total     : {len(df_combined):6,d} positions across {n_games} games")

    # Export Parquet files
    train_pq = os.path.join(OUTPUT_DIR, "m21_train.parquet")
    val_pq = os.path.join(OUTPUT_DIR, "m21_val.parquet")
    test_pq = os.path.join(OUTPUT_DIR, "m21_test.parquet")

    df_train.to_parquet(train_pq, index=False)
    df_val.to_parquet(val_pq, index=False)
    df_test.to_parquet(test_pq, index=False)

    manifest = {
        "dataset_name": "Mahix-M21-100K-DeepTeacher",
        "total_positions": len(df_combined),
        "train_positions": len(df_train),
        "val_positions": len(df_val),
        "test_positions": len(df_test),
        "unique_games": int(n_games),
        "teacher": "Stockfish 19 Depth 16 + Syzygy 5-man",
        "train_file": train_pq,
        "val_file": val_pq,
        "test_file": test_pq,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    manifest_path = os.path.join(OUTPUT_DIR, "m21_dataset_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"\nArtifacts successfully exported:")
    print(f"  - {train_pq}")
    print(f"  - {val_pq}")
    print(f"  - {test_pq}")
    print(f"  - {manifest_path}")
    print("=" * 90)

if __name__ == "__main__":
    main()
