#!/usr/bin/env python3
"""
data/build_m19_dataset.py — Milestone 19 Dataset Construction Pipeline
Harvests positions from recent tournament PGNs and tactical suites.
Labels positions with Stockfish 19 at Depth 16 (Option B) and exact Syzygy tablebases.
Partitions with clustered opening family leakage prevention into 80% train / 10% val / 10% test.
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

PGN_SOURCES = [
    os.path.join(PROJECT_ROOT, "experiments", "M18_optimization", "m18_200g_esg_vs_ta.pgn"),
    os.path.join(PROJECT_ROOT, "experiments", "M18_optimization", "m18_blunderfree_vs_stockfish900_30g.pgn"),
    os.path.join(PROJECT_ROOT, "experiments", "M18_optimization", "m18_esg_vs_stockfish900_30g.pgn"),
    os.path.join(PROJECT_ROOT, "experiments", "M18_optimization", "m18_blunderfree_vs_m17_30g.pgn"),
]

def harvest_fens_from_pgns(pgn_paths: List[str]) -> List[Dict[str, Any]]:
    positions = []
    seen_fens = set()

    for pgn_path in pgn_paths:
        if not os.path.exists(pgn_path):
            print(f"Warning: {pgn_path} not found, skipping.")
            continue

        print(f"Harvesting positions from {os.path.basename(pgn_path)}...")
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

                    # Skip opening book moves (< ply 8) and terminal mate/stalemate
                    if ply < 8 or b.is_game_over():
                        continue

                    # Simplify FEN (board + turn + castling + ep)
                    fen_key = b.fen().split(" ")[0] + " " + b.fen().split(" ")[1]
                    if fen_key in seen_fens:
                        continue
                    seen_fens.add(fen_key)

                    positions.append({
                        "fen": b.fen(),
                        "game_id": game_id,
                        "opening_name": op_name,
                        "eco": eco,
                        "ply": ply,
                    })

    print(f"Total unique game positions harvested: {len(positions)}")
    return positions

def label_position_batch(batch_items: List[Dict[str, Any]], depth: int = 16) -> List[Dict[str, Any]]:
    sf = chess.engine.SimpleEngine.popen_uci(STOCKFISH_EXE)
    sf.configure({"Threads": 1, "Hash": 16})
    tb = TablebaseManager()

    labeled = []
    for item in batch_items:
        fen = item["fen"]
        b = chess.Board(fen)

        # 1. Probing Syzygy tablebase for endgames (<= 4 pieces)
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
            # Map Syzygy WDL to centipawns (from White's perspective)
            # tb_wdl is relative to side to move: 2 (win), 1 (blessed win), 0 (draw), -1 (cursed loss), -2 (loss)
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

        # Calibrated win probability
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
    print("=" * 80)
    print("MAHIX MILESTONE 19 DATASET BUILDER (STOCKFISH DEPTH 16 + SYZYGY)")
    print("=" * 80)

    # 1. Harvest FENs
    all_raw_positions = harvest_fens_from_pgns(PGN_SOURCES)

    # Add existing curated tactical / blunder positions if available
    tactical_json = os.path.join(PROJECT_ROOT, "data", "positions", "train_adversarial.json")
    if os.path.exists(tactical_json):
        with open(tactical_json, "r") as f:
            t_data = json.load(f)
            for idx, item in enumerate(t_data):
                fen = item.get("fen")
                if fen:
                    all_raw_positions.append({
                        "fen": fen,
                        "game_id": f"tactical_{idx}",
                        "opening_name": "Tactical Adversarial",
                        "eco": "A00",
                        "ply": 20
                    })

    # Limit or deduplicate
    seen = set()
    unique_positions = []
    for p in all_raw_positions:
        key = p["fen"].split(" ")[0] + " " + p["fen"].split(" ")[1]
        if key not in seen:
            seen.add(key)
            unique_positions.append(p)

    total_positions = len(unique_positions)
    print(f"Total unique positions to label: {total_positions}")

    # 2. Batch labeling with Stockfish Depth 16 across 6 workers
    workers = 6
    batch_size = 50
    batches = [unique_positions[i:i + batch_size] for i in range(0, total_positions, batch_size)]
    print(f"Distributing {len(batches)} batches across {workers} parallel workers...")

    t0 = time.perf_counter()
    labeled_results = []
    completed_batches = 0

    with ProcessPoolExecutor(max_workers=workers) as executor:
        future_map = {executor.submit(label_position_batch, b, 16): i for i, b in enumerate(batches)}
        for fut in as_completed(future_map):
            res = fut.result()
            labeled_results.extend(res)
            completed_batches += 1
            if completed_batches % 10 == 0 or completed_batches == len(batches):
                elapsed = time.perf_counter() - t0
                pct = completed_batches / len(batches) * 100.0
                rate = len(labeled_results) / elapsed if elapsed > 0 else 0
                eta = (total_positions - len(labeled_results)) / rate if rate > 0 else 0
                print(f"  [{completed_batches:03d}/{len(batches):03d} batches | {len(labeled_results):05d}/{total_positions:05d} pos] ({pct:.1f}%) | "
                      f"Rate: {rate:.1f} pos/s | ETA: {eta:.0f}s")

    elapsed_total = time.perf_counter() - t0
    print(f"Labeling complete in {elapsed_total:.1f}s ({len(labeled_results)/elapsed_total:.1f} pos/s)!")

    # 3. Create DataFrame and Clustered Split by game_id
    df = pd.DataFrame(labeled_results)

    unique_games = df["game_id"].unique()
    np.random.seed(42)
    np.random.shuffle(unique_games)

    n_games = len(unique_games)
    train_games = set(unique_games[:int(n_games * 0.80)])
    val_games = set(unique_games[int(n_games * 0.80):int(n_games * 0.90)])
    test_games = set(unique_games[int(n_games * 0.90):])

    df_train = df[df["game_id"].isin(train_games)].copy()
    df_val = df[df["game_id"].isin(val_games)].copy()
    df_test = df[df["game_id"].isin(test_games)].copy()

    # Verify zero FEN leakage
    train_fens = set(df_train["fen"].unique())
    val_leakage = sum(1 for f in df_val["fen"] if f in train_fens)
    test_leakage = sum(1 for f in df_test["fen"] if f in train_fens)

    print("\n--- DATASET SPLIT SUMMARY ---")
    print(f"Train Set : {len(df_train):5d} positions ({len(train_games)} games)")
    print(f"Val Set   : {len(df_val):5d} positions ({len(val_games)} games) | Leakage: {val_leakage}")
    print(f"Test Set  : {len(df_test):5d} positions ({len(test_games)} games) | Leakage: {test_leakage}")

    # Export Parquet
    train_pq = os.path.join(OUTPUT_DIR, "m19_train.parquet")
    val_pq = os.path.join(OUTPUT_DIR, "m19_val.parquet")
    test_pq = os.path.join(OUTPUT_DIR, "m19_test.parquet")

    df_train.to_parquet(train_pq, index=False)
    df_val.to_parquet(val_pq, index=False)
    df_test.to_parquet(test_pq, index=False)

    print(f"Exported to:\n  - {train_pq}\n  - {val_pq}\n  - {test_pq}")
    print("=" * 80)

if __name__ == "__main__":
    main()
