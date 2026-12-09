#!/usr/bin/env python3
# Copyright (C) 2026 Amirhossein Haddadi
# SPDX-License-Identifier: GPL-3.0-only
"""
training/build_1m_dataset.py — Pipeline to build the 1M+ Position Training Corpus for NNUE v3.
Merges existing 125k Depth-16 labeled positions with 125k fresh tournament positions labeled
via parallel Stockfish 19 workers to create a 250k base dataset (1M+ under 4-fold group symmetry).
"""

import os
import sys
import time
import math
import glob
import chess
import chess.pgn
import chess.engine
import pandas as pd
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import List, Dict, Any, Tuple

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
STOCKFISH_EXE = os.path.join(PROJECT_ROOT, "tools", "stockfish", "stockfish-windows-x86-64-universal.exe")
OUTPUT_PARQUET = os.path.join(DATA_DIR, "m48_1m_base.parquet")

def cp_to_win_prob(cp: float) -> float:
    return 1.0 / (1.0 + math.pow(10.0, -cp / 400.0))

def load_existing_positions() -> Tuple[List[Dict[str, Any]], set]:
    sources = [
        os.path.join(DATA_DIR, "m21_train.parquet"),
        os.path.join(DATA_DIR, "m21_val.parquet"),
        os.path.join(DATA_DIR, "m21_test.parquet"),
        os.path.join(DATA_DIR, "m19_train.parquet"),
    ]
    seen_fens = set()
    records = []
    for s in sources:
        if os.path.exists(s):
            df = pd.read_parquet(s)
            for _, row in df.iterrows():
                fen = row["fen"]
                key = " ".join(fen.split(" ")[:4])
                if key not in seen_fens:
                    seen_fens.add(key)
                    records.append({
                        "fen": fen,
                        "target_win_prob": float(row["target_win_prob"]),
                    })
    print(f"Loaded {len(records):,d} existing labeled positions.")
    return records, seen_fens

def harvest_fresh_fens(existing_keys: set, target_fresh: int = 125000) -> List[str]:
    CLEAN_PGNS = [
        os.path.join(PROJECT_ROOT, "experiments", "M18_confirmatory_certification", "m18_vs_m17_200g.pgn"),
        os.path.join(PROJECT_ROOT, "experiments", "M17_confirmatory_certification", "m17_vs_tav2_200g.pgn"),
        os.path.join(PROJECT_ROOT, "experiments", "M15_confirmatory_certification", "m15_vs_tav2_200g.pgn"),
        os.path.join(PROJECT_ROOT, "experiments", "M22_championship_quad_and_sf200", "m22_quad_championship_204g.pgn"),
        os.path.join(PROJECT_ROOT, "experiments", "recreation_match", "mahix_ladder_sf4_6_8_10_80g.pgn"),
        os.path.join(PROJECT_ROOT, "experiments", "recreation_match", "mahix_ladder_sf12_14_16_20_80g.pgn"),
        os.path.join(PROJECT_ROOT, "experiments", "recreation_match", "mahix_ladder_sf2_4_6_8_10_50g.pgn"),
        os.path.join(PROJECT_ROOT, "experiments", "E018_release_candidate_certification", "pgn", "matchup_d_see_on_vs_see_off.pgn"),
        os.path.join(PROJECT_ROOT, "experiments", "E017_egs_ta_native_revival", "pgn", "stockfish_ladder", "sf_bench_d_vs_sf_skill0_2_4_6_8.pgn"),
    ]
    CLEAN_PGNS.extend(glob.glob(os.path.join(PROJECT_ROOT, "experiments", "stockfish_benchmark", "*.pgn")))

    fresh_fens = []
    seen = set(existing_keys)

    for pgn_path in CLEAN_PGNS:
        if not os.path.exists(pgn_path):
            continue
        try:
            with open(pgn_path, "r", encoding="utf-8", errors="ignore") as f:
                while True:
                    game = chess.pgn.read_game(f)
                    if game is None:
                        break
                    b = game.board()
                    ply = 0
                    for move in game.mainline_moves():
                        b.push(move)
                        ply += 1
                        if ply >= 10 and not b.is_game_over():
                            key = " ".join(b.fen().split(" ")[:4])
                            if key not in seen:
                                seen.add(key)
                                fresh_fens.append(b.fen())
                                if len(fresh_fens) >= target_fresh:
                                    print(f"Collected {len(fresh_fens):,d} fresh candidate FENs.")
                                    return fresh_fens
        except Exception:
            continue

    print(f"Collected {len(fresh_fens):,d} fresh candidate FENs.")
    return fresh_fens

def label_chunk_worker(fens: List[str], depth: int = 8) -> List[Dict[str, Any]]:
    sf = chess.engine.SimpleEngine.popen_uci(STOCKFISH_EXE)
    sf.configure({"Threads": 1, "Hash": 16})
    results = []
    try:
        for fen in fens:
            b = chess.Board(fen)
            info = sf.analyse(b, chess.engine.Limit(depth=depth))
            score = info.get("score")
            if score is None:
                continue
            # Relative score to centipawns for side to move
            if score.is_mate():
                m = score.relative.mate()
                cp = 30000 if m > 0 else -30000
            else:
                cp = score.relative.score()
            if cp is None:
                cp = 0

            # Convert to White win prob:
            # If b.turn == chess.WHITE, cp is from White's POV.
            # If b.turn == chess.BLACK, cp is from Black's POV, so White cp is -cp.
            white_cp = cp if b.turn == chess.WHITE else -cp
            win_p = cp_to_win_prob(white_cp)
            results.append({
                "fen": fen,
                "target_win_prob": float(win_p),
            })
    finally:
        sf.quit()
    return results

def main():
    t_start = time.perf_counter()
    print("=== Step 1: Loading Existing Certified Datasets ===")
    existing_records, existing_keys = load_existing_positions()

    print("\n=== Step 2: Harvesting Fresh Tournament FENs ===")
    target_fresh = 125000
    fresh_fens = harvest_fresh_fens(existing_keys, target_fresh=target_fresh)

    print(f"\n=== Step 3: Parallel Stockfish 19 Labeling ({len(fresh_fens):,d} positions) ===")
    num_workers = 6
    chunk_size = 2000
    chunks = [fresh_fens[i:i + chunk_size] for i in range(0, len(fresh_fens), chunk_size)]
    print(f"Dispatching {len(chunks)} chunks across {num_workers} parallel workers...")

    labeled_fresh = []
    completed = 0
    t0_label = time.perf_counter()

    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = {executor.submit(label_chunk_worker, chunk, 8): i for i, chunk in enumerate(chunks)}
        for future in as_completed(futures):
            res = future.result()
            labeled_fresh.extend(res)
            completed += len(res)
            elapsed = time.perf_counter() - t0_label
            rate = completed / elapsed if elapsed > 0 else 1
            eta = (len(fresh_fens) - completed) / rate if rate > 0 else 0
            if len(labeled_fresh) % 10000 < chunk_size or completed >= len(fresh_fens):
                print(f"Labeled: {completed:7,d} / {len(fresh_fens):,d} positions ({completed/len(fresh_fens)*100:5.1f}%) | "
                      f"Speed: {rate:6.1f} pos/sec | ETA: {eta/60:4.1f}m", flush=True)

    print("\n=== Step 4: Merging & Deduplicating Dataset ===")
    all_records = existing_records + labeled_fresh
    df_all = pd.DataFrame(all_records)
    df_all = df_all.drop_duplicates(subset=["fen"]).reset_index(drop=True)
    print(f"Total Base Positions in Corpus: {len(df_all):,d}")
    print(f"Effective positions under 4-fold group symmetry: {len(df_all) * 4:,d}")

    print(f"Saving merged corpus to {OUTPUT_PARQUET}...")
    df_all.to_parquet(OUTPUT_PARQUET, index=False)
    total_time = time.perf_counter() - t_start
    print(f"Corpus successfully built in {total_time/60:.2f} minutes!")

if __name__ == "__main__":
    main()
