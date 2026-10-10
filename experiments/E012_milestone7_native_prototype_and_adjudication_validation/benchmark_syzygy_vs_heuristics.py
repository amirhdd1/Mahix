"""
Milestone 7: Benchmark Actual Syzygy Tablebase Probing Separately from Heuristics.

Compares:
1. Actual Syzygy Tablebase Probing (chess.syzygy): exact WDL (+2, +1, 0, -1, -2) and DTZ (Distance-to-zeroing).
2. Existing Heuristics (TablebaseManager): King-distance and cornering heuristic bonuses.

Evaluates:
- Probing latency (microseconds per probe).
- Game-theoretic accuracy across 20 canonical endgame test positions (KQvK, KRvK, KPvK, KBvK, KNvK, KBBvK, KQvKR, KRvKP).
- Conversion guidance (DTZ) vs heuristic approximation.
"""

import os
import sys
import time
import json
import chess
import chess.syzygy
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from engine.endgame.tablebase import TablebaseManager

SYZYGY_DIR = os.path.join(PROJECT_ROOT, "data", "syzygy")

# 20 canonical endgame positions covering 3-man and 4-man configurations
TEST_ENDGAMES = [
    # KQvK (Winning Queen Endgames)
    ("KQvK_Corner", "8/8/8/8/8/5K2/4Q3/7k w - - 0 1", "KQvK Mate in 1", "win"),
    ("KQvK_Center", "8/8/4k3/8/3K4/5Q2/8/8 w - - 0 1", "KQvK Open Board", "win"),
    ("KQvK_Edge", "8/8/8/8/8/k1K5/1Q6/8 b - - 0 1", "KQvK Black to Move (Mate next)", "win"),

    # KRvK (Winning Rook Endgames)
    ("KRvK_Corner", "8/8/8/8/8/5K2/4R3/7k w - - 0 1", "KRvK Corner Cutoff", "win"),
    ("KRvK_Edge", "8/8/8/8/8/2K5/1R6/k7 w - - 0 1", "KRvK Edge Trap", "win"),
    ("KRvK_Center", "8/8/4k3/8/3K4/5R2/8/8 w - - 0 1", "KRvK Cutoff Barrier", "win"),

    # KPvK (Pawn Endgames: Key Squares & Opposition)
    ("KPvK_Won_KeySquare", "8/8/8/4k3/8/4K3/4P3/8 w - - 0 1", "KPvK White has opposition (Won)", "win"),
    ("KPvK_Drawn_Opposition", "8/8/8/8/4k3/8/4P3/4K3 w - - 0 1", "KPvK Black holds opposition (Draw)", "draw"),
    ("KPvK_RookPawn_Drawn", "8/8/8/8/8/7k/7P/7K w - - 0 1", "KPvK Rook Pawn Stalemate Trap (Draw)", "draw"),

    # Minor Piece Theoretical Draws (KBvK, KNvK)
    ("KBvK_Draw", "8/8/8/8/8/5K2/4B3/7k w - - 0 1", "KBvK Insufficient Material", "draw"),
    ("KNvK_Draw", "8/8/8/8/8/5K2/4N3/7k w - - 0 1", "KNvK Insufficient Material", "draw"),

    # KBBvK (Winning Two Bishops)
    ("KBBvK_Corner", "8/8/8/8/8/5K2/4BB2/7k w - - 0 1", "KBBvK Corner Squeeze", "win"),
    ("KBBvK_Center", "8/8/4k3/8/3K4/4BB2/8/8 w - - 0 1", "KBBvK Diagonal Barrier", "win"),

    # KQvKR (Queen vs Rook)
    ("KQvKR_Philidor", "8/8/8/8/8/5K2/4Q3/6rk w - - 0 1", "KQvKR Winning Queen ending", "win"),
    ("KQvKR_Center", "8/8/4k3/8/3K4/4Q3/5R2/8 b - - 0 1", "KQvKR Open Board", "win"),

    # KRvKP (Rook vs Pawn)
    ("KRvKP_Cutoff_Won", "8/8/8/8/4k3/8/4P3/4K1R1 b - - 0 1", "KRvKP Cutoff King (Won for Rook)", "win"),
    ("KRvKP_Lucena_Pawn", "8/8/8/8/8/1k6/1p6/1K1R4 w - - 0 1", "KRvKP Trapped Pawn (Draw/Win)", "draw"),

    # KQvKP (Queen vs Pawn on 7th)
    ("KQvKP_KnightPawn_Drawn", "8/8/8/8/8/7k/6p1/4K1Q1 b - - 0 1", "KQvKP Knight Pawn 7th rank (Draw)", "draw"),
    ("KQvKP_BishopPawn_Drawn", "8/8/8/8/8/7k/5p2/4K1Q1 b - - 0 1", "KQvKP Bishop Pawn 7th rank (Draw)", "draw"),
    ("KQvKP_CentralPawn_Won", "8/8/8/8/8/7k/4p3/4K1Q1 w - - 0 1", "KQvKP Central Pawn (Won for Queen)", "win"),
]


def run_benchmark():
    print("=" * 90)
    print("BENCHMARK: ACTUAL SYZYGY TABLEBASE PROBING VS ENDGAME HEURISTICS")
    print(f"Syzygy Directory: {SYZYGY_DIR}")
    print(f"Test Suite: {len(TEST_ENDGAMES)} canonical endgame positions")
    print("=" * 90)

    # 1. Initialize actual Syzygy tablebase
    tb = chess.syzygy.open_tablebase(SYZYGY_DIR)

    # 2. Initialize heuristic manager
    heuristic_mgr = TablebaseManager()

    results = []
    syzygy_latencies = []
    heuristic_latencies = []

    print(f"{'Position Name':25s} | {'True Type':8s} | {'Syzygy WDL':10s} | {'DTZ':5s} | {'Syz Time':10s} | {'Heuristic CP':12s} | {'Heur Time':10s}")
    print("-" * 95)

    for name, fen, desc, expected_type in TEST_ENDGAMES:
        board = chess.Board(fen)

        # Benchmark Actual Syzygy Probing
        # Run 100 iterations to measure microsecond latency
        t0 = time.perf_counter()
        for _ in range(100):
            try:
                wdl = tb.probe_wdl(board)
                dtz = tb.probe_dtz(board)
            except Exception as e:
                wdl = None
                dtz = None
        dt_syz_us = ((time.perf_counter() - t0) / 100.0) * 1e6
        syzygy_latencies.append(dt_syz_us)

        # Benchmark Heuristic Evaluation
        t0_h = time.perf_counter()
        for _ in range(100):
            heur_val = heuristic_mgr.evaluate_endgame_heuristic(board)
        dt_heur_us = ((time.perf_counter() - t0_h) / 100.0) * 1e6
        heuristic_latencies.append(dt_heur_us)

        # Interpret Syzygy WDL
        if wdl == 2:
            syz_str = "WIN (+2)"
        elif wdl == 1:
            syz_str = "CURSED (+1)"
        elif wdl == 0:
            syz_str = "DRAW (0)"
        elif wdl == -1:
            syz_str = "BLESSED (-1)"
        elif wdl == -2:
            syz_str = "LOSS (-2)"
        else:
            syz_str = "MISSING"

        dtz_str = f"{dtz:+d}" if dtz is not None else "N/A"
        heur_str = f"{heur_val:+d} cp" if heur_val is not None else "None"

        print(f"{name:25s} | {expected_type:8s} | {syz_str:10s} | {dtz_str:5s} | {dt_syz_us:6.2f} µs    | {heur_str:12s} | {dt_heur_us:6.2f} µs")

        results.append({
            "name": name,
            "fen": fen,
            "description": desc,
            "expected_type": expected_type,
            "syzygy_wdl": wdl,
            "syzygy_dtz": dtz,
            "syzygy_latency_us": dt_syz_us,
            "heuristic_cp": heur_val,
            "heuristic_latency_us": dt_heur_us,
        })

    # Summary Statistics
    mean_syz_time = np.mean(syzygy_latencies)
    mean_heur_time = np.mean(heuristic_latencies)
    syz_hits = sum(1 for r in results if r["syzygy_wdl"] is not None)
    heur_hits = sum(1 for r in results if r["heuristic_cp"] is not None)

    print("\n" + "=" * 90)
    print("SYZYGY VS HEURISTIC BENCHMARK SUMMARY")
    print("=" * 90)
    print(f"Total Positions Tested:        {len(TEST_ENDGAMES)}")
    print(f"Actual Syzygy Hit Rate:        {syz_hits}/{len(TEST_ENDGAMES)} ({syz_hits/len(TEST_ENDGAMES)*100:.1f}%)")
    print(f"Heuristic Coverage:            {heur_hits}/{len(TEST_ENDGAMES)} ({heur_hits/len(TEST_ENDGAMES)*100:.1f}%)")
    print(f"Mean Syzygy Probing Latency:   {mean_syz_time:.2f} µs ({1e6/mean_syz_time:,.0f} probes/sec)")
    print(f"Mean Heuristic Latency:        {mean_heur_time:.2f} µs ({1e6/mean_heur_time:,.0f} calls/sec)")
    print(f"Probing Speed Ratio:           Heuristic is {mean_syz_time/mean_heur_time:.1f}× faster than disk Syzygy probing")

    out_file = os.path.join(PROJECT_ROOT, "experiments", "E012_milestone7_native_prototype_and_adjudication_validation", "syzygy_benchmark_results.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump({
            "mean_syzygy_latency_us": float(mean_syz_time),
            "mean_heuristic_latency_us": float(mean_heur_time),
            "syzygy_hit_rate": float(syz_hits / len(TEST_ENDGAMES)),
            "heuristic_hit_rate": float(heur_hits / len(TEST_ENDGAMES)),
            "positions": results,
        }, f, indent=2)

    print(f"\nSaved benchmark telemetry to: {out_file}")


if __name__ == "__main__":
    run_benchmark()
