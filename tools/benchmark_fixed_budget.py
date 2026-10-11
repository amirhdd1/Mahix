#!/usr/bin/env python3
"""
tools/benchmark_fixed_budget.py
Systematic benchmark across the Mahix Failure Corpus at Fixed Nodes and Fixed Time.

Evaluates:
- Variant D (Native Fixed-T1 + Model V2)
- Mahix-TA-V2 (Native Tactical-Adaptive + Model V2)
- Mahix-EGS-V2 (Native EGS + Model V2)
- Variant C (Native Fixed-T1 + Model V1) - to isolate model architecture effects!

Regimes:
1. Fixed Node Limits: [500, 1000, 2500, 5000]
2. Fixed Time Limits: [50ms, 100ms, 250ms]

Metrics:
- Solve Rate (% correct best move found)
- Effective Depth reached
- TT Hit Rate & Efficiency
- Breakdown by Position Class (Tactical, Endgame, Positional)
"""

import os
import sys
import time
import json
from typing import Dict, List, Any
import chess
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from engine.search.native_search import NativeSearchEngine
from engine.book.opening_book import OpeningBookManager
from engine.endgame.tablebase import TablebaseManager

CORPUS_PATH = os.path.join(PROJECT_ROOT, "data", "failure_corpus.json")
OUTPUT_REPORT = os.path.join(PROJECT_ROOT, "experiments", "E017_egs_ta_native_revival", "benchmark_fixed_budget_results.json")

V1_ONNX = os.path.join(PROJECT_ROOT, "models", "fixed_t1_v1.onnx")
V2_ONNX = os.path.join(PROJECT_ROOT, "models", "fixed_t1_v2.onnx")

ENGINES = {
    "Variant_D": {"model": V2_ONNX, "policy": "fixed_t1"},
    "TA_V2": {"model": V2_ONNX, "policy": "tactical_adaptive"},
    "EGS_V2": {"model": V2_ONNX, "policy": "egs"},
    "Variant_C": {"model": V1_ONNX, "policy": "fixed_t1"},
}

def load_corpus() -> List[Dict[str, Any]]:
    with open(CORPUS_PATH, "r", encoding="utf-8") as f:
        doc = json.load(f)
        return doc.get("positions", [])

def run_benchmark():
    corpus = load_corpus()
    print("=" * 80)
    print(f"MAHIX BENCHMARK: FIXED NODE & FIXED TIME REGIMES")
    print(f"Corpus size: {len(corpus)} positions")
    print(f"Engines: {list(ENGINES.keys())}")
    print("=" * 80)

    book = OpeningBookManager()
    tb = TablebaseManager()

    NODE_BUDGETS = [500, 1000, 2500, 5000]
    TIME_BUDGETS = [0.050, 0.100, 0.250] # 50ms, 100ms, 250ms

    results = {
        "metadata": {
            "date": time.strftime("%Y-%m-%d %H:%M:%S"),
            "corpus_size": len(corpus),
            "node_budgets": NODE_BUDGETS,
            "time_budgets_s": TIME_BUDGETS,
        },
        "fixed_nodes": {},
        "fixed_time": {},
        "class_breakdown": {}
    }

    # Instantiate engines
    engine_instances = {}
    for eng_name, cfg in ENGINES.items():
        engine_instances[eng_name] = NativeSearchEngine(
            model_path=cfg["model"],
            hash_size_mb=32,
            book=book,
            tablebase=tb,
            search_policy=cfg["policy"]
        )

    # 1. FIXED NODES BENCHMARK
    print("\n--- 1. FIXED NODES BENCHMARK ---")
    for n_limit in NODE_BUDGETS:
        print(f"\nEvaluating Node Limit: {n_limit} nodes")
        results["fixed_nodes"][str(n_limit)] = {}
        for eng_name, eng in engine_instances.items():
            solved = 0
            depths = []
            nodes_used = []
            times_ms = []

            for p in corpus:
                board = chess.Board(p["fen"])
                acceptable = [chess.Move.from_uci(m) for m in p.get("acceptable_moves", [p["best_move"]])]

                res = eng.search(board, max_depth=20, max_nodes=n_limit, time_limit=5.0)
                is_correct = (res.best_move in acceptable)
                if is_correct:
                    solved += 1
                depths.append(res.depth)
                nodes_used.append(res.nodes)
                times_ms.append(res.time_taken * 1000.0)

            solve_pct = (solved / len(corpus)) * 100.0
            mean_d = float(np.mean(depths))
            mean_n = float(np.mean(nodes_used))
            mean_t = float(np.mean(times_ms))

            results["fixed_nodes"][str(n_limit)][eng_name] = {
                "solved": solved,
                "total": len(corpus),
                "solve_rate_pct": solve_pct,
                "mean_depth": mean_d,
                "mean_nodes": mean_n,
                "mean_time_ms": mean_t,
            }
            print(f"  {eng_name:<12}: Solved {solved:>2}/{len(corpus)} ({solve_pct:>5.1f}%) | Depth {mean_d:.1f} | Nodes {mean_n:.0f} | Time {mean_t:.1f} ms")

    # 2. FIXED TIME BENCHMARK
    print("\n--- 2. FIXED TIME BENCHMARK ---")
    for t_limit in TIME_BUDGETS:
        t_ms = int(t_limit * 1000)
        print(f"\nEvaluating Time Limit: {t_ms} ms")
        results["fixed_time"][str(t_ms)] = {}
        for eng_name, eng in engine_instances.items():
            solved = 0
            depths = []
            nodes_used = []
            nps_list = []

            for p in corpus:
                board = chess.Board(p["fen"])
                acceptable = [chess.Move.from_uci(m) for m in p.get("acceptable_moves", [p["best_move"]])]

                res = eng.search(board, max_depth=30, max_nodes=None, time_limit=t_limit)
                is_correct = (res.best_move in acceptable)
                if is_correct:
                    solved += 1
                depths.append(res.depth)
                nodes_used.append(res.nodes)
                if res.time_taken > 0:
                    nps_list.append(res.nodes / res.time_taken)

            solve_pct = (solved / len(corpus)) * 100.0
            mean_d = float(np.mean(depths))
            mean_n = float(np.mean(nodes_used))
            mean_nps = float(np.mean(nps_list)) if nps_list else 0.0

            results["fixed_time"][str(t_ms)][eng_name] = {
                "solved": solved,
                "total": len(corpus),
                "solve_rate_pct": solve_pct,
                "mean_depth": mean_d,
                "mean_nodes": mean_n,
                "mean_nps": mean_nps,
            }
            print(f"  {eng_name:<12}: Solved {solved:>2}/{len(corpus)} ({solve_pct:>5.1f}%) | Depth {mean_d:.1f} | Nodes {mean_n:.0f} | NPS {mean_nps:.0f}")

    # 3. POSITION CLASS BREAKDOWN (AT 250 MS NOMINAL CLOCK)
    print("\n--- 3. POSITION CLASS DIAGNOSTIC BREAKDOWN (250 ms) ---")
    classes = {}
    for p in corpus:
        c = p["class"]
        classes.setdefault(c, []).append(p)

    for c_name, c_positions in sorted(classes.items()):
        print(f"\nClass: {c_name.upper()} ({len(c_positions)} positions)")
        results["class_breakdown"][c_name] = {}
        for eng_name, eng in engine_instances.items():
            solved = 0
            for p in c_positions:
                board = chess.Board(p["fen"])
                acceptable = [chess.Move.from_uci(m) for m in p.get("acceptable_moves", [p["best_move"]])]
                res = eng.search(board, max_depth=30, time_limit=0.250)
                if res.best_move in acceptable:
                    solved += 1
            pct = (solved / len(c_positions)) * 100.0
            results["class_breakdown"][c_name][eng_name] = {
                "solved": solved,
                "total": len(c_positions),
                "solve_rate_pct": pct,
            }
            print(f"  {eng_name:<12}: {solved:>2}/{len(c_positions)} ({pct:>5.1f}%)")

    # Save JSON report
    with open(OUTPUT_REPORT, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\nBenchmark results saved to: {OUTPUT_REPORT}")

if __name__ == "__main__":
    run_benchmark()
