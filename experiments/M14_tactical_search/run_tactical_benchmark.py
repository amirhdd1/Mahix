"""
experiments/M14_tactical_search/run_tactical_benchmark.py — Tactical Regression Benchmark Runner
Measures solve rate, latency, nodes, and depth across 5 tactical categories:
- Sacrifices
- Defensive Resources
- Quiet Tactical Moves
- Mating Threats
- Horizon Effect

Supports testing across equal wall-clock budgets (e.g., 50ms, 100ms, 250ms).
"""

import os
import sys
import time
import json
import argparse
import chess

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from engine.search.native_search import NativeSearchEngine

SUITE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tactical_benchmark_suite.json")

def load_candidate_engine(config_path: str):
    """Initializes NativeSearchEngine from candidate JSON configuration."""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    # Note: If dll is specified in config, temporarily or dynamically override DLL path if needed
    model_path = os.path.join(PROJECT_ROOT, cfg.get("model_path", "models/fixed_t1_v2.onnx"))
    policy = cfg.get("search_policy", "tactical_adaptive")
    use_see = cfg.get("use_see", True)
    hash_mb = cfg.get("hash_size_mb", 32)

    # Check if custom dll is specified
    custom_dll = cfg.get("binary_path")
    if custom_dll:
        custom_dll_full = os.path.join(PROJECT_ROOT, custom_dll)
        if os.path.exists(custom_dll_full):
            import engine.search.native_search as ns_mod
            import ctypes
            ns_mod.DLL_PATH = custom_dll_full
            ns_mod._dll = ctypes.CDLL(custom_dll_full)
            # Rebind signatures
            _dll = ns_mod._dll
            _dll.mahix_create_engine.argtypes = [ctypes.c_char_p, ctypes.c_int]
            _dll.mahix_create_engine.restype = ctypes.c_void_p
            _dll.mahix_destroy_engine.argtypes = [ctypes.c_void_p]
            _dll.mahix_destroy_engine.restype = None
            _dll.mahix_search.argtypes = [
                ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_uint64,
                ctypes.c_int, ctypes.c_char_p, ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_uint64)
            ]
            _dll.mahix_search.restype = ctypes.c_int
            _dll.mahix_request_stop.argtypes = [ctypes.c_void_p]
            _dll.mahix_request_stop.restype = None
            _dll.mahix_set_search_policy.argtypes = [ctypes.c_void_p, ctypes.c_int]
            _dll.mahix_set_search_policy.restype = None
            _dll.mahix_set_use_see.argtypes = [ctypes.c_void_p, ctypes.c_int]
            _dll.mahix_set_use_see.restype = None

    engine = NativeSearchEngine(
        model_path=model_path,
        hash_size_mb=hash_mb,
        search_policy=policy,
        use_see=use_see
    )
    return engine, cfg

def evaluate_benchmark(engine, candidate_name: str, time_budget_ms: int = 250):
    with open(SUITE_PATH, "r", encoding="utf-8") as f:
        suite = json.load(f)

    time_limit_s = time_budget_ms / 1000.0

    print("=" * 85)
    print(f"TACTICAL REGRESSION BENCHMARK: {candidate_name}")
    print(f"Positions: {len(suite)} | Budget: {time_budget_ms} ms / position ({time_limit_s} s)")
    print("=" * 85)

    category_stats = {}
    results = []
    total_solved = 0
    total_nodes = 0
    total_time_ms = 0.0

    for idx, item in enumerate(suite):
        fen = item["fen"]
        pos_id = item["id"]
        cat = item["category"]
        acceptable = item["acceptable_moves"]
        board = chess.Board(fen)

        if cat not in category_stats:
            category_stats[cat] = {"total": 0, "solved": 0, "nodes": 0, "time_ms": 0.0}
        category_stats[cat]["total"] += 1

        t0 = time.perf_counter()
        search_res = engine.search(board, max_depth=64, time_limit=time_limit_s)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        chosen_move = search_res.best_move.uci() if search_res.best_move else "none"
        solved = (chosen_move in acceptable)

        if solved:
            total_solved += 1
            category_stats[cat]["solved"] += 1

        total_nodes += search_res.nodes
        total_time_ms += elapsed_ms
        category_stats[cat]["nodes"] += search_res.nodes
        category_stats[cat]["time_ms"] += elapsed_ms

        mark = "[PASS]" if solved else "[FAIL]"
        print(f"{pos_id:8s} | {cat:22s} | Move: {chosen_move:5s} | Expected: {str(acceptable):18s} | Depth: {search_res.depth:2d} | Nodes: {search_res.nodes:6d} | Time: {elapsed_ms:5.1f} ms | {mark}")

        results.append({
            "id": pos_id,
            "category": cat,
            "theme": item.get("theme", ""),
            "fen": fen,
            "chosen_move": chosen_move,
            "acceptable_moves": acceptable,
            "solved": solved,
            "depth": search_res.depth,
            "nodes": search_res.nodes,
            "score_cp": search_res.score,
            "wall_clock_ms": elapsed_ms
        })

    overall_solve_pct = (total_solved / len(suite)) * 100.0
    avg_nodes = total_nodes / len(suite)
    avg_time = total_time_ms / len(suite)

    print("-" * 85)
    print("CATEGORY BREAKDOWN:")
    cat_summary = {}
    for cat, stat in category_stats.items():
        pct = (stat["solved"] / stat["total"]) * 100.0
        avg_cat_nodes = stat["nodes"] / stat["total"]
        avg_cat_time = stat["time_ms"] / stat["total"]
        cat_summary[cat] = {
            "solved": stat["solved"],
            "total": stat["total"],
            "pct": pct,
            "avg_nodes": avg_cat_nodes,
            "avg_time_ms": avg_cat_time
        }
        print(f"  {cat:24s}: {stat['solved']}/{stat['total']} ({pct:5.1f}%) | Avg Nodes: {avg_cat_nodes:6.0f} | Avg Time: {avg_cat_time:5.1f} ms")

    print("=" * 85)
    print(f"FINAL RESULT: {total_solved}/{len(suite)} SOLVED ({overall_solve_pct:.2f}%)")
    print(f"Avg Time: {avg_time:.2f} ms | Avg Nodes: {avg_nodes:.1f}")
    print("=" * 85)

    summary_out = {
        "candidate": candidate_name,
        "time_budget_ms": time_budget_ms,
        "total_positions": len(suite),
        "total_solved": total_solved,
        "solve_rate_pct": overall_solve_pct,
        "avg_nodes": avg_nodes,
        "avg_time_ms": avg_time,
        "category_summary": cat_summary,
        "position_results": results
    }

    return summary_out

def main():
    parser = argparse.ArgumentParser(description="Run Mahix Tactical Regression Benchmark")
    parser.add_argument("--config", type=str, default="configs/candidates/ta_v2.json", help="Candidate configuration JSON")
    parser.add_argument("--budget", type=int, default=250, help="Wall-clock budget in ms (default: 250)")
    parser.add_argument("--out", type=str, default=None, help="Output JSON path")
    args = parser.parse_args()

    engine, cfg = load_candidate_engine(args.config)
    cand_name = cfg.get("name", os.path.basename(args.config))

    report = evaluate_benchmark(engine, cand_name, args.budget)

    out_file = args.out or os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        f"benchmark_result_{cfg.get('candidate_id', 'cand').lower()}_{args.budget}ms.json"
    )
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved benchmark report to: {out_file}")

if __name__ == "__main__":
    main()
