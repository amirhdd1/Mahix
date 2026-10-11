import os
import sys
import time
import json
import chess
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from engine.evaluation.onnx_dlr_evaluator import ONNXDLRModel
from engine.evaluation.dlr_evaluator import DLREvaluator
from engine.search.alpha_beta import SearchEngine
from engine.search.native_search import NativeSearchEngine
from engine.tt.transposition_table import TranspositionTable

FROZEN_TEST_POSITIONS = [
    ("Startpos", chess.STARTING_FEN, "Standard Opening"),
    ("Ruy Lopez", "r1bqk2r/2ppbppp/p1n2n2/1p2p3/4P3/1B3N2/PPPP1PPP/RNBQR1K1 b kq - 3 7", "Middlegame Open"),
    ("Sicilian Najdorf", "rnbqkb1r/1p2pppp/p2p1n2/8/3NP3/2N5/PPP2PPP/R1BQKB1R w KQkq - 0 6", "Sharp Asymmetric"),
    ("French Defense", "rnbqkbnr/pppp1ppp/4p3/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2", "Solid Closed"),
    ("Tactical Fork", "r1bqkb1r/pppp1ppp/2n5/4p3/2B1n3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 5", "Tactical Pin/Fork"),
    ("Queen vs Rook Tactical", "8/8/5k2/8/8/2K5/4Q3/6r1 w - - 0 1", "Major Piece Tension"),
    ("Endgame KRPvKR", "8/5pk1/4p1p1/7p/7P/4P1P1/5PK1/8 w - - 0 45", "Rook & Pawn Endgame"),
    ("King Under Attack", "r1b2rk1/pp1p1ppp/2p5/4q3/2B5/5Q2/P1P2PPP/R3R1K1 b - - 1 15", "Back-Rank / King Threat"),
    ("King's Indian Classical", "rnbq1rk1/ppp1ppbp/3p1np1/8/2PPP3/2N2N2/PP2BPPP/R1BQK2R b KQkq - 1 6", "Complex Maneuvering"),
    ("Slav Chebanenko", "r1bqkb1r/pp1n1ppp/2p1pn2/3p4/2PP4/2N1PN2/PP3PPP/R1BQKB1R w KQkq - 1 6", "Pawn Structure Tension"),
]

def main():
    model_path = os.path.join(PROJECT_ROOT, "models", "fixed_t1_v1.onnx")
    
    # Python engine setup
    onnx_dlr = ONNXDLRModel(model_path, model_path, None, intra_threads=1)
    py_evaluator = DLREvaluator(onnx_dlr, thought_steps=1)
    py_engine = SearchEngine(evaluator=py_evaluator, tt=TranspositionTable(size_power_of_two=16))

    # Native engine setup
    native_engine = NativeSearchEngine(model_path=model_path, hash_size_mb=64)

    benchmark_records = []
    py_nodes_list = []
    native_nodes_list = []
    py_nps_list = []
    native_nps_list = []
    speedup_ratios = []

    print("=" * 80)
    print("RUNNING WORKSTREAM C NATIVE BENCHMARK (250 MS BUDGET)")
    print("=" * 80)

    for name, fen, category in FROZEN_TEST_POSITIONS:
        board = chess.Board(fen)

        # 1. Benchmark Python Search
        t_py_start = time.perf_counter()
        py_res = py_engine.search(board, max_depth=16, time_limit=0.25)
        t_py_elapsed = time.perf_counter() - t_py_start
        py_nps = int(py_res.nodes / max(1e-4, t_py_elapsed))

        # 2. Benchmark Native C++ Search
        t_nat_start = time.perf_counter()
        nat_res = native_engine.search(board, max_depth=16, time_limit=0.25)
        t_nat_elapsed = time.perf_counter() - t_nat_start
        nat_nps = int(nat_res.nodes / max(1e-4, t_nat_elapsed))

        ratio = nat_nps / max(1, py_nps)
        speedup_ratios.append(ratio)
        py_nodes_list.append(py_res.nodes)
        native_nodes_list.append(nat_res.nodes)
        py_nps_list.append(py_nps)
        native_nps_list.append(nat_nps)

        record = {
            "position": name,
            "category": category,
            "fen": fen,
            "python": {
                "nodes": py_res.nodes,
                "nps": py_nps,
                "depth": py_res.depth,
                "best_move": py_res.best_move.uci() if py_res.best_move else "none",
                "score": py_res.score,
                "elapsed_ms": t_py_elapsed * 1000.0
            },
            "native": {
                "nodes": nat_res.nodes,
                "nps": nat_nps,
                "depth": nat_res.depth,
                "best_move": nat_res.best_move.uci() if nat_res.best_move else "none",
                "score": nat_res.score,
                "elapsed_ms": t_nat_elapsed * 1000.0
            },
            "speedup_ratio": ratio,
            "root_move_agreement": (py_res.best_move == nat_res.best_move)
        }
        benchmark_records.append(record)

        print(f"[{name:22s}] Python: {py_nps:5d} NPS (D={py_res.depth}) -> Native: {nat_nps:6d} NPS (D={nat_res.depth}) | Speedup: {ratio:.2f}x | Moves: {record['python']['best_move']} vs {record['native']['best_move']}")

    mean_speedup = float(np.mean(speedup_ratios))
    median_speedup = float(np.median(speedup_ratios))
    mean_py_nps = float(np.mean(py_nps_list))
    mean_nat_nps = float(np.mean(native_nps_list))

    report = {
        "benchmark_suite": "Milestone 11 Native Throughput and Depth Benchmark",
        "time_control_ms": 250,
        "mean_python_nps": mean_py_nps,
        "mean_native_nps": mean_nat_nps,
        "mean_speedup_factor": mean_speedup,
        "median_speedup_factor": median_speedup,
        "acceptance_target_met": (mean_speedup >= 2.0),
        "target_factor": 2.0,
        "detailed_results": benchmark_records
    }

    out_path = os.path.join(PROJECT_ROOT, "experiments", "M11", "native_benchmark.json")
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)

    print("=" * 80)
    print(f"Mean Python NPS: {mean_py_nps:.0f} NPS")
    print(f"Mean Native NPS: {mean_nat_nps:.0f} NPS")
    print(f"Mean End-to-End Speedup: {mean_speedup:.2f}x (Acceptance Gate: >= 2.0x -> {'PASS' if mean_speedup >= 2.0 else 'FAIL'})")
    print(f"Saved benchmark report to {out_path}")

if __name__ == "__main__":
    main()
