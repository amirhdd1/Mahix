import os
import sys
import time
import chess

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from engine.search.alpha_beta import SearchEngine
from engine.evaluation.onnx_dlr_evaluator import ONNXDLRModel
from engine.evaluation.dlr_evaluator import DLREvaluator
from engine.tt.transposition_table import TranspositionTable

def diagnose():
    t1 = os.path.join(PROJECT_ROOT, "experiments/E009_compiled_inference_benchmark/onnx_models/dlr_t1.onnx")
    t4 = os.path.join(PROJECT_ROOT, "experiments/E009_compiled_inference_benchmark/onnx_models/dlr_t4.onnx")
    onnx_dlr = ONNXDLRModel(t1, t4)
    evaluator = DLREvaluator(onnx_dlr, thought_steps=1)
    tt = TranspositionTable(16)
    engine = SearchEngine(evaluator, tt)

    board = chess.Board()

    print("=== TESTING STARTPOS SEARCH @ 250ms ===", flush=True)
    t0 = time.perf_counter()
    res = engine.search(board, max_depth=10, time_limit=0.250)
    print(f"Result @ 250ms: depth={res.depth}, nodes={res.nodes}, best_move={res.best_move}, time={res.time_taken*1000:.1f}ms", flush=True)

    print("\n=== TESTING STARTPOS SEARCH @ 1000ms ===", flush=True)
    tt.clear()
    res = engine.search(board, max_depth=10, time_limit=1.000)
    print(f"Result @ 1000ms: depth={res.depth}, nodes={res.nodes}, best_move={res.best_move}, time={res.time_taken*1000:.1f}ms", flush=True)

if __name__ == "__main__":
    diagnose()
