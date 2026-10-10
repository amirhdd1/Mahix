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

def test_depths():
    t1 = os.path.join(PROJECT_ROOT, "experiments/E009_compiled_inference_benchmark/onnx_models/dlr_t1.onnx")
    t4 = os.path.join(PROJECT_ROOT, "experiments/E009_compiled_inference_benchmark/onnx_models/dlr_t4.onnx")
    onnx_dlr = ONNXDLRModel(t1, t4)
    evaluator = DLREvaluator(onnx_dlr, thought_steps=1)
    tt = TranspositionTable(16)
    engine = SearchEngine(evaluator, tt)

    board = chess.Board()

    for d in range(1, 6):
        tt.clear()
        t0 = time.perf_counter()
        res = engine.search(board, max_depth=d, time_limit=None)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        print(f"Fixed max_depth={d}: completed_depth={res.depth}, nodes={res.nodes}, best_move={res.best_move}, time={dt_ms:.1f}ms", flush=True)

if __name__ == "__main__":
    test_depths()
