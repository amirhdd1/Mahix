import chess
import time
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from engine.search.alpha_beta import SearchEngine
from engine.evaluation.onnx_dlr_evaluator import ONNXDLRModel
from engine.evaluation.dlr_evaluator import DLREvaluator
from engine.tt.transposition_table import TranspositionTable

def debug():
    t1 = os.path.join(PROJECT_ROOT, "experiments/E009_compiled_inference_benchmark/onnx_models/dlr_t1.onnx")
    t4 = os.path.join(PROJECT_ROOT, "experiments/E009_compiled_inference_benchmark/onnx_models/dlr_t4.onnx")
    onnx_dlr = ONNXDLRModel(t1, t4)
    evaluator = DLREvaluator(onnx_dlr, thought_steps=1)
    tt = TranspositionTable(16)
    engine = SearchEngine(evaluator, tt)

    def info(depth, score, nodes, nps, time_ms, pv):
        print(f"  Iteration Depth {depth} done: score={score}, nodes={nodes}, nps={nps}, elapsed={time_ms}ms, pv={[m.uci() for m in pv]}")

    board = chess.Board()
    print("Testing 1.0 second search from Startpos...")
    res = engine.search(board, max_depth=6, time_limit=1.0, info_callback=info)
    print(f"Final Result: completed_depth={res.depth}, nodes={res.nodes}, time={res.time_taken*1000:.1f}ms")

    print("\nTesting fixed depths 1, 2, 3 with no time limit...")
    for d in [1, 2, 3]:
        tt.clear()
        t0 = time.perf_counter()
        r = engine.search(board, max_depth=d, time_limit=None)
        dt = (time.perf_counter() - t0) * 1000.0
        print(f"  Fixed Depth {d}: nodes={r.nodes}, time={dt:.1f}ms, bestmove={r.best_move}")

if __name__ == "__main__":
    debug()
