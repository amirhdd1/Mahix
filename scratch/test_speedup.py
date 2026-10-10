import os
import sys
import time
import chess

PROJECT_ROOT = r"."
sys.path.insert(0, PROJECT_ROOT)

from engine.evaluation.onnx_dlr_evaluator import ONNXDLRModel
from engine.evaluation.dlr_evaluator import DLREvaluator
from engine.search.alpha_beta import SearchEngine
from engine.tt.transposition_table import TranspositionTable

t1_onnx = os.path.join(PROJECT_ROOT, "experiments", "E009_compiled_inference_benchmark", "onnx_models", "dlr_t1.onnx")
t4_onnx = os.path.join(PROJECT_ROOT, "experiments", "E009_compiled_inference_benchmark", "onnx_models", "dlr_t4.onnx")
multi_onnx = os.path.join(PROJECT_ROOT, "experiments", "E009_compiled_inference_benchmark", "onnx_models", "dlr_multi.onnx")

onnx_dlr = ONNXDLRModel(t1_onnx, t4_onnx, multi_onnx)
eval_t1 = DLREvaluator(onnx_dlr, thought_steps=1)

fen = "r1bqk2r/2ppbppp/p1n2n2/1p2p3/4P3/1B3N2/PPPP1PPP/RNBQR1K1 b kq - 3 7"
board = chess.Board(fen)

tt = TranspositionTable(size_power_of_two=16)
searcher = SearchEngine(evaluator=eval_t1, tt=tt)

t0 = time.perf_counter()
res = searcher.search(board, max_depth=10, time_limit=0.225)
dt = time.perf_counter() - t0

print(f"Current Engine Search @ 225ms: Depth={res.depth}, Nodes={res.nodes}, NPS={int(res.nodes/dt)}")
