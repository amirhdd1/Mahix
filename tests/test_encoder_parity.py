import os
import sys
import json
import ctypes
import numpy as np
import chess

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from engine.board.representation import board_to_feature_vector
from engine.evaluation.onnx_dlr_evaluator import ONNXDLRModel

ort_dir = r"site-packages\onnxruntime\capi"
if os.path.exists(ort_dir):
    os.add_dll_directory(ort_dir)
os.environ["PATH"] = ort_dir + os.pathsep + os.environ.get("PATH", "")

DLL_PATH = os.path.join(PROJECT_ROOT, "native", "mahix_core.dll")
dll = ctypes.CDLL(DLL_PATH)

dll.mahix_encode_features.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_float)]
dll.mahix_encode_features.restype = None

dll.mahix_create_engine.argtypes = [ctypes.c_char_p, ctypes.c_int]
dll.mahix_create_engine.restype = ctypes.c_void_p

dll.mahix_evaluate_fen.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
dll.mahix_evaluate_fen.restype = ctypes.c_int

dll.mahix_evaluate_raw_fen.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
dll.mahix_evaluate_raw_fen.restype = ctypes.c_float

dll.mahix_destroy_engine.argtypes = [ctypes.c_void_p]
dll.mahix_destroy_engine.restype = None

FROZEN_SUITE = [
    ("Startpos", chess.STARTING_FEN),
    ("Ruy Lopez", "r1bqk2r/2ppbppp/p1n2n2/1p2p3/4P3/1B3N2/PPPP1PPP/RNBQR1K1 b kq - 3 7"),
    ("Sicilian Najdorf", "rnbqkb1r/1p2pppp/p2p1n2/8/3NP3/2N5/PPP2PPP/R1BQKB1R w KQkq - 0 6"),
    ("French Defense", "rnbqkbnr/pppp1ppp/4p3/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"),
    ("Tactical Fork", "r1bqkb1r/pppp1ppp/2n5/4p3/2B1n3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 5"),
    ("Queen vs Rook Tactical", "8/8/5k2/8/8/2K5/4Q3/6r1 w - - 0 1"),
    ("Endgame KRPvKR", "8/5pk1/4p1p1/7p/7P/4P1P1/5PK1/8 w - - 0 45"),
    ("King Under Attack", "r1b2rk1/pp1p1ppp/2p5/4q3/2B5/5Q2/P1P2PPP/R3R1K1 b - - 1 15"),
    ("King's Indian Classical", "rnbq1rk1/ppp1ppbp/3p1np1/8/2PPP3/2N2N2/PP2BPPP/R1BQK2R b KQkq - 1 6"),
    ("Slav Chebanenko", "r1bqkb1r/pp1n1ppp/2p1pn2/3p4/2PP4/2N1PN2/PP3PPP/R1BQKB1R w KQkq - 1 6"),
]

def main():
    model_path = os.path.join(PROJECT_ROOT, "models", "fixed_t1_v1.onnx")
    py_evaluator = ONNXDLRModel(model_path, model_path, None, intra_threads=1)
    c_engine = dll.mahix_create_engine(model_path.encode(), 64)

    c_buf = (ctypes.c_float * 773)()
    suite_results = []
    max_global_diff = 0.0
    all_eval_match = True

    print("Verifying 773-feature encoding and evaluation parity across frozen suite...")
    for name, fen in FROZEN_SUITE:
        board = chess.Board(fen)

        # 1. Feature parity
        py_features = board_to_feature_vector(board)
        dll.mahix_encode_features(fen.encode(), c_buf)
        c_features = np.ctypeslib.as_array(c_buf)

        max_diff = float(np.max(np.abs(py_features - c_features)))
        max_global_diff = max(max_global_diff, max_diff)

        # 2. Evaluation parity
        py_cp, py_unc = py_evaluator.evaluate_board(board, steps=1)
        c_cp = dll.mahix_evaluate_fen(c_engine, fen.encode())
        c_raw = dll.mahix_evaluate_raw_fen(c_engine, fen.encode())

        eval_diff = abs(py_cp - c_cp)
        if eval_diff > 1:
            all_eval_match = False

        suite_results.append({
            "name": name,
            "fen": fen,
            "max_feature_diff": max_diff,
            "feature_parity": max_diff < 1e-5,
            "py_score_cp": py_cp,
            "c_score_cp": c_cp,
            "cp_agreement": eval_diff <= 1,
            "c_raw_prob": float(c_raw)
        })

        print(f"  {name:25s}: Max feat diff = {max_diff:.2e}, Py cp = {py_cp:5d}, C++ cp = {c_cp:5d} "
              f"[{'PASS' if max_diff < 1e-5 and eval_diff <= 1 else 'FAIL'}]")

    dll.mahix_destroy_engine(c_engine)

    report = {
        "status": "PASS" if max_global_diff < 1e-5 and all_eval_match else "FAIL",
        "max_feature_discrepancy": max_global_diff,
        "feature_tolerance": 1e-5,
        "evaluation_exact_agreement": all_eval_match,
        "suite_results": suite_results
    }

    out_path = os.path.join(PROJECT_ROOT, "experiments", "M11", "encoder_parity.json")
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\nSaved encoder parity report to {out_path}")
    print(f"Overall status: {report['status']} (Max Discrepancy: {max_global_diff:.2e})")

if __name__ == "__main__":
    main()
