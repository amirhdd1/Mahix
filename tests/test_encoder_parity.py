import os
import sys
import ctypes
import unittest
import numpy as np
import chess

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from engine.board.representation import board_to_feature_vector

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


class TestEncoderParity(unittest.TestCase):
    def test_feature_encoding_parity(self):
        dll_path = os.path.join(PROJECT_ROOT, "native", "mahix_m18_core.dll")
        if not os.path.exists(dll_path):
            self.skipTest("Native DLL not found")
        dll = ctypes.CDLL(dll_path)
        dll.mahix_encode_features.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_float)]
        dll.mahix_encode_features.restype = None

        c_buf = (ctypes.c_float * 773)()
        for name, fen in FROZEN_SUITE:
            board = chess.Board(fen)
            py_features = board_to_feature_vector(board)
            dll.mahix_encode_features(fen.encode(), c_buf)
            c_features = np.ctypeslib.as_array(c_buf)
            max_diff = float(np.max(np.abs(py_features - c_features)))
            self.assertLess(max_diff, 1e-5, f"Feature mismatch on {name}: {max_diff}")


if __name__ == "__main__":
    unittest.main()
