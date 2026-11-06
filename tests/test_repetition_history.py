import sys, os
import unittest
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import chess
from engine.search.native_search import NativeSearchEngine, _dll

def test_repetition_tracking():
    moves_none = "e2e4 e7e5 g1f3 b8c6 f1c4"
    r_none = _dll.mahix_is_repetition(chess.STARTING_FEN.encode(), moves_none.encode(), 2)
    assert r_none == 0, f"Expected 0, got {r_none}"

    # 1. Nf3 Nf6 2. Ng1 Ng8 (2nd occurrence of starting position)
    moves_rep2 = "g1f3 g8f6 f3g1 f6g8"
    r2 = _dll.mahix_is_repetition(chess.STARTING_FEN.encode(), moves_rep2.encode(), 2)
    r3 = _dll.mahix_is_repetition(chess.STARTING_FEN.encode(), moves_rep2.encode(), 3)
    assert r2 == 1, f"Expected 1, got {r2}"
    assert r3 == 0, f"Expected 0, got {r3}"

    # 3. Nf3 Nf6 4. Ng1 Ng8 (3rd occurrence of starting position -> Threefold!)
    moves_rep3 = "g1f3 g8f6 f3g1 f6g8 g1f3 g8f6 f3g1 f6g8"
    r3_actual = _dll.mahix_is_repetition(chess.STARTING_FEN.encode(), moves_rep3.encode(), 3)
    assert r3_actual == 1, f"Expected 1, got {r3_actual}"

    engine = NativeSearchEngine(search_policy="tactical_adaptive")
    board = chess.Board()
    for m in ["g1f3", "g8f6", "f3g1", "f6g8"]:
        board.push_san(m)
    res = engine.search(board, max_depth=6, time_limit=0.1)
    assert res.best_move is not None


class TestRepetitionHistory(unittest.TestCase):
    def test_repetition_tracking_suite(self):
        test_repetition_tracking()


if __name__ == "__main__":
    unittest.main()
