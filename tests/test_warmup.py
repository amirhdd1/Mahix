import sys
import unittest
import chess
import chess.engine
import time

def test_warmup():
    mahix_cmd = [sys.executable, "mahix_uci.py"]
    with chess.engine.SimpleEngine.popen_uci(mahix_cmd) as eng:
        board = chess.Board()
        for i in range(4):
            t0 = time.perf_counter()
            res = eng.play(board, chess.engine.Limit(time=0.05))
            dt = (time.perf_counter() - t0) * 1000.0
            assert res.move in board.legal_moves
            assert dt < 1000.0
            board.push(res.move)
            board.push(list(board.legal_moves)[0])


class TestWarmup(unittest.TestCase):
    def test_engine_warmup_play(self):
        test_warmup()


if __name__ == "__main__":
    unittest.main()
