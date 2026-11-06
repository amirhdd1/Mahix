import os
import sys
import unittest
import chess
import chess.engine

def test_stockfish():
    sf_path = os.path.abspath(r"tools\stockfish\stockfish-windows-x86-64-universal.exe")
    with chess.engine.SimpleEngine.popen_uci(sf_path) as sf:
        sf.configure({"UCI_LimitStrength": True, "UCI_Elo": 1320, "Threads": 1, "Hash": 16})
        board = chess.Board()
        res = sf.play(board, chess.engine.Limit(time=0.05))
        assert res.move in board.legal_moves

    mahix_cmd = [sys.executable, os.path.abspath("mahix_uci.py")]
    with chess.engine.SimpleEngine.popen_uci(mahix_cmd) as mahix:
        mahix.configure({"Hash": 16})
        board = chess.Board()
        res = mahix.play(board, chess.engine.Limit(time=0.05))
        assert res.move in board.legal_moves


class TestStockfishAndMahixUCI(unittest.TestCase):
    def test_simpleengine_uci_interop(self):
        test_stockfish()


if __name__ == "__main__":
    unittest.main()
