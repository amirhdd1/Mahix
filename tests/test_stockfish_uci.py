import os
import chess
import chess.engine

def test_stockfish():
    sf_path = os.path.abspath(r"tools\stockfish\stockfish-windows-x86-64-universal.exe")
    print(f"Testing Stockfish at {sf_path}...")
    with chess.engine.SimpleEngine.popen_uci(sf_path) as sf:
        print("Stockfish ID:", sf.id.get("name"))
        # Test UCI_LimitStrength
        sf.configure({"UCI_LimitStrength": True, "UCI_Elo": 1320, "Threads": 1, "Hash": 16})
        board = chess.Board()
        limit = chess.engine.Limit(time=0.1)
        res = sf.play(board, limit)
        print("Move in 0.1s:", res.move)
    print("Testing Mahix UCI via python-chess...")
    mahix_cmd = [r"python", os.path.abspath("mahix_uci.py")]
    with chess.engine.SimpleEngine.popen_uci(mahix_cmd) as mahix:
        print("Mahix ID:", mahix.id.get("name"))
        mahix.configure({"EvaluatorType": "egs_full", "Hash": 16})
        board = chess.Board()
        limit = chess.engine.Limit(time=0.2)
        res = mahix.play(board, limit)
        print("Mahix Move in 0.2s:", res.move)
        assert res.move is not None, "Mahix returned None move"
    print(">>> BOTH ENGINES VERIFIED VIA SIMPLEENGINE! <<<")

if __name__ == "__main__":
    test_stockfish()
