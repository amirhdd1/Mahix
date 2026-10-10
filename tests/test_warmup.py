import chess
import chess.engine
import time

def test_warmup():
    mahix_cmd = ["python", "mahix_uci.py"]
    with chess.engine.SimpleEngine.popen_uci(mahix_cmd) as eng:
        board = chess.Board()
        for i in range(6):
            t0 = time.perf_counter()
            res = eng.play(board, chess.engine.Limit(time=0.1))
            dt = (time.perf_counter() - t0) * 1000.0
            print(f"Move {i+1} time: {dt:.1f}ms (played {res.move})")
            board.push(res.move)
            board.push(list(board.legal_moves)[0])

if __name__ == "__main__":
    test_warmup()
