import os
import sys
import time
import chess
import chess.engine
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

def test_uci():
    print("Testing UCI ONNX Engine Integration...")
    cmd = [sys.executable, os.path.join(PROJECT_ROOT, "mahix_uci.py")]
    engine = chess.engine.SimpleEngine.popen_uci(cmd)
    
    print("Engine ID:", engine.id)
    engine.configure({"MoveOverhead": 25, "Backend": "onnx", "EvaluatorType": "egs_full"})
    engine.ping()
    
    board = chess.Board()
    times_250 = []
    print("\nTesting 5 moves @ 250ms...")
    for i in range(5):
        t0 = time.perf_counter()
        res = engine.play(board, chess.engine.Limit(time=0.250))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        times_250.append(elapsed_ms)
        print(f"  Move {i+1}: bestmove = {res.move}, elapsed = {elapsed_ms:.1f} ms")
        assert res.move is not None
        board.push(res.move)

    print(f"250ms Telemetry: Mean = {np.mean(times_250):.1f} ms, Median = {np.median(times_250):.1f} ms, Max = {np.max(times_250):.1f} ms")
    
    times_500 = []
    print("\nTesting 3 moves @ 500ms...")
    for i in range(3):
        t0 = time.perf_counter()
        res = engine.play(board, chess.engine.Limit(time=0.500))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        times_500.append(elapsed_ms)
        print(f"  Move {i+1}: bestmove = {res.move}, elapsed = {elapsed_ms:.1f} ms")
        assert res.move is not None
        board.push(res.move)

    print(f"500ms Telemetry: Mean = {np.mean(times_500):.1f} ms, Median = {np.median(times_500):.1f} ms, Max = {np.max(times_500):.1f} ms")

    engine.quit()
    print("\nALL UCI ONNX INTEGRATION CHECKS PASSED!")

if __name__ == "__main__":
    test_uci()
