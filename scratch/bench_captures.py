import chess
import time

board = chess.Board('r1bqk2r/2ppbppp/p1n2n2/1p2p3/4P3/1B3N2/PPPP1PPP/RNBQR1K1 b kq - 3 7')

t0 = time.perf_counter()
for _ in range(5000):
    c1 = [m for m in board.legal_moves if board.is_capture(m)]
dt1 = time.perf_counter() - t0

t0 = time.perf_counter()
for _ in range(5000):
    c2 = list(board.generate_legal_captures())
dt2 = time.perf_counter() - t0

print(f"Old capture filter: {dt1*1000:.2f} ms")
print(f"generate_legal_captures(): {dt2*1000:.2f} ms")
print(f"Speedup: {dt1/dt2:.2f}x!")
assert set(c1) == set(c2)
