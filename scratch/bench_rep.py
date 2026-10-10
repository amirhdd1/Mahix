import chess
import time

board = chess.Board()
for m in ['e4', 'e5', 'Nf3', 'Nc6', 'Bb5', 'a6', 'Ba4', 'Nf6', 'O-O', 'Be7', 'Re1', 'b5', 'Bb3', 'd6', 'c3', 'O-O', 'h3', 'Nb8', 'd4', 'Nbd7']:
    board.push_san(m)

t0 = time.perf_counter()
for _ in range(5000):
    board.is_repetition(2)
dt1 = time.perf_counter() - t0

t0 = time.perf_counter()
for _ in range(5000):
    board.can_claim_threefold_repetition()
dt2 = time.perf_counter() - t0

print(f"is_repetition(2): {dt1*1000:.2f} ms ({dt1/5000*1e6:.1f} us/call)")
print(f"can_claim_threefold_repetition: {dt2*1000:.2f} ms ({dt2/5000*1e6:.1f} us/call)")
print(f"Speedup: {dt2/dt1:.1f}x!")
