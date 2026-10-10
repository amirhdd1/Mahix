import os
import sys
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import chess
from engine.uci.uci_engine import UCIEngine

eng = UCIEngine()
eng._init_evaluator()

b = chess.Board("7K/Q7/3k1P2/P7/8/8/8/8 w - - 0 1")
print("Searching position:", b.fen())

moves_played = []
for ply in range(30):
    if b.is_game_over():
        print(f"Game over at ply {ply}: result={b.result()}")
        break
    res = eng.search_engine.search(b, time_limit=0.200)
    if res.best_move is None:
        print("No move returned!")
        break
    moves_played.append(res.best_move.uci())
    b.push(res.best_move)
    print(f"Ply {ply+1:02d}: {res.best_move.uci()} (score={res.score}, depth={res.depth}, nodes={res.nodes}) -> FEN: {b.fen()}")

print(f"Final status: is_game_over={b.is_game_over()}, result={b.result()}")
