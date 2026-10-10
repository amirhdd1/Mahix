import os
import sys
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import chess
from engine.uci.uci_engine import UCIEngine

eng = UCIEngine()
eng._init_evaluator()

b = chess.Board("8/3k4/8/8/4P3/6PK/8/8 w - - 0 1")

for ply in range(50):
    if b.is_game_over():
        print(f"Game over at ply {ply}: result={b.result()} ({b.outcome().termination})")
        break
    res = eng.search_engine.search(b, time_limit=0.100)
    print(f"Ply {ply+1}: {res.best_move} (score={res.score}, depth={res.depth}) -> fen={b.fen()}")
    b.push(res.best_move)
