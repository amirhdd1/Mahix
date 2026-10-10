import os
import sys
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import chess
from engine.uci.uci_engine import UCIEngine

eng = UCIEngine()
eng._init_evaluator()

fens = [
    ("Pair 2 Game 1 (KPPQ vs k)", "7K/Q7/3k1P2/P7/8/8/8/8 w - - 97 201"),
    ("Pair 8 Game 1 (KPPPPQ vs k)", "7k/8/8/P1P1P1P1/8/8/7Q/4K3 w - - 0 1"),
    ("Pair 11 Game 1 (KPP vs k)", "8/3k4/8/8/4P3/6PK/8/8 w - - 0 1"),
    ("Pair 10 Game 2 (Black kppq vs K)", "8/8/8/8/p1p5/3K4/q7/5k2 b - - 0 1"),
]

for name, fen in fens:
    b = chess.Board(fen)
    moves = 0
    while not b.is_game_over() and moves < 40:
        res = eng.search_engine.search(b, time_limit=0.080)
        if res.best_move is None:
            break
        b.push(res.best_move)
        moves += 1
    print(f"{name:35s} -> Result: {b.result()} in {moves} plies | Outcome: {b.outcome()}")
