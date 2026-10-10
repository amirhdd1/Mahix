import os
import sys
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import chess
from engine.endgame.tablebase import TablebaseManager

tb = TablebaseManager()
b = chess.Board("3K2k1/8/8/8/4P3/6P1/8/8 w - - 16 9")

moves = list(b.legal_moves)
for m in moves:
    is_zeroing = b.is_zeroing(m)
    b.push(m)
    child_wdl = tb.probe_wdl(b)
    child_dtz = tb.probe_dtz(b)
    b.pop()

    move_wdl = -child_wdl if child_wdl is not None else 0
    if is_zeroing:
        move_dtz = 1
    elif child_dtz is not None:
        move_dtz = 1 + abs(child_dtz)
    else:
        move_dtz = 999

    print(f"Move {m.uci():5s} | is_zeroing={is_zeroing} | move_wdl={move_wdl:+d} | move_dtz={move_dtz:2d}")
