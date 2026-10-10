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
print("FEN:", b.fen())
for m in moves:
    b.push(m)
    wdl = tb.probe_wdl(b)
    dtz = tb.probe_dtz(b)
    b.pop()
    print(f"Move {m.uci():5s} -> child_wdl={wdl:+2d}, child_dtz={dtz:+3d} -> move_wdl={-wdl if wdl else 0:+2d}, move_dtz={-dtz if dtz else 0:+3d}")

print("Root selected:", tb.select_root_move(b))
