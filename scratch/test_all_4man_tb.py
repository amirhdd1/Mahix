import os
import sys
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import chess
from engine.endgame.tablebase import TablebaseManager

tb = TablebaseManager()
inv = tb.get_table_inventory()
print(f"Total inventory configs tested: {len(inv)}")
print(f"Inventory active: {sum(1 for v in inv.values() if v)} / {len(inv)}")

test_fens = [
    ("KPPvK White Winning", "8/3k4/8/8/4P3/6PK/8/8 w - - 0 1"),
    ("KQPvK White Winning", "8/8/3k4/8/P7/8/7Q/4K3 w - - 0 1"),
    ("KRPvK White Winning", "8/8/3k4/8/P7/8/7R/4K3 w - - 0 1"),
    ("KQQvK White Winning", "8/8/3k4/8/8/8/6QQ/4K3 w - - 0 1"),
    ("KQvK White Mate in 1", "8/8/8/8/8/5K2/4Q3/7k w - - 0 1"),
    ("KPvK Opposition Draw", "8/8/8/8/4k3/8/4P3/4K3 w - - 0 1"),
]

for name, fen in test_fens:
    b = chess.Board(fen)
    wdl = tb.probe_wdl(b)
    dtz = tb.probe_dtz(b)
    root = tb.select_root_move(b)
    print(f"{name:22s} | WDL: {wdl} | DTZ: {dtz} | Root Move: {root}")
