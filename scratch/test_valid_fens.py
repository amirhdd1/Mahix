import os
import sys
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import chess
import chess.syzygy
from engine.endgame.tablebase import TablebaseManager

tb = TablebaseManager()

test_fens = [
    ("KPPvK (2 Pawns vs King)", "8/3k4/8/8/4P3/6PK/8/8 w - - 0 1"),
    ("KQPvK (Queen + Pawn vs King)", "8/8/4k3/8/P7/8/7Q/4K3 w - - 0 1"),
    ("KRPvK (Rook + Pawn vs King)", "8/8/4k3/8/P7/8/7R/4K3 w - - 0 1"),
    ("KQQvK (2 Queens vs King)", "8/8/4k3/8/8/8/6QQ/4K3 w - - 0 1"),
    ("KRRvK (2 Rooks vs King)", "8/8/4k3/8/8/8/6RR/4K3 w - - 0 1"),
    ("KQBvK (Queen + Bishop vs King)", "8/8/4k3/8/8/8/5B1Q/4K3 w - - 0 1"),
    ("KQNvK (Queen + Knight vs King)", "8/8/4k3/8/8/8/5N1Q/4K3 w - - 0 1"),
    ("KBPvK (Bishop + Pawn vs King)", "8/8/4k3/8/P7/8/5B2/4K3 w - - 0 1"),
    ("KNPvK (Knight + Pawn vs King)", "8/8/4k3/8/P7/8/5N2/4K3 w - - 0 1"),
    ("KQvKP (Queen vs Pawn)", "8/8/8/8/8/7k/4p3/4K1Q1 w - - 0 1"),
    ("KRvKP (Rook vs Pawn)", "8/8/8/8/4k3/8/4P3/4K1R1 b - - 0 1"),
]

for name, fen in test_fens:
    b = chess.Board(fen)
    wdl = tb.probe_wdl(b)
    dtz = tb.probe_dtz(b)
    root = tb.select_root_move(b)
    print(f"{name:32s} | WDL: {wdl} | DTZ: {dtz} | Root Move: {root}")
