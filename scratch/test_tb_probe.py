import os
import sys
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import chess
from engine.endgame.tablebase import TablebaseManager

tb = TablebaseManager()
b = chess.Board('7K/Q7/3k1P2/P7/8/8/8/8 w - - 97 201')
print('Inventory:', tb.get_table_inventory())
print('Pieces:', len(b.piece_map()))
print('WDL:', tb.probe_wdl(b))
print('Root move:', tb.select_root_move(b))
