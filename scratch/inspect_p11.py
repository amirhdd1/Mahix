import os
import sys
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import json
import chess
from engine.endgame.tablebase import TablebaseManager
from experiments.E010_powered_paired_tournaments.openings import TOURNAMENT_OPENINGS_50

tb = TablebaseManager()

with open('experiments/E013_natural_rules_tournament/natural_rules_egs_vs_tactical_results.json') as f:
    d = json.load(f)

g = d['pair_results'][10]['game1'] # P11 game1
b = chess.Board()
for m in TOURNAMENT_OPENINGS_50[10][2]:
    b.push_san(m)

for i, m in enumerate(g['moves']):
    b.push_uci(m)
    if len(b.piece_map()) <= 4:
        wdl = tb.probe_wdl(b)
        root = tb.select_root_move(b)
        print(f"Ply {i+1} ({m}): pieces={len(b.piece_map())} fen={b.fen()} -> WDL={wdl}, root={root}")
        if i > 150:
            break
