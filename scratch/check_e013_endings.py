import os
import sys
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import json
import chess
from experiments.E010_powered_paired_tournaments.openings import TOURNAMENT_OPENINGS_50

with open('experiments/E013_natural_rules_tournament/natural_rules_egs_vs_tactical_results.json') as f:
    d = json.load(f)

for pair_idx in range(5):
    for g_key in ['game1', 'game2']:
        g = d['pair_results'][pair_idx][g_key]
        b = chess.Board()
        for m in TOURNAMENT_OPENINGS_50[pair_idx][2]:
            b.push_san(m)
        for m in g['moves']:
            b.push_uci(m)
        print(f"Pair {pair_idx+1} {g_key}: {g['white']} vs {g['black']} -> {g['result']} ({g['termination']}) | Pieces: {len(b.piece_map())} | FEN: {b.fen()}")
