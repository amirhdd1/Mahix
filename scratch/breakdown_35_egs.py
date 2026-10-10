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

print(f"{'#':2s} | {'Pair':4s} | {'Game':5s} | {'Term':20s} | {'Plies':5s} | {'Total':5s} | {'White':15s} | {'Black':15s} | {'Winning Side Material'}")
print("-" * 105)

count = 0
for p_idx, pair in enumerate(d['pair_results']):
    for g_key in ['game1', 'game2']:
        g = pair[g_key]
        tel = g['material_telemetry']
        if tel['threshold_achieved'] and not tel['converted_to_natural_win'] and 'EGS' in tel['threshold_leader']:
            count += 1
            b = chess.Board()
            for m in TOURNAMENT_OPENINGS_50[p_idx][2]:
                b.push_san(m)
            for m in g['moves']:
                b.push_uci(m)
            w_str = "".join(sorted([p.symbol() for p in b.piece_map().values() if p.color == chess.WHITE]))
            b_str = "".join(sorted([p.symbol() for p in b.piece_map().values() if p.color == chess.BLACK]))
            
            # Determine who was winning
            egs_color = "White" if g['white'] == "Mahix-EGS-Full (Compiled)" else "Black"
            winning_mat = w_str if egs_color == "White" else b_str
            losing_mat = b_str if egs_color == "White" else w_str
            print(f"{count:02d} | P{p_idx+1:02d} | {g_key:5s} | {g['termination']:20s} | {g['ply_count']:5d} | {len(b.piece_map()):5d} | {w_str:15s} | {b_str:15s} | EGS({egs_color}): {winning_mat} vs {losing_mat}")
