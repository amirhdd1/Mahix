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

unconverted = []
for p_idx, pair in enumerate(d['pair_results']):
    for g_key in ['game1', 'game2']:
        g = pair[g_key]
        tel = g['material_telemetry']
        if tel['threshold_achieved'] and not tel['converted_to_natural_win']:
            b = chess.Board()
            for m in TOURNAMENT_OPENINGS_50[p_idx][2]:
                b.push_san(m)
            for m in g['moves']:
                b.push_uci(m)
            unconverted.append({
                "pair": p_idx + 1,
                "game": g_key,
                "leader": tel['threshold_leader'],
                "result": g['result'],
                "termination": g['termination'],
                "plies": g['ply_count'],
                "final_fen": b.fen(),
                "piece_count": len(b.piece_map()),
                "white_pieces": [p.symbol() for p in b.piece_map().values() if p.color == chess.WHITE],
                "black_pieces": [p.symbol() for p in b.piece_map().values() if p.color == chess.BLACK],
            })

print(f"Total unconverted games: {len(unconverted)}")
print(f"Leader breakdown: EGS={sum(1 for u in unconverted if 'EGS' in u['leader'])}, Tactical={sum(1 for u in unconverted if 'Tactical' in u['leader'])}")

for i, u in enumerate(unconverted[:10]):
    w_str = "".join(sorted(u['white_pieces']))
    b_str = "".join(sorted(u['black_pieces']))
    print(f"#{i+1:02d} Pair {u['pair']} {u['game']} ({u['leader']}): {u['termination']} @ {u['plies']}p | W:[{w_str}] vs B:[{b_str}] (Total {u['piece_count']} pieces)")
