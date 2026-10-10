import os
import sys
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import json
import chess
import chess.pgn
from experiments.E010_powered_paired_tournaments.openings import TOURNAMENT_OPENINGS_50

json_path = os.path.join(PROJECT_ROOT, "experiments", "E015_milestone10_fixed_t1_vs_egs_full", "fixed_t1_vs_egs_full_results.json")
with open(json_path, "r", encoding="utf-8") as f:
    d = json.load(f)

candidates = []
for p_idx, p in enumerate(d["pair_results"]):
    for g_key in ["game1", "game2"]:
        g = p[g_key]
        if g["result"] in ("1-0", "0-1") and g["white"] == "Fixed-T1 (Compiled)" and g["result"] == "1-0":
            # Fixed-T1 won as White by checkmate with material conversion
            tel = g["material_telemetry"]
            if tel["threshold_achieved"] and tel["converted_to_natural_win"]:
                candidates.append((p_idx, g_key, p["opening_name"], p["eco"], g["ply_count"], g))

print(f"Found {len(candidates)} decisive Fixed-T1 White wins with conversion.")
for i, c in enumerate(candidates[:5]):
    print(f"#{i+1}: Pair {c[0]+1} ({c[2]}, {c[3]}) - {c[4]} plies")

# Let's inspect candidate #1 in detail and generate full PGN
best = candidates[0]
p_idx, g_key, op_name, eco, plies, g_data = best

game = chess.pgn.Game()
game.headers["Event"] = "Mahix Milestone 10 Decisive Nomination Match"
game.headers["Site"] = "Local Host"
game.headers["Date"] = "2026.10.10"
game.headers["Round"] = f"{p_idx+1}.1"
game.headers["White"] = g_data["white"]
game.headers["Black"] = g_data["black"]
game.headers["Result"] = g_data["result"]
game.headers["ECO"] = eco
game.headers["Opening"] = op_name
game.headers["TimeControl"] = "0.25+0"
game.headers["Termination"] = g_data["termination"]

board = chess.Board()
node = game
for m_san in TOURNAMENT_OPENINGS_50[p_idx][2]:
    m = board.parse_san(m_san)
    board.push(m)
    node = node.add_variation(m)

for m_uci in g_data["moves"]:
    m = chess.Move.from_uci(m_uci)
    board.push(m)
    node = node.add_variation(m)

exporter = chess.pgn.StringExporter(headers=True, variations=False, comments=False)
pgn_str = game.accept(exporter)

print("\n--- SAMPLE PGN ---")
print(pgn_str)
