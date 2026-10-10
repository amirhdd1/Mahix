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

for target_pair in [5, 7]:
    p = d["pair_results"][target_pair - 1]
    g = p["game1"]
    game = chess.pgn.Game()
    game.headers["Event"] = "Mahix Milestone 10 Decisive Nomination Match"
    game.headers["Site"] = "Local Host"
    game.headers["Date"] = "2026.10.10"
    game.headers["Round"] = f"{target_pair}.1"
    game.headers["White"] = g["white"]
    game.headers["Black"] = g["black"]
    game.headers["Result"] = g["result"]
    game.headers["ECO"] = p["eco"]
    game.headers["Opening"] = p["opening_name"]
    game.headers["TimeControl"] = "0.25+0"
    game.headers["Termination"] = g["termination"]

    board = chess.Board()
    node = game
    for m_san in TOURNAMENT_OPENINGS_50[target_pair - 1][2]:
        m = board.parse_san(m_san)
        board.push(m)
        node = node.add_variation(m)

    for m_uci in g["moves"]:
        m = chess.Move.from_uci(m_uci)
        board.push(m)
        node = node.add_variation(m)

    exporter = chess.pgn.StringExporter(headers=True, variations=False, comments=False)
    print(f"\n=================== PAIR {target_pair} PGN ({g['ply_count']} plies) ===================")
    print(game.accept(exporter))
