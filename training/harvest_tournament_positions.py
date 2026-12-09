# Copyright (C) 2026 Amirhossein Haddadi
# SPDX-License-Identifier: GPL-3.0-only
import os
import glob
import chess
import chess.pgn

CLEAN_PGNS = [
    "experiments/M18_confirmatory_certification/m18_vs_m17_200g.pgn",
    "experiments/M17_confirmatory_certification/m17_vs_tav2_200g.pgn",
    "experiments/M15_confirmatory_certification/m15_vs_tav2_200g.pgn",
    "experiments/M22_championship_quad_and_sf200/m22_quad_championship_204g.pgn",
    "experiments/recreation_match/mahix_ladder_sf4_6_8_10_80g.pgn",
    "experiments/recreation_match/mahix_ladder_sf12_14_16_20_80g.pgn",
    "experiments/recreation_match/mahix_ladder_sf2_4_6_8_10_50g.pgn",
    "experiments/E018_release_candidate_certification/pgn/matchup_d_see_on_vs_see_off.pgn",
    "experiments/E017_egs_ta_native_revival/pgn/stockfish_ladder/sf_bench_d_vs_sf_skill0_2_4_6_8.pgn",
]

# Add all stockfish_benchmark pgn files
for p in glob.glob("experiments/stockfish_benchmark/*.pgn"):
    CLEAN_PGNS.append(p)

unique_fens = set()
total_games = 0

for pgn_path in CLEAN_PGNS:
    if not os.path.exists(pgn_path):
        continue
    try:
        with open(pgn_path, "r", encoding="utf-8", errors="ignore") as f:
            while True:
                game = chess.pgn.read_game(f)
                if game is None:
                    break
                total_games += 1
                b = game.board()
                ply = 0
                for move in game.mainline_moves():
                    b.push(move)
                    ply += 1
                    if ply >= 10 and not b.is_game_over():
                        key = " ".join(b.fen().split(" ")[:4])
                        unique_fens.add(key)
    except Exception as e:
        continue

print(f"Total Clean Tournament Games: {total_games:,d}")
print(f"Total Unique Clean FENs:      {len(unique_fens):,d}")
