#!/usr/bin/env python3
"""
Extract quiet positions (8-16 FENs per game) from archived SPRT & 4-Way Round-Robin PGNs
in `data/selfplay/vps_pgns/` into JSONL format ready for depth-7 re-scoring by Mahix_Tactical.
"""
import argparse
import glob
import io
import json
import os
import random
from pathlib import Path

import chess
import chess.pgn

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def extract_quiet_fens_from_pgn(
    pgn_paths: list[str],
    out_jsonl: Path,
    max_per_game: int = 14,
    min_ply: int = 16,
    seed: int = 42,
) -> tuple[int, int]:
    rng = random.Random(seed)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    games_count = 0
    pos_count = 0
    seen_games = set()

    with open(out_jsonl, "w", encoding="utf-8") as out_f:
        for p_str in pgn_paths:
            for path in sorted(glob.glob(p_str)):
                with open(path, "r", encoding="utf-8", errors="replace") as f:
                    while True:
                        try:
                            game = chess.pgn.read_game(f)
                        except Exception:
                            continue
                        if game is None:
                            break
                        res = game.headers.get("Result", "*")
                        if res == "1-0":
                            wdl = 1.0
                        elif res == "0-1":
                            wdl = 0.0
                        elif res == "1/2-1/2":
                            wdl = 0.5
                        else:
                            continue

                        board = game.board()
                        candidates = []
                        moves_uci = []
                        for ply_idx, move in enumerate(game.mainline_moves(), start=1):
                            is_cap = board.is_capture(move)
                            is_promo = move.promotion is not None
                            board.push(move)
                            moves_uci.append(move.uci())
                            if ply_idx >= min_ply and not is_cap and not is_promo and not board.is_check():
                                if not board.is_game_over():
                                    candidates.append((ply_idx, board.fen()))

                        if not candidates:
                            continue
                        # Deduplicate games across cumulative PGN snapshots
                        game_sig = (res, tuple(moves_uci[:24]), len(moves_uci))
                        if game_sig in seen_games:
                            continue
                        seen_games.add(game_sig)
                        games_count += 1

                        if len(candidates) > max_per_game:
                            sampled = sorted(rng.sample(candidates, max_per_game), key=lambda x: x[0])
                        else:
                            sampled = candidates

                        for ply_idx, fen in sampled:
                            rec = {
                                "fen": fen,
                                "cp": 0,
                                "wdl": wdl,
                                "ply": ply_idx,
                                "game": games_count,
                            }
                            out_f.write(json.dumps(rec) + "\n")
                            pos_count += 1

    return games_count, pos_count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pgns",
        default=str(PROJECT_ROOT / "data" / "selfplay" / "vps_pgns" / "*.pgn"),
        help="Glob pattern for input PGN files",
    )
    parser.add_argument(
        "--out",
        default=str(PROJECT_ROOT / "data" / "selfplay" / "gen5_pgn_clashes_unscored.jsonl"),
        help="Output JSONL path (to be re-scored by Mahix_Tactical)",
    )
    parser.add_argument("--max-per-game", type=int, default=14, help="Max quiet FENs extracted per game")
    args = parser.parse_args()

    g_cnt, p_cnt = extract_quiet_fens_from_pgn([args.pgns], Path(args.out), max_per_game=args.max_per_game)
    print(f"[PGN -> JSONL] Extracted {p_cnt:,} quiet positions from {g_cnt:,} unique high-depth games -> {args.out}")


if __name__ == "__main__":
    main()
