#!/usr/bin/env python3
# Copyright (C) 2026 Amirhossein Haddadi
# SPDX-License-Identifier: GPL-3.0-only
"""
Extract quiet positions (16 <= ply <= 160, |cp| <= 2000) from archived SPRT,
4-Way Round-Robin, and Stockfish Ladder PGNs into JSONL format for Gen-6 training:
  1. If the move was played by `Gen-5` or `Mahix_Tactical` (`Gen-4 Tactical`) AND
     the PGN comment contains a valid search evaluation at `depth >= 9`, preserve
     that exact in-game `cp` evaluation (White perspective) and `depth` directly.
  2. For all other quiet positions (moves played by `Stockfish`, `Main`, `Solid`,
     `Endgame`, earlier SPRTs, or searches with `depth < 9`), batch re-score them
     using `models/mahix_nnue_scratch_gen5.bin` at `--depth 9`.
"""
import argparse
import glob
import json
import random
import re
import subprocess
import tempfile
from pathlib import Path

import chess
import chess.pgn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
COMMENT_SCORE_RE = re.compile(r"([+-]?(?:\d+\.?\d*|\.\d+))/(\d+)")
MATE_COMMENT_RE = re.compile(r"[+-]?M\d+/(\d+)", re.IGNORECASE)


REJECTED_DEV_MOVERS = frozenset(
    {
        "Mahix_Phase12",
        "Mahix_UCIv2c",
        "Mahix_UCIv2d",
        "Mahix_UCIv2e",
        "Mahix_UCIv2f",
    }
)


def is_trusted_tactical_or_gen5_mover(
    mover_name: str,
    game_date: str,
    source_file: str = "",
    min_trusted_gen: int = 5,
) -> bool:
    """Return True if the mover meets or exceeds `min_trusted_gen` (5 or 6)."""
    if mover_name in REJECTED_DEV_MOVERS:
        return False
    # Exclude failed v1 CorrHist dev moves & older Mahix_Base moves from SPRTs
    if "corrhist_v1" in source_file and mover_name == "Mahix_CorrHist":
        return False
    if "gen5_vs_gen4" in source_file and mover_name == "Mahix_Base":
        return False
    if "gen6_vs_gen5" in source_file and mover_name == "Mahix_Base":
        return False
    if min_trusted_gen >= 6:
        return game_date >= "2026.11.13" and mover_name.startswith("Mahix")
    if mover_name == "Mahix_Tactical":
        return True
    # From 2026.11.09 onward, certified Mahix_* SPRT / Ladder binaries use Gen-5+ (MNN7-128 / MNN7-256)
    if game_date >= "2026.11.09" and mover_name.startswith("Mahix"):
        return True
    return False


def parse_pgn_comment_eval(comment: str, mover_color: chess.Color) -> tuple[int | None, int | None, bool]:
    """
    Parse Fastchess comment like '+0.86/14 0.242s' into (cp_white, depth, is_mate_or_extreme).
    Fastchess records scores from the mover's perspective in pawns.
    """
    if not comment:
        return None, None, False
    if MATE_COMMENT_RE.search(comment):
        return None, None, True
    m = COMMENT_SCORE_RE.search(comment)
    if not m:
        return None, None, False
    try:
        score_pawns = float(m.group(1))
        depth = int(m.group(2))
    except ValueError:
        return None, None, False
    cp_mover = int(round(score_pawns * 100.0))
    cp_white = cp_mover if mover_color == chess.WHITE else -cp_mover
    if abs(cp_white) > 2000:
        return cp_white, depth, True
    return cp_white, depth, False


def extract_and_rescore_pgns(
    pgn_patterns: list[str],
    out_jsonl: Path,
    max_per_game: int = 14,
    min_ply: int = 16,
    max_ply: int = 160,
    max_abs_cp: int = 2000,
    rescore_depth: int = 9,
    rescore_threads: int = 10,
    seed: int = 42,
    preserve_only: bool = False,
    min_trusted_gen: int = 5,
) -> dict[str, int]:
    rng = random.Random(seed)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    # Expand globs and put newest/superset files first so deduplication prefers latest headers
    all_files: list[str] = []
    for pat in pgn_patterns:
        matched = sorted(glob.glob(pat))
        all_files.extend(matched)
    # Sort so vps1_sprt_gen5_vs_gen4 / vps2_sprt_gen5_vs_gen4 come before pre_rr_sprt snapshots
    all_files.sort(key=lambda p: (0 if "gen5_vs_gen4" in p else 1, p))

    games_count = 0
    seen_games: set[tuple] = set()
    preserved_items: list[dict] = []
    rescore_items: list[dict] = []

    for path in all_files:
        src_fname = Path(path).name.lower()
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

                term = game.headers.get("Termination", "").lower()
                if any(bad in term for bad in ("time", "forfeit", "illegal", "abandoned", "stalled", "unterminated")):
                    continue

                white_name = game.headers.get("White", "")
                black_name = game.headers.get("Black", "")
                game_date = game.headers.get("Date", "")

                board = game.board()
                candidates = []
                moves_uci = []
                node = game
                ply_idx = 0

                while node.variations:
                    next_node = node.variation(0)
                    move = next_node.move
                    ply_idx += 1
                    mover_color = board.turn
                    mover_name = white_name if mover_color == chess.WHITE else black_name

                    in_check_before = board.is_check()
                    is_cap = board.is_capture(move)
                    is_promo = move.promotion is not None
                    fen_before = board.fen()

                    board.push(move)
                    moves_uci.append(move.uci())
                    node = next_node

                    if min_ply <= ply_idx <= max_ply:
                        if not in_check_before and not is_cap and not is_promo and not board.is_check():
                            if not board.is_game_over():
                                cp_w, dep, is_extreme = parse_pgn_comment_eval(next_node.comment, mover_color)
                                if is_extreme:
                                    continue
                                trusted = is_trusted_tactical_or_gen5_mover(
                                    mover_name, game_date, src_fname, min_trusted_gen=min_trusted_gen
                                )
                                if trusted and cp_w is not None and dep is not None and dep >= rescore_depth:
                                    candidates.append((ply_idx, fen_before, cp_w, dep, True))
                                elif not preserve_only:
                                    candidates.append((ply_idx, fen_before, 0, rescore_depth, False))

                if not candidates:
                    continue

                game_sig = (res, tuple(moves_uci[:28]), len(moves_uci))
                if game_sig in seen_games:
                    continue
                seen_games.add(game_sig)
                games_count += 1
                game_id_str = f"{out_jsonl.stem}-{games_count}"

                if len(candidates) > max_per_game:
                    sampled = sorted(rng.sample(candidates, max_per_game), key=lambda x: x[0])
                else:
                    sampled = candidates

                for ply_i, fen_s, cp_val, dep_val, is_preserved in sampled:
                    rec = {
                        "fen": fen_s,
                        "cp": cp_val,
                        "wdl": wdl,
                        "ply": ply_i,
                        "depth": dep_val,
                        "game": game_id_str,
                        "game_num": games_count,
                    }
                    if is_preserved:
                        preserved_items.append(rec)
                    else:
                        rescore_items.append(rec)

    print(
        f"[PGN Extract] Found {games_count:,} unique games | "
        f"Preserved (depth>={rescore_depth}, Gen-5/Tactical): {len(preserved_items):,} | "
        f"Queued for depth-{rescore_depth} Gen-5 rescore: {len(rescore_items):,}"
    )

    rescored_kept: list[dict] = []
    if rescore_items:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_in = Path(tmpdir) / "to_rescore.jsonl"
            tmp_out = Path(tmpdir) / "rescored.jsonl"
            with open(tmp_in, "w", encoding="utf-8") as tf:
                for item in rescore_items:
                    tf.write(
                        json.dumps(
                            {
                                "fen": item["fen"],
                                "cp": 0,
                                "wdl": item["wdl"],
                                "ply": item["ply"],
                                "game": item["game"],
                            }
                        )
                        + "\n"
                    )

            uci_exe = PROJECT_ROOT / "mahix_uci.exe"
            cmd = [
                str(uci_exe),
                "rescore",
                str(tmp_in),
                str(tmp_out),
                str(rescore_depth),
                str(rescore_threads),
            ]
            print(f"[PGN Rescore] Running: {' '.join(cmd)}")
            subprocess.run(cmd, check=True)

            with open(tmp_out, "r", encoding="utf-8") as rf:
                for orig, line in zip(rescore_items, rf):
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    cp_new = int(obj["cp"])
                    if abs(cp_new) <= max_abs_cp:
                        orig["cp"] = cp_new
                        orig["depth"] = rescore_depth
                        rescored_kept.append(orig)

    all_final = preserved_items + rescored_kept
    all_final.sort(key=lambda r: (r["game_num"], r["ply"]))

    with open(out_jsonl, "w", encoding="utf-8") as out_f:
        for r in all_final:
            out_rec = {
                "fen": r["fen"],
                "cp": r["cp"],
                "wdl": r["wdl"],
                "ply": r["ply"],
                "depth": r["depth"],
                "game": r["game"],
            }
            out_f.write(json.dumps(out_rec) + "\n")

    return {
        "games": games_count,
        "preserved": len(preserved_items),
        "rescored_input": len(rescore_items),
        "rescored_kept": len(rescored_kept),
        "total_written": len(all_final),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pgns",
        nargs="+",
        default=[
            str(PROJECT_ROOT / "data" / "selfplay" / "vps_pgns" / "*.pgn"),
            str(PROJECT_ROOT / "experiments" / "stockfish_benchmark" / "*6_8_10_12_14*.pgn"),
        ],
        help="Glob patterns for input PGN files",
    )
    parser.add_argument(
        "--out",
        default=str(PROJECT_ROOT / "data" / "selfplay" / "gen6_pgn_clash_depth9.jsonl"),
        help="Output JSONL path",
    )
    parser.add_argument("--max-per-game", type=int, default=14, help="Max quiet FENs extracted per game")
    parser.add_argument("--min-ply", type=int, default=16)
    parser.add_argument("--max-ply", type=int, default=160)
    parser.add_argument("--max-abs-cp", type=int, default=2000)
    parser.add_argument("--depth", type=int, default=9, help="Minimum preserved depth and batch rescore depth")
    parser.add_argument("--threads", type=int, default=10, help="Threads for mahix_uci.exe rescore")
    parser.add_argument(
        "--preserve-only",
        action="store_true",
        help="Only extract trusted Gen-5+ in-game evaluations with depth >= --depth (zero local C++ rescore CPU)",
    )
    parser.add_argument(
        "--min-trusted-gen",
        type=int,
        default=5,
        choices=[5, 6],
        help="Minimum trusted generation whose in-game depth >= --depth evals are preserved (5 or 6)",
    )
    args = parser.parse_args()

    stats = extract_and_rescore_pgns(
        pgn_patterns=args.pgns,
        out_jsonl=Path(args.out),
        max_per_game=args.max_per_game,
        min_ply=args.min_ply,
        max_ply=args.max_ply,
        max_abs_cp=args.max_abs_cp,
        rescore_depth=args.depth,
        rescore_threads=args.threads,
        preserve_only=args.preserve_only,
        min_trusted_gen=args.min_trusted_gen,
    )
    print(
        f"[PGN -> JSONL Complete] Games: {stats['games']:,} | "
        f"Preserved (depth>={args.depth}): {stats['preserved']:,} | "
        f"Rescored (depth={args.depth}): {stats['rescored_kept']:,}/{stats['rescored_input']:,} | "
        f"Total Written: {stats['total_written']:,} -> {args.out}"
    )


if __name__ == "__main__":
    main()
