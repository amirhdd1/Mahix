#!/usr/bin/env python3
"""
experiments/run_v11_vs_v10_50pair_match.py

Head-to-head 50-pair (100 games) Championship Match:
  Candidate : Mahix NNUE v11 Wide-256 (k=256, Val MSE = 0.027056, models/mahix_nnue_v11.bin)
  Champion  : Mahix NNUE v10 Standard-128 (k=128, Val MSE = 0.027150, models/mahix_nnue_v10.bin)

Specifications:
- 50 balanced master opening pairs (100 games total), alternating colors per pair
- 250 ms fixed move budget per move
- Isolated native C++ AVX2 DLL instances per model (mahix_m18_core_v11.dll vs mahix_m18_core.dll)
- Parallel execution across 4 worker processes
- Full PGN export and JSON summary
"""

import os
import sys
import time
import math
import json
import shutil
import argparse
import chess
import chess.pgn
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, List, Tuple, Any

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from engine.search.native_search import NativeSearchEngine
from experiments.E018_release_candidate_certification.certification_openings import CERTIFICATION_OPENINGS_50

OUTPUT_DIR = os.path.join(PROJECT_ROOT, "experiments", "nnue_vs_texel_match")
os.makedirs(OUTPUT_DIR, exist_ok=True)
PGN_PATH = os.path.join(OUTPUT_DIR, "mahix_nnue_v11_wide256_vs_v10_128_50pairs_100g.pgn")
JSON_PATH = os.path.join(OUTPUT_DIR, "mahix_nnue_v11_wide256_vs_v10_128_50pairs_100g_results.json")

DLL_V10 = os.path.join(PROJECT_ROOT, "native", "mahix_m18_core.dll")
DLL_V11 = os.path.join(PROJECT_ROOT, "native", "mahix_m18_core_v11.dll")
MODEL_V10 = os.path.join(PROJECT_ROOT, "models", "mahix_nnue_v10.bin")
MODEL_V11 = os.path.join(PROJECT_ROOT, "models", "mahix_nnue_v11.bin")

_WORKER_V11 = None
_WORKER_V10 = None


def _get_worker_engines():
    global _WORKER_V11, _WORKER_V10
    if _WORKER_V11 is None:
        _WORKER_V11 = NativeSearchEngine(
            use_nnue=True,
            nnue_path=MODEL_V11,
            dll_path=DLL_V11,
            book=False,
            tablebase=False,
        )
    if _WORKER_V10 is None:
        _WORKER_V10 = NativeSearchEngine(
            use_nnue=True,
            nnue_path=MODEL_V10,
            dll_path=DLL_V10,
            book=False,
            tablebase=False,
        )
    return _WORKER_V11, _WORKER_V10


def play_single_game(
    pair_idx: int,
    game_in_pair: int,
    white_is_v11: bool,
    opening_moves: List[str],
    opening_name: str,
    eco: str,
    time_limit_s: float = 0.250,
    max_moves: int = 150,
) -> Dict[str, Any]:
    board = chess.Board()
    for san in opening_moves:
        try:
            board.push_san(san)
        except Exception:
            try:
                board.push(chess.Move.from_uci(san))
            except Exception:
                pass

    eng_v11, eng_v10 = _get_worker_engines()

    eng_white = eng_v11 if white_is_v11 else eng_v10
    eng_black = eng_v10 if white_is_v11 else eng_v11

    white_times = []
    black_times = []
    overshoots = 0

    while not board.is_game_over(claim_draw=True) and board.fullmove_number <= max_moves:
        curr_eng = eng_white if board.turn == chess.WHITE else eng_black
        t0 = time.perf_counter()
        res = curr_eng.search(board, time_limit=time_limit_s)
        elapsed = time.perf_counter() - t0

        if board.turn == chess.WHITE:
            white_times.append(elapsed)
        else:
            black_times.append(elapsed)

        if elapsed > time_limit_s + 0.050:
            overshoots += 1

        move = res.best_move
        if not move or move not in board.legal_moves:
            legal = list(board.legal_moves)
            if not legal:
                break
            move = legal[0]

        board.push(move)

    result_str = board.result(claim_draw=True)
    if result_str == "*":
        result_str = "1/2-1/2"

    if result_str == "1-0":
        v11_score = 1.0 if white_is_v11 else 0.0
    elif result_str == "0-1":
        v11_score = 0.0 if white_is_v11 else 1.0
    else:
        v11_score = 0.5

    game = chess.pgn.Game()
    game.headers["Event"] = "50-Pair Championship Match: NNUE v11 (Wide-256) vs NNUE v10 (k=128)"
    game.headers["Site"] = "Mahix Engineering Lab"
    game.headers["Round"] = f"{pair_idx}.{game_in_pair}"
    game.headers["White"] = "Mahix NNUE v11 (Wide-256)" if white_is_v11 else "Mahix NNUE v10 (k=128)"
    game.headers["Black"] = "Mahix NNUE v10 (k=128)" if white_is_v11 else "Mahix NNUE v11 (Wide-256)"
    game.headers["Result"] = result_str
    game.headers["Opening"] = opening_name
    game.headers["ECO"] = eco

    node = game
    for m in board.move_stack:
        node = node.add_variation(m)

    return {
        "pair_idx": pair_idx,
        "game_in_pair": game_in_pair,
        "white_is_v11": white_is_v11,
        "result_str": result_str,
        "v11_score": v11_score,
        "opening_name": opening_name,
        "eco": eco,
        "ply_count": len(board.move_stack),
        "pgn_text": str(game),
        "white_avg_ms": (sum(white_times) / len(white_times) * 1000.0) if white_times else 0.0,
        "black_avg_ms": (sum(black_times) / len(black_times) * 1000.0) if black_times else 0.0,
        "overshoots": overshoots,
    }


def play_pair_worker(task: Tuple[int, Tuple[str, str, List[str]], float]) -> Dict[str, Any]:
    pair_idx, (name, eco, moves), time_limit_s = task
    # Game 1: NNUE v11 (Wide-256) is White, NNUE v10 (k=128) is Black
    g1 = play_single_game(pair_idx, 1, True, moves, name, eco, time_limit_s)
    # Game 2: NNUE v10 (k=128) is White, NNUE v11 (Wide-256) is Black
    g2 = play_single_game(pair_idx, 2, False, moves, name, eco, time_limit_s)
    pair_score = g1["v11_score"] + g2["v11_score"]
    return {
        "pair_idx": pair_idx,
        "opening_name": name,
        "eco": eco,
        "g1": g1,
        "g2": g2,
        "pair_score": pair_score,
    }


def main():
    global PGN_PATH, JSON_PATH
    parser = argparse.ArgumentParser(description="50-Pair Match: NNUE v11 (Wide-256) vs NNUE v10 (k=128)")
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker processes (default: 4)")
    parser.add_argument("--pairs", type=int, default=50, help="Number of opening pairs (default: 50 -> 100 games)")
    parser.add_argument("--time", type=float, default=0.250, help="Move clock in seconds (default: 0.250)")
    args = parser.parse_args()

    # Ensure isolated DLL copy is up-to-date with latest Fused-AVX2 mahix_m18_core.dll
    shutil.copyfile(DLL_V10, DLL_V11)

    openings = CERTIFICATION_OPENINGS_50[:args.pairs]
    total_pairs = len(openings)
    total_games = total_pairs * 2
    ms_val = int(round(args.time * 1000))
    if total_pairs != 50 or ms_val != 250:
        PGN_PATH = os.path.join(OUTPUT_DIR, f"mahix_nnue_v11_wide256_vs_v10_128_{total_pairs}pairs_{total_games}g_{ms_val}ms.pgn")
        JSON_PATH = os.path.join(OUTPUT_DIR, f"mahix_nnue_v11_wide256_vs_v10_128_{total_pairs}pairs_{total_games}g_{ms_val}ms_results.json")

    print("=" * 95)
    print(f"MAHIX {total_pairs}-PAIR ({ms_val}ms/move) CHAMPIONSHIP MATCH: NNUE v11 (WIDE-256) vs NNUE v10 (STANDARD-128)")
    print(f"  Candidate : Mahix NNUE v11 Wide-256 (k=256, Val MSE = 0.027056, Fused AVX2)")
    print(f"  Champion  : Mahix NNUE v10 Standard-128 (k=128, Val MSE = 0.027150, Fused AVX2)")
    print(f"  Openings  : {total_pairs} master balanced opening pairs ({total_games} total games)")
    print(f"  Move Clock: {ms_val} ms per move | Workers: {args.workers}")
    print(f"  PGN Output: {PGN_PATH}")
    print("=" * 95, flush=True)

    tasks = [(i + 1, openings[i], args.time) for i in range(total_pairs)]
    results = []
    total_v11_pts = 0.0
    wins = 0
    draws = 0
    losses = 0
    total_overshoots = 0

    t_start = time.perf_counter()

    with open(PGN_PATH, "w", encoding="utf-8") as pgn_file:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            future_map = {executor.submit(play_pair_worker, t): t[0] for t in tasks}
            for future in as_completed(future_map):
                pair_res = future.result()
                results.append(pair_res)

                g1 = pair_res["g1"]
                pgn_file.write(g1["pgn_text"] + "\n\n")
                pgn_file.flush()
                total_v11_pts += g1["v11_score"]
                total_overshoots += g1["overshoots"]
                if g1["v11_score"] == 1.0:
                    wins += 1
                elif g1["v11_score"] == 0.5:
                    draws += 1
                else:
                    losses += 1

                g2 = pair_res["g2"]
                pgn_file.write(g2["pgn_text"] + "\n\n")
                pgn_file.flush()
                total_v11_pts += g2["v11_score"]
                total_overshoots += g2["overshoots"]
                if g2["v11_score"] == 1.0:
                    wins += 1
                elif g2["v11_score"] == 0.5:
                    draws += 1
                else:
                    losses += 1

                completed_games = len(results) * 2
                elapsed = time.perf_counter() - t_start
                rate = completed_games / elapsed if elapsed > 0 else 0.01
                remaining_s = (total_games - completed_games) / rate if rate > 0 else 0
                pct = (completed_games / total_games) * 100.0
                win_pct = (total_v11_pts / completed_games) * 100.0

                print(
                    f"[REPORT] [Pair {pair_res['pair_idx']:02d}/{total_pairs:02d}] "
                    f"v11: {pair_res['pair_score']:.1f}/2.0 (G1={g1['result_str']}, G2={g2['result_str']}) | "
                    f"Progress: {completed_games:03d}/{total_games:03d} ({pct:5.1f}%) | "
                    f"v11 Score: {total_v11_pts:5.1f}/{completed_games:03d} ({win_pct:5.1f}%) "
                    f"(+{wins} ={draws} -{losses}) | ETA: {remaining_s/60.0:.1f}m",
                    flush=True,
                )

    total_time = time.perf_counter() - t_start
    win_fraction = total_v11_pts / total_games
    if 0.0 < win_fraction < 1.0:
        elo_delta = -400.0 * math.log10(1.0 / win_fraction - 1.0)
    elif win_fraction >= 1.0:
        elo_delta = 800.0
    else:
        elo_delta = -800.0

    game_scores = []
    for r in results:
        game_scores.append(r["g1"]["v11_score"])
        game_scores.append(r["g2"]["v11_score"])

    mean_score = win_fraction
    if len(game_scores) > 1:
        variance = sum((s - mean_score) ** 2 for s in game_scores) / (len(game_scores) - 1)
        se = math.sqrt(variance / len(game_scores))
    else:
        se = 0.0

    ci95_low_frac = max(0.01, min(0.99, mean_score - 1.96 * se))
    ci95_high_frac = max(0.01, min(0.99, mean_score + 1.96 * se))

    try:
        elo_ci_low = -400.0 * math.log10(max(0.001, (1.0 / ci95_low_frac - 1.0)))
    except Exception:
        elo_ci_low = -800.0
    try:
        elo_ci_high = -400.0 * math.log10(max(0.001, (1.0 / ci95_high_frac - 1.0)))
    except Exception:
        elo_ci_high = 800.0

    summary = {
        "candidate": "Mahix NNUE v11 Wide-256 (k=256, Val MSE = 0.027056)",
        "baseline": "Mahix NNUE v10 Standard-128 (k=128, Val MSE = 0.027150)",
        "total_pairs": total_pairs,
        "total_games": total_games,
        "v11_points": total_v11_pts,
        "v10_points": total_games - total_v11_pts,
        "v11_win_percentage": win_fraction * 100.0,
        "record": {"wins": wins, "draws": draws, "losses": losses},
        "elo_delta": elo_delta,
        "elo_ci_95": [elo_ci_low, elo_ci_high],
        "total_time_seconds": total_time,
        "total_overshoots": total_overshoots,
    }

    with open(JSON_PATH, "w", encoding="utf-8") as jf:
        json.dump(summary, jf, indent=2)

    print("\n" + "=" * 95)
    print("50-PAIR (100-GAME) CHAMPIONSHIP MATCH COMPLETE: NNUE v11 (k=256) vs NNUE v10 (k=128)!")
    print(f"  Total Games    : {total_games}")
    print(f"  NNUE v11 Score : {total_v11_pts:.1f} / {total_games} ({win_fraction*100.0:.1f}%)")
    print(f"  NNUE v10 Score : {total_games - total_v11_pts:.1f} / {total_games} ({(1.0 - win_fraction)*100.0:.1f}%)")
    print(f"  v11 Record     : +{wins} ={draws} -{losses}")
    print(f"  Net Elo Delta  : {elo_delta:+.1f} Elo (95% CI: [{elo_ci_low:+.1f}, {elo_ci_high:+.1f}])")
    print(f"  Overshoots     : {total_overshoots} moves > 300 ms")
    print(f"  Duration       : {total_time:.1f}s ({total_time/60.0:.2f} min)")
    print(f"  PGN Saved      : {PGN_PATH}")
    print(f"  JSON Saved     : {JSON_PATH}")
    print("=" * 95, flush=True)


if __name__ == "__main__":
    main()
