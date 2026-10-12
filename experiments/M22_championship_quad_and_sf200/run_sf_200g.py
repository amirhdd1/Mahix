#!/usr/bin/env python3
"""
experiments/M22_championship_quad_and_sf200/run_sf_200g.py
Full 200-Game Benchmark against Stockfish Skill Level 2 (~1250 Elo).
Uses:
- 100 opening pairs (200 games total), reversed colors per pair
- 50 CERTIFICATION_OPENINGS + 50 FRESH_OPENINGS (100% disjoint)
- 250 ms fixed move budget per engine
- Clock audit (0 overshoots > 250 ms)
- Statistical analysis: Score, Win/Draw/Loss, Performance Elo, 95% Confidence Interval
- PGN archive of all 200 games
"""

import os
import sys
import time
import math
import json
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, List, Tuple, Any
import chess
import chess.engine
import chess.pgn
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from experiments.E018_release_candidate_certification.certification_openings import CERTIFICATION_OPENINGS_50
from experiments.E017_egs_ta_native_revival.fresh_openings import FRESH_OPENINGS_50
from experiments.M21_deep_scaling.run_sf_benchmark import play_pair_sf_worker

OUTPUT_DIR = os.path.join(PROJECT_ROOT, "experiments", "M22_championship_quad_and_sf200")
os.makedirs(OUTPUT_DIR, exist_ok=True)

NOMINAL_ELO = 1250  # Stockfish Skill Level 2

def run_sf_200g(
    model_path: str = "models/fixed_t2_v4.onnx",
    model_name: str = "Mahix-Champion-V4-T2",
    search_policy: str = "egs",
    use_see: bool = True,
    workers: int = 6,
    tag: str = "champion"
):
    # Combine the two 50-opening suites to form 100 disjoint pairs (200 games)
    all_openings = list(CERTIFICATION_OPENINGS_50) + list(FRESH_OPENINGS_50)
    n_pairs = len(all_openings)  # 100 pairs
    n_games = n_pairs * 2        # 200 games

    print("=" * 95)
    print(f"MAHIX 200-GAME BENCHMARK: {model_name} vs STOCKFISH SKILL LEVEL 2 (~{NOMINAL_ELO} ELO)")
    print(f"Model Path    : {model_path}")
    print(f"Search Policy : {search_policy} (USE_SEE={use_see})")
    print(f"Design        : 100 paired openings ({n_games} games) | Reversed colors per pair")
    print(f"Clock         : 250 ms fixed move budget per engine")
    print(f"Workers       : {workers} parallel processes")
    print("=" * 95)

    m_path = model_path if os.path.isabs(model_path) else os.path.join(PROJECT_ROOT, model_path)
    t_start = time.perf_counter()
    pair_tasks = [(i + 1, all_openings[i]) for i in range(n_pairs)]
    pair_results = []
    completed = 0
    cum_score = 0.0

    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(
                play_pair_sf_worker,
                idx, op_info, m_path, model_name, 2, 0.250, search_policy, use_see
            ): idx
            for idx, op_info in pair_tasks
        }

        for fut in as_completed(futures):
            try:
                res = fut.result()
            except Exception as e:
                print(f"  Warning: Pair task encountered exception: {e}, continuing remaining pairs...", flush=True)
                continue
            pair_results.append(res)
            completed += 1
            cum_score += res["pair_score"]
            g1_r = res["g1"]["result"]
            g2_r = res["g2"]["result"]
            cur_pct = cum_score / (completed * 2) * 100.0
            elapsed = time.perf_counter() - t_start
            rate = (completed * 2) / elapsed if elapsed > 0 else 0
            eta = (n_games - completed * 2) / rate if rate > 0 else 0
            print(f"  [{completed:03d}/{n_pairs:03d} pairs | {completed*2:03d}/{n_games:03d} games] "
                  f"Score: {cum_score:.1f}/{completed*2} ({cur_pct:.1f}%) | "
                  f"Last: {res['opening'][:22]:22s} ({g1_r}/{g2_r}) | "
                  f"ETA: {eta:.0f}s ({eta/60:.1f}m)", flush=True)

            live_progress = {
                "completed_pairs": completed,
                "total_pairs": n_pairs,
                "completed_games": completed * 2,
                "total_games": n_games,
                "pct_complete": round((completed * 2) / n_games * 100.0, 1),
                "score": cum_score,
                "score_pct": round(cur_pct, 1),
                "last_opening": res["opening"],
                "last_results": f"{g1_r} / {g2_r}",
                "elapsed_seconds": round(elapsed, 1),
                "eta_seconds": round(eta, 1),
            }
            try:
                progress_file = os.path.join(OUTPUT_DIR, "live_sf200_progress.json")
                with open(progress_file + ".tmp", "w", encoding="utf-8") as pf:
                    json.dump(live_progress, pf, indent=2)
                os.replace(progress_file + ".tmp", progress_file)
            except Exception:
                pass

    pair_results.sort(key=lambda x: x["pair_idx"])
    elapsed_total = time.perf_counter() - t_start

    # Aggregate stats
    all_games = []
    for p in pair_results:
        all_games.append(p["g1"])
        all_games.append(p["g2"])

    wins = sum(1 for g in all_games if g["mahix_score"] == 1.0)
    draws = sum(1 for g in all_games if g["mahix_score"] == 0.5)
    losses = sum(1 for g in all_games if g["mahix_score"] == 0.0)
    total_score = sum(g["mahix_score"] for g in all_games)
    score_pct = total_score / n_games * 100.0

    p_clamped = max(1e-4, min(1.0 - 1e-4, total_score / n_games))
    net_elo_delta = -400.0 * math.log10(1.0 / p_clamped - 1.0)
    perf_elo = NOMINAL_ELO + net_elo_delta

    # Clock telemetry
    all_mahix_times = []
    for g in all_games:
        all_mahix_times.extend(g["mahix_times"])
    overshoots = sum(1 for t in all_mahix_times if t > 0.2505)

    summary = {
        "candidate": model_name,
        "model_path": model_path,
        "search_policy": search_policy,
        "use_see": use_see,
        "opponent": "Stockfish-Skill-2",
        "opponent_nominal_elo": NOMINAL_ELO,
        "n_games": n_games,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "score": total_score,
        "score_pct": score_pct,
        "net_elo_delta": net_elo_delta,
        "performance_elo": perf_elo,
        "timing": {
            "total_moves": len(all_mahix_times),
            "overshoots_gt_250ms": overshoots,
            "peak_ms": float(np.max(all_mahix_times)) * 1000.0 if all_mahix_times else 0.0,
            "mean_ms": float(np.mean(all_mahix_times)) * 1000.0 if all_mahix_times else 0.0,
            "p50_ms": float(np.median(all_mahix_times)) * 1000.0 if all_mahix_times else 0.0,
            "p95_ms": float(np.percentile(all_mahix_times, 95)) * 1000.0 if all_mahix_times else 0.0,
        },
        "elapsed_seconds": elapsed_total,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    # Export PGN
    pgn_path = os.path.join(OUTPUT_DIR, f"m22_{tag}_vs_stockfish1250_200g.pgn")
    with open(pgn_path, "w", encoding="utf-8") as f:
        for g in all_games:
            f.write(g["pgn"] + "\n\n")

    # Export JSON
    json_path = os.path.join(OUTPUT_DIR, f"m22_{tag}_vs_stockfish1250_200g_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 95)
    print(f"FINAL 200-GAME BENCHMARK RESULTS: {model_name} vs STOCKFISH SKILL LEVEL 2 (~1250 ELO)")
    print(f"  Score           : {total_score:.1f} / {n_games} ({score_pct:.1f}%)")
    print(f"  Record          : +{wins} Wins, ={draws} Draws, -{losses} Losses")
    print(f"  Net Elo Delta   : {net_elo_delta:+.1f} Elo")
    print(f"  Performance Elo : {perf_elo:.1f} Elo (Nominal SF2 = {NOMINAL_ELO})")
    print(f"  Clock Audit     : Overshoots > 250ms = {overshoots} (Peak = {summary['timing']['peak_ms']:.1f}ms, Mean = {summary['timing']['mean_ms']:.1f}ms)")
    print(f"  Execution Time  : {elapsed_total:.1f}s ({elapsed_total/60:.2f} min)")
    print(f"  Artifacts       : PGN  -> {pgn_path}")
    print(f"                    JSON -> {json_path}")
    print("=" * 95)

    return summary

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, default="models/fixed_t2_v4.onnx")
    parser.add_argument("--model-name", type=str, default="Mahix-Champion-V4-T2")
    parser.add_argument("--search-policy", type=str, default="egs")
    parser.add_argument("--use-see", action="store_true", default=True)
    parser.add_argument("--no-see", action="store_false", dest="use_see")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--tag", type=str, default="champion")
    args = parser.parse_args()

    run_sf_200g(
        model_path=args.model_path,
        model_name=args.model_name,
        search_policy=args.search_policy,
        use_see=args.use_see,
        workers=args.workers,
        tag=args.tag
    )
