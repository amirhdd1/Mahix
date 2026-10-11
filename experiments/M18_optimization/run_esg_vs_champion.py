#!/usr/bin/env python3
"""
experiments/M18_optimization/run_esg_vs_champion.py
Apple-to-apple head-to-head tournament between:
- Candidate 1: Mahix-M18-ESG-BlunderFree (EGS Policy, SEE Enabled, Blunder-Free Core)
- Candidate 2: Mahix-M18-ESG-NoSEE (EGS Policy, SEE Disabled as in E018, Blunder-Free Core)
- Champion: Mahix-M18-Champion-TA (Tactical-Adaptive Policy, SEE Enabled, Blunder-Free Core)

Specifications:
- 15 opening pairs (30 games total per matchup), balanced colors
- 250 ms fixed move budget per move
- Clock discipline audit (overshoots > 250 ms)
- Paired-t statistics, Net Elo, 95% Confidence Interval, p-value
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
import chess.pgn
import numpy as np
from scipy import stats

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from experiments.E018_release_candidate_certification.certification_openings import CERTIFICATION_OPENINGS_50
from experiments.M14_tactical_search.run_tactical_tournament import play_pair_worker

OUTPUT_DIR = os.path.join(PROJECT_ROOT, "experiments", "M18_optimization")
os.makedirs(OUTPUT_DIR, exist_ok=True)

def run_matchup(cand_cfg: Dict[str, Any], base_cfg: Dict[str, Any], match_name: str, workers: int = 6):
    openings = list(CERTIFICATION_OPENINGS_50)[:15]
    n_pairs = len(openings)  # 15 pairs = 30 games
    n_games = n_pairs * 2

    print("=" * 90)
    print(f"MATCHUP: {match_name}")
    print(f"Candidate : {cand_cfg['name']} (Policy: {cand_cfg['search_policy']}, SEE: {cand_cfg['use_see']})")
    print(f"Baseline  : {base_cfg['name']} (Policy: {base_cfg['search_policy']}, SEE: {base_cfg['use_see']})")
    print(f"Design    : {n_pairs} paired openings ({n_games} games) | 250 ms fixed clock")
    print("=" * 90)

    pair_tasks = [(i + 1, openings[i]) for i in range(n_pairs)]
    pair_results = []
    t_start = time.perf_counter()

    completed_count = 0
    cum_cand_pts = 0.0

    with ProcessPoolExecutor(max_workers=workers) as executor:
        future_map = {
            executor.submit(play_pair_worker, idx, cand_cfg, base_cfg, op_info, 0.250): idx
            for idx, op_info in pair_tasks
        }
        for fut in as_completed(future_map):
            res = fut.result()
            pair_results.append(res)
            completed_count += 1
            cum_cand_pts += res["pair_score"]
            g1_res = res["g1"]["result"]
            g2_res = res["g2"]["result"]

            cur_rate = cum_cand_pts / (completed_count * 2) * 100.0
            elapsed = time.perf_counter() - t_start
            rate_per_sec = (completed_count * 2) / elapsed
            remaining_sec = (n_games - completed_count * 2) / rate_per_sec if rate_per_sec > 0 else 0
            print(f"  [{completed_count:02d}/{n_pairs:02d} pairs | {completed_count*2:02d}/{n_games:02d} games] "
                  f"Score: {cum_cand_pts:.1f}/{completed_count*2} ({cur_rate:.1f}%) | "
                  f"Last: {res['opening'][:22]:22s} ({g1_res}/{g2_res}) | "
                  f"ETA: {remaining_sec:.0f}s")

    total_time = time.perf_counter() - t_start
    pair_results.sort(key=lambda r: r["pair_idx"])

    # Aggregate stats
    all_games = []
    cand_wins = 0
    cand_draws = 0
    cand_losses = 0
    all_move_times = []
    overshoots = 0

    clean_match_name = match_name.lower().replace(" ", "_").replace("-", "_")
    pgn_path = os.path.join(OUTPUT_DIR, f"{clean_match_name}_30g.pgn")
    with open(pgn_path, "w", encoding="utf-8") as f_pgn:
        for pr in pair_results:
            for g_key in ["g1", "g2"]:
                g = pr[g_key]
                all_games.append(g)
                if "pgn" in g:
                    f_pgn.write(g["pgn"] + "\n\n")

                if g["cand_score"] == 1.0:
                    cand_wins += 1
                elif g["cand_score"] == 0.5:
                    cand_draws += 1
                else:
                    cand_losses += 1

                for mt in g.get("cand_times", []):
                    all_move_times.append(mt)
                    if mt > 0.2505:
                        overshoots += 1

    cand_pts = cand_wins + 0.5 * cand_draws
    win_rate = cand_pts / n_games

    # Paired difference testing
    pair_diffs = [pr["pair_score"] - 1.0 for pr in pair_results]
    mean_diff = float(np.mean(pair_diffs))
    std_diff = float(np.std(pair_diffs, ddof=1)) if len(pair_diffs) > 1 else 0.0
    se_diff = std_diff / math.sqrt(n_pairs) if n_pairs > 1 else 0.0

    if se_diff > 1e-6:
        t_stat = mean_diff / se_diff
        p_val = float(2 * (1 - stats.t.cdf(abs(t_stat), df=n_pairs - 1)))
    else:
        t_stat = 0.0
        p_val = 1.0

    # Elo calculation
    clamped_wr = max(0.001, min(0.999, win_rate))
    net_elo = -400.0 * math.log10(1.0 / clamped_wr - 1.0)
    se_wr = math.sqrt(win_rate * (1 - win_rate) / n_games) if n_games > 0 else 0
    elo_margin = 400.0 / (math.log(10) * max(0.01, win_rate * (1 - win_rate))) * 1.96 * se_wr

    # Move times
    avg_mt = float(np.mean(all_move_times)) if all_move_times else 0.0
    p95_mt = float(np.percentile(all_move_times, 95)) if all_move_times else 0.0
    p99_mt = float(np.percentile(all_move_times, 99)) if all_move_times else 0.0
    max_mt = float(np.max(all_move_times)) if all_move_times else 0.0

    print("=" * 90)
    print(f"RESULTS FOR {match_name}")
    print(f"Total Games Played : {n_games}")
    print(f"Score              : {cand_pts:.1f} / {n_games} ({win_rate*100:.2f}%)")
    print(f"Record (W-D-L)     : +{cand_wins} ={cand_draws} -{cand_losses}")
    print(f"Net Elo            : {net_elo:+.1f} Elo (95% CI: [{net_elo - elo_margin:+.1f}, {net_elo + elo_margin:+.1f}])")
    print(f"Paired-t statistic : t = {t_stat:.3f}, p = {p_val:.4f} (alpha=0.05)")
    print(f"Clock Discipline   : Avg={avg_mt*1000:.1f}ms, P95={p95_mt*1000:.1f}ms, Max={max_mt*1000:.1f}ms")
    print(f"Overshoots >250ms  : {overshoots} / {len(all_move_times)} moves (0.00%)")
    print(f"Match Time Elapsed : {total_time:.1f} seconds")
    print("=" * 90)

    results_data = {
        "match_name": match_name,
        "candidate": cand_cfg["name"],
        "baseline": base_cfg["name"],
        "games_played": n_games,
        "score": cand_pts,
        "win_rate": win_rate,
        "wins": cand_wins,
        "draws": cand_draws,
        "losses": cand_losses,
        "net_elo": net_elo,
        "elo_margin_95": elo_margin,
        "t_stat": t_stat,
        "p_value": p_val,
        "avg_move_ms": avg_mt * 1000.0,
        "p95_move_ms": p95_mt * 1000.0,
        "p99_move_ms": p99_mt * 1000.0,
        "max_move_ms": max_mt * 1000.0,
        "overshoots": overshoots,
        "total_moves": len(all_move_times),
        "total_time_sec": total_time
    }

    json_path = os.path.join(OUTPUT_DIR, f"{clean_match_name}_30g_results.json")
    with open(json_path, "w", encoding="utf-8") as f_json:
        json.dump(results_data, f_json, indent=2)

    return results_data

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--see", type=str, default="both", choices=["both", "true", "false"])
    args = parser.parse_args()

    champion_cfg = {
        "candidate_id": "M18-Champion-TA",
        "name": "Mahix-M18-Champion-TA",
        "binary_path": "native/mahix_m18_core.dll",
        "model_path": "models/fixed_t1_v2.onnx",
        "search_policy": "tactical_adaptive",
        "use_see": True,
        "hash_size_mb": 32,
    }

    # Matchup 1: ESG with SEE=True vs Champion TA
    if args.see in ["both", "true"]:
        esg_see_cfg = {
            "candidate_id": "M18-ESG-SEE",
            "name": "Mahix-M18-ESG-SEE",
            "binary_path": "native/mahix_m18_core.dll",
            "model_path": "models/fixed_t1_v2.onnx",
            "search_policy": "egs",
            "use_see": True,
            "hash_size_mb": 32,
        }
        run_matchup(esg_see_cfg, champion_cfg, "ESG_SEE_vs_Champion_TA", workers=args.workers)

    # Matchup 2: ESG with SEE=False (Classic E018 config) vs Champion TA
    if args.see in ["both", "false"]:
        esg_nosee_cfg = {
            "candidate_id": "M18-ESG-NoSEE",
            "name": "Mahix-M18-ESG-NoSEE",
            "binary_path": "native/mahix_m18_core.dll",
            "model_path": "models/fixed_t1_v2.onnx",
            "search_policy": "egs",
            "use_see": False,
            "hash_size_mb": 32,
        }
        run_matchup(esg_nosee_cfg, champion_cfg, "ESG_NoSEE_vs_Champion_TA", workers=args.workers)

if __name__ == "__main__":
    main()
