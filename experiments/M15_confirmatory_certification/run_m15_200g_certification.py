#!/usr/bin/env python3
"""
experiments/M15_confirmatory_certification/run_m15_200g_certification.py
Executes the full 200-game confirmatory certification tournament between:
- Candidate: Mahix-M15-Ordering (Counter-Move History + Conservative Staged SEE)
- Baseline: Mahix-TA-V2 (Reigning Frozen Champion)

Specifications:
- 100 opening pairs (200 games total), balanced colors (Game 1: Cand White, Game 2: Cand Black)
- 50 CERTIFICATION_OPENINGS + 50 FRESH_OPENINGS (100% disjoint, 0 book leakage)
- 250 ms fixed wall-clock budget per move
- Full clock discipline audit (0 overshoots > 250 ms)
- Paired-t statistics, Net Elo, 95% Confidence Interval, p-value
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
import chess.pgn
import numpy as np
from scipy import stats

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from experiments.E018_release_candidate_certification.certification_openings import CERTIFICATION_OPENINGS_50
from experiments.E017_egs_ta_native_revival.fresh_openings import FRESH_OPENINGS_50
from experiments.M14_tactical_search.run_tactical_tournament import play_pair_worker, analyze_tournament_results

OUTPUT_DIR = os.path.join(PROJECT_ROOT, "experiments", "M15_confirmatory_certification")
os.makedirs(OUTPUT_DIR, exist_ok=True)

def run_200g_certification(workers: int = 6):
    cand_cfg = {
        "candidate_id": "M15-Ord",
        "name": "Mahix-M15-Ordering",
        "binary_path": "native/mahix_m15_core.dll",
        "model_path": "models/fixed_t1_v2.onnx",
        "search_policy": "tactical_adaptive",
        "use_see": True,
        "hash_size_mb": 32,
        "ablation_config": {
            "counter_moves": True,
            "see_stage_mode": 1
        }
    }
    
    base_cfg = {
        "candidate_id": "TA-V2",
        "name": "Mahix-TA-V2",
        "binary_path": "native/mahix_core.dll",
        "model_path": "models/fixed_t1_v2.onnx",
        "search_policy": "tactical_adaptive",
        "use_see": True,
        "hash_size_mb": 32
    }

    all_openings = list(CERTIFICATION_OPENINGS_50) + list(FRESH_OPENINGS_50)
    n_pairs = len(all_openings)  # Exactly 100 pairs = 200 games
    n_games = n_pairs * 2

    print("=" * 90)
    print("MAHIX MILESTONE 15 CONFIRMATORY CERTIFICATION TOURNAMENT (200 GAMES)")
    print(f"Candidate : {cand_cfg['name']} ({cand_cfg['binary_path']})")
    print(f"Baseline  : {base_cfg['name']} ({base_cfg['binary_path']})")
    print(f"Design    : {n_pairs} paired openings ({n_games} games) | Reversed colors per pair")
    print(f"Clock     : 250 ms fixed move budget | Workers: {workers}")
    print("=" * 90)

    pair_tasks = [(i + 1, all_openings[i]) for i in range(n_pairs)]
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
            idx = res["pair_idx"]
            g1_res = res["g1"]["result"]
            g2_res = res["g2"]["result"]
            pts = res["pair_score"]

            # Progress logging every 5 pairs or decisive sweeps
            if completed_count % 5 == 0 or completed_count == n_pairs:
                cur_rate = cum_cand_pts / (completed_count * 2) * 100.0
                elapsed = time.perf_counter() - t_start
                rate_per_sec = (completed_count * 2) / elapsed
                remaining_sec = (n_games - completed_count * 2) / rate_per_sec if rate_per_sec > 0 else 0
                print(f"  [{completed_count:03d}/{n_pairs:03d} pairs | {completed_count*2:03d}/{n_games:03d} games] "
                      f"Score: {cum_cand_pts:.1f}/{completed_count*2} ({cur_rate:.1f}%) | "
                      f"Last: {res['opening'][:22]:22s} ({g1_res}/{g2_res}) | "
                      f"ETA: {remaining_sec:.0f}s")

    pair_results.sort(key=lambda x: x["pair_idx"])
    elapsed_total = time.perf_counter() - t_start

    # Statistical Analysis
    summary = analyze_tournament_results(pair_results, cand_cfg["name"], base_cfg["name"])
    summary["elapsed_seconds"] = elapsed_total
    summary["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")

    # Export PGN
    pgn_path = os.path.join(OUTPUT_DIR, "m15_vs_tav2_200g.pgn")
    with open(pgn_path, "w", encoding="utf-8") as f:
        for p in pair_results:
            f.write(p["g1"]["pgn"] + "\n\n")
            f.write(p["g2"]["pgn"] + "\n\n")

    # Export JSON
    json_path = os.path.join(OUTPUT_DIR, "m15_vs_tav2_200g_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 90)
    print("FINAL 200-GAME CERTIFICATION RESULTS:")
    print(f"  Candidate Score : {summary['cand_score']:.1f} / {summary['n_games']} ({summary['score_pct']:.2f}%)")
    print(f"  Match Record    : +{summary['wins']} Wins, ={summary['draws']} Draws, -{summary['losses']} Losses")
    print(f"  Net Elo Delta   : {summary['net_elo']:+.1f} Elo")
    print(f"  95% Conf Int    : [{summary['elo_95_ci'][0]:+.1f}, {summary['elo_95_ci'][1]:+.1f}]")
    print(f"  Paired-t Stat   : t = {summary['t_stat']:.3f}, p = {summary['p_value']:.4f} (df={summary['df']})")
    print(f"  Clock Audit     : Overshoots > 250ms = {summary['timing']['overshoots_gt_250ms']} "
          f"(Peak = {summary['timing']['peak_ms']:.1f}ms, p50 = {summary['timing']['p50_ms']:.1f}ms, p95 = {summary['timing']['p95_ms']:.1f}ms)")
    print(f"  Total Moves     : {summary['timing']['total_moves']} moves played")
    print(f"  Execution Time  : {elapsed_total:.1f}s ({elapsed_total/60:.2f} min)")
    print(f"  Artifacts       : PGN -> {pgn_path}")
    print(f"                    JSON -> {json_path}")
    print("=" * 90)

    return summary

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    run_200g_certification(args.workers)
