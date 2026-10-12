#!/usr/bin/env python3
"""
experiments/M22_championship_quad_and_sf200/run_quad_tournament.py
Championship Quad Tournament (204 Games):
Competitors:
1. TA-V4 (Policy: tactical_adaptive, SEE: True, Model: fixed_t1_v4.onnx)
2. TA-V4-T2 (Policy: tactical_adaptive, SEE: True, Model: fixed_t2_v4.onnx)
3. EGS-SEE-V4-T2 (Policy: egs, SEE: True, Model: fixed_t2_v4.onnx)
4. EGS-NOSEE-V4-T2 (Policy: egs, SEE: False, Model: fixed_t2_v4.onnx)

Specifications:
- 6 Head-to-Head Pairings across 17 opening pairs (34 games per pairing = 204 games total)
- Balanced colors (Reversed colors per opening pair)
- 250 ms fixed move budget per engine
- Clock discipline audit (0 overshoots > 250 ms)
- Full crosstable, leaderboard standings, Net Elo calculations, PGN archive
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

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from experiments.E018_release_candidate_certification.certification_openings import CERTIFICATION_OPENINGS_50
from experiments.M14_tactical_search.run_tactical_tournament import play_pair_worker

OUTPUT_DIR = os.path.join(PROJECT_ROOT, "experiments", "M22_championship_quad_and_sf200")
os.makedirs(OUTPUT_DIR, exist_ok=True)

CANDIDATES = {
    "TA-V4": {
        "candidate_id": "TA-V4",
        "name": "Mahix-TA-V4",
        "model_path": "models/fixed_t1_v4.onnx",
        "binary_path": "native/mahix_m18_core.dll",
        "search_policy": "tactical_adaptive",
        "use_see": True,
        "hash_size_mb": 32,
    },
    "TA-V4-T2": {
        "candidate_id": "TA-V4-T2",
        "name": "Mahix-TA-V4-T2",
        "model_path": "models/fixed_t2_v4.onnx",
        "binary_path": "native/mahix_m18_core.dll",
        "search_policy": "tactical_adaptive",
        "use_see": True,
        "hash_size_mb": 32,
    },
    "EGS-SEE-V4-T2": {
        "candidate_id": "EGS-SEE-V4-T2",
        "name": "Mahix-EGS-SEE-V4-T2",
        "model_path": "models/fixed_t2_v4.onnx",
        "binary_path": "native/mahix_m18_core.dll",
        "search_policy": "egs",
        "use_see": True,
        "hash_size_mb": 32,
    },
    "EGS-NOSEE-V4-T2": {
        "candidate_id": "EGS-NOSEE-V4-T2",
        "name": "Mahix-EGS-NOSEE-V4-T2",
        "model_path": "models/fixed_t2_v4.onnx",
        "binary_path": "native/mahix_m18_core.dll",
        "search_policy": "egs",
        "use_see": False,
        "hash_size_mb": 32,
    },
}

MATCHUPS = [
    ("TA-V4", "TA-V4-T2"),
    ("TA-V4", "EGS-SEE-V4-T2"),
    ("TA-V4", "EGS-NOSEE-V4-T2"),
    ("TA-V4-T2", "EGS-SEE-V4-T2"),
    ("TA-V4-T2", "EGS-NOSEE-V4-T2"),
    ("EGS-SEE-V4-T2", "EGS-NOSEE-V4-T2"),
]

def run_quad_tournament(n_pairs_per_matchup: int = 17, workers: int = 6):
    total_matchups = len(MATCHUPS)
    total_pairs = total_matchups * n_pairs_per_matchup
    total_games = total_pairs * 2

    print("=" * 95)
    print("MAHIX MILESTONE 22: 4-WAY CHAMPIONSHIP QUAD TOURNAMENT")
    print(f"Competitors : {', '.join(CANDIDATES.keys())}")
    print(f"Design      : 6 Matchups x {n_pairs_per_matchup} opening pairs = {total_pairs} pairs ({total_games} games)")
    print(f"Clock       : 250 ms fixed move budget per engine | Workers: {workers}")
    print("=" * 95)

    openings = CERTIFICATION_OPENINGS_50[:n_pairs_per_matchup]

    # Build task list: (task_id, c1_key, c2_key, pair_idx, opening_info)
    tasks = []
    task_id = 1
    for c1_key, c2_key in MATCHUPS:
        for p_idx in range(n_pairs_per_matchup):
            tasks.append((task_id, c1_key, c2_key, p_idx + 1, openings[p_idx]))
            task_id += 1

    t_start = time.perf_counter()
    completed_pairs = 0
    results_by_matchup: Dict[Tuple[str, str], List[Dict[str, Any]]] = {m: [] for m in MATCHUPS}
    all_game_pgns = []
    all_move_times = []

    with ProcessPoolExecutor(max_workers=workers) as executor:
        future_map = {
            executor.submit(
                play_pair_worker,
                t[0],
                CANDIDATES[t[1]],
                CANDIDATES[t[2]],
                t[4],
                0.250
            ): (t[1], t[2], t[3])
            for t in tasks
        }

        for fut in as_completed(future_map):
            c1_key, c2_key, p_idx = future_map[fut]
            res = fut.result()
            results_by_matchup[(c1_key, c2_key)].append(res)
            completed_pairs += 1

            all_game_pgns.append(res["g1"]["pgn"])
            all_game_pgns.append(res["g2"]["pgn"])
            all_move_times.extend(res["g1"]["cand_times"])
            all_move_times.extend(res["g1"]["base_times"])
            all_move_times.extend(res["g2"]["cand_times"])
            all_move_times.extend(res["g2"]["base_times"])

            elapsed = time.perf_counter() - t_start
            rate = (completed_pairs * 2) / elapsed if elapsed > 0 else 0
            eta = (total_games - completed_pairs * 2) / rate if rate > 0 else 0

            g1_r = res["g1"]["result"]
            g2_r = res["g2"]["result"]
            print(f"  [{completed_pairs:03d}/{total_pairs:03d} pairs | {completed_pairs*2:03d}/{total_games:03d} games] "
                  f"{c1_key:15s} vs {c2_key:15s} | Score: {res['pair_score']:.1f}/2 ({g1_r}/{g2_r}) | "
                  f"ETA: {eta:.0f}s ({eta/60:.1f}m)", flush=True)

            # Atomic live progress export
            live_progress = {
                "completed_pairs": completed_pairs,
                "total_pairs": total_pairs,
                "completed_games": completed_pairs * 2,
                "total_games": total_games,
                "pct_complete": round((completed_pairs * 2) / total_games * 100.0, 1),
                "last_matchup": f"{c1_key} vs {c2_key}",
                "last_opening": res["opening"],
                "last_results": f"{g1_r} / {g2_r}",
                "elapsed_seconds": round(elapsed, 1),
                "eta_seconds": round(eta, 1),
            }
            try:
                progress_file = os.path.join(OUTPUT_DIR, "live_quad_progress.json")
                with open(progress_file + ".tmp", "w", encoding="utf-8") as pf:
                    json.dump(live_progress, pf, indent=2)
                os.replace(progress_file + ".tmp", progress_file)
            except Exception:
                pass

    elapsed_total = time.perf_counter() - t_start

    # Compute Standings and Crosstable
    scores = {k: 0.0 for k in CANDIDATES}
    wins = {k: 0 for k in CANDIDATES}
    draws = {k: 0 for k in CANDIDATES}
    losses = {k: 0 for k in CANDIDATES}
    games_played = {k: 0 for k in CANDIDATES}
    head_to_head = {k1: {k2: 0.0 for k2 in CANDIDATES} for k1 in CANDIDATES}

    for (c1_key, c2_key), pair_list in results_by_matchup.items():
        for p in pair_list:
            # Game 1: C1 White, C2 Black
            g1_cand_pts = p["g1"]["cand_score"]  # C1 score
            g2_cand_pts = p["g2"]["cand_score"]  # C1 score (as Black)

            # C1 stats
            scores[c1_key] += g1_cand_pts + g2_cand_pts
            head_to_head[c1_key][c2_key] += g1_cand_pts + g2_cand_pts
            head_to_head[c2_key][c1_key] += (2.0 - (g1_cand_pts + g2_cand_pts))

            games_played[c1_key] += 2
            games_played[c2_key] += 2

            for pts in [g1_cand_pts, g2_cand_pts]:
                if pts == 1.0:
                    wins[c1_key] += 1
                    losses[c2_key] += 1
                elif pts == 0.5:
                    draws[c1_key] += 1
                    draws[c2_key] += 1
                else:
                    losses[c1_key] += 1
                    wins[c2_key] += 1

            scores[c2_key] += (2.0 - (g1_cand_pts + g2_cand_pts))

    # Clock statistics
    overshoots = sum(1 for t in all_move_times if t > 0.2505)
    peak_ms = float(np.max(all_move_times)) * 1000.0 if all_move_times else 0.0
    mean_ms = float(np.mean(all_move_times)) * 1000.0 if all_move_times else 0.0
    p50_ms = float(np.median(all_move_times)) * 1000.0 if all_move_times else 0.0
    p95_ms = float(np.percentile(all_move_times, 95)) * 1000.0 if all_move_times else 0.0

    # Standings table
    standings = []
    for k in CANDIDATES:
        n_g = games_played[k]
        sc = scores[k]
        pct = sc / n_g * 100.0 if n_g > 0 else 0.0
        p_clamped = max(1e-4, min(1.0 - 1e-4, sc / n_g))
        elo_delta = -400.0 * math.log10(1.0 / p_clamped - 1.0)
        standings.append({
            "candidate_id": k,
            "name": CANDIDATES[k]["name"],
            "points": sc,
            "games": n_g,
            "pct": pct,
            "wins": wins[k],
            "draws": draws[k],
            "losses": losses[k],
            "elo_delta": elo_delta,
        })

    standings.sort(key=lambda s: (s["points"], s["wins"]), reverse=True)
    champion = standings[0]

    # Export PGN
    pgn_path = os.path.join(OUTPUT_DIR, f"m22_quad_championship_{total_games}g.pgn")
    with open(pgn_path, "w", encoding="utf-8") as f:
        for pgn_text in all_game_pgns:
            f.write(pgn_text + "\n\n")

    summary = {
        "tournament": f"M22 4-Way Championship Quad ({total_games} Games)",
        "total_games": total_games,
        "n_pairs_per_matchup": n_pairs_per_matchup,
        "elapsed_seconds": elapsed_total,
        "champion": champion,
        "standings": standings,
        "head_to_head": head_to_head,
        "timing": {
            "total_moves": len(all_move_times),
            "overshoots_gt_250ms": overshoots,
            "peak_ms": peak_ms,
            "mean_ms": mean_ms,
            "p50_ms": p50_ms,
            "p95_ms": p95_ms,
        },
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    json_path = os.path.join(OUTPUT_DIR, f"m22_quad_championship_{total_games}g_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 95)
    print(f"FINAL 4-WAY QUAD CHAMPIONSHIP STANDINGS ({total_games} GAMES)")
    print(f"{'Rank':<5} {'Engine':<24} {'Score':<14} {'Pct':<8} {'W-D-L':<14} {'Net Elo':<10}")
    print("-" * 95)
    for idx, s in enumerate(standings, 1):
        flag = " [CHAMPION]" if idx == 1 else ""
        wdl = f"+{s['wins']} ={s['draws']} -{s['losses']}"
        sc_str = f"{s['points']:.1f} / {s['games']}"
        print(f"{idx:<5} {s['candidate_id']:<24} {sc_str:<14} {s['pct']:.1f}%   {wdl:<14} {s['elo_delta']:+6.1f} Elo{flag}")
    print("-" * 95)

    print("\nHEAD-TO-HEAD MATRIX (Row vs Column):")
    header = f"{'Engine':<20}" + "".join(f"{k:>15}" for k in CANDIDATES)
    print(header)
    for r_k in CANDIDATES:
        row_str = f"{r_k:<20}"
        for c_k in CANDIDATES:
            if r_k == c_k:
                row_str += f"{'--':>15}"
            else:
                row_str += f"{head_to_head[r_k][c_k]:>15.1f}"
        print(row_str)

    print(f"\nClock Audit: Overshoots > 250ms = {overshoots} (Peak = {peak_ms:.1f}ms, p50 = {p50_ms:.1f}ms, p95 = {p95_ms:.1f}ms)")
    print(f"Total Moves: {len(all_move_times)} | Execution Time: {elapsed_total:.1f}s ({elapsed_total/60:.2f} min)")
    print(f"Artifacts  : PGN  -> {pgn_path}")
    print(f"             JSON -> {json_path}")
    print("=" * 95)

    return summary

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs-per-matchup", type=int, default=17)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    run_quad_tournament(n_pairs_per_matchup=args.pairs_per_matchup, workers=args.workers)
