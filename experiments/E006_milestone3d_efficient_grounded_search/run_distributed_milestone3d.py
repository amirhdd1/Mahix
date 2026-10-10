"""Milestone 3D Distributed Tournament Runner.

Connects with evaluation/distributed_match.py so games are computed
in parallel across local CPU cores AND remote machines on the network
(e.g. secondary laptop at 192.168.50.2 via Ethernet).

Automatically checks milestone3d_results.json and resumes from completed matchups.
"""

import os
import sys
import json
import time
import random
import numpy as np
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from evaluation.distributed_match import DistributedMatchRunner
from evaluation.parallel_match import EXPANDED_TEST_SUITE


def run_distributed_tournament(
    exp_dir: str = "experiments/E006_milestone3d_efficient_grounded_search",
    dlr_model_path: str = "experiments/E002_dlr_and_evolutionary/dlr_model.pt",
    baseline_model_path: str = "experiments/E001_baseline_vs_adversarial/model_b_adversarial.pt",
    port: int = 8000,
):
    print("=" * 80)
    print("PROJECT EVILTWIN (MAHIX) — DISTRIBUTED FRONTIER TOURNAMENT")
    print("Multi-Node Network Workload Sharing (Primary 192.168.50.1 + Remote 192.168.50.2)")
    print("=" * 80)

    results_path = os.path.join(exp_dir, "milestone3d_results.json")
    if os.path.exists(results_path):
        with open(results_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
    else:
        payload = {
            "experiment_id": "E006_milestone3d_efficient_grounded_search",
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }

    tournament_results = payload.get("frontier_tournament", {})
    total_games_played = payload.get("total_games_played", 0)

    frontier_matchups = [
        ("Fixed T1", f"t1:{dlr_model_path}"),
        ("Fixed T4", f"t4:{dlr_model_path}"),
        ("Tactical-Only Adaptive", f"tactical_adaptive:{dlr_model_path}"),
        ("Conventional Baseline", baseline_model_path),
    ]

    budgets = [
        (50, 44),
        (150, 50),
        (300, 44),
    ]

    for opp_name, opp_spec in frontier_matchups:
        if opp_name not in tournament_results:
            tournament_results[opp_name] = {}

        print(f"\n>>> FRONTIER MATCHUP: Efficient Grounded Search (EGS Full) vs {opp_name} <<<")

        for node_budget, num_games in budgets:
            bkey = f"budget_{node_budget}"
            if bkey in tournament_results[opp_name]:
                saved = tournament_results[opp_name][bkey]
                print(
                    f"  [Budget: {node_budget} nodes/move] ALREADY COMPLETED: "
                    f"EGS {saved['egs_wins']}W - {saved['opp_wins']}L - {saved['draws']}D "
                    f"({saved['games']} games) | Elo: {saved['egs_elo']:+.1f}"
                )
                continue

            print(f"\n  [Budget: {node_budget} nodes/move | {num_games} games] Launching distributed match runner...")
            runner = DistributedMatchRunner(
                model_path_a=opp_spec,
                model_path_b=f"egs_full:{dlr_model_path}",
                fixed_nodes=node_budget,
                max_moves=70,
                test_positions=EXPANDED_TEST_SUITE,
                port=port,
            )
            stats = runner.run_match(num_games=num_games, test_positions=EXPANDED_TEST_SUITE)
            total_games_played += stats.total_games

            tournament_results[opp_name][bkey] = {
                "nodes_per_move": node_budget,
                "games": stats.total_games,
                "opp_wins": stats.wins_a,
                "egs_wins": stats.wins_b,
                "draws": stats.draws,
                "egs_elo": stats.elo_diff_b_vs_a,
                "ci_95": stats.elo_ci_95,
            }

            print(
                f"  --> Result ({node_budget} nodes): EGS Full {stats.wins_b}W - {stats.wins_a}L - {stats.draws}D "
                f"({stats.score_b:.1f}/{stats.total_games}) | Elo Advantage: {stats.elo_diff_b_vs_a:+.1f} ± {stats.elo_ci_95:.1f}"
            )
            payload["frontier_tournament"] = tournament_results
            payload["total_games_played"] = total_games_played
            with open(results_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)

    print(f"\n[Distributed Tournament Complete] Successfully recorded {total_games_played} games!")
    print(f"Results saved to: {results_path}")
    return payload


if __name__ == "__main__":
    run_distributed_tournament()
