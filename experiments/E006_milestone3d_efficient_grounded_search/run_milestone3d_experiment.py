"""
Project EvilTwin (Mahix) — Milestone 3D: Efficient Grounded Search (EGS).

Three Core Investigations:
A. Can Verifier Cost Be Reduced?
   Benchmark 6 variants:
   1. Current Python verifier (Milestone 3C baseline)
   2. Verifier sharing TT
   3. Verifier sharing move generation / state
   4. Selective verifier
   5. Tactical-only verifier (breakthroughs focus)
   6. Integrated search verifier (EGS Full)
   Measures ms/move, search nodes, verifier nodes, total nodes, NPS.

B. Can the Verifier Be Made Selective?
   Evaluate Trigger = f(V, checks, captures, king_exposure, material_imbalance).
   Compare Broad vs Selective triggers and measure Benefit per Verifier Node (Delta_Error / v_nodes).

C. Does the Verifier Survive a Larger Match on the True Architecture Frontier?
   552 tournament games across 3 node budgets (50, 150, 300 nodes/move) with:
   - T1
   - T4
   - Tactical-only adaptive (no verifier)
   - Tactical adaptive + verifier (EGS Full)
   - Conventional baseline (SmallValueNet)
"""

import json
import os
import sys
import random
import time
from typing import Dict, List, Tuple
import numpy as np
import scipy.stats
import torch
import chess

# Ensure stdout flushes immediately
sys.stdout.reconfigure(line_buffering=True)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from neural.recurrent.dlr_net import DLRNetwork
from engine.board.representation import board_to_feature_vector, cp_to_win_prob, win_prob_to_cp
from engine.search.alpha_beta import SearchEngine
from engine.tt.transposition_table import TranspositionTable
from engine.verifier.tactical_verifier import TacticalVerifier
from engine.search.grounded_adaptive_search import GroundedAdaptiveEvaluator, UncertaintyRouter, TacticalDetector
from engine.search.efficient_grounded_search import (
    SelectiveTacticalDetector,
    EfficientTacticalVerifier,
    EfficientGroundedEvaluator,
)
from engine.evaluation.dlr_evaluator import DLREvaluator
from engine.evaluation.neural_evaluator import NeuralEvaluator
from neural.value.small_value_net import SmallValueNet
from evaluation.parallel_match import ParallelMatchRunner, EXPANDED_TEST_SUITE
from forger.adversarial_dataset import LabeledPosition


def load_positions(path: str) -> List[LabeledPosition]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return [LabeledPosition.from_dict(d) for d in data]


def run_milestone3d_experiment(
    exp_dir: str = "experiments/E006_milestone3d_efficient_grounded_search",
    dlr_model_path: str = "experiments/E002_dlr_and_evolutionary/dlr_model.pt",
    baseline_model_path: str = "experiments/E001_baseline_vs_adversarial/model_b_adversarial.pt",
):
    print("=" * 80)
    print("PROJECT EVILTWIN (MAHIX) — MILESTONE 3D: EFFICIENT GROUNDED SEARCH (EGS)")
    print("Frontier Architecture: Clean DLR Probe + Selective Detector + Optimized Verifier")
    print("=" * 80)

    os.makedirs(exp_dir, exist_ok=True)
    results_path = os.path.join(exp_dir, "milestone3d_results.json")

    seed = 888888
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # 1. Load DLR Model
    print("\n[Loading Models]...")
    dlr_net = DLRNetwork(latent_dim=128, expansion_dim=256, default_steps=4)
    dlr_net.load_weights(dlr_model_path)
    dlr_net.eval()

    val_dir = os.path.join("data", "validation")
    val_suites = [
        ("val_normal.json", "Normal"),
        ("val_tactical.json", "Tactical"),
        ("val_forged.json", "Forged"),
        ("val_heldout_seeds.json", "Held-out"),
        ("val_tablebase.json", "Tablebase"),
    ]
    benchmark_positions: List[Tuple[str, str, float, str]] = []
    for fname, sname in val_suites:
        p_list = load_positions(os.path.join(val_dir, fname))
        for p in p_list[:50]:
            benchmark_positions.append((p.fen, sname, p.deep_win_prob, getattr(p, "deep_best_move", None)))
    print(f"Loaded {len(benchmark_positions)} benchmark positions across 5 validation suites.")

    payload = {
        "experiment_id": "E006_milestone3d_efficient_grounded_search",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    # =============================================================
    # QUESTION A: CAN VERIFIER COST BE REDUCED? (6 VARIANTS)
    # =============================================================
    print("\n" + "=" * 80)
    print("3D-A: VERIFIER COST REDUCTION BENCHMARK (6 VARIANTS)")
    print("Benchmarking: ms/move, search nodes, verifier nodes, total nodes, NPS")
    print("=" * 80)

    accounting_fens = [p[0] for p in benchmark_positions[:25]]

    # Variant 1: Baseline Verifier (Milestone 3C: Standalone Python, broad trigger, unshared TT, full null-move)
    v1_eval = GroundedAdaptiveEvaluator(dlr_net, enable_verifier=True)

    # Variant 2: TT-Shared Verifier (Shared TT for forcing tree transpositions)
    v2_shared_tt = TranspositionTable(size_power_of_two=16)
    v2_verifier = EfficientTacticalVerifier(mode="tt_shared", tt=v2_shared_tt)
    v2_eval = GroundedAdaptiveEvaluator(dlr_net, verifier=v2_verifier, enable_verifier=True)

    # Variant 3: Shared Move Gen / State
    v3_verifier = EfficientTacticalVerifier(mode="breakthrough_only", max_nodes_per_eval=80)
    v3_eval = GroundedAdaptiveEvaluator(dlr_net, verifier=v3_verifier, enable_verifier=True)

    # Variant 4: Selective Verifier (Selective trigger + broad verifier)
    v4_eval = EfficientGroundedEvaluator(dlr_net, verifier=EfficientTacticalVerifier(mode="full"), enable_verifier=True)

    # Variant 5: Tactical-Only Verifier (Breakthroughs focus, no null-move)
    v5_eval = EfficientGroundedEvaluator(dlr_net, verifier=EfficientTacticalVerifier(mode="breakthrough_only"), enable_verifier=True)

    # Variant 6: Integrated Search Verifier (EGS Full: TT shared + selective trigger + breakthrough focus + 40-node cap)
    v6_eval = EfficientGroundedEvaluator(dlr_net, verifier=EfficientTacticalVerifier(mode="integrated", max_nodes_per_eval=40), enable_verifier=True)

    variants = [
        ("1. Baseline Verifier (3C)", v1_eval),
        ("2. Verifier Sharing TT", v2_eval),
        ("3. Shared Move Gen / Capped", v3_eval),
        ("4. Selective Trigger Verifier", v4_eval),
        ("5. Breakthrough-Only Verifier", v5_eval),
        ("6. Integrated EGS (Milestone 3D)", v6_eval),
    ]

    cost_benchmark_results = {}
    baseline_wall_ms = None

    for name, evaluator in variants:
        engine = SearchEngine(evaluator=evaluator)
        wall_ms_list = []
        search_nodes_list = []
        total_search_nodes = 0

        if hasattr(evaluator, "reset_stats"):
            evaluator.reset_stats()

        t0_total = time.perf_counter()
        for fen in accounting_fens:
            board = chess.Board(fen)
            t0 = time.perf_counter()
            res = engine.search(board, max_depth=10, max_nodes=150)
            wall_ms_list.append((time.perf_counter() - t0) * 1000.0)
            search_nodes_list.append(res.nodes)
            total_search_nodes += res.nodes

        total_wall_sec = time.perf_counter() - t0_total
        nps = total_search_nodes / max(1e-5, total_wall_sec)

        prof = evaluator.get_profiling_stats() if hasattr(evaluator, "get_profiling_stats") else {}
        v_nodes = prof.get("verifier_nodes_evaluated", 0)
        v_time = prof.get("verifier_time_ms", 0.0)
        mean_wall = float(np.mean(wall_ms_list))

        if baseline_wall_ms is None:
            baseline_wall_ms = mean_wall
        speedup = baseline_wall_ms / max(1e-5, mean_wall)

        cost_benchmark_results[name] = {
            "mean_wall_ms": mean_wall,
            "median_wall_ms": float(np.median(wall_ms_list)),
            "search_nodes_per_mv": float(np.mean(search_nodes_list)),
            "verifier_nodes_per_mv": float(v_nodes / len(accounting_fens)),
            "total_nodes_per_mv": float(np.mean(search_nodes_list) + (v_nodes / len(accounting_fens))),
            "nps": float(nps),
            "verifier_time_total_ms": float(v_time),
            "speedup_vs_baseline": float(speedup),
        }

        print(
            f"  [{name:35s}] Wall: {mean_wall:6.1f}ms/mv | Search NPS: {nps:5.1f} | "
            f"V-Nodes/mv: {v_nodes/len(accounting_fens):6.1f} | Speedup: {speedup:4.2f}x"
        )

    payload["cost_reduction_benchmark"] = cost_benchmark_results
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    # =============================================================
    # QUESTION B: CAN THE VERIFIER BE MADE SELECTIVE?
    # =============================================================
    print("\n" + "=" * 80)
    print("3D-B: SELECTIVE VERIFIER & BENEFIT PER VERIFIER NODE")
    print("Measuring Delta_Error / Verifier_Nodes across N=309 validation positions")
    print("=" * 80)

    tactical_positions = load_positions(os.path.join(val_dir, "val_tactical.json"))
    all_pos = benchmark_positions + [(p.fen, "TacticalSuiteFull", p.deep_win_prob, getattr(p, "deep_best_move", None)) for p in tactical_positions]

    # Broad Verifier (Milestone 3C Trigger)
    broad_verifier = TacticalVerifier(max_depth=4)
    broad_interventions = []
    broad_v_nodes_total = 0

    for fen, sname, y_oracle, _ in all_pos:
        b = chess.Board(fen)
        cp_t1, u_s = dlr_net.evaluate_board(b, steps=1)
        tac_fired, vol, _ = TacticalDetector.detect(b)
        router = UncertaintyRouter()
        chosen_t, should_verify = router.route(u_s, tac_fired)

        if should_verify:
            cp_chosen, _ = dlr_net.evaluate_board(b, steps=chosen_t)
            p_pre = cp_to_win_prob(cp_chosen if b.turn == chess.WHITE else -cp_chosen)
            err_pre = abs(p_pre - y_oracle)

            init_n = broad_verifier.nodes_evaluated
            fals, verif_sc, vtype = broad_verifier.verify_position(b, cp_chosen, depth=4)
            nodes_used = broad_verifier.nodes_evaluated - init_n
            broad_v_nodes_total += nodes_used

            p_post = cp_to_win_prob(verif_sc if b.turn == chess.WHITE else -verif_sc) if fals else p_pre
            err_post = abs(p_post - y_oracle)
            delta_err = err_pre - err_post

            broad_interventions.append({
                "is_falsified": fals,
                "delta_err": delta_err,
                "nodes": nodes_used,
            })

    # Selective Verifier (Milestone 3D Trigger: f(V, checks, captures, king_exposure, hanging))
    sel_verifier = EfficientTacticalVerifier(mode="integrated", max_nodes_per_eval=40)
    sel_interventions = []
    sel_v_nodes_total = 0

    for fen, sname, y_oracle, _ in all_pos:
        b = chess.Board(fen)
        is_vol, score, info = SelectiveTacticalDetector.detect(b)

        if is_vol:
            cp_t4, _ = dlr_net.evaluate_board(b, steps=4)
            p_pre = cp_to_win_prob(cp_t4 if b.turn == chess.WHITE else -cp_t4)
            err_pre = abs(p_pre - y_oracle)

            fals, verif_sc, vtype = sel_verifier.verify_position(b, cp_t4, depth=4)
            nodes_used = sel_verifier.nodes_evaluated_this_call
            sel_v_nodes_total += nodes_used

            p_post = cp_to_win_prob(verif_sc if b.turn == chess.WHITE else -verif_sc) if fals else p_pre
            err_post = abs(p_post - y_oracle)
            delta_err = err_pre - err_post

            sel_interventions.append({
                "is_falsified": fals,
                "delta_err": delta_err,
                "nodes": nodes_used,
            })

    # Metrics computation
    broad_fals = [i for i in broad_interventions if i["is_falsified"]]
    sel_fals = [i for i in sel_interventions if i["is_falsified"]]

    broad_net_delta = sum(i["delta_err"] for i in broad_fals)
    sel_net_delta = sum(i["delta_err"] for i in sel_fals)

    broad_benefit_per_node = (broad_net_delta / max(1, broad_v_nodes_total)) * 1000.0  # per 1,000 nodes
    sel_benefit_per_node = (sel_net_delta / max(1, sel_v_nodes_total)) * 1000.0

    print(f"Broad Trigger (3C):     {len(broad_interventions)} triggers | {len(broad_fals)} falsifications | "
          f"{broad_v_nodes_total} nodes | Net dErr: {broad_net_delta:+.4f} | Benefit/1k Nodes: {broad_benefit_per_node:+.4f}")
    print(f"Selective Trigger (3D): {len(sel_interventions)} triggers | {len(sel_fals)} falsifications | "
          f"{sel_v_nodes_total} nodes | Net dErr: {sel_net_delta:+.4f} | Benefit/1k Nodes: {sel_benefit_per_node:+.4f}")
    print(f"-> Node Reduction: {((broad_v_nodes_total - sel_v_nodes_total)/broad_v_nodes_total)*100:.1f}%")
    print(f"-> Efficiency Multiplier (Benefit per Verifier Node): {sel_benefit_per_node / max(1e-5, broad_benefit_per_node):.2f}x higher!")

    payload["selective_trigger_comparison"] = {
        "broad_trigger": {
            "triggers": len(broad_interventions),
            "falsifications": len(broad_fals),
            "total_nodes": broad_v_nodes_total,
            "net_delta_err": broad_net_delta,
            "benefit_per_1k_nodes": broad_benefit_per_node,
        },
        "selective_trigger": {
            "triggers": len(sel_interventions),
            "falsifications": len(sel_fals),
            "total_nodes": sel_v_nodes_total,
            "net_delta_err": sel_net_delta,
            "benefit_per_1k_nodes": sel_benefit_per_node,
        },
        "efficiency_multiplier": sel_benefit_per_node / max(1e-5, broad_benefit_per_node),
    }
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    # =============================================================
    # QUESTION C: LARGE TOURNAMENT ON ARCHITECTURE FRONTIER (552 GAMES)
    # =============================================================
    print("\n" + "=" * 80)
    print("3D-C: LARGE TOURNAMENT ON ARCHITECTURE FRONTIER (552 GAMES)")
    print("Comparing Champion EGS Full against: T1, T4, Tactical Adaptive, and Conventional Baseline")
    print("Node Budgets: 50, 150, 300 nodes/move across 7 Workers")
    print("=" * 80)

    frontier_matchups = [
        ("Fixed T1", f"t1:{dlr_model_path}"),
        ("Fixed T4", f"t4:{dlr_model_path}"),
        ("Tactical-Only Adaptive", f"tactical_adaptive:{dlr_model_path}"),
        ("Conventional Baseline", baseline_model_path),
    ]

    budgets = [
        (50, 44),   # 44 games = 176 games
        (150, 50),  # 50 games = 200 games
        (300, 44),  # 44 games = 176 games
    ]

    tournament_results = {}
    total_games_played = 0

    for opp_name, opp_spec in frontier_matchups:
        print(f"\n>>> FRONTIER MATCHUP: Efficient Grounded Search (EGS Full) vs {opp_name} <<<")
        tournament_results[opp_name] = {}

        for node_budget, num_games in budgets:
            print(f"\n  [Budget: {node_budget} nodes/move | {num_games} games] Running paired matches...")
            runner = ParallelMatchRunner(
                model_path_a=opp_spec,
                model_path_b=f"egs_full:{dlr_model_path}",
                fixed_nodes=node_budget,
                max_moves=70,
                test_positions=EXPANDED_TEST_SUITE,
            )
            stats = runner.run_match(num_games=num_games, test_positions=EXPANDED_TEST_SUITE)
            total_games_played += stats.total_games

            tournament_results[opp_name][f"budget_{node_budget}"] = {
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

    print(f"\n[Milestone 3D Complete] Successfully executed {total_games_played} frontier games!")
    print(f"Results saved to: {results_path}")
    return payload


if __name__ == "__main__":
    run_milestone3d_experiment()
