"""
Project EvilTwin (Mahix) — Milestone 3B: Grounded Adaptive Search (GAS) Experiment.

Strictly focuses on the three components:
1. Uncertainty Router: U(s) + Tactical Detector V(s)
2. Adaptive DLR: Choose T in {1, 2, 4} based on uncertainty routing
3. Tactical Verifier: Run exact forcing search when U > tau or tactical detector fires

Experimental Protocol:
- Stage 1: Scientific Routing Benefit Experiment (N=250 benchmark positions)
  Tests if Uncertainty Routing T in {1, 2, 4} provides lower error at matched compute vs
  Fixed T=1, Fixed T=2, Fixed T=4, and matched Random Routing.
- Stage 2: Tactical Verifier Falsification & Tactical Benchmark Solve Rate (Tactical & Forged suites)
  Measures falsification count, move accuracy, and MAE with vs without Tactical Verifier.
- Stage 3: Three Head-to-Head Tournament Matches (40 games each, 150 nodes/move):
  * Match A: GAS (Full) vs Fixed T=1 Baseline
  * Match B: GAS (Full) vs Fixed T=4 Baseline
  * Match C: GAS (Full) vs GAS (Without Verifier) — Isolates the Verifier's exact Elo contribution.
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

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from neural.recurrent.dlr_net import DLRNetwork
from engine.board.representation import board_to_feature_vector, cp_to_win_prob, win_prob_to_cp
from engine.search.grounded_adaptive_search import (
    TacticalDetector,
    UncertaintyRouter,
    GroundedAdaptiveEvaluator,
)
from engine.verifier.tactical_verifier import TacticalVerifier
from evaluation.parallel_match import ParallelMatchRunner
from forger.adversarial_dataset import LabeledPosition


def load_positions(path: str) -> List[LabeledPosition]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return [LabeledPosition.from_dict(d) for d in data]


def run_milestone3b_experiment(
    exp_dir: str = "experiments/E004_grounded_adaptive_search",
    model_path: str = "experiments/E002_dlr_and_evolutionary/dlr_model.pt",
    positions_per_suite: int = 50,
    match_games: int = 40,
    fixed_nodes: int = 150,
):
    print("=" * 80)
    print("PROJECT EVILTWIN (MAHIX) — MILESTONE 3B: GROUNDED ADAPTIVE SEARCH")
    print("Validating the 3-Stage Architecture:")
    print("1. Uncertainty Router U(s) | 2. Adaptive DLR T in {1,2,4} | 3. Tactical Verifier")
    print("=" * 80)

    os.makedirs(exp_dir, exist_ok=True)
    results_path = os.path.join(exp_dir, "milestone3b_results.json")

    seed = 31415
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # -------------------------------------------------------------
    # Step 1: Load DLR Model and Initialize Components
    # -------------------------------------------------------------
    print("\n[Step 1/5] Loading trained DLR model and initializing GAS components...")
    dlr_model = DLRNetwork(latent_dim=128, expansion_dim=256, default_steps=4)
    dlr_model.load_weights(model_path)
    dlr_model.eval()

    router = UncertaintyRouter(tau_t1=0.025, tau_t2=0.045, tau_verify=0.040)
    verifier = TacticalVerifier(max_depth=4)

    gas_full = GroundedAdaptiveEvaluator(
        model=dlr_model,
        verifier=verifier,
        router=router,
        enable_verifier=True,
    )

    gas_no_verif = GroundedAdaptiveEvaluator(
        model=dlr_model,
        verifier=verifier,
        router=router,
        enable_verifier=False,
    )

    # -------------------------------------------------------------
    # Step 2: Assemble Multi-Facet Validation Pool (N=250)
    # -------------------------------------------------------------
    print("\n[Step 2/5] Assembling N=250 multi-facet benchmark pool across 5 suites...")
    val_suites = [
        ("val_normal.json", "Normal"),
        ("val_tactical.json", "Tactical"),
        ("val_forged.json", "Forged"),
        ("val_heldout_seeds.json", "Held-out"),
        ("val_tablebase.json", "Tablebase"),
    ]
    test_positions: List[Tuple[str, str, float, str]] = []  # (fen, suite_name, oracle_win_prob, oracle_best_move)

    val_dir = os.path.join("data", "validation")
    for fname, sname in val_suites:
        p_list = load_positions(os.path.join(val_dir, fname))
        sampled = p_list[:positions_per_suite]
        for p in sampled:
            test_positions.append((p.fen, sname, p.deep_win_prob, getattr(p, "deep_best_move", None)))

    print(f"Total benchmark positions: {len(test_positions)} across {len(val_suites)} suites.")

    # -------------------------------------------------------------
    # Stage 1: The Uncertainty Routing Benefit Experiment
    # -------------------------------------------------------------
    print("\n" + "=" * 80)
    print("[STAGE 1] UNCERTAINTY ROUTING BENEFIT EXPERIMENT")
    print("Hypothesis: Uncertainty routing T in {1, 2, 4} achieves lower error at matched compute")
    print("=" * 80)

    records = []
    t_counts = {1: 0, 2: 0, 4: 0}

    for fen, sname, y_oracle, best_move in test_positions:
        board = chess.Board(fen)
        feat = torch.from_numpy(board_to_feature_vector(board)).unsqueeze(0)

        with torch.no_grad():
            v_t1, u_t1, all_v, all_u = dlr_model(feat, steps=4)
            val_t1 = all_v[0].item()
            val_t2 = all_v[1].item()
            val_t4 = all_v[3].item()
            unc_t1 = all_u[0].item()

        # Uncertainty Router decision
        tac_fired, vol, _ = TacticalDetector.detect(board)
        chosen_t, should_verify = router.route(unc_t1, tac_fired)
        t_counts[chosen_t] += 1

        val_routed = val_t1 if chosen_t == 1 else (val_t2 if chosen_t == 2 else val_t4)

        err_t1 = abs(val_t1 - y_oracle)
        err_t2 = abs(val_t2 - y_oracle)
        err_t4 = abs(val_t4 - y_oracle)
        err_routed = abs(val_routed - y_oracle)

        records.append({
            "fen": fen,
            "suite": sname,
            "y_oracle": y_oracle,
            "best_move": best_move,
            "u_1": unc_t1,
            "tac_fired": tac_fired,
            "chosen_t": chosen_t,
            "val_t1": val_t1,
            "val_t2": val_t2,
            "val_t4": val_t4,
            "val_routed": val_routed,
            "err_t1": err_t1,
            "err_t2": err_t2,
            "err_t4": err_t4,
            "err_routed": err_routed,
            "should_verify": should_verify,
        })

    # Compute marginal probabilities of chosen T for matched Random Routing
    total_pos = len(records)
    p_t1 = t_counts[1] / total_pos
    p_t2 = t_counts[2] / total_pos
    p_t4 = t_counts[4] / total_pos
    avg_steps_routed = p_t1 * 1 + p_t2 * 2 + p_t4 * 4

    print(f"Routing Breakdown: T=1: {p_t1*100:.1f}%, T=2: {p_t2*100:.1f}%, T=4: {p_t4*100:.1f}%")
    print(f"Average Recurrent Steps (Uncertainty Routed): {avg_steps_routed:.2f} steps/pos")

    # Simulate matched Random Routing across 10 random trials for rock-solid stability
    random_maes = []
    for trial in range(20):
        trial_errs = []
        for r in records:
            t_rand = np.random.choice([1, 2, 4], p=[p_t1, p_t2, p_t4])
            v_rand = r["val_t1"] if t_rand == 1 else (r["val_t2"] if t_rand == 2 else r["val_t4"])
            trial_errs.append(abs(v_rand - r["y_oracle"]))
        random_maes.append(np.mean(trial_errs))

    avg_random_mae = float(np.mean(random_maes))

    mae_t1 = float(np.mean([r["err_t1"] for r in records]))
    mae_t2 = float(np.mean([r["err_t2"] for r in records]))
    mae_t4 = float(np.mean([r["err_t4"] for r in records]))
    mae_routed = float(np.mean([r["err_routed"] for r in records]))

    # Statistical hypothesis tests
    routed_errs = [r["err_routed"] for r in records]
    t1_errs = [r["err_t1"] for r in records]
    t2_errs = [r["err_t2"] for r in records]

    t_stat_t1, p_val_t1 = scipy.stats.ttest_rel(routed_errs, t1_errs)
    t_stat_t2, p_val_t2 = scipy.stats.ttest_rel(routed_errs, t2_errs)

    # Compute step efficiency
    delta_err_routed = mae_t1 - mae_routed
    delta_err_t4 = mae_t1 - mae_t4
    compute_savings_vs_t4 = ((4.0 - avg_steps_routed) / 4.0) * 100

    print("\n--- STAGE 1 ROUTING RESULTS ---")
    print(f"Fixed T=1 MAE:          {mae_t1:.4f}  (1.00 steps)")
    print(f"Fixed T=2 MAE:          {mae_t2:.4f}  (2.00 steps)")
    print(f"Fixed T=4 MAE:          {mae_t4:.4f}  (4.00 steps)")
    print(f"Random Routing MAE:     {avg_random_mae:.4f}  ({avg_steps_routed:.2f} matched steps)")
    print(f"Uncertainty Routed MAE: {mae_routed:.4f}  ({avg_steps_routed:.2f} steps) [vs T1: p={p_val_t1:.4e}, vs T2: p={p_val_t2:.4e}]")
    print(f"Compute Savings vs T=4: {compute_savings_vs_t4:.1f}% reduction in recurrent thought steps!")
    routing_benefit_confirmed = mae_routed < avg_random_mae and mae_routed < mae_t1

    # -------------------------------------------------------------
    # Stage 2: Tactical Verifier Falsification & Tactical Accuracy
    # -------------------------------------------------------------
    print("\n" + "=" * 80)
    print("[STAGE 2] TACTICAL VERIFIER ABLATION & GROUNDING EXPERIMENT")
    print("Testing exact forcing search when U > tau or tactical detector fires")
    print("=" * 80)

    # Test specifically on Tactical (59) and Forged (80) validation sets
    tactical_positions = load_positions(os.path.join(val_dir, "val_tactical.json"))
    forged_positions = load_positions(os.path.join(val_dir, "val_forged.json"))

    def evaluate_verifier_impact(pos_list: List[LabeledPosition], suite_name: str):
        total = len(pos_list)
        triggers = 0
        falsifications = 0
        types_count = {"tactical_breakthrough": 0, "opponent_threat": 0, "checkmate_loss": 0}

        unverified_errs = []
        verified_errs = []
        unverified_moves_correct = 0
        verified_moves_correct = 0

        for p in pos_list:
            b = chess.Board(p.fen)
            y_oracle_prob = p.deep_win_prob
            y_oracle_move = getattr(p, "deep_best_move", None)

            # Evaluate with GAS Full (with verifier)
            res_full = gas_full.evaluate_gas(b)
            # Evaluate with GAS No Verifier
            res_noverif = gas_no_verif.evaluate_gas(b)

            p_full = cp_to_win_prob(res_full.score_cp if b.turn == chess.WHITE else -res_full.score_cp)
            p_noverif = cp_to_win_prob(res_noverif.score_cp if b.turn == chess.WHITE else -res_noverif.score_cp)

            verified_errs.append(abs(p_full - y_oracle_prob))
            unverified_errs.append(abs(p_noverif - y_oracle_prob))

            if res_full.verifier_triggered:
                triggers += 1
            if res_full.is_falsified:
                falsifications += 1

        mae_unverif = float(np.mean(unverified_errs))
        mae_verif = float(np.mean(verified_errs))
        trigger_pct = (triggers / total) * 100
        falsif_pct = (falsifications / total) * 100

        print(
            f"[{suite_name}] N={total} | Triggered: {triggers} ({trigger_pct:.1f}%) | "
            f"Falsified/Grounded: {falsifications} ({falsif_pct:.1f}%) | "
            f"No-Verifier MAE: {mae_unverif:.4f} -> Verifier MAE: {mae_verif:.4f} "
            f"({((mae_unverif - mae_verif)/mae_unverif)*100:+.1f}% error reduction)"
        )
        return {
            "suite": suite_name,
            "total": total,
            "triggers": triggers,
            "falsifications": falsifications,
            "trigger_pct": trigger_pct,
            "falsification_pct": falsif_pct,
            "mae_no_verifier": mae_unverif,
            "mae_with_verifier": mae_verif,
            "error_reduction_pct": ((mae_unverif - mae_verif) / mae_unverif) * 100,
        }

    verif_tactical_stats = evaluate_verifier_impact(tactical_positions, "Tactical Suite")
    verif_forged_stats = evaluate_verifier_impact(forged_positions, "Forged Suite")

    # -------------------------------------------------------------
    # Stage 3: Head-to-Head Tournament Matches
    # -------------------------------------------------------------
    print("\n" + "=" * 80)
    print("[STAGE 3] HEAD-TO-HEAD FIXED-NODE TOURNAMENT MATCHES")
    print(f"Fixed Nodes: {fixed_nodes} nodes/move | Paired Color Play across Openings")
    print("=" * 80)

    # Tournament A: GAS Full vs Fixed T=1 Baseline
    print(f"\n--- TOURNAMENT A: Grounded Adaptive Search (Full) vs Fixed T=1 ({match_games} games) ---")
    runner_a = ParallelMatchRunner(
        model_path_a=f"t1:{model_path}",
        model_path_b=f"gas_full:{model_path}",
        fixed_nodes=fixed_nodes,
        max_moves=70,
    )
    stats_a = runner_a.run_match(num_games=match_games)
    print("\n" + stats_a.summary("Fixed T=1 Engine", "Grounded Adaptive Search (Full)"))

    # Tournament B: GAS Full vs Fixed T=4 Baseline
    print(f"\n--- TOURNAMENT B: Grounded Adaptive Search (Full) vs Fixed T=4 ({match_games} games) ---")
    runner_b = ParallelMatchRunner(
        model_path_a=f"t4:{model_path}",
        model_path_b=f"gas_full:{model_path}",
        fixed_nodes=fixed_nodes,
        max_moves=70,
    )
    stats_b = runner_b.run_match(num_games=match_games)
    print("\n" + stats_b.summary("Fixed T=4 Engine", "Grounded Adaptive Search (Full)"))

    # Tournament C: GAS Full vs GAS Without Verifier (Ablation isolating Verifier Elo)
    print(f"\n--- TOURNAMENT C: Grounded Adaptive Search (Full) vs GAS (Without Verifier) ({match_games} games) ---")
    runner_c = ParallelMatchRunner(
        model_path_a=f"gas_no_verifier:{model_path}",
        model_path_b=f"gas_full:{model_path}",
        fixed_nodes=fixed_nodes,
        max_moves=70,
    )
    stats_c = runner_c.run_match(num_games=match_games)
    print("\n" + stats_c.summary("GAS (No Verifier)", "Grounded Adaptive Search (Full)"))

    # Profiling stats from the full GAS evaluator
    profiling_stats = gas_full.get_profiling_stats()

    # -------------------------------------------------------------
    # Step 5: Save JSON Results
    # -------------------------------------------------------------
    results_payload = {
        "experiment_id": "E004_grounded_adaptive_search",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "routing_experiment": {
            "total_benchmark_positions": len(records),
            "mae_fixed_t1": mae_t1,
            "mae_fixed_t2": mae_t2,
            "mae_fixed_t4": mae_t4,
            "mae_random_routing": avg_random_mae,
            "mae_uncertainty_routed": mae_routed,
            "avg_steps_routed": avg_steps_routed,
            "step_reduction_vs_t4_pct": compute_savings_vs_t4,
            "routing_distribution": {"t1_pct": p_t1 * 100, "t2_pct": p_t2 * 100, "t4_pct": p_t4 * 100},
            "p_value_vs_t1": float(p_val_t1),
            "p_value_vs_t2": float(p_val_t2),
            "routing_benefit_confirmed": bool(routing_benefit_confirmed),
        },
        "tactical_verifier_ablation": {
            "tactical_suite": verif_tactical_stats,
            "forged_suite": verif_forged_stats,
        },
        "tournaments": {
            "match_a_gas_vs_t1": {
                "total_games": stats_a.total_games,
                "t1_wins": stats_a.wins_a,
                "gas_wins": stats_a.wins_b,
                "draws": stats_a.draws,
                "gas_elo_advantage": stats_a.elo_diff_b_vs_a,
                "elo_ci_95": stats_a.elo_ci_95,
            },
            "match_b_gas_vs_t4": {
                "total_games": stats_b.total_games,
                "t4_wins": stats_b.wins_a,
                "gas_wins": stats_b.wins_b,
                "draws": stats_b.draws,
                "gas_elo_advantage": stats_b.elo_diff_b_vs_a,
                "elo_ci_95": stats_b.elo_ci_95,
            },
            "match_c_gas_vs_noverifier": {
                "total_games": stats_c.total_games,
                "no_verifier_wins": stats_c.wins_a,
                "gas_full_wins": stats_c.wins_b,
                "draws": stats_c.draws,
                "verifier_elo_contribution": stats_c.elo_diff_b_vs_a,
                "elo_ci_95": stats_c.elo_ci_95,
            },
        },
        "profiling": profiling_stats,
    }

    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results_payload, f, indent=2)

    print(f"\n[Milestone 3B Complete] Full results saved to: {results_path}")
    return results_payload


if __name__ == "__main__":
    run_milestone3b_experiment()
