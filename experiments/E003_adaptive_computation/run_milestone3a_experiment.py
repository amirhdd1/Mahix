"""
Milestone 3A Experiment: Uncertainty-Guided Adaptive Computation & Tactical Verification.
Tests the central scientific question:
"Can DLR uncertainty predict where additional computation actually improves the evaluation?"
Evaluates:
1. Uncertainty Quintile Analysis: Does high U(s) predict high delta_Error?
2. Exact statistical hypothesis testing (Mann-Whitney U and Welch t-test with p-values).
3. Compute efficiency: Fixed T=1 vs Fixed T=8 vs Adaptive Evaluator.
4. Parallel tournament match: Adaptive Engine vs Fixed T=1 Baseline.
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
from torch.utils.data import DataLoader
import chess

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from engine.evaluators import StockfishOracle
from engine.verifier.tactical_verifier import TacticalVerifier
from engine.adaptive.compute_allocator import AdaptiveEvaluator
from neural.recurrent.dlr_net import DLRNetwork
from forger.adversarial_dataset import LabeledPosition
from evaluation.parallel_match import ParallelMatchRunner


def load_positions(path: str) -> List[LabeledPosition]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return [LabeledPosition.from_dict(d) for d in data]


def run_milestone3a_experiment(
    exp_dir: str = "experiments/E003_adaptive_computation",
    model_path: str = "experiments/E002_dlr_and_evolutionary/dlr_model.pt",
    positions_per_suite: int = 50,
    match_games: int = 40,
    fixed_nodes: int = 150,
):
    print("=" * 80)
    print("PROJECT EVILTWIN (MAHIX) — MILESTONE 3A EXPERIMENT")
    print("Testing Hypothesis: Can DLR uncertainty predict where additional computation improves evaluation?")
    print("=" * 80)

    os.makedirs(exp_dir, exist_ok=True)
    results_path = os.path.join(exp_dir, "milestone3a_results.json")

    seed = 4242
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # -------------------------------------------------------------
    # Step 1: Load DLR Model and Initialize Evaluator & Verifier
    # -------------------------------------------------------------
    print("\n[Step 1/5] Loading trained DLR model and initializing Tactical Verifier...")
    dlr_model = DLRNetwork(latent_dim=128, expansion_dim=256, default_steps=4)
    dlr_model.load_weights(model_path)

    verifier = TacticalVerifier(max_depth=4)
    adaptive_eval = AdaptiveEvaluator(
        model=dlr_model,
        verifier=verifier,
        tau_low=0.08,
        tau_high=0.18,
    )

    # -------------------------------------------------------------
    # Step 2: Assemble Multi-Facet Evaluation Pool (N=250 positions)
    # -------------------------------------------------------------
    print("\n[Step 2/5] Assembling balanced evaluation pool across all 5 benchmark suites...")
    val_suites = [
        ("val_normal.json", "Normal"),
        ("val_tactical.json", "Tactical"),
        ("val_forged.json", "Forged"),
        ("val_heldout_seeds.json", "Held-out"),
        ("val_tablebase.json", "Tablebase"),
    ]
    test_positions: List[Tuple[str, str, float]] = []  # (fen, suite_name, oracle_win_prob)

    val_dir = os.path.join("data", "validation")
    for fname, sname in val_suites:
        p_list = load_positions(os.path.join(val_dir, fname))
        sampled = p_list[:positions_per_suite]
        for p in sampled:
            test_positions.append((p.fen, sname, p.deep_win_prob))

    print(f"Total test positions assembled: {len(test_positions)} across {len(val_suites)} suites.")

    # -------------------------------------------------------------
    # Step 3: Compute Progressive Thought Evaluations & Uncertainties
    # -------------------------------------------------------------
    print("\n[Step 3/5] Evaluating positions across thought depths T=1, T=4, T=8, and Adaptive...")
    records = []

    for i, (fen, sname, y_oracle) in enumerate(test_positions):
        board = chess.Board(fen)
        x = dlr_model.encoder(torch.from_numpy(board_to_feat(board)).unsqueeze(0))

        with torch.no_grad():
            v_t1, u_t1, all_v, all_u = dlr_model(torch.from_numpy(board_to_feat(board)).unsqueeze(0), steps=8)
            val_1 = all_v[0].item()
            val_4 = all_v[3].item()
            val_8 = all_v[7].item()
            unc_1 = all_u[0].item()

        # Adaptive evaluation
        adapt_res = adaptive_eval.evaluate_adaptive(board)
        # Convert cp to win prob
        from engine.board.representation import cp_to_win_prob
        val_adapt = cp_to_win_prob(adapt_res.score_cp if board.turn == chess.WHITE else -adapt_res.score_cp)

        err_1 = abs(val_1 - y_oracle)
        err_4 = abs(val_4 - y_oracle)
        err_8 = abs(val_8 - y_oracle)
        err_adapt = abs(val_adapt - y_oracle)

        delta_err_8 = err_1 - err_8  # Positive means T=8 improved over T=1
        delta_err_adapt = err_1 - err_adapt

        records.append({
            "fen": fen,
            "suite": sname,
            "y_oracle": y_oracle,
            "u_1": unc_1,
            "val_1": val_1,
            "val_4": val_4,
            "val_8": val_8,
            "val_adapt": val_adapt,
            "err_1": err_1,
            "err_4": err_4,
            "err_8": err_8,
            "err_adapt": err_adapt,
            "delta_err_8": delta_err_8,
            "delta_err_adapt": delta_err_adapt,
            "steps_adapt": adapt_res.steps_used,
            "verifier_triggered": adapt_res.verifier_triggered,
            "is_falsified": adapt_res.is_falsified,
        })

    # -------------------------------------------------------------
    # Step 4: Uncertainty Quintile Analysis & Statistical Tests
    # -------------------------------------------------------------
    print("\n" + "=" * 80)
    print("[EVALUATION] UNCERTAINTY QUINTILE ANALYSIS")
    print("Does high predicted uncertainty predict where additional computation improves the answer?")
    print("=" * 80)

    # Sort records ascending by uncertainty u_1
    records.sort(key=lambda r: r["u_1"])
    n_total = len(records)
    q_size = n_total // 5

    quintiles = []
    quintile_metrics = []

    for q in range(5):
        q_records = records[q * q_size : (q + 1) * q_size] if q < 4 else records[q * q_size :]
        avg_u = np.mean([r["u_1"] for r in q_records])
        avg_err1 = np.mean([r["err_1"] for r in q_records])
        avg_err8 = np.mean([r["err_8"] for r in q_records])
        avg_delta = np.mean([r["delta_err_8"] for r in q_records])
        improved_pct = np.mean([1.0 if r["delta_err_8"] > 0.005 else 0.0 for r in q_records]) * 100

        q_info = {
            "quintile": q + 1,
            "count": len(q_records),
            "avg_uncertainty": float(avg_u),
            "avg_err_t1": float(avg_err1),
            "avg_err_t8": float(avg_err8),
            "avg_delta_err": float(avg_delta),
            "improvement_rate_pct": float(improved_pct),
        }
        quintile_metrics.append(q_info)
        quintiles.append(q_records)

        print(
            f"  Quintile {q+1} (U={avg_u:.4f}): "
            f"Err(T=1)={avg_err1:.4f} -> Err(T=8)={avg_err8:.4f} | "
            f"Delta Error: {avg_delta:+.4f} | "
            f"Improvement Rate: {improved_pct:.1f}%"
        )

    # Statistical Significance Testing: Top Quintile (Q5) vs Bottom Quintile (Q1)
    q1_deltas = [r["delta_err_8"] for r in quintiles[0]]
    q5_deltas = [r["delta_err_8"] for r in quintiles[4]]

    t_stat, t_pval = scipy.stats.ttest_ind(q5_deltas, q1_deltas, equal_var=False)
    u_stat, u_pval = scipy.stats.mannwhitneyu(q5_deltas, q1_deltas, alternative="greater")

    print("\nStatistical Hypothesis Test (Q5 High-Uncertainty vs Q1 Low-Uncertainty):")
    print(f"  Welch's t-test:        t = {t_stat:+.3f}, p-value = {t_pval:.4e}")
    print(f"  Mann-Whitney U test:   U = {u_stat:.1f}, p-value = {u_pval:.4e} (one-sided)")

    is_stat_sig = u_pval < 0.05
    print(f"  --> Statistically Significant (p < 0.05): {'YES' if is_stat_sig else 'NO'}")

    # Compute Overall Model Efficiency
    overall_err1 = np.mean([r["err_1"] for r in records])
    overall_err4 = np.mean([r["err_4"] for r in records])
    overall_err8 = np.mean([r["err_8"] for r in records])
    overall_err_adapt = np.mean([r["err_adapt"] for r in records])
    avg_steps_adapt = np.mean([r["steps_adapt"] for r in records])
    falsified_count = sum(1 for r in records if r["is_falsified"])

    print("\n" + "=" * 80)
    print("COMPUTE EFFICIENCY & ACCURACY COMPARISON:")
    print(f"  Fixed T=1 (Fastest):    MAE = {overall_err1:.4f} | Avg Steps: 1.0  (100% compute)")
    print(f"  Fixed T=4 (Moderate):   MAE = {overall_err4:.4f} | Avg Steps: 4.0  (400% compute)")
    print(f"  Fixed T=8 (Deepest):    MAE = {overall_err8:.4f} | Avg Steps: 8.0  (800% compute)")
    print(f"  Adaptive Engine:        MAE = {overall_err_adapt:.4f} | Avg Steps: {avg_steps_adapt:.2f} ({(avg_steps_adapt/8.0)*100:.1f}% of T=8 compute)")
    print(f"  Tactical Falsifications by Verifier: {falsified_count}/{len(records)} positions saved from hallucination")
    print("=" * 80)

    # -------------------------------------------------------------
    # Step 5: Fixed-Node Tournament: Adaptive Engine vs Fixed T=1
    # -------------------------------------------------------------
    print(f"\n[Step 5/5] Running {match_games}-Game Parallel Tournament: Adaptive Engine vs Fixed T=1 Baseline...")
    # Save a temporary T=1 evaluator model checkpoint if needed
    t1_weights_path = os.path.join(exp_dir, "dlr_t1_model.pt")
    dlr_model.save_weights(t1_weights_path)

    # Run tournament
    runner = ParallelMatchRunner(
        model_path_a=t1_weights_path,
        model_path_b=model_path,
        fixed_nodes=fixed_nodes,
        max_moves=70,
    )
    match_stats = runner.run_match(num_games=match_games)
    print("\n" + match_stats.summary("Fixed T=1 Engine", "Adaptive DLR Engine"))

    # Save complete JSON
    summary_data = {
        "experiment_id": "E003_adaptive_computation",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_positions_evaluated": len(records),
        "uncertainty_quintiles": quintile_metrics,
        "statistical_tests": {
            "welch_t_stat": float(t_stat),
            "welch_t_pval": float(t_pval),
            "mann_whitney_u_stat": float(u_stat),
            "mann_whitney_u_pval": float(u_pval),
            "statistically_significant": bool(is_stat_sig),
        },
        "efficiency_comparison": {
            "mae_t1": float(overall_err1),
            "mae_t4": float(overall_err4),
            "mae_t8": float(overall_err8),
            "mae_adaptive": float(overall_err_adapt),
            "avg_steps_adaptive": float(avg_steps_adapt),
            "falsifications_count": falsified_count,
        },
        "tournament_results": {
            "total_games": match_stats.total_games,
            "engine_t1_wins": match_stats.wins_a,
            "engine_adaptive_wins": match_stats.wins_b,
            "draws": match_stats.draws,
            "elo_advantage_adaptive": match_stats.elo_diff_b_vs_a,
            "elo_ci_95": match_stats.elo_ci_95,
        },
    }

    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=2)

    print(f"\n[Milestone 3A Completed] Full results saved to: {results_path}")
    return summary_data


def board_to_feat(board: chess.Board):
    from engine.board.representation import board_to_feature_vector
    return board_to_feature_vector(board)


if __name__ == "__main__":
    run_milestone3a_experiment()
