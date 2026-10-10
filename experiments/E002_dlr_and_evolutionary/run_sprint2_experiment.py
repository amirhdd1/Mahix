"""
Experiment E002: Dynamic Latent Rollout (DLR) & Evolutionary Forger (Sprint 2).
Tests:
1. Evil Twin 2.0 (Evolutionary Forger) vs Random Walk Forger.
2. Recurrent Thought Scaling: Accuracy and error across thought steps T = 1 -> 2 -> 4 -> 8.
3. Recurrent Latent Computation vs Feed-Forward Depth at equal parameter count.
4. Uncertainty Calibration: Does predicted uncertainty correlate with actual deep-search error?
5. Fixed-Node Engine Tournament: DLR Engine vs Baseline.
"""

import json
import os
import sys
import random
import time
from typing import Dict, List
import numpy as np
import scipy.stats
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from engine.evaluators import StockfishOracle
from engine.search.alpha_beta import SearchEngine
from engine.evaluation.dlr_evaluator import DLREvaluator
from neural.recurrent.dlr_net import DLRNetwork
from neural.recurrent.feedforward_baseline import FeedForwardBaseline
from training.dataset import ChessValueDataset
from training.dlr_trainer import (
    train_dlr_network,
    train_feedforward_network,
    evaluate_dlr_benchmarks,
)
from forger.evolutionary import EvolutionaryForger
from forger.random_walk import RandomWalkForger
from forger.adversarial_dataset import LabeledPosition
from data.sampler import PositionReservoir
from evaluation.parallel_match import ParallelMatchRunner


def load_positions(path: str) -> List[LabeledPosition]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return [LabeledPosition.from_dict(d) for d in data]


def run_sprint2_experiment(
    exp_dir: str = "experiments/E002_dlr_and_evolutionary",
    train_size: int = 700,
    forged_ratio: float = 0.15,
    epochs: int = 12,
    batch_size: int = 32,
    lr: float = 1e-3,
):
    print("=" * 80)
    print("PROJECT EVILTWIN (MAHIX) — SPRINT 2: DLR & EVOLUTIONARY FORGER")
    print("=" * 80)

    os.makedirs(exp_dir, exist_ok=True)
    results_path = os.path.join(exp_dir, "sprint2_results.json")

    seed = 2026
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # -------------------------------------------------------------
    # Step 1: Load Frozen Validation Benchmarks and Pools
    # -------------------------------------------------------------
    val_dir = os.path.join("data", "validation")
    val_files = [
        "val_normal.json",
        "val_forged.json",
        "val_tactical.json",
        "val_tablebase.json",
        "val_heldout_seeds.json",
    ]
    val_datasets = {}
    for name in val_files:
        p_list = load_positions(os.path.join(val_dir, name))
        val_datasets[name.replace(".json", "")] = ChessValueDataset(p_list)

    pool_normal = load_positions(os.path.join("data", "positions", "frozen_normal_pool.json"))
    pool_forged = load_positions(os.path.join("data", "positions", "frozen_forged_pool.json"))

    # -------------------------------------------------------------
    # Step 2: Pillar 1 Experiment — Evolutionary Forger vs Random Walk
    # -------------------------------------------------------------
    print("\n" + "=" * 80)
    print("[PILLAR 1] EVIL TWIN 2.0 (EVOLUTIONARY) VS RANDOM WALK FORGER")
    print("=" * 80)

    reservoir = PositionReservoir(seed=seed)
    comparison_seeds = reservoir.sample_diverse_seed_positions(count=12)

    with StockfishOracle() as oracle:
        # A. Random Walk Forger
        rw_forger = RandomWalkForger(oracle=oracle, seed=seed)
        rw_cands = []
        for s in comparison_seeds:
            rw_cands.extend(rw_forger.forge_candidates_from_seed(s, num_walks=5, min_plies=2, max_plies=6))

        avg_rw_gap = sum(c.gap_metrics.gap_cp for c in rw_cands) / max(1, len(rw_cands))
        avg_rw_score = sum(c.forge_score for c in rw_cands) / max(1, len(rw_cands))

        # B. Evolutionary Forger
        evo_forger = EvolutionaryForger(oracle=oracle, population_size=30, elite_fraction=0.25, seed=seed)
        evolved_cands = evo_forger.evolve_from_seeds(comparison_seeds, generations=4, target_positions=len(rw_cands))

        avg_evo_gap = sum(c.gap_cp for c in evolved_cands) / max(1, len(evolved_cands))
        avg_evo_score = sum(c.fitness for c in evolved_cands) / max(1, len(evolved_cands))
        avg_evo_tactical = sum(c.tactical_density for c in evolved_cands) / max(1, len(evolved_cands))

    print(f"\nForger Comparison Results (Evaluated on {len(comparison_seeds)} identical seeds):")
    print(f"  Random Walk Forger:   Avg Gap = {avg_rw_gap:.1f} cp | Avg Forge Score = {avg_rw_score:.3f}")
    print(f"  Evolutionary Forger:  Avg Gap = {avg_evo_gap:.1f} cp | Avg Fitness = {avg_evo_score:.3f} | Tactical Density = {avg_evo_tactical*100:.1f}%")
    gap_improvement_pct = ((avg_evo_gap - avg_rw_gap) / max(1e-3, avg_rw_gap)) * 100
    print(f"  --> Evolutionary Advantage: {gap_improvement_pct:+.1f}% larger evaluation gaps discovered!")

    # -------------------------------------------------------------
    # Step 3: Pillar 2 Experiment — Dynamic Latent Rollout (DLR) Training
    # -------------------------------------------------------------
    print("\n" + "=" * 80)
    print("[PILLAR 2] DYNAMIC LATENT ROLLOUT (DLR) RECURRENT REASONING")
    print("=" * 80)

    num_forged = int(train_size * forged_ratio)
    num_normal = train_size - num_forged
    train_positions = pool_normal[:num_normal] + pool_forged[:num_forged]
    rng = random.Random(seed)
    rng.shuffle(train_positions)
    train_ds = ChessValueDataset(train_positions)

    # 1. Train or Load DLR Network with max_thought_steps = 4
    torch.manual_seed(seed)
    dlr_model = DLRNetwork(latent_dim=128, expansion_dim=256, default_steps=4)
    dlr_weights_path = os.path.join(exp_dir, "dlr_model.pt")

    if os.path.exists(dlr_weights_path):
        print(f"Loading existing DLR model weights from {dlr_weights_path}...")
        dlr_model.load_weights(dlr_weights_path)
    else:
        train_dlr_network(
            model=dlr_model,
            train_dataset=train_ds,
            val_datasets=val_datasets,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            max_thought_steps=4,
            lambda_uncertainty=0.5,
            save_path=dlr_weights_path,
        )

    # 2. Train or Load Feed-Forward Depth Baseline (Equal parameters/FLOPs)
    torch.manual_seed(seed)
    ff_model = FeedForwardBaseline(latent_dim=128, num_layers=4)
    ff_weights_path = os.path.join(exp_dir, "ff_baseline.pt")

    if os.path.exists(ff_weights_path):
        print(f"Loading existing FF baseline weights from {ff_weights_path}...")
        ff_model.load_weights(ff_weights_path)
    else:
        train_feedforward_network(
            model=ff_model,
            train_dataset=train_ds,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            save_path=ff_weights_path,
        )

    # -------------------------------------------------------------
    # Step 4: Critical Experiment — Accuracy vs Thought Steps (T = 1, 2, 4, 8)
    # -------------------------------------------------------------
    print("\n" + "=" * 80)
    print("[EVALUATION] THOUGHT STEP SCALING (T = 1 -> 2 -> 4 -> 8)")
    print("Testing whether additional recurrent computation refines chess accuracy")
    print("=" * 80)

    thought_steps_list = [1, 2, 4, 8]
    step_scaling_metrics = {}

    for t in thought_steps_list:
        m_t = evaluate_dlr_benchmarks(dlr_model, val_datasets, steps=t)
        step_scaling_metrics[f"T{t}"] = m_t
        print(
            f"  T={t} Thought Steps: "
            f"Norm MAE = {m_t['val_normal_mae_T' + str(t)]:.4f} | "
            f"Tact MAE = {m_t['val_tactical_mae_T' + str(t)]:.4f} | "
            f"Held-out MAE = {m_t['val_heldout_seeds_mae_T' + str(t)]:.4f} | "
            f"Forged MAE = {m_t['val_forged_mae_T' + str(t)]:.4f}"
        )

    # Feed-forward baseline evaluation on benchmarks
    crit = torch.nn.MSELoss()
    ff_metrics = {}
    with torch.no_grad():
        for b_name, b_ds in val_datasets.items():
            loader = DataLoader(b_ds, batch_size=64, shuffle=False)
            tot_err = 0.0
            tot_n = 0
            for x, y in loader:
                v, _ = ff_model(x)
                tot_err += torch.sum(torch.abs(v - y)).item()
                tot_n += len(y)
            ff_metrics[f"{b_name}_mae"] = tot_err / max(1, tot_n)

    print("\nFeed-Forward Depth Baseline (Equal Depth & Parameters):")
    for k, v in ff_metrics.items():
        print(f"  FF {k:25s}: {v:.4f}")

    # -------------------------------------------------------------
    # Step 5: Critical Experiment — Uncertainty Calibration
    # Does predicted uncertainty correlate with actual deep-search error?
    # -------------------------------------------------------------
    print("\n" + "=" * 80)
    print("[EVALUATION] UNCERTAINTY HEAD CALIBRATION")
    print("Testing correlation between predicted uncertainty U(z) and actual prediction error")
    print("=" * 80)

    all_uncertainties = []
    all_absolute_errors = []

    # Test across tactical and forged validation sets
    combined_val_loader = DataLoader(val_datasets["val_tactical"], batch_size=64, shuffle=False)
    with torch.no_grad():
        for x, y in combined_val_loader:
            val, unc, _, _ = dlr_model(x, steps=4)
            errs = torch.abs(val - y).squeeze().cpu().numpy()
            uncs = unc.squeeze().cpu().numpy()
            all_absolute_errors.extend(errs.tolist())
            all_uncertainties.extend(uncs.tolist())

    corr_coef, p_value = scipy.stats.pearsonr(all_uncertainties, all_absolute_errors)
    spearman_coef, sp_p = scipy.stats.spearmanr(all_uncertainties, all_absolute_errors)

    print(f"Pearson Correlation (Uncertainty vs Actual Error):  r = {corr_coef:+.4f} (p = {p_value:.3e})")
    print(f"Spearman Correlation (Uncertainty vs Actual Error): rho = {spearman_coef:+.4f} (p = {sp_p:.3e})")

    # -------------------------------------------------------------
    # Step 6: Engine Tournament Match — DLR Engine vs Baseline
    # -------------------------------------------------------------
    print("\n" + "=" * 80)
    print("[TOURNAMENT] FIXED-NODE MATCH: DLR ENGINE (T=4) VS FEED-FORWARD BASELINE")
    print("=" * 80)

    runner = ParallelMatchRunner(
        model_path_a=ff_weights_path,
        model_path_b=dlr_weights_path,
        fixed_nodes=150,
        max_moves=70,
    )
    match_stats = runner.run_match(num_games=40)
    print("\n" + match_stats.summary("Feed-Forward Baseline", "DLR Engine (T=4)"))

    # Save complete experimental results
    summary_data = {
        "experiment_id": "E002_dlr_and_evolutionary",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "config": {
            "train_size": train_size,
            "forged_ratio": forged_ratio,
            "epochs": epochs,
        },
        "forger_comparison": {
            "random_walk": {
                "avg_gap_cp": avg_rw_gap,
                "avg_score": avg_rw_score,
            },
            "evolutionary": {
                "avg_gap_cp": avg_evo_gap,
                "avg_fitness": avg_evo_score,
                "tactical_density": avg_evo_tactical,
                "gap_advantage_pct": gap_improvement_pct,
            },
        },
        "dlr_step_scaling": step_scaling_metrics,
        "feedforward_baseline_metrics": ff_metrics,
        "uncertainty_calibration": {
            "pearson_r": corr_coef,
            "pearson_p": p_value,
            "spearman_rho": spearman_coef,
            "spearman_p": sp_p,
        },
        "tournament_match_results": {
            "total_games": match_stats.total_games,
            "ff_baseline_wins": match_stats.wins_a,
            "dlr_engine_wins": match_stats.wins_b,
            "draws": match_stats.draws,
            "elo_advantage_dlr": match_stats.elo_diff_b_vs_a,
            "elo_ci_95": match_stats.elo_ci_95,
        },
    }

    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=2)

    print(f"\n[Sprint 2 Completed] Full results saved to: {results_path}")
    return summary_data


if __name__ == "__main__":
    run_sprint2_experiment()
