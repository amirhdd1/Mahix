"""
Master Execution Script for Experiment E001.1: Replication & Robustness Sprint.
Executes:
1. Generation and freezing of 5 validation benchmarks (normal, forged, tactical, tablebase, held-out seeds)
2. Generation and freezing of training position pools (normal and top forged)
3. Forged Fraction Sweep: 0% -> 5% -> 10% -> 15% -> 25% (at N=700)
4. Position Scaling Sweep: N = 350 -> 700 -> 1,400
5. High-Sample Parallel Tournament Match: 200 games between Baseline and Adversarial models
6. Cross-benchmark evaluation across all 5 frozen validation suites to test the representation regularizer hypothesis
"""

import json
import os
import sys
import random
import time
from typing import Dict, List
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from engine.evaluators import StockfishOracle
from neural.value.small_value_net import SmallValueNet
from training.dataset import ChessValueDataset
from training.train import train_value_network, evaluate_dataset
from forger.adversarial_dataset import LabeledPosition
from data.create_frozen_benchmarks import create_frozen_benchmarks
from data.create_frozen_pool import create_frozen_pools
from evaluation.parallel_match import ParallelMatchRunner


def load_positions(path: str) -> List[LabeledPosition]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return [LabeledPosition.from_dict(d) for d in data]


def run_robustness_sprint(
    exp_dir: str = "experiments/E001_1_robustness_replication",
    epochs: int = 12,
    batch_size: int = 32,
    lr: float = 1e-3,
    match_games: int = 200,
    fixed_nodes: int = 150,
):
    print("=" * 80)
    print("PROJECT EVILTWIN (MAHIX) — EXPERIMENT E001.1 REPLICATION & ROBUSTNESS SPRINT")
    print("=" * 80)

    os.makedirs(exp_dir, exist_ok=True)
    results_path = os.path.join(exp_dir, "robustness_results.json")

    # Set seeds for deterministic reproducibility
    seed = 1337
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # -------------------------------------------------------------
    # Step 1: Ensure Frozen Benchmarks Exist
    # -------------------------------------------------------------
    val_files = [
        "val_normal.json",
        "val_forged.json",
        "val_tactical.json",
        "val_tablebase.json",
        "val_heldout_seeds.json",
    ]
    val_dir = os.path.join("data", "validation")
    benchmarks_ready = all(os.path.exists(os.path.join(val_dir, f)) for f in val_files)

    pool_normal_path = os.path.join("data", "positions", "frozen_normal_pool.json")
    pool_forged_path = os.path.join("data", "positions", "frozen_forged_pool.json")
    pools_ready = os.path.exists(pool_normal_path) and os.path.exists(pool_forged_path)

    if not benchmarks_ready or not pools_ready:
        print("\n[Step 1/5] Initializing Oracle to freeze benchmarks and pools...")
        with StockfishOracle() as oracle:
            if not benchmarks_ready:
                print("  Generating 5 frozen validation benchmark suites...")
                create_frozen_benchmarks(oracle, save_dir=val_dir, num_per_benchmark=80, seed=seed)
            if not pools_ready:
                print("  Generating frozen training pools (Normal & Forged)...")
                create_frozen_pools(oracle, save_dir="data/positions", num_normal=1500, num_forged_seeds=60, walks_per_seed=6)
    else:
        print("\n[Step 1/5] Verified all 5 frozen validation suites and training pools exist.")

    # Load frozen validation benchmarks
    print("\n[Step 2/5] Loading and vectorizing frozen validation benchmarks...")
    val_datasets = {}
    for name in val_files:
        p_list = load_positions(os.path.join(val_dir, name))
        val_datasets[name.replace(".json", "")] = ChessValueDataset(p_list)
        print(f"  {name}: {len(p_list)} positions loaded.")

    # Load frozen training pools
    print("\n[Step 3/5] Loading frozen training pools...")
    pool_normal = load_positions(pool_normal_path)
    pool_forged = load_positions(pool_forged_path)
    print(f"  Frozen Normal Pool: {len(pool_normal)} positions")
    print(f"  Frozen Forged Pool: {len(pool_forged)} positions")

    criterion = nn.MSELoss()

    def evaluate_all_benchmarks(model: SmallValueNet) -> Dict[str, float]:
        metrics = {}
        for b_name, b_dataset in val_datasets.items():
            loader = DataLoader(b_dataset, batch_size=64, shuffle=False)
            res = evaluate_dataset(model, loader, criterion)
            metrics[f"{b_name}_mae"] = res["mae"]
            metrics[f"{b_name}_loss"] = res["loss"]
        return metrics

    # -------------------------------------------------------------
    # Step 4: Sweep 1 — Forged Fraction Grid (0% -> 5% -> 10% -> 15% -> 25%) at N=700
    # -------------------------------------------------------------
    print("\n" + "=" * 80)
    print("[Step 4/5] SWEEP 1: FORGED FRACTION DOSE-RESPONSE (N = 700)")
    print("Testing 0% -> 5% -> 10% -> 15% -> 25% forged data")
    print("=" * 80)

    fractions = [0.0, 0.05, 0.10, 0.15, 0.25]
    fraction_results = {}
    models_sweep1 = {}

    for frac in fractions:
        frac_pct = int(frac * 100)
        tag = f"model_N700_F{frac_pct:02d}"
        model_save_path = os.path.join(exp_dir, f"{tag}.pt")

        num_forged = int(700 * frac)
        num_normal = 700 - num_forged

        train_positions = pool_normal[:num_normal] + pool_forged[:num_forged]
        # Deterministic shuffle
        rng = random.Random(seed)
        rng.shuffle(train_positions)

        train_ds = ChessValueDataset(train_positions)
        print(f"\n--- Training {tag} ({num_normal} normal + {num_forged} forged = {len(train_ds)} total) ---")

        torch.manual_seed(seed)
        model = SmallValueNet()
        train_value_network(
            model=model,
            train_dataset=train_ds,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            save_path=model_save_path,
        )

        models_sweep1[frac] = model_save_path

        # Evaluate across all 5 frozen validation benchmarks
        eval_metrics = evaluate_all_benchmarks(model)
        fraction_results[f"F{frac_pct:02d}"] = {
            "forged_fraction": frac,
            "train_size": len(train_ds),
            "num_normal": num_normal,
            "num_forged": num_forged,
            **eval_metrics,
        }

        print(f"Results for {tag}:")
        for k, v in eval_metrics.items():
            if k.endswith("_mae"):
                print(f"  {k:25s}: {v:.4f}")

    # -------------------------------------------------------------
    # Step 5: Sweep 2 — Position Scaling (N = 350 -> 700 -> 1,400)
    # Compare 0% vs 15% forged across scale
    # -------------------------------------------------------------
    print("\n" + "=" * 80)
    print("[Step 5/5] SWEEP 2: POSITION SCALING (N = 350 -> 700 -> 1,400)")
    print("Testing Baseline (0%) vs Adversarial (15%) across scale")
    print("=" * 80)

    n_sizes = [350, 700, 1400]
    scaling_results = {}
    scaling_models = {}

    for n in n_sizes:
        scaling_results[f"N{n}"] = {}
        for is_adv in [False, True]:
            frac = 0.15 if is_adv else 0.0
            tag = f"model_N{n}_{'adv' if is_adv else 'base'}"
            model_save_path = os.path.join(exp_dir, f"{tag}.pt")

            num_forged = int(n * frac)
            num_normal = n - num_forged

            train_positions = pool_normal[:num_normal] + pool_forged[:num_forged]
            rng = random.Random(seed)
            rng.shuffle(train_positions)

            train_ds = ChessValueDataset(train_positions)
            print(f"\n--- Training {tag} ({num_normal} normal + {num_forged} forged = {len(train_ds)} total) ---")

            torch.manual_seed(seed)
            model = SmallValueNet()
            train_value_network(
                model=model,
                train_dataset=train_ds,
                epochs=epochs,
                batch_size=batch_size,
                lr=lr,
                save_path=model_save_path,
            )

            scaling_models[(n, is_adv)] = model_save_path
            eval_metrics = evaluate_all_benchmarks(model)
            scaling_results[f"N{n}"]["adversarial" if is_adv else "baseline"] = {
                "n": n,
                "forged_fraction": frac,
                **eval_metrics,
            }

    # -------------------------------------------------------------
    # Step 6: High-Sample Parallel Tournament Match
    # 200 Games: N=700 Baseline (F00) vs N=700 Adversarial (F15)
    # -------------------------------------------------------------
    print("\n" + "=" * 80)
    print(f"[Tournament] HIGH-SAMPLE PARALLEL TOURNAMENT ({match_games} GAMES)")
    print("Engine A: N=700 Baseline (0% Forged) vs Engine B: N=700 Adversarial (15% Forged)")
    print(f"Fixed Compute Budget: {fixed_nodes} nodes/move across 8 cores")
    print("=" * 80)

    base_model_path = models_sweep1[0.0]
    adv_model_path = models_sweep1[0.15]

    runner = ParallelMatchRunner(
        model_path_a=base_model_path,
        model_path_b=adv_model_path,
        fixed_nodes=fixed_nodes,
        max_moves=70,
    )

    match_stats = runner.run_match(num_games=match_games)
    print("\n" + match_stats.summary("N=700 Baseline (0% Forged)", "N=700 Adversarial (15% Forged)"))

    # Save complete experimental results
    summary_data = {
        "experiment_id": "E001_1_robustness_replication",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "config": {
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "fixed_nodes": fixed_nodes,
            "match_games": match_games,
        },
        "sweep_1_forged_fraction_dose_response": fraction_results,
        "sweep_2_position_scaling": scaling_results,
        "tournament_match_results": {
            "total_games": match_stats.total_games,
            "baseline_wins": match_stats.wins_a,
            "adversarial_wins": match_stats.wins_b,
            "draws": match_stats.draws,
            "baseline_score": match_stats.score_a,
            "adversarial_score": match_stats.score_b,
            "elo_diff_adv_vs_base": match_stats.elo_diff_b_vs_a,
            "elo_ci_95": match_stats.elo_ci_95,
        },
    }

    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=2)

    print(f"\n[E001.1 Completed] Comprehensive results saved to: {results_path}")
    return summary_data


if __name__ == "__main__":
    run_robustness_sprint()
