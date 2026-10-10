"""
Experiment E001: Baseline vs Adversarial Training (Sprint 1 Milestone).
Directly tests the core research question:
"Can the Evil Twin generate training examples that produce more Elo
per training position than ordinary positions?"
"""

import json
import os
import sys
import random
import time
import torch
import numpy as np

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from engine.evaluators import StockfishOracle
from engine.search.alpha_beta import SearchEngine
from engine.evaluation.neural_evaluator import NeuralEvaluator
from forger.adversarial_dataset import AdversarialDataPipeline
from neural.value.small_value_net import SmallValueNet
from training.dataset import ChessValueDataset
from training.train import train_value_network, evaluate_dataset
from evaluation.match import MatchRunner, STANDARD_TEST_SUITE


def run_experiment(
    total_train_positions: int = 350,
    adversarial_ratio: float = 0.15,
    val_positions: int = 60,
    num_seeds: int = 40,
    walks_per_seed: int = 5,
    epochs: int = 12,
    batch_size: int = 32,
    lr: float = 1e-3,
    fixed_nodes_per_move: int = 150,
    tournament_repeats: int = 1,
    exp_dir: str = "experiments/E001_baseline_vs_adversarial",
):
    print("=" * 70)
    print("PROJECT EVILTWIN (MAHIX) — SPRINT 1 EXPERIMENT E001")
    print("Testing Hypothesis: Adversarially Forged vs Ordinary Positions")
    print("=" * 70)

    os.makedirs(exp_dir, exist_ok=True)
    results_path = os.path.join(exp_dir, "results.json")

    # Set seeds for reproducibility
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    start_total_time = time.time()

    # Step 1: Initialize Oracle and Data Pipeline
    print("\n[Step 1/6] Initializing Stockfish Oracle & Data Pipeline...")
    with StockfishOracle() as oracle:
        pipeline = AdversarialDataPipeline(oracle=oracle)
        
        # Step 2: Generate Datasets
        print("\n[Step 2/6] Generating Normal and Adversarial-Forged Datasets...")
        train_norm_raw, train_adv_raw, val_norm_raw, val_adv_raw = pipeline.generate_datasets(
            total_train_positions=total_train_positions,
            adversarial_ratio=adversarial_ratio,
            val_positions=val_positions,
            num_seeds=num_seeds,
            walks_per_seed=walks_per_seed,
            save_dir="data",
        )

    # Step 3: Create PyTorch Datasets
    print("\n[Step 3/6] Vectorizing positions into PyTorch datasets...")
    train_norm_ds = ChessValueDataset(train_norm_raw)
    train_adv_ds = ChessValueDataset(train_adv_raw)
    val_norm_ds = ChessValueDataset(val_norm_raw)
    val_adv_ds = ChessValueDataset(val_adv_raw)

    print(f"Dataset A (Normal) size: {len(train_norm_ds)}")
    print(f"Dataset B (Adversarial-Augmented) size: {len(train_adv_ds)}")
    print(f"Validation Normal size: {len(val_norm_ds)}")
    print(f"Validation Adversarial size: {len(val_adv_ds)}")

    # Step 4: Train Model A (Trained exclusively on Normal positions)
    print("\n[Step 4/6] Training Model A (Normal Baseline Dataset)...")
    torch.manual_seed(seed)
    model_a = SmallValueNet()
    path_a = os.path.join(exp_dir, "model_a_normal.pt")
    history_a = train_value_network(
        model=model_a,
        train_dataset=train_norm_ds,
        val_normal_dataset=val_norm_ds,
        val_adv_dataset=val_adv_ds,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        save_path=path_a,
    )

    # Step 5: Train Model B (Trained on Adversarially-Augmented Dataset)
    print("\n[Step 5/6] Training Model B (Adversarially-Augmented Dataset)...")
    torch.manual_seed(seed)
    model_b = SmallValueNet()
    path_b = os.path.join(exp_dir, "model_b_adversarial.pt")
    history_b = train_value_network(
        model=model_b,
        train_dataset=train_adv_ds,
        val_normal_dataset=val_norm_ds,
        val_adv_dataset=val_adv_ds,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        save_path=path_b,
    )

    # Compare validation accuracy
    crit = torch.nn.MSELoss()
    val_norm_loader = torch.utils.data.DataLoader(val_norm_ds, batch_size=64, shuffle=False)
    val_adv_loader = torch.utils.data.DataLoader(val_adv_ds, batch_size=64, shuffle=False)

    val_a_on_norm = evaluate_dataset(model_a, val_norm_loader, crit)
    val_a_on_adv = evaluate_dataset(model_a, val_adv_loader, crit)

    val_b_on_norm = evaluate_dataset(model_b, val_norm_loader, crit)
    val_b_on_adv = evaluate_dataset(model_b, val_adv_loader, crit)

    print("\n" + "=" * 70)
    print("VALIDATION ACCURACY COMPARISON (Mean Absolute Error on Win Prob):")
    print(f"Normal Positions Validation:")
    print(f"  Model A (Normal):      MAE = {val_a_on_norm['mae']:.4f}")
    print(f"  Model B (Adversarial): MAE = {val_b_on_norm['mae']:.4f}")
    print(f"Adversarial Positions Validation:")
    print(f"  Model A (Normal):      MAE = {val_a_on_adv['mae']:.4f}")
    print(f"  Model B (Adversarial): MAE = {val_b_on_adv['mae']:.4f}")
    print("=" * 70)

    # Step 6: Fixed-Node Engine Tournament Match
    print(f"\n[Step 6/6] Conducting Head-to-Head Tournament at {fixed_nodes_per_move} nodes/move...")
    evaluator_a = NeuralEvaluator(model_a)
    evaluator_b = NeuralEvaluator(model_b)

    engine_a = SearchEngine(evaluator=evaluator_a)
    engine_b = SearchEngine(evaluator=evaluator_b)

    runner = MatchRunner(
        engine_a=engine_a,
        engine_b=engine_b,
        fixed_nodes=fixed_nodes_per_move,
        max_moves_per_game=80,
    )

    match_stats = runner.run_tournament(
        test_positions=STANDARD_TEST_SUITE,
        repeat=tournament_repeats,
    )

    print("\n" + match_stats.summary("Model A (Normal)", "Model B (Adversarial)"))

    total_time = time.time() - start_total_time

    # Save complete experiment results
    summary_data = {
        "experiment_id": "E001_baseline_vs_adversarial",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_time_seconds": total_time,
        "config": {
            "total_train_positions": total_train_positions,
            "adversarial_ratio": adversarial_ratio,
            "val_positions": val_positions,
            "epochs": epochs,
            "fixed_nodes_per_move": fixed_nodes_per_move,
            "tournament_repeats": tournament_repeats,
            "total_games": match_stats.total_games,
        },
        "validation_metrics": {
            "model_a_normal_dataset": {
                "val_normal_mae": val_a_on_norm["mae"],
                "val_adversarial_mae": val_a_on_adv["mae"],
            },
            "model_b_adversarial_dataset": {
                "val_normal_mae": val_b_on_norm["mae"],
                "val_adversarial_mae": val_b_on_adv["mae"],
            },
        },
        "tournament_results": {
            "total_games": match_stats.total_games,
            "model_a_wins": match_stats.wins_a,
            "model_b_wins": match_stats.wins_b,
            "draws": match_stats.draws,
            "score_model_a": match_stats.score_a,
            "score_model_b": match_stats.score_b,
            "elo_diff_b_vs_a": match_stats.elo_diff_b_vs_a,
            "elo_ci_95": match_stats.elo_ci_95,
        },
    }

    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=2)

    print(f"\n[Experiment Completed] Full results saved to: {results_path}")
    return summary_data


if __name__ == "__main__":
    run_experiment()
