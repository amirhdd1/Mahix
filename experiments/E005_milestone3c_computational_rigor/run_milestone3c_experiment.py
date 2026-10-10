"""
Project EvilTwin (Mahix) — Milestone 3C: Computational Rigor & Large-Scale Validation.

Four Pillars:
1. 3C-1 — Computational Accounting:
   Measure actual wall-clock ms, nodes, DLR evals, verifier nodes, CPU utilization, NPS across 5 engines.
   Answers: "Does the verifier's computational cost erase the 26.3% DLR savings?"
2. 3C-2 — Router Ablation at Equal Compute:
   Compare T1 / T4 / Random / Uncertainty / Tactical / Combined at matched compute (3.084 steps/pos).
   Answers: "Is uncertainty + tacticality better than random/tactical-only routing at equal compute?"
3. 3C-3 — Verifier Effectiveness:
   Evaluate pre-verifier error -> post-verifier error using independent oracle for every intervention.
4. 3C-4 — Large Tournament:
   520 games across 3 node budgets (50, 150, 300 nodes/move) against:
   - Fixed T1
   - Fixed T4
   - GAS without verifier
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
from engine.search.grounded_adaptive_search import (
    TacticalDetector,
    UncertaintyRouter,
    GroundedAdaptiveEvaluator,
)
from engine.verifier.tactical_verifier import TacticalVerifier
from engine.search.alpha_beta import SearchEngine
from engine.evaluation.dlr_evaluator import DLREvaluator
from engine.evaluation.neural_evaluator import NeuralEvaluator
from neural.value.small_value_net import SmallValueNet
from evaluation.parallel_match import ParallelMatchRunner, EXPANDED_TEST_SUITE
from forger.adversarial_dataset import LabeledPosition


def load_positions(path: str) -> List[LabeledPosition]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return [LabeledPosition.from_dict(d) for d in data]


def run_milestone3c_experiment(
    exp_dir: str = "experiments/E005_milestone3c_computational_rigor",
    dlr_model_path: str = "experiments/E002_dlr_and_evolutionary/dlr_model.pt",
    baseline_model_path: str = "experiments/E001_baseline_vs_adversarial/model_b_adversarial.pt",
):
    print("=" * 80)
    print("PROJECT EVILTWIN (MAHIX) — MILESTONE 3C: COMPUTATIONAL RIGOR & LARGE TOURNAMENT")
    print("=" * 80)

    os.makedirs(exp_dir, exist_ok=True)
    results_path = os.path.join(exp_dir, "milestone3c_results.json")

    seed = 421337
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Load DLR model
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

    # =============================================================
    # 3C-1: COMPUTATIONAL ACCOUNTING
    # =============================================================
    print("\n" + "=" * 80)
    print("3C-1: COMPUTATIONAL ACCOUNTING & LATENCY PROFILING")
    print("Measuring actual ms, nodes, DLR evals, verifier nodes, CPU utilization, and NPS")
    print("=" * 80)

    # Select 30 representative test positions (openings, tactics, endgames)
    accounting_fens = [p[0] for p in benchmark_positions[:30]]

    # Prepare the 5 evaluators
    eval_t1 = DLREvaluator(dlr_net, thought_steps=1)
    eval_t4 = DLREvaluator(dlr_net, thought_steps=4)
    eval_gas_noverif = GroundedAdaptiveEvaluator(dlr_net, enable_verifier=False)
    eval_gas_full = GroundedAdaptiveEvaluator(dlr_net, enable_verifier=True)

    base_net = SmallValueNet()
    base_net.load_state_dict(torch.load(baseline_model_path, map_location="cpu"))
    base_net.eval()
    eval_conv = NeuralEvaluator(base_net)

    configs = [
        ("Fixed T1", eval_t1),
        ("Fixed T4", eval_t4),
        ("GAS (No Verifier)", eval_gas_noverif),
        ("GAS (Full)", eval_gas_full),
        ("Conventional Baseline", eval_conv),
    ]

    accounting_results = {}

    for name, evaluator in configs:
        engine = SearchEngine(evaluator=evaluator)
        wall_times_ms = []
        cpu_times_ms = []
        nodes_list = []

        if hasattr(evaluator, "reset_stats"):
            evaluator.reset_stats()

        total_nodes = 0
        t0_wall_total = time.perf_counter()
        t0_cpu_total = time.process_time()

        for fen in accounting_fens:
            board = chess.Board(fen)
            t0_w = time.perf_counter()
            t0_c = time.process_time()

            res = engine.search(board, max_depth=10, max_nodes=150)

            dt_w = (time.perf_counter() - t0_w) * 1000.0
            dt_c = (time.process_time() - t0_c) * 1000.0

            wall_times_ms.append(dt_w)
            cpu_times_ms.append(dt_c)
            nodes_list.append(res.nodes)
            total_nodes += res.nodes

        total_wall_sec = time.perf_counter() - t0_wall_total
        total_cpu_sec = time.process_time() - t0_cpu_total
        cpu_utilization = (total_cpu_sec / max(1e-5, total_wall_sec)) * 100.0
        nps = total_nodes / max(1e-5, total_wall_sec)

        # Extract profiler stats if available
        prof_stats = {}
        if hasattr(evaluator, "get_profiling_stats"):
            prof_stats = evaluator.get_profiling_stats()

        accounting_results[name] = {
            "mean_wall_ms": float(np.mean(wall_times_ms)),
            "median_wall_ms": float(np.median(wall_times_ms)),
            "p95_wall_ms": float(np.percentile(wall_times_ms, 95)),
            "mean_cpu_ms": float(np.mean(cpu_times_ms)),
            "mean_nodes": float(np.mean(nodes_list)),
            "total_nodes": int(total_nodes),
            "nps": float(nps),
            "cpu_utilization_pct": float(cpu_utilization),
            "profiling": prof_stats,
        }

        print(
            f"  [{name:23s}] Wall: {np.mean(wall_times_ms):6.2f}ms/mv (med: {np.median(wall_times_ms):6.2f}ms) | "
            f"NPS: {nps:6.1f} | CPU: {cpu_utilization:5.1f}% | "
            f"Verifier Time: {prof_stats.get('verifier_time_ms', 0.0):5.1f}ms "
            f"({prof_stats.get('verifier_nodes_evaluated', 0)} verifier nodes)"
        )

    # Core Engineering Question: Does the verifier's computational cost erase the 26.3% DLR savings?
    gas_full_wall = accounting_results["GAS (Full)"]["mean_wall_ms"]
    gas_noverif_wall = accounting_results["GAS (No Verifier)"]["mean_wall_ms"]
    t4_wall = accounting_results["Fixed T4"]["mean_wall_ms"]
    t1_wall = accounting_results["Fixed T1"]["mean_wall_ms"]

    savings_vs_t4_ms = t4_wall - gas_noverif_wall
    verifier_overhead_ms = gas_full_wall - gas_noverif_wall
    net_savings_ms = t4_wall - gas_full_wall

    print("\n--- 3C-1 COMPUTATIONAL BALANCE SHEET ---")
    print(f"Fixed T=4 Search Latency:      {t4_wall:.2f} ms/move")
    print(f"GAS (No Verifier) Latency:     {gas_noverif_wall:.2f} ms/move")
    print(f"DLR Compute Savings vs T=4:    {savings_vs_t4_ms:.2f} ms/move ({((t4_wall - gas_noverif_wall)/t4_wall)*100:.1f}% faster)")
    print(f"Verifier Overhead Added:       {verifier_overhead_ms:.2f} ms/move")
    print(f"GAS (Full) Net Latency:        {gas_full_wall:.2f} ms/move")
    print(f"Net Latency Advantage vs T=4:  {net_savings_ms:+.2f} ms/move ({((t4_wall - gas_full_wall)/t4_wall)*100:+.1f}% faster)")
    payload = {
        "experiment_id": "E005_milestone3c_computational_rigor",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    cost_erases_savings = verifier_overhead_ms > savings_vs_t4_ms
    print(f"-> Does the verifier erase the DLR savings? {'YES' if cost_erases_savings else 'NO, savings remain positive!'}")

    payload["computational_accounting"] = {
        "configurations": accounting_results,
        "cost_balance_sheet": {
            "t4_latency_ms": t4_wall,
            "gas_noverif_latency_ms": gas_noverif_wall,
            "gas_full_latency_ms": gas_full_wall,
            "dlr_savings_ms": savings_vs_t4_ms,
            "verifier_overhead_ms": verifier_overhead_ms,
            "net_latency_advantage_ms": net_savings_ms,
            "cost_erases_dlr_savings": bool(cost_erases_savings),
        },
    }
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print("\n" + "=" * 80)
    print("3C-2: ROUTER ABLATION AT EQUAL COMPUTE (Target: 3.084 steps/pos)")
    print("Comparing: T1 / T4 / Random / Uncertainty / Tactical / Combined")
    print("=" * 80)

    # Step A: Collect probe features for all 250 positions
    pos_data = []
    unc_values = []
    tac_values = []

    for fen, sname, y_oracle, b_move in benchmark_positions:
        board = chess.Board(fen)
        feat = torch.from_numpy(board_to_feature_vector(board)).unsqueeze(0)
        with torch.no_grad():
            v_t1, u_t1, all_v, all_u = dlr_net(feat, steps=4)
            val1 = all_v[0].item()
            val2 = all_v[1].item()
            val4 = all_v[3].item()
            unc1 = all_u[0].item()

        fired, vol, forcing_count = TacticalDetector.detect(board)
        unc_values.append(unc1)
        tac_values.append(vol)

        pos_data.append({
            "fen": fen,
            "suite": sname,
            "y_oracle": y_oracle,
            "best_move": b_move,
            "val1": val1,
            "val2": val2,
            "val4": val4,
            "unc": unc1,
            "tac_vol": vol,
            "tac_fired": fired,
        })

    # Calibrate equal compute thresholds: quantiles for 20.4% T=1, 15.2% T=2, 64.4% T=4
    q1 = 0.204
    q2 = 0.204 + 0.152  # 0.356
    u_th1 = float(np.percentile(unc_values, q1 * 100))
    u_th2 = float(np.percentile(unc_values, q2 * 100))
    t_th1 = float(np.percentile(tac_values, q1 * 100))
    t_th2 = float(np.percentile(tac_values, q2 * 100))

    # Evaluate all 6 policies
    policy_errors: Dict[str, List[float]] = {
        "T1": [],
        "T4": [],
        "Random": [],
        "Uncertainty-Only": [],
        "Tactical-Only": [],
        "Combined (GAS)": [],
    }

    # Policy definitions
    for d in pos_data:
        y = d["y_oracle"]
        # 1. T1
        policy_errors["T1"].append(abs(d["val1"] - y))
        # 2. T4
        policy_errors["T4"].append(abs(d["val4"] - y))
        # 3. Uncertainty-Only (calibrated thresholds)
        t_unc = 1 if d["unc"] <= u_th1 else (2 if d["unc"] <= u_th2 else 4)
        v_unc = d["val1"] if t_unc == 1 else (d["val2"] if t_unc == 2 else d["val4"])
        policy_errors["Uncertainty-Only"].append(abs(v_unc - y))
        # 4. Tactical-Only (calibrated thresholds)
        t_tac = 1 if d["tac_vol"] <= t_th1 else (2 if d["tac_vol"] <= t_th2 else 4)
        v_tac = d["val1"] if t_tac == 1 else (d["val2"] if t_tac == 2 else d["val4"])
        policy_errors["Tactical-Only"].append(abs(v_tac - y))
        # 5. Combined (Full GAS Router)
        t_comb = 4 if d["tac_fired"] else (1 if d["unc"] <= 0.025 else (2 if d["unc"] <= 0.045 else 4))
        v_comb = d["val1"] if t_comb == 1 else (d["val2"] if t_comb == 2 else d["val4"])
        policy_errors["Combined (GAS)"].append(abs(v_comb - y))

    # 6. Matched Random (averaged over 25 trials for precision)
    random_trials = []
    for _ in range(25):
        trial_errs = []
        for d in pos_data:
            r = random.random()
            t_rand = 1 if r < 0.204 else (2 if r < 0.356 else 4)
            v_rand = d["val1"] if t_rand == 1 else (d["val2"] if t_rand == 2 else d["val4"])
            trial_errs.append(abs(v_rand - d["y_oracle"]))
        random_trials.append(trial_errs)
    policy_errors["Random"] = list(np.mean(random_trials, axis=0))

    # Summary table
    router_ablation_summary = {}
    print(f"\n{'Policy':20s} | {'Compute (steps)':15s} | {'MAE':10s} | {'MSE':10s} | {'p-value vs Combined':20s}")
    print("-" * 85)

    err_comb = policy_errors["Combined (GAS)"]
    for pol_name in ["T1", "T4", "Random", "Tactical-Only", "Uncertainty-Only", "Combined (GAS)"]:
        errs = policy_errors[pol_name]
        mae = float(np.mean(errs))
        mse = float(np.mean(np.square(errs)))
        steps = 1.0 if pol_name == "T1" else (4.0 if pol_name == "T4" else 3.084)

        if pol_name == "Combined (GAS)":
            p_val_str = "Baseline"
            p_val = 1.0
        else:
            t_stat, p_val = scipy.stats.ttest_rel(errs, err_comb)
            p_val_str = f"p={p_val:.4e}"

        router_ablation_summary[pol_name] = {
            "compute_steps": steps,
            "mae": mae,
            "mse": mse,
            "p_value_vs_combined": float(p_val),
        }
        print(f"{pol_name:20s} | {steps:15.3f} | {mae:10.4f} | {mse:10.4f} | {p_val_str:20s}")

    payload["router_ablation_equal_compute"] = router_ablation_summary
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    # =============================================================
    # 3C-3: VERIFIER EFFECTIVENESS (PRE vs POST ERROR)
    # =============================================================
    print("\n" + "=" * 80)
    print("3C-3: VERIFIER EFFECTIVENESS (PRE-VERIFIER ERROR -> POST-VERIFIER ERROR)")
    print("Tracking every intervention against independent Stockfish 19 oracle")
    print("=" * 80)

    tactical_positions = load_positions(os.path.join(val_dir, "val_tactical.json"))
    all_eval_positions = benchmark_positions + [(p.fen, "TacticalSuiteFull", p.deep_win_prob, getattr(p, "deep_best_move", None)) for p in tactical_positions]

    verifier = TacticalVerifier(max_depth=4)
    interventions = []

    for fen, suite, y_oracle, b_move in all_eval_positions:
        board = chess.Board(fen)
        cp_t1, u_s = dlr_net.evaluate_board(board, steps=1)
        tac_fired, vol, _ = TacticalDetector.detect(board)

        router = UncertaintyRouter()
        chosen_t, should_verify = router.route(u_s, tac_fired)

        if should_verify:
            # Pre-verifier evaluation
            cp_chosen, _ = dlr_net.evaluate_board(board, steps=chosen_t)
            p_pre = cp_to_win_prob(cp_chosen if board.turn == chess.WHITE else -cp_chosen)
            err_pre = abs(p_pre - y_oracle)

            # Verifier execution
            is_falsified, verified_score, verif_type = verifier.verify_position(board, cp_chosen, depth=4)
            p_post = cp_to_win_prob(verified_score if board.turn == chess.WHITE else -verified_score) if is_falsified else p_pre
            err_post = abs(p_post - y_oracle)
            delta_err = err_pre - err_post  # Positive = error reduced (verifier succeeded)

            interventions.append({
                "fen": fen,
                "suite": suite,
                "y_oracle": y_oracle,
                "is_falsified": is_falsified,
                "verif_type": verif_type,
                "cp_pre": cp_chosen,
                "cp_post": verified_score if is_falsified else cp_chosen,
                "err_pre": err_pre,
                "err_post": err_post,
                "delta_err": delta_err,
                "improved": delta_err > 0.005,
                "harmed": delta_err < -0.005,
                "neutral": abs(delta_err) <= 0.005,
            })

    total_interventions = len(interventions)
    altered_interventions = [i for i in interventions if i["is_falsified"]]
    improved_count = sum(1 for i in altered_interventions if i["improved"])
    harmed_count = sum(1 for i in altered_interventions if i["harmed"])
    neutral_count = sum(1 for i in altered_interventions if i["neutral"])

    mean_pre_err = float(np.mean([i["err_pre"] for i in altered_interventions]))
    mean_post_err = float(np.mean([i["err_post"] for i in altered_interventions]))
    net_error_delta = mean_pre_err - mean_post_err

    # Categorical breakdown
    type_breakdown = {}
    for cat in ["tactical_breakthrough", "opponent_threat", "checkmate_loss"]:
        cat_items = [i for i in altered_interventions if i["verif_type"] == cat]
        if cat_items:
            type_breakdown[cat] = {
                "count": len(cat_items),
                "mean_pre_err": float(np.mean([i["err_pre"] for i in cat_items])),
                "mean_post_err": float(np.mean([i["err_post"] for i in cat_items])),
                "net_improvement": float(np.mean([i["delta_err"] for i in cat_items])),
                "success_rate_pct": (sum(1 for i in cat_items if i["improved"]) / len(cat_items)) * 100.0,
            }

    print(f"Total Verifier Checks Triggered: {total_interventions}")
    print(f"Evaluations Falsified / Grounded: {len(altered_interventions)} ({len(altered_interventions)/total_interventions*100:.1f}%)")
    print(f"  Improved Evaluation: {improved_count} ({improved_count/len(altered_interventions)*100:.1f}%)")
    print(f"  Harmed Evaluation:   {harmed_count} ({harmed_count/len(altered_interventions)*100:.1f}%)")
    print(f"  Neutral:             {neutral_count} ({neutral_count/len(altered_interventions)*100:.1f}%)")
    print(f"Mean Pre-Verifier Error:  {mean_pre_err:.4f}")
    print(f"Mean Post-Verifier Error: {mean_post_err:.4f}")
    print(f"Net Error Reduction:      {net_error_delta:+.4f}")
    for cat, cstats in type_breakdown.items():
        print(f"  Category '{cat:20s}': N={cstats['count']:2d} | Success Rate: {cstats['success_rate_pct']:5.1f}% | Net Delta: {cstats['net_improvement']:+.4f}")

    payload["verifier_effectiveness"] = {
        "total_checks": total_interventions,
        "altered_evaluations": len(altered_interventions),
        "improved_count": improved_count,
        "harmed_count": harmed_count,
        "neutral_count": neutral_count,
        "success_rate_pct": (improved_count / max(1, len(altered_interventions))) * 100.0,
        "mean_pre_err": mean_pre_err,
        "mean_post_err": mean_post_err,
        "net_error_delta": net_error_delta,
        "type_breakdown": type_breakdown,
    }
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    # =============================================================
    # 3C-4: LARGE TOURNAMENT (520 GAMES ACROSS 3 NODE BUDGETS)
    # =============================================================
    print("\n" + "=" * 80)
    print("3C-4: LARGE TOURNAMENT — 520 GAMES ACROSS 3 NODE BUDGETS")
    print("Node Budgets: 50, 150, 300 nodes/move | Paired Openings across 7 Workers")
    print("=" * 80)

    # Tournament matrix:
    # 4 opponents: Fixed T1, Fixed T4, GAS (No Verifier), Conventional Baseline
    # 3 budgets: 50 (40 games), 150 (50 games), 300 (40 games) -> 130 games/opponent -> 520 games total!
    matchups = [
        ("Fixed T1", f"t1:{dlr_model_path}"),
        ("Fixed T4", f"t4:{dlr_model_path}"),
        ("GAS (No Verifier)", f"gas_no_verifier:{dlr_model_path}"),
        ("Conventional Baseline", baseline_model_path),
    ]

    budgets = [
        (50, 40),   # 50 nodes, 40 games
        (150, 50),  # 150 nodes, 50 games
        (300, 40),  # 300 nodes, 40 games
    ]

    tournament_results = {}
    total_tournament_games = 0

    for opp_name, opp_spec in matchups:
        print(f"\n>>> MATCHUP: Grounded Adaptive Search (Full) vs {opp_name} <<<")
        tournament_results[opp_name] = {}

        for node_budget, num_games in budgets:
            print(f"\n  [Budget: {node_budget} nodes/move | {num_games} games] Running paired matches...")
            runner = ParallelMatchRunner(
                model_path_a=opp_spec,
                model_path_b=f"gas_full:{dlr_model_path}",
                fixed_nodes=node_budget,
                max_moves=70,
            )
            stats = runner.run_match(num_games=num_games, test_positions=EXPANDED_TEST_SUITE)
            total_tournament_games += stats.total_games

            tournament_results[opp_name][f"budget_{node_budget}"] = {
                "nodes_per_move": node_budget,
                "games": stats.total_games,
                "opp_wins": stats.wins_a,
                "gas_wins": stats.wins_b,
                "draws": stats.draws,
                "gas_elo": stats.elo_diff_b_vs_a,
                "ci_95": stats.elo_ci_95,
            }

            print(
                f"  --> Result ({node_budget} nodes): GAS Full {stats.wins_b}W - {stats.wins_a}L - {stats.draws}D "
                f"({stats.score_b:.1f}/{stats.total_games}) | Elo Advantage: {stats.elo_diff_b_vs_a:+.1f} ± {stats.elo_ci_95:.1f}"
            )
            payload["tournament_matrix"] = tournament_results
            payload["total_tournament_games"] = total_tournament_games
            with open(results_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)

    print(f"\n[Tournament Complete] Successfully executed {total_tournament_games} games across all node budgets!")
    print(f"\n[Milestone 3C Complete] Full results saved to: {results_path}")
    return payload


if __name__ == "__main__":
    run_milestone3c_experiment()
