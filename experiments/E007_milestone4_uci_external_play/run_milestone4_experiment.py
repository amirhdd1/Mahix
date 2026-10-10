"""
Project EvilTwin (Mahix) — Milestone 4: UCI & Fixed-Time External Evaluation.

Centerpiece: Fixed-Time External Play & Architecture Scaling under Wall-Clock Constraints.
1. Section 4A: UCI Protocol Compliance & Clock Adherence Benchmark.
2. Section 4B: Fixed-Time Frontier Tournament (EGS Full vs Fixed T1, Fixed T4, Tactical Adaptive, Baseline).
3. Section 4C: External Benchmark Play against Stockfish 19 (Calibrated Elo / LimitStrength).
"""

import os
import sys
import time
import json
import random
import numpy as np
import chess
import chess.engine

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from evaluation.external_match import ExternalMatchRunner, EngineConfig, STOCKFISH_BINARY
from evaluation.parallel_match import EXPANDED_TEST_SUITE


def run_milestone4_experiment(
    exp_dir: str = "experiments/E007_milestone4_uci_external_play",
    num_workers: int = 4,
):
    print("=" * 80)
    print("PROJECT EVILTWIN (MAHIX) — MILESTONE 4: UCI & FIXED-TIME EXTERNAL PLAY")
    print("Centerpiece: Evaluating Real-World Strength under Strict Wall-Clock Time Controls")
    print("=" * 80)

    os.makedirs(exp_dir, exist_ok=True)
    results_path = os.path.join(exp_dir, "milestone4_results.json")

    payload = {
        "experiment_id": "E007_milestone4_uci_external_play",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "stockfish_binary": STOCKFISH_BINARY,
        "external_engine": "Stockfish 19",
    }

    # =========================================================================
    # SECTION 4A: UCI CLOCK ADHERENCE BENCHMARK
    # =========================================================================
    print("\n" + "=" * 80)
    print("4A: UCI PROTOCOL COMPLIANCE & CLOCK ADHERENCE BENCHMARK")
    print("Testing Mahix response latency across fixed movetime budgets: 100ms, 250ms, 500ms, 1000ms")
    print("=" * 80)

    from engine.uci.uci_engine import UCIEngine
    mahix_cmd = [sys.executable, os.path.join(PROJECT_ROOT, "mahix_uci.py")]

    clock_test_budgets_ms = [100, 250, 500, 1000]
    test_fens = EXPANDED_TEST_SUITE[:8]
    clock_results = {}

    with chess.engine.SimpleEngine.popen_uci(mahix_cmd) as uci_eng:
        uci_eng.configure({"EvaluatorType": "egs_full", "Hash": 16})

        for budget_ms in clock_test_budgets_ms:
            latencies = []
            limit = chess.engine.Limit(time=budget_ms / 1000.0)

            for fen in test_fens:
                b = chess.Board(fen)
                t0 = time.perf_counter()
                res = uci_eng.play(b, limit)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                latencies.append(dt_ms)

            mean_lat = float(np.mean(latencies))
            std_lat = float(np.std(latencies))
            max_lat = float(np.max(latencies))
            ratio = mean_lat / budget_ms

            clock_results[f"{budget_ms}ms"] = {
                "target_ms": budget_ms,
                "mean_actual_ms": mean_lat,
                "std_ms": std_lat,
                "max_ms": max_lat,
                "adherence_ratio": ratio,
            }

            print(
                f"  [Target: {budget_ms:4d}ms] Actual Mean: {mean_lat:6.1f}ms | Std: {std_lat:5.1f}ms | "
                f"Max: {max_lat:6.1f}ms | Ratio: {ratio:.2f}x"
            )

    payload["clock_adherence_benchmark"] = clock_results
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    # =========================================================================
    # SECTION 4B: FIXED-TIME INTERNAL FRONTIER TOURNAMENT
    # =========================================================================
    print("\n" + "=" * 80)
    print("4B: FIXED-TIME INTERNAL FRONTIER TOURNAMENT")
    print("Comparing Champion EGS Full against: Fixed T1, Fixed T4, Tactical Adaptive, Baseline")
    print("Time Controls: 200 ms/move and 500 ms/move")
    print("=" * 80)

    champion_cfg = EngineConfig.mahix(name="Mahix-EGS-Full", evaluator_type="egs_full")

    internal_opponents = [
        ("Fixed-T1", EngineConfig.mahix(name="Fixed-T1", evaluator_type="dlr_t1")),
        ("Fixed-T4", EngineConfig.mahix(name="Fixed-T4", evaluator_type="dlr_t4")),
        ("Tactical-Adaptive", EngineConfig.mahix(name="Tactical-Adaptive", evaluator_type="tactical_adaptive")),
        ("Conventional-Baseline", EngineConfig.mahix(name="Conventional-Baseline", evaluator_type="baseline")),
    ]

    time_controls = [
        (0.20, "200ms", 24),  # 24 games per matchup
        (0.50, "500ms", 20),  # 20 games per matchup
    ]

    frontier_results = {}

    for opp_name, opp_cfg in internal_opponents:
        print(f"\n>>> FIXED-TIME MATCHUP: Mahix EGS Full vs {opp_name} <<<")
        frontier_results[opp_name] = {}

        for tc_sec, tc_label, num_games in time_controls:
            runner = ExternalMatchRunner(
                engine_a=opp_cfg,
                engine_b=champion_cfg,
                movetime_sec=tc_sec,
                max_moves=65,
                num_workers=num_workers,
            )
            stats, telem = runner.run_match(num_games=num_games)

            frontier_results[opp_name][tc_label] = {
                "time_control_sec": tc_sec,
                "games": stats.total_games,
                "opp_wins": stats.wins_a,
                "egs_wins": stats.wins_b,
                "draws": stats.draws,
                "egs_elo": stats.elo_diff_b_vs_a,
                "ci_95": stats.elo_ci_95,
                "mean_time_opp_ms": telem["mean_movetime_a_ms"],
                "mean_time_egs_ms": telem["mean_movetime_b_ms"],
            }

            print(
                f"  --> Result ({tc_label}): EGS Full {stats.wins_b}W - {stats.wins_a}L - {stats.draws}D "
                f"({stats.score_b:.1f}/{stats.total_games}) | Elo Advantage: {stats.elo_diff_b_vs_a:+.1f} ± {stats.elo_ci_95:.1f} | "
                f"Avg Time: {telem['mean_movetime_b_ms']:.0f}ms vs {telem['mean_movetime_a_ms']:.0f}ms"
            )

            payload["fixed_time_frontier_tournament"] = frontier_results
            with open(results_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)

    # =========================================================================
    # SECTION 4C: EXTERNAL BENCHMARK PLAY AGAINST STOCKFISH 19
    # =========================================================================
    print("\n" + "=" * 80)
    print("4C: EXTERNAL BENCHMARK PLAY AGAINST STOCKFISH 19")
    print("Testing Mahix EGS Full and Baseline against Stockfish (Calibrated Elo 1320)")
    print("=" * 80)

    sf_1320_cfg = EngineConfig.stockfish_limited(name="Stockfish-1320", elo=1320)
    stockfish_results = {}

    sf_matchups = [
        ("Mahix-EGS-Full", champion_cfg, 0.25, 24),
        ("Conventional-Baseline", EngineConfig.mahix(name="Conventional-Baseline", evaluator_type="baseline"), 0.25, 20),
    ]

    for eng_label, eng_cfg, tc_sec, num_games in sf_matchups:
        print(f"\n>>> EXTERNAL MATCH: {eng_label} vs Stockfish-1320 ({tc_sec*1000:.0f} ms/move) <<<")
        runner = ExternalMatchRunner(
            engine_a=sf_1320_cfg,
            engine_b=eng_cfg,
            movetime_sec=tc_sec,
            max_moves=65,
            num_workers=num_workers,
        )
        stats, telem = runner.run_match(num_games=num_games)

        stockfish_results[eng_label] = {
            "time_control_sec": tc_sec,
            "games": stats.total_games,
            "stockfish_wins": stats.wins_a,
            "engine_wins": stats.wins_b,
            "draws": stats.draws,
            "engine_elo_vs_sf": stats.elo_diff_b_vs_a,
            "ci_95": stats.elo_ci_95,
            "mean_time_sf_ms": telem["mean_movetime_a_ms"],
            "mean_time_engine_ms": telem["mean_movetime_b_ms"],
        }

        print(
            f"  --> Result vs Stockfish: {eng_label} {stats.wins_b}W - {stats.wins_a}L - {stats.draws}D "
            f"({stats.score_b:.1f}/{stats.total_games}) | Elo vs SF-1320: {stats.elo_diff_b_vs_a:+.1f} ± {stats.elo_ci_95:.1f}"
        )

        payload["stockfish_benchmark"] = stockfish_results
        with open(results_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    print("\n[Milestone 4 Complete] Successfully finished fixed-time external evaluation!")
    print(f"Results saved to: {results_path}")
    return payload


if __name__ == "__main__":
    run_milestone4_experiment()
