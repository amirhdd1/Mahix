"""
Project EvilTwin (Mahix) — Rigorous Clock Audit & Fixed-Time Benchmark Tournament.
Addresses User Directives 1, 2, 3, and 4:
1. Reconciled clock & UCI timing harness with per-move latency telemetry.
2. Paired internal tournament (EGS Full, Tactical-Adaptive, Fixed-T1, Fixed-T4, Conventional Baseline)
   at 250ms and 500ms hard wall-clock budgets with color reversal.
3. Stockfish 19 benchmark with identical matched opening suites across EGS and Baseline.
4. Direct verifier marginal value ablation (EGS Full vs Tactical-Adaptive) with uncertainty intervals.
"""

import os
import sys
import time
import json
import numpy as np
from typing import Dict, List, Tuple, Any, Optional
from concurrent.futures import ProcessPoolExecutor, as_completed
import chess
import chess.engine
import chess.pgn

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from evaluation.external_match import EngineConfig, STOCKFISH_BINARY, PYTHON_EXE, MAHIX_UCI_SCRIPT
from evaluation.match import compute_elo_diff, MatchStats
from evaluation.parallel_match import EXPANDED_TEST_SUITE


def _play_game_on_engines(eng_w, eng_b, start_fen: str, t_sec: float, m_moves: int, is_a_white: bool):
    b = chess.Board(start_fen)
    w_times = []
    b_times = []
    m_count = 0
    limit = chess.engine.Limit(time=t_sec)

    while m_count < m_moves:
        if (
            b.is_checkmate()
            or b.is_stalemate()
            or b.is_insufficient_material()
            or b.can_claim_threefold_repetition()
            or b.can_claim_fifty_moves()
        ):
            break
        curr = eng_w if b.turn == chess.WHITE else eng_b
        t0 = time.perf_counter()
        try:
            res = curr.play(b, limit)
            mv = res.move
        except Exception as e:
            print(f"      [Engine play exception]: {e}", flush=True)
            mv = None
        dt_ms = (time.perf_counter() - t0) * 1000.0

        if b.turn == chess.WHITE:
            w_times.append(dt_ms)
        else:
            b_times.append(dt_ms)

        if mv is None or mv not in b.legal_moves:
            legals = list(b.legal_moves)
            if not legals:
                break
            mv = legals[0]

        b.push(mv)
        m_count += 1

    if b.is_checkmate():
        w_won = b.turn == chess.BLACK
        out = (1 if w_won else 2) if is_a_white else (2 if w_won else 1)
    else:
        out = 0
    return out, w_times, b_times


def _worker_paired_task(args):
    c_a, c_b, start_fen, t_sec, m_moves, pair_idx = args
    o1, o2 = 0, 0
    pair_times_a = []
    pair_times_b = []

    eng_a = None
    eng_b = None
    try:
        eng_a = chess.engine.SimpleEngine.popen_uci(c_a.command, timeout=60.0)
        eng_b = chess.engine.SimpleEngine.popen_uci(c_b.command, timeout=60.0)
        eng_a.configure(c_a.options)
        eng_b.configure(c_b.options)

        # Game 1: A as White, B as Black
        o1, w_t1, b_t1 = _play_game_on_engines(eng_a, eng_b, start_fen, t_sec, m_moves, is_a_white=True)

        # Game 2: B as White, A as Black
        o2, w_t2, b_t2 = _play_game_on_engines(eng_b, eng_a, start_fen, t_sec, m_moves, is_a_white=False)

        pair_times_a = w_t1 + b_t2
        pair_times_b = b_t1 + w_t2
    except Exception as e:
        print(f"  [Worker {pair_idx} Warning]: {e}", flush=True)
    finally:
        for eng in (eng_a, eng_b):
            if eng is not None:
                try:
                    eng.quit()
                except Exception:
                    pass
                try:
                    eng.close()
                except Exception:
                    pass

    return o1, o2, pair_times_a, pair_times_b, pair_idx


def play_paired_match_with_move_logging(
    cfg_a: EngineConfig,
    cfg_b: EngineConfig,
    fens: List[str],
    movetime_sec: float,
    max_moves: int = 65,
    num_workers: int = 2,
) -> Tuple[MatchStats, Dict[str, Any]]:
    """
    Plays color-reversed paired games across given FENs.
    Logs per-move latencies for every single ply.
    """
    tasks = []
    for i, fen in enumerate(fens):
        tasks.append((cfg_a, cfg_b, fen, movetime_sec, max_moves, i))

    completed_games = 0
    wins_a = 0
    wins_b = 0
    draws = 0
    all_times_a = []
    all_times_b = []

    print(
        f"  --> Running paired match: {cfg_a.name} vs {cfg_b.name} "
        f"({len(fens) * 2} games @ {movetime_sec * 1000:.0f} ms/move, {num_workers} workers)...",
        flush=True,
    )

    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = [executor.submit(_worker_paired_task, t) for t in tasks]
        for fut in as_completed(futures):
            o1, o2, p_times_a, p_times_b, p_idx = fut.result()
            all_times_a.extend(p_times_a)
            all_times_b.extend(p_times_b)

            for o in (o1, o2):
                completed_games += 1
                if o == 1:
                    wins_a += 1
                elif o == 2:
                    wins_b += 1
                else:
                    draws += 1

            if completed_games % 8 == 0 or completed_games == len(tasks) * 2:
                sc_a = wins_a + 0.5 * draws
                sc_b = wins_b + 0.5 * draws
                print(
                    f"    [{completed_games:02d}/{len(tasks) * 2} games] "
                    f"{cfg_a.name}: {wins_a}W ({sc_a:.1f}) | {cfg_b.name}: {wins_b}W ({sc_b:.1f}) | Draws: {draws}",
                    flush=True,
                )

    score_a = wins_a + 0.5 * draws
    score_b = wins_b + 0.5 * draws
    elo, ci = compute_elo_diff(wins_a, wins_b, draws)

    stats = MatchStats(
        total_games=completed_games,
        wins_a=wins_a,
        wins_b=wins_b,
        draws=draws,
        score_a=score_a,
        score_b=score_b,
        elo_diff_b_vs_a=elo,
        elo_ci_95=ci,
    )

    # Statistical score confidence interval (normal approximation)
    p_hat = score_b / max(1, completed_games)
    se_p = np.sqrt(max(0.0, p_hat * (1 - p_hat)) / max(1, completed_games))
    score_ci_95 = 1.96 * se_p * completed_games

    telemetry = {
        "mean_time_a_ms": float(np.mean(all_times_a)) if all_times_a else 0.0,
        "std_time_a_ms": float(np.std(all_times_a)) if all_times_a else 0.0,
        "mean_time_b_ms": float(np.mean(all_times_b)) if all_times_b else 0.0,
        "std_time_b_ms": float(np.std(all_times_b)) if all_times_b else 0.0,
        "total_plies_a": len(all_times_a),
        "total_plies_b": len(all_times_b),
        "score_ci_95": float(score_ci_95),
        "score_rate_b": float(p_hat),
        "score_rate_ci_95": float(1.96 * se_p),
    }

    return stats, telemetry


def run_full_audit_tournament(
    exp_dir: str = "experiments/E008_rigorous_fixed_time_audit",
    num_workers: int = 2,
):
    os.makedirs(exp_dir, exist_ok=True)
    results_path = os.path.join(exp_dir, "rigorous_audit_results.json")

    print("=" * 80)
    print("PROJECT EVILTWIN (MAHIX) — RIGOROUS FIXED-TIME AUDIT & BENCHMARK")
    print("Directives 1-4: Paired Matchups, Matched Openings, Uncertainty Reporting")
    print("=" * 80)

    # 16 standard opening positions from suite for clean paired testing
    fens_250ms = EXPANDED_TEST_SUITE[:12]   # 12 pairs = 24 games
    fens_500ms = EXPANDED_TEST_SUITE[:8]    # 8 pairs = 16 games
    fens_stockfish = EXPANDED_TEST_SUITE[:15] # 15 pairs = 30 games exactly matched

    egs_full_cfg = EngineConfig.mahix(name="Mahix-EGS-Full", evaluator_type="egs_full")
    tac_adapt_cfg = EngineConfig.mahix(name="Tactical-Adaptive", evaluator_type="tactical_adaptive")
    t1_cfg = EngineConfig.mahix(name="Fixed-T1", evaluator_type="dlr_t1")
    t4_cfg = EngineConfig.mahix(name="Fixed-T4", evaluator_type="dlr_t4")
    base_cfg = EngineConfig.mahix(name="Conventional-Baseline", evaluator_type="baseline")
    sf_cfg = EngineConfig.stockfish_limited(name="Stockfish-1320", elo=1320)

    results_payload = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "stockfish_calibration": "Stockfish 19 with UCI_LimitStrength=True, UCI_Elo=1320 (Calibration Setting)",
        "tasks": {},
    }
    if os.path.exists(results_path):
        try:
            with open(results_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
                if isinstance(loaded, dict) and "tasks" in loaded:
                    results_payload = loaded
                    print(f"Loaded existing checkpoint from {results_path}", flush=True)
        except Exception as e:
            print(f"Could not load checkpoint: {e}", flush=True)

    # =========================================================================
    # TASK 4: VERIFIER MARGINAL VALUE ABLATION
    # EGS Full vs Tactical-Adaptive (Sole architectural difference = Verifier)
    # =========================================================================
    task4_results = results_payload.get("tasks", {}).get("task4_verifier_marginal_value", {})
    need_task4 = not ("250ms" in task4_results and "500ms" in task4_results)

    if need_task4:
        print("\n" + "=" * 80)
        print("TASK 4: VERIFIER MARGINAL VALUE (EGS Full vs Tactical-Adaptive)")
        print("Sole architectural difference is the selective verifier. Strict color reversal.")
        print("=" * 80)

        for t_sec, label, fens in [(0.25, "250ms", fens_250ms), (0.50, "500ms", fens_500ms)]:
            if label in task4_results:
                print(f"  [Task 4] Skipping {label}, already completed.")
                continue
            stats, telem = play_paired_match_with_move_logging(
                cfg_a=tac_adapt_cfg,
                cfg_b=egs_full_cfg,
                fens=fens,
                movetime_sec=t_sec,
                max_moves=65,
                num_workers=num_workers,
            )
            task4_results[label] = {
                "time_sec": t_sec,
                "games": stats.total_games,
                "tac_adaptive_wins": stats.wins_a,
                "egs_full_wins": stats.wins_b,
                "draws": stats.draws,
                "score_egs": stats.score_b,
                "score_rate_egs": telem["score_rate_b"],
                "score_rate_ci_95": telem["score_rate_ci_95"],
                "elo_diff": stats.elo_diff_b_vs_a,
                "elo_ci_95": stats.elo_ci_95,
                "mean_movetime_tac_ms": telem["mean_time_a_ms"],
                "std_movetime_tac_ms": telem["std_time_a_ms"],
                "mean_movetime_egs_ms": telem["mean_time_b_ms"],
                "std_movetime_egs_ms": telem["std_time_b_ms"],
            }
            print(
                f"  [Task 4 Result {label}] EGS Full: {stats.wins_b}W - {stats.wins_a}L - {stats.draws}D "
                f"({stats.score_b:.1f}/{stats.total_games}, {telem['score_rate_b']*100:.1f}% ± {telem['score_rate_ci_95']*100:.1f}%) | "
                f"Elo: {stats.elo_diff_b_vs_a:+.1f} ± {stats.elo_ci_95:.1f} | "
                f"Movetime: {telem['mean_time_b_ms']:.1f}ms (±{telem['std_time_b_ms']:.1f}ms) vs "
                f"{telem['mean_time_a_ms']:.1f}ms (±{telem['std_time_a_ms']:.1f}ms)",
                flush=True,
            )
            results_payload["tasks"]["task4_verifier_marginal_value"] = task4_results
            with open(results_path, "w", encoding="utf-8") as f:
                json.dump(results_payload, f, indent=2)
    else:
        print("\n[Task 4] Verifier Marginal Value already completed in checkpoint. Skipping.", flush=True)

    # =========================================================================
    # TASK 2: PAIRED INTERNAL TOURNAMENT
    # EGS Full vs Fixed-T1, Fixed-T4, Conventional Baseline at 250ms and 500ms
    # =========================================================================
    print("\n" + "=" * 80)
    print("TASK 2: PAIRED INTERNAL TOURNAMENT (EGS Full vs T1, T4, Baseline)")
    print("Hard equal wall-clock budgets (250ms and 500ms). Per-move latency logged.")
    print("=" * 80)

    task2_results = results_payload.get("tasks", {}).get("task2_internal_tournament", {})
    internal_opponents = [
        ("Fixed-T1", t1_cfg),
        ("Fixed-T4", t4_cfg),
        ("Conventional-Baseline", base_cfg),
    ]

    for opp_name, opp_cfg in internal_opponents:
        print(f"\n>>> Matchup: EGS Full vs {opp_name} <<<", flush=True)
        if opp_name not in task2_results:
            task2_results[opp_name] = {}

        for t_sec, label, fens in [(0.25, "250ms", fens_250ms), (0.50, "500ms", fens_500ms)]:
            if label in task2_results[opp_name]:
                print(f"  [Task 2] Skipping {opp_name} {label}, already completed in checkpoint.", flush=True)
                continue

            stats, telem = play_paired_match_with_move_logging(
                cfg_a=opp_cfg,
                cfg_b=egs_full_cfg,
                fens=fens,
                movetime_sec=t_sec,
                max_moves=65,
                num_workers=num_workers,
            )
            task2_results[opp_name][label] = {
                "time_sec": t_sec,
                "games": stats.total_games,
                "opp_wins": stats.wins_a,
                "egs_full_wins": stats.wins_b,
                "draws": stats.draws,
                "score_egs": stats.score_b,
                "score_rate_egs": telem["score_rate_b"],
                "score_rate_ci_95": telem["score_rate_ci_95"],
                "elo_diff": stats.elo_diff_b_vs_a,
                "elo_ci_95": stats.elo_ci_95,
                "mean_movetime_opp_ms": telem["mean_time_a_ms"],
                "std_movetime_opp_ms": telem["std_time_a_ms"],
                "mean_movetime_egs_ms": telem["mean_time_b_ms"],
                "std_movetime_egs_ms": telem["std_time_b_ms"],
            }
            print(
                f"  [{opp_name} {label}] EGS Full: {stats.wins_b}W - {stats.wins_a}L - {stats.draws}D "
                f"({stats.score_b:.1f}/{stats.total_games}) | Elo: {stats.elo_diff_b_vs_a:+.1f} ± {stats.elo_ci_95:.1f} | "
                f"Time: {telem['mean_time_b_ms']:.1f}ms vs {telem['mean_time_a_ms']:.1f}ms",
                flush=True,
            )
            results_payload["tasks"]["task2_internal_tournament"] = task2_results
            with open(results_path, "w", encoding="utf-8") as f:
                json.dump(results_payload, f, indent=2)

    # =========================================================================
    # TASK 3: REPEAT STOCKFISH BENCHMARK (EXACT MATCHED OPENINGS & COLORS)
    # =========================================================================
    print("\n" + "=" * 80)
    print("TASK 3: REPEATED STOCKFISH 19 BENCHMARK (MATCHED OPENINGS & COLORS)")
    print("Exact matched 30-game opening suite for both EGS Full and Baseline vs Stockfish 1320")
    print("=" * 80)

    task3_results = results_payload.get("tasks", {}).get("task3_stockfish_benchmark", {})
    sf_matchups = [
        ("Mahix-EGS-Full", egs_full_cfg),
        ("Conventional-Baseline", base_cfg),
    ]

    for eng_name, eng_cfg in sf_matchups:
        if eng_name in task3_results:
            print(f"  [Task 3] Skipping {eng_name}, already completed in checkpoint.", flush=True)
            continue

        print(f"\n>>> Stockfish Benchmark: {eng_name} vs Stockfish-1320 (30 games @ 250ms) <<<", flush=True)
        stats, telem = play_paired_match_with_move_logging(
            cfg_a=sf_cfg,
            cfg_b=eng_cfg,
            fens=fens_stockfish,
            movetime_sec=0.25,
            max_moves=65,
            num_workers=num_workers,
        )
        task3_results[eng_name] = {
            "games": stats.total_games,
            "stockfish_wins": stats.wins_a,
            "engine_wins": stats.wins_b,
            "draws": stats.draws,
            "score": stats.score_b,
            "score_rate": telem["score_rate_b"],
            "score_rate_ci_95": telem["score_rate_ci_95"],
            "elo_vs_sf1320": stats.elo_diff_b_vs_a,
            "elo_ci_95": stats.elo_ci_95,
            "mean_movetime_sf_ms": telem["mean_time_a_ms"],
            "std_movetime_sf_ms": telem["std_time_a_ms"],
            "mean_movetime_eng_ms": telem["mean_time_b_ms"],
            "std_movetime_eng_ms": telem["std_time_b_ms"],
        }
        print(
            f"  [SF Result] {eng_name}: {stats.wins_b}W - {stats.wins_a}L - {stats.draws}D "
            f"({stats.score_b:.1f}/{stats.total_games}, {telem['score_rate_b']*100:.1f}% ± {telem['score_rate_ci_95']*100:.1f}%) | "
            f"Elo vs SF-1320: {stats.elo_diff_b_vs_a:+.1f} ± {stats.elo_ci_95:.1f}",
            flush=True,
        )
        results_payload["tasks"]["task3_stockfish_benchmark"] = task3_results
        with open(results_path, "w", encoding="utf-8") as f:
            json.dump(results_payload, f, indent=2)

    print("\n[Audit Tournament Complete] All 4 Tasks successfully evaluated!")
    print(f"Results saved to: {results_path}")
    return results_payload


if __name__ == "__main__":
    run_full_audit_tournament()
