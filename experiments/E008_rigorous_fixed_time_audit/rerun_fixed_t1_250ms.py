"""
Rerun Fixed-T1 vs Mahix-EGS-Full at 250ms with MoveOverhead and Monotonic Clock.
Logs per-opening pair game telemetry and resolves the legacy 266ms clock discrepancy.
"""

import os
import sys
import time
import json
import numpy as np
import chess
import chess.engine
from typing import Dict, List, Tuple, Any

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from evaluation.external_match import EngineConfig
from evaluation.parallel_match import EXPANDED_TEST_SUITE


def play_one_game(eng_w, eng_b, start_fen: str, movetime_sec: float = 0.25, max_moves: int = 65):
    board = chess.Board(start_fen)
    w_times = []
    b_times = []
    limit = chess.engine.Limit(time=movetime_sec)

    m_count = 0
    while m_count < max_moves:
        if (
            board.is_checkmate()
            or board.is_stalemate()
            or board.is_insufficient_material()
            or board.can_claim_threefold_repetition()
            or board.can_claim_fifty_moves()
        ):
            break
        curr = eng_w if board.turn == chess.WHITE else eng_b
        t0 = time.perf_counter()
        try:
            res = curr.play(board, limit)
            mv = res.move
        except Exception as e:
            mv = None
        dt_ms = (time.perf_counter() - t0) * 1000.0

        if board.turn == chess.WHITE:
            w_times.append(dt_ms)
        else:
            b_times.append(dt_ms)

        if mv is None or mv not in board.legal_moves:
            legals = list(board.legal_moves)
            if not legals:
                break
            mv = legals[0]

        board.push(mv)
        m_count += 1

    if board.is_checkmate():
        w_score = 1.0 if board.turn == chess.BLACK else 0.0
    else:
        w_score = 0.5
    return w_score, w_times, b_times


def run_fixed_t1_250ms_audit():
    fens = EXPANDED_TEST_SUITE[:12]  # 12 pairs = 24 games
    t1_cfg = EngineConfig.mahix(name="Fixed-T1", evaluator_type="dlr_t1")
    egs_cfg = EngineConfig.mahix(name="Mahix-EGS-Full", evaluator_type="egs_full")

    print("=" * 80)
    print("RERUNNING FIXED-T1 vs MAHIX-EGS-FULL (250 ms, 12 pairs = 24 games)")
    print("Testing with updated monotonic clock and MoveOverhead = 20ms")
    print("=" * 80)

    pair_results = []
    all_times_t1 = []
    all_times_egs = []

    for i, fen in enumerate(fens):
        print(f"  [Pair {i+1:02d}/12] ...", end="", flush=True)
        t1_proc = chess.engine.SimpleEngine.popen_uci(t1_cfg.command, timeout=60.0)
        egs_proc = chess.engine.SimpleEngine.popen_uci(egs_cfg.command, timeout=60.0)
        t1_proc.configure(t1_cfg.options)
        egs_proc.configure(egs_cfg.options)

        try:
            # Game 1: Fixed-T1 is White, EGS is Black
            sc_w1, t_t1_g1, t_egs_g1 = play_one_game(t1_proc, egs_proc, fen, 0.25)
            sc_t1_g1 = sc_w1
            sc_egs_g1 = 1.0 - sc_w1

            # Game 2: EGS is White, Fixed-T1 is Black
            sc_w2, t_egs_g2, t_t1_g2 = play_one_game(egs_proc, t1_proc, fen, 0.25)
            sc_egs_g2 = sc_w2
            sc_t1_g2 = 1.0 - sc_w2

            pair_egs = sc_egs_g1 + sc_egs_g2
            pair_t1 = sc_t1_g1 + sc_t1_g2

            all_times_t1.extend(t_t1_g1 + t_t1_g2)
            all_times_egs.extend(t_egs_g1 + t_egs_g2)

            pair_info = {
                "pair_index": i + 1,
                "game1_t1": sc_t1_g1,
                "game1_egs": sc_egs_g1,
                "game2_t1": sc_t1_g2,
                "game2_egs": sc_egs_g2,
                "pair_t1": pair_t1,
                "pair_egs": pair_egs,
            }
            pair_results.append(pair_info)
            print(f" EGS: {pair_egs:.1f}/2.0 | T1: {pair_t1:.1f}/2.0", flush=True)

        finally:
            for p in (t1_proc, egs_proc):
                try:
                    p.quit()
                except Exception:
                    pass
                try:
                    p.close()
                except Exception:
                    pass

    total_egs = sum(p["pair_egs"] for p in pair_results)
    total_t1 = sum(p["pair_t1"] for p in pair_results)

    pair_scores_egs = np.array([p["pair_egs"] for p in pair_results])
    n_pairs = len(pair_scores_egs)
    mean_pair = np.mean(pair_scores_egs)
    std_pair = np.std(pair_scores_egs, ddof=1)
    se_score_rate = (std_pair / np.sqrt(n_pairs)) / 2.0

    p_hat = total_egs / 24.0
    elo_diff = -400.0 * np.log10((1.0 - p_hat) / p_hat) if 0 < p_hat < 1 else 0.0

    res = {
        "budget_ms": 250,
        "pairs_played": n_pairs,
        "total_games": 24,
        "score_egs": total_egs,
        "score_t1": total_t1,
        "score_rate_egs": float(p_hat),
        "score_rate_se_cluster": float(se_score_rate),
        "elo_diff": float(elo_diff),
        "mean_movetime_t1_ms": float(np.mean(all_times_t1)),
        "std_movetime_t1_ms": float(np.std(all_times_t1)),
        "median_movetime_t1_ms": float(np.median(all_times_t1)),
        "p95_movetime_t1_ms": float(np.percentile(all_times_t1, 95)),
        "max_movetime_t1_ms": float(np.max(all_times_t1)),
        "mean_movetime_egs_ms": float(np.mean(all_times_egs)),
        "std_movetime_egs_ms": float(np.std(all_times_egs)),
        "median_movetime_egs_ms": float(np.median(all_times_egs)),
        "p95_movetime_egs_ms": float(np.percentile(all_times_egs, 95)),
        "max_movetime_egs_ms": float(np.max(all_times_egs)),
        "pair_results": pair_results,
    }

    out_file = os.path.join(PROJECT_ROOT, "experiments", "E008_rigorous_fixed_time_audit", "fixed_t1_250ms_rerun.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print("\n" + "=" * 80)
    print(f"RERUN COMPLETE:")
    print(f"  Score: EGS {total_egs:.1f} / 24 | Fixed-T1 {total_t1:.1f} / 24")
    print(f"  Fixed-T1 Movetime: Mean = {res['mean_movetime_t1_ms']:.1f} ms (±{res['std_movetime_t1_ms']:.1f} ms), Median = {res['median_movetime_t1_ms']:.1f} ms, p95 = {res['p95_movetime_t1_ms']:.1f} ms")
    print(f"  EGS Full Movetime: Mean = {res['mean_movetime_egs_ms']:.1f} ms (±{res['std_movetime_egs_ms']:.1f} ms), Median = {res['median_movetime_egs_ms']:.1f} ms, p95 = {res['p95_movetime_egs_ms']:.1f} ms")
    print("=" * 80)
    return res


if __name__ == "__main__":
    run_fixed_t1_250ms_audit()
