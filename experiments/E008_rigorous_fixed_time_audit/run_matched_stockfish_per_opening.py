"""
Project EvilTwin (Mahix) — Matched-Opening Stockfish 19 Benchmark.
Per-opening pair game logging, PGN generation, and paired statistical analysis.

Implements User Directives:
1. Recompute confidence intervals preserving matched-opening cluster structure.
2. Publish complete per-opening side-by-side results table.
3. Compute exact paired t-test and Wilcoxon signed-rank test.
4. Export full standard PGNs for all games.
"""

import os
import sys
import time
import json
import numpy as np
import scipy.stats as stats
import chess
import chess.engine
import chess.pgn
from typing import Dict, List, Tuple, Any

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from evaluation.external_match import EngineConfig, STOCKFISH_BINARY
from evaluation.parallel_match import EXPANDED_TEST_SUITE

OPENING_NAMES = [
    "Standard Startpos (ECO A00/C00)",
    "Open Game: 1.e4 e5 2.Nf3 Nc6 (ECO C44)",
    "Sicilian Defense: 1.e4 c5 (ECO B20)",
    "French Defense: 1.e4 e6 (ECO C00)",
    "Caro-Kann Defense: 1.e4 c6 (ECO B10)",
    "Indian Defense: 1.d4 Nf6 (ECO A45)",
    "Queen's Gambit: 1.d4 d5 2.c4 (ECO D06)",
    "Giuoco Piano / Italian: 1.e4 e5 2.Nf3 Nc6 3.Bc4 Bc5 (ECO C50)",
    "Sicilian Dragon / Najdorf setup: 1.e4 c5 2.Nf3 d6 3.d4 cxd4 (ECO B50)",
    "Philidor / Modern Italian setup: 1.e4 e5 2.Nf3 d6 (ECO C41)",
    "English Opening: 1.c4 (ECO A10)",
    "Reti Opening: 1.Nf3 (ECO A04)",
    "King's Indian Defense: 1.d4 Nf6 2.c4 g6 (ECO E60)",
    "Dutch Defense: 1.d4 f5 (ECO A80)",
    "Nimzo-Indian Defense: 1.d4 Nf6 2.c4 e6 3.Nc3 Bb4 (ECO E20)",
]


def play_one_game(
    eng_w: chess.engine.SimpleEngine,
    eng_b: chess.engine.SimpleEngine,
    name_w: str,
    name_b: str,
    start_fen: str,
    movetime_sec: float = 0.25,
    max_moves: int = 65,
    round_label: str = "1",
) -> Tuple[float, List[float], List[float], chess.pgn.Game]:
    """
    Plays a single game between eng_w (White) and eng_b (Black).
    Returns (score_white, times_w, times_b, pgn_game).
    score_white: 1.0 (White won), 0.5 (Draw), 0.0 (Black won / White lost).
    """
    board = chess.Board(start_fen)
    w_times = []
    b_times = []
    limit = chess.engine.Limit(time=movetime_sec)

    game = chess.pgn.Game()
    game.headers["Event"] = "Mahix Matched Stockfish 19 Benchmark (250ms)"
    game.headers["Site"] = "Project EvilTwin Lab"
    game.headers["Date"] = time.strftime("%Y.%m.%d")
    game.headers["Round"] = round_label
    game.headers["White"] = name_w
    game.headers["Black"] = name_b
    game.setup(board)
    node = game

    move_count = 0
    while move_count < max_moves:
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
            print(f"      [play error in {round_label}]: {e}", flush=True)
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

        node = node.add_variation(mv)
        board.push(mv)
        move_count += 1

    if board.is_checkmate():
        w_score = 1.0 if board.turn == chess.BLACK else 0.0
        res_str = "1-0" if w_score == 1.0 else "0-1"
    else:
        w_score = 0.5
        res_str = "1/2-1/2"

    game.headers["Result"] = res_str
    return w_score, w_times, b_times, game


def run_benchmark_for_engine(
    eng_cfg: EngineConfig,
    sf_cfg: EngineConfig,
    fens: List[str],
    movetime_sec: float = 0.25,
) -> Dict[str, Any]:
    """
    Evaluates eng_cfg against Stockfish on given FENs with strict color reversal.
    """
    print(f"\n================================================================================")
    print(f"Running Matched Benchmark: {eng_cfg.name} vs {sf_cfg.name} (15 pairs = 30 games)")
    print(f"================================================================================", flush=True)

    pair_results = []
    all_times_eng = []
    all_times_sf = []
    pgn_games = []

    for i, fen in enumerate(fens):
        op_name = OPENING_NAMES[i] if i < len(OPENING_NAMES) else f"Opening {i+1}"
        print(f"  [Pair {i+1:02d}/15] {op_name} ...", end="", flush=True)

        eng_proc = None
        sf_proc = None
        try:
            eng_proc = chess.engine.SimpleEngine.popen_uci(eng_cfg.command, timeout=60.0)
            sf_proc = chess.engine.SimpleEngine.popen_uci(sf_cfg.command, timeout=60.0)
            eng_proc.configure(eng_cfg.options)
            sf_proc.configure(sf_cfg.options)

            # Game 1: Engine is White, Stockfish is Black
            sc_w1, t_w1, t_b1, g1 = play_one_game(
                eng_proc, sf_proc, eng_cfg.name, sf_cfg.name, fen, movetime_sec, max_moves=65,
                round_label=f"Pair-{i+1}-G1"
            )
            sc_eng_g1 = sc_w1
            sc_sf_g1 = 1.0 - sc_w1

            # Game 2: Stockfish is White, Engine is Black
            sc_w2, t_w2, t_b2, g2 = play_one_game(
                sf_proc, eng_proc, sf_cfg.name, eng_cfg.name, fen, movetime_sec, max_moves=65,
                round_label=f"Pair-{i+1}-G2"
            )
            sc_sf_g2 = sc_w2
            sc_eng_g2 = 1.0 - sc_w2

            pair_eng_score = sc_eng_g1 + sc_eng_g2
            pair_sf_score = sc_sf_g1 + sc_sf_g2

            all_times_eng.extend(t_w1 + t_b2)
            all_times_sf.extend(t_b1 + t_w2)
            pgn_games.extend([g1, g2])

            pair_info = {
                "pair_index": i + 1,
                "opening_name": op_name,
                "fen": fen,
                "game1_white": eng_cfg.name,
                "game1_score_eng": sc_eng_g1,
                "game1_score_sf": sc_sf_g1,
                "game2_white": sf_cfg.name,
                "game2_score_eng": sc_eng_g2,
                "game2_score_sf": sc_sf_g2,
                "pair_score_eng": pair_eng_score,
                "pair_score_sf": pair_sf_score,
            }
            pair_results.append(pair_info)
            print(f" Engine: {pair_eng_score:.1f}/2.0 (G1: {sc_eng_g1}, G2: {sc_eng_g2})", flush=True)

        except Exception as e:
            print(f" ERROR in pair {i+1}: {e}", flush=True)
        finally:
            for p in (eng_proc, sf_proc):
                if p is not None:
                    try:
                        p.quit()
                    except Exception:
                        pass
                    try:
                        p.close()
                    except Exception:
                        pass

    total_eng_score = sum(p["pair_score_eng"] for p in pair_results)
    total_sf_score = sum(p["pair_score_sf"] for p in pair_results)
    total_games = len(pair_results) * 2

    # Cluster-based standard error across opening pairs
    pair_scores_eng = np.array([p["pair_score_eng"] for p in pair_results])
    n_pairs = len(pair_scores_eng)
    mean_pair_score = np.mean(pair_scores_eng)
    std_pair_score = np.std(pair_scores_eng, ddof=1) if n_pairs > 1 else 0.0
    se_pair_score = std_pair_score / np.sqrt(n_pairs) if n_pairs > 1 else 0.0

    score_rate = total_eng_score / max(1, total_games)
    se_score_rate = se_pair_score / 2.0  # since each pair has 2 games
    t_crit = stats.t.ppf(0.975, df=n_pairs - 1) if n_pairs > 1 else 1.96
    score_rate_ci_95 = t_crit * se_score_rate

    # Elo difference from logistic formula
    p_hat = np.clip(score_rate, 0.001, 0.999)
    elo_diff = -400.0 * np.log10((1.0 - p_hat) / p_hat)

    # Delta method for Elo variance from cluster SE
    # d(Elo)/dp = 400 / (ln(10) * p * (1 - p))
    d_elo_dp = 400.0 / (np.log(10.0) * p_hat * (1.0 - p_hat))
    elo_se = d_elo_dp * se_score_rate
    elo_ci_95 = t_crit * elo_se

    return {
        "engine_name": eng_cfg.name,
        "pairs_played": n_pairs,
        "total_games": total_games,
        "total_score_eng": total_eng_score,
        "total_score_sf": total_sf_score,
        "score_rate": float(score_rate),
        "score_rate_se_cluster": float(se_score_rate),
        "score_rate_ci_95": float(score_rate_ci_95),
        "elo_vs_sf1320": float(elo_diff),
        "elo_se_cluster": float(elo_se),
        "elo_ci_95": float(elo_ci_95),
        "mean_movetime_eng_ms": float(np.mean(all_times_eng)) if all_times_eng else 0.0,
        "std_movetime_eng_ms": float(np.std(all_times_eng)) if all_times_eng else 0.0,
        "mean_movetime_sf_ms": float(np.mean(all_times_sf)) if all_times_sf else 0.0,
        "std_movetime_sf_ms": float(np.std(all_times_sf)) if all_times_sf else 0.0,
        "pair_results": pair_results,
        "pgn_games": pgn_games,
    }


def compute_matched_comparative_statistics(
    res_egs: Dict[str, Any],
    res_base: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Performs rigorous paired comparison preserving matched opening structure.
    """
    pairs_egs = res_egs["pair_results"]
    pairs_base = res_base["pair_results"]

    assert len(pairs_egs) == len(pairs_base), "Must have identical opening pairs"
    K = len(pairs_egs)

    egs_scores = np.array([p["pair_score_eng"] for p in pairs_egs])
    base_scores = np.array([p["pair_score_eng"] for p in pairs_base])

    # Paired difference per opening: D_k = Y_k,EGS - Y_k,Base
    diffs = egs_scores - base_scores
    mean_diff = float(np.mean(diffs))
    std_diff = float(np.std(diffs, ddof=1)) if K > 1 else 0.0
    se_diff = std_diff / np.sqrt(K) if K > 1 else 0.0

    # Paired Student's t-test
    if se_diff > 0:
        t_stat = mean_diff / se_diff
        df = K - 1
        p_val_two_sided = float(2.0 * (1.0 - stats.t.cdf(abs(t_stat), df=df)))
        p_val_one_sided = float(1.0 - stats.t.cdf(t_stat, df=df))
        t_crit = stats.t.ppf(0.975, df=df)
        mean_diff_ci_95 = (float(mean_diff - t_crit * se_diff), float(mean_diff + t_crit * se_diff))
    else:
        t_stat = 0.0
        df = K - 1
        p_val_two_sided = 1.0
        p_val_one_sided = 0.5
        mean_diff_ci_95 = (0.0, 0.0)

    # Wilcoxon signed-rank test
    non_zero_diffs = diffs[diffs != 0]
    if len(non_zero_diffs) > 0:
        try:
            w_res = stats.wilcoxon(egs_scores, base_scores, alternative="two-sided")
            wilcoxon_stat = float(w_res.statistic)
            wilcoxon_p = float(w_res.pvalue)
        except Exception:
            wilcoxon_stat = None
            wilcoxon_p = None
    else:
        wilcoxon_stat = 0.0
        wilcoxon_p = 1.0

    # Paired Cluster Bootstrap (10,000 resamples of opening pairs)
    np.random.seed(42)
    B = 10000
    boot_diffs = []
    boot_elo_diffs = []
    for _ in range(B):
        sample_indices = np.random.choice(K, size=K, replace=True)
        b_egs = egs_scores[sample_indices]
        b_base = base_scores[sample_indices]
        b_diff = np.mean(b_egs - b_base)
        boot_diffs.append(b_diff)

        p_egs = np.clip(np.sum(b_egs) / (2.0 * K), 0.001, 0.999)
        p_base = np.clip(np.sum(b_base) / (2.0 * K), 0.001, 0.999)
        elo_egs = -400.0 * np.log10((1.0 - p_egs) / p_egs)
        elo_base = -400.0 * np.log10((1.0 - p_base) / p_base)
        boot_elo_diffs.append(elo_egs - elo_base)

    boot_diffs = np.array(boot_diffs)
    boot_elo_diffs = np.array(boot_elo_diffs)

    boot_mean_diff_ci = (float(np.percentile(boot_diffs, 2.5)), float(np.percentile(boot_diffs, 97.5)))
    boot_elo_ci = (float(np.percentile(boot_elo_diffs, 2.5)), float(np.percentile(boot_elo_diffs, 97.5)))

    # Net Elo advantage
    p_egs = res_egs["score_rate"]
    p_base = res_base["score_rate"]
    net_elo_delta = res_egs["elo_vs_sf1320"] - res_base["elo_vs_sf1320"]

    return {
        "pairs_compared": K,
        "mean_pair_difference": mean_diff,
        "std_pair_difference": std_diff,
        "se_pair_difference": se_diff,
        "t_statistic": float(t_stat),
        "degrees_of_freedom": int(df),
        "p_value_two_sided": p_val_two_sided,
        "p_value_one_sided": p_val_one_sided,
        "mean_diff_t_ci_95": mean_diff_ci_95,
        "wilcoxon_statistic": wilcoxon_stat,
        "wilcoxon_p_value": wilcoxon_p,
        "bootstrap_mean_diff_ci_95": boot_mean_diff_ci,
        "net_elo_delta": float(net_elo_delta),
        "bootstrap_elo_delta_ci_95": boot_elo_ci,
    }


def main():
    exp_dir = "experiments/E008_rigorous_fixed_time_audit"
    os.makedirs(exp_dir, exist_ok=True)
    json_path = os.path.join(exp_dir, "stockfish_matched_per_opening.json")
    pgn_path = os.path.join(exp_dir, "matched_stockfish_benchmark.pgn")

    fens = EXPANDED_TEST_SUITE[:15]
    egs_cfg = EngineConfig.mahix(name="Mahix-EGS-Full", evaluator_type="egs_full")
    base_cfg = EngineConfig.mahix(name="Conventional-Baseline", evaluator_type="baseline")
    sf_cfg = EngineConfig.stockfish_limited(name="Stockfish-1320", elo=1320)

    print("=" * 80)
    print("PROJECT EVILTWIN (MAHIX) — MATCHED STOCKFISH 19 BENCHMARK PER OPENING")
    print("Strict Paired Structure: 15 Opening Pairs, Color Reversal, Game-Level Telemetry")
    print("=" * 80)

    # 1. Run Mahix-EGS-Full
    res_egs = run_benchmark_for_engine(egs_cfg, sf_cfg, fens, movetime_sec=0.25)

    # 2. Run Conventional-Baseline
    res_base = run_benchmark_for_engine(base_cfg, sf_cfg, fens, movetime_sec=0.25)

    # 3. Compute Comparative Paired Statistics
    print("\nComputing Matched Comparative Statistics...")
    stats_comparison = compute_matched_comparative_statistics(res_egs, res_base)

    # 4. Save PGN file
    with open(pgn_path, "w", encoding="utf-8") as f_pgn:
        for g in res_egs["pgn_games"] + res_base["pgn_games"]:
            exporter = chess.pgn.FileExporter(f_pgn)
            g.accept(exporter)
            f_pgn.write("\n\n")
    print(f"Exported all 60 standard PGN games to: {pgn_path}")

    # Remove non-serializable PGN game objects for JSON dump
    res_egs.pop("pgn_games", None)
    res_base.pop("pgn_games", None)

    full_payload = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "calibration": "Stockfish 19 with UCI_LimitStrength=True, UCI_Elo=1320 (Calibration Setting)",
        "movetime_sec": 0.25,
        "egs_full": res_egs,
        "conventional_baseline": res_base,
        "matched_comparison": stats_comparison,
    }

    with open(json_path, "w", encoding="utf-8") as f_json:
        json.dump(full_payload, f_json, indent=2)
    print(f"Exported detailed per-opening analysis to: {json_path}")

    # Print Side-by-Side Table
    print("\n" + "=" * 95)
    print(f"{'#':<3} | {'Opening Name':<42} | {'EGS Full':<10} | {'Baseline':<10} | {'Difference (D_k)':<15}")
    print("-" * 95)
    for i in range(len(fens)):
        p_egs = res_egs["pair_results"][i]
        p_base = res_base["pair_results"][i]
        d = p_egs["pair_score_eng"] - p_base["pair_score_eng"]
        print(
            f"{i+1:02d}  | {p_egs['opening_name'][:42]:<42} | "
            f"{p_egs['pair_score_eng']:.1f}/2.0     | "
            f"{p_base['pair_score_eng']:.1f}/2.0     | "
            f"{d:+.1f}"
        )
    print("=" * 95)
    print(f"Total Score (30 games): EGS = {res_egs['total_score_eng']:.1f} | Base = {res_base['total_score_eng']:.1f}")
    print(f"Mean Paired Difference (D_bar): {stats_comparison['mean_pair_difference']:+.3f} ± {stats_comparison['se_pair_difference']*stats.t.ppf(0.975, 14):.3f}")
    print(f"Paired t-test: t({stats_comparison['degrees_of_freedom']}) = {stats_comparison['t_statistic']:.3f}, p (two-sided) = {stats_comparison['p_value_two_sided']:.4f}, p (one-sided) = {stats_comparison['p_value_one_sided']:.4f}")
    print(f"Wilcoxon Signed-Rank Test: W = {stats_comparison['wilcoxon_statistic']}, p = {stats_comparison['wilcoxon_p_value']}")
    print(f"Bootstrap 95% CI for Mean Difference: [{stats_comparison['bootstrap_mean_diff_ci_95'][0]:.3f}, {stats_comparison['bootstrap_mean_diff_ci_95'][1]:.3f}]")
    print(f"Bootstrap 95% CI for Net Elo Delta (+{stats_comparison['net_elo_delta']:.1f} Elo): [{stats_comparison['bootstrap_elo_delta_ci_95'][0]:.1f}, {stats_comparison['bootstrap_elo_delta_ci_95'][1]:.1f}]")
    print("=" * 95)


if __name__ == "__main__":
    main()
