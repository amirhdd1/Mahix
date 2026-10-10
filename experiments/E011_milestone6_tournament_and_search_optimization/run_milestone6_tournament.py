"""
Milestone 6 Tournament Runner: Symmetric Termination Policy & Candidate Benchmark.
Executes 100-game paired matches (50 opening pairs, colors reversed) under:
1. Strict 250 ms/move hard wall-clock budget (MoveOverhead = 25 ms).
2. Symmetric, pre-registered termination policy:
   - max_moves = 200 full moves (400 plies).
   - Symmetric material adjudication: |mat_diff| >= 7 points held for 16 consecutive plies (8 full moves).
   - Standard 50-move rule, threefold repetition, checkmate, stalemate, insufficient material.
3. Cluster-level Student's t statistical analysis (df=49) and bootstrap distribution.
"""

import os
import sys
import time
import json
import argparse
from typing import Dict, List, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
import chess
import chess.engine
import numpy as np
from scipy import stats

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from experiments.E010_powered_paired_tournaments.openings import TOURNAMENT_OPENINGS_50

MAHIX_UCI_SCRIPT = os.path.join(PROJECT_ROOT, "mahix_uci.py")
STOCKFISH_BINARY = os.path.join(PROJECT_ROOT, "tools", "stockfish", "stockfish-windows-x86-64-universal.exe")

PIECE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 0,
}


def elo_from_score_rate(p: float) -> float:
    p = min(max(p, 1e-4), 1.0 - 1e-4)
    return -400.0 * np.log10((1.0 - p) / p)


def spawn_engine_process(eng_type: str) -> chess.engine.SimpleEngine:
    """Spawns and configures either Mahix UCI or calibrated Stockfish 19."""
    if eng_type == "stockfish_1320":
        eng = chess.engine.SimpleEngine.popen_uci([STOCKFISH_BINARY])
        eng.configure({
            "UCI_LimitStrength": True,
            "UCI_Elo": 1320,
            "Threads": 1,
            "Hash": 16,
            "Move Overhead": 25,
        })
    else:
        eng = chess.engine.SimpleEngine.popen_uci([sys.executable, MAHIX_UCI_SCRIPT])
        eng.configure({"Backend": "onnx", "EvaluatorType": eng_type, "MoveOverhead": 25})
    eng.ping()
    return eng


def play_single_game(
    opening_name: str,
    eco: str,
    opening_moves: List[str],
    white_type: str,
    black_type: str,
    white_name: str,
    black_name: str,
    movetime_ms: int = 250,
    max_moves: int = 200,
    adjudication_material_threshold: int = 7,
    adjudication_plies_required: int = 16,
) -> Dict:
    """
    Plays a single game between two UCI engines with a symmetric termination policy.
    """
    board = chess.Board()
    for m_san in opening_moves:
        try:
            mv = board.parse_san(m_san)
            board.push(mv)
        except Exception:
            try:
                mv = chess.Move.from_uci(m_san)
                board.push(mv)
            except Exception:
                pass

    eng_w = spawn_engine_process(white_type)
    eng_b = spawn_engine_process(black_type)

    game_moves = []
    white_times = []
    black_times = []
    result = "*"
    termination = "normal"

    # Symmetric adjudication tracker
    consecutive_white_lead_plies = 0
    consecutive_black_lead_plies = 0

    try:
        while not board.is_game_over() and len(board.move_stack) < max_moves * 2:
            is_white = (board.turn == chess.WHITE)
            current_eng = eng_w if is_white else eng_b

            t0 = time.perf_counter()
            limit = chess.engine.Limit(time=movetime_ms / 1000.0)
            res = current_eng.play(board, limit)
            dt_ms = (time.perf_counter() - t0) * 1000.0

            if is_white:
                white_times.append(dt_ms)
            else:
                black_times.append(dt_ms)

            if res.move is None or res.move not in board.legal_moves:
                result = "0-1" if is_white else "1-0"
                termination = "illegal_move_or_timeout"
                break

            game_moves.append(board.san(res.move))
            board.push(res.move)

            # Check 50-move rule or repetition at ply level
            if board.can_claim_fifty_moves() or board.halfmove_clock >= 100:
                result = "1/2-1/2"
                termination = "50_move_rule"
                break
            if board.can_claim_threefold_repetition() or board.is_repetition(3):
                result = "1/2-1/2"
                termination = "threefold_repetition"
                break
            if board.is_insufficient_material():
                result = "1/2-1/2"
                termination = "insufficient_material"
                break

            # Symmetric Material Adjudication Check
            w_mat = sum(len(board.pieces(pt, chess.WHITE)) * val for pt, val in PIECE_VALUES.items())
            b_mat = sum(len(board.pieces(pt, chess.BLACK)) * val for pt, val in PIECE_VALUES.items())
            mat_diff = w_mat - b_mat

            if mat_diff >= adjudication_material_threshold and not board.is_check():
                consecutive_white_lead_plies += 1
                consecutive_black_lead_plies = 0
            elif mat_diff <= -adjudication_material_threshold and not board.is_check():
                consecutive_black_lead_plies += 1
                consecutive_white_lead_plies = 0
            else:
                consecutive_white_lead_plies = 0
                consecutive_black_lead_plies = 0

            if consecutive_white_lead_plies >= adjudication_plies_required:
                result = "1-0"
                termination = "material_adjudication"
                break
            elif consecutive_black_lead_plies >= adjudication_plies_required:
                result = "0-1"
                termination = "material_adjudication"
                break

        if result == "*":
            if board.is_checkmate():
                result = "0-1" if board.turn == chess.WHITE else "1-0"
                termination = "checkmate"
            elif board.is_stalemate():
                result = "1/2-1/2"
                termination = "stalemate"
            elif board.is_insufficient_material():
                result = "1/2-1/2"
                termination = "insufficient_material"
            elif board.can_claim_threefold_repetition() or board.is_repetition(3):
                result = "1/2-1/2"
                termination = "threefold_repetition"
            elif board.can_claim_fifty_moves() or board.halfmove_clock >= 100:
                result = "1/2-1/2"
                termination = "50_move_rule"
            else:
                result = "1/2-1/2"
                termination = "max_moves_adjudication"

    finally:
        eng_w.quit()
        eng_b.quit()

    if result == "1-0":
        score_w, score_b = 1.0, 0.0
    elif result == "0-1":
        score_w, score_b = 0.0, 1.0
    else:
        score_w, score_b = 0.5, 0.5

    return {
        "white": white_name,
        "black": black_name,
        "result": result,
        "score_white": score_w,
        "score_black": score_b,
        "termination": termination,
        "ply_count": len(board.move_stack),
        "mean_white_time_ms": float(np.mean(white_times)) if white_times else 0.0,
        "mean_black_time_ms": float(np.mean(black_times)) if black_times else 0.0,
        "max_white_time_ms": float(np.max(white_times)) if white_times else 0.0,
        "max_black_time_ms": float(np.max(black_times)) if black_times else 0.0,
        "moves": game_moves,
    }


def play_opening_pair(
    pair_idx: int,
    opening_tuple: Tuple[str, str, List[str]],
    eng_a_type: str,
    eng_b_type: str,
    eng_a_name: str,
    eng_b_name: str,
    movetime_ms: int = 250,
) -> Dict:
    """Plays 2 color-reversed games for a single opening pair."""
    op_name, eco, moves = opening_tuple
    
    # Game 1: A as White, B as Black
    g1 = play_single_game(
        op_name, eco, moves,
        white_type=eng_a_type, black_type=eng_b_type,
        white_name=eng_a_name, black_name=eng_b_name,
        movetime_ms=movetime_ms,
    )
    score_a_g1 = g1["score_white"]
    score_b_g1 = g1["score_black"]

    # Game 2: B as White, A as Black
    g2 = play_single_game(
        op_name, eco, moves,
        white_type=eng_b_type, black_type=eng_a_type,
        white_name=eng_b_name, black_name=eng_a_name,
        movetime_ms=movetime_ms,
    )
    score_a_g2 = g2["score_black"]
    score_b_g2 = g2["score_white"]

    pair_score_a = score_a_g1 + score_a_g2
    pair_score_b = score_b_g1 + score_b_g2

    return {
        "pair_index": pair_idx,
        "opening_name": op_name,
        "eco": eco,
        "game1": g1,
        "game2": g2,
        "pair_score_a": pair_score_a,
        "pair_score_b": pair_score_b,
    }


def compute_cluster_statistics(pair_scores_a: List[float]) -> Dict:
    """Computes exact opening-pair cluster statistics."""
    K = len(pair_scores_a)
    N = 2 * K
    arr = np.array(pair_scores_a, dtype=np.float64)

    mean_pair_score = float(np.mean(arr))
    total_score = float(np.sum(arr))
    score_rate = total_score / N

    s_Y = float(np.std(arr, ddof=1)) if K > 1 else 0.0
    se_mean_pair = s_Y / np.sqrt(K) if K > 0 else 0.0
    se_score_rate = se_mean_pair / 2.0

    t_crit = float(stats.t.ppf(0.975, df=K - 1)) if K > 1 else 1.96

    if s_Y == 0.0:
        z = 1.95996
        p = score_rate
        denom = 1.0 + (z**2 / N)
        center = (p + (z**2 / (2 * N))) / denom
        delta = (z * np.sqrt((p * (1 - p) / N) + (z**2 / (4 * N**2)))) / denom
        ci_lower = max(0.0, center - delta)
        ci_upper = min(1.0, center + delta)
        ci_half = delta
        method = "wilson_score_zero_variance"
    else:
        ci_lower = max(0.0, score_rate - t_crit * se_score_rate)
        ci_upper = min(1.0, score_rate + t_crit * se_score_rate)
        ci_half = t_crit * se_score_rate
        method = "cluster_student_t"

    elo_point = elo_from_score_rate(score_rate) if 0 < score_rate < 1.0 else (np.nan if score_rate == 0.0 else np.nan)
    elo_lower = elo_from_score_rate(ci_lower) if ci_lower > 0 else -1600.0
    elo_upper = elo_from_score_rate(ci_upper) if ci_upper < 1.0 else +1600.0

    # Bootstrap verification
    rng = np.random.RandomState(42)
    B = 10000
    boot_rates = []
    for _ in range(B):
        sample = rng.choice(arr, size=K, replace=True)
        boot_rates.append(np.mean(sample) / 2.0)
    boot_ci_low = float(np.percentile(boot_rates, 2.5))
    boot_ci_high = float(np.percentile(boot_rates, 97.5))

    t_val = (total_score / K - 1.0) / (s_Y / np.sqrt(K)) if s_Y > 0 else 0.0
    p_val = float(2.0 * (1.0 - stats.t.cdf(abs(t_val), df=K - 1))) if s_Y > 0 else 1.0

    return {
        "pairs_count": K,
        "total_games": N,
        "total_score_a": total_score,
        "score_rate_a": score_rate,
        "cluster_s_Y": s_Y,
        "se_score_rate": se_score_rate,
        "ci_half_width": ci_half,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "method": method,
        "elo_point": elo_point,
        "elo_lower": elo_lower,
        "elo_upper": elo_upper,
        "paired_t_statistic": t_val,
        "p_value": p_val,
        "bootstrap_elo_ci": [elo_from_score_rate(boot_ci_low), elo_from_score_rate(boot_ci_high)],
    }


def write_pgn_file(filepath: str, pair_results: List[Dict], event_name: str):
    """Exports all tournament games into standard PGN archive."""
    with open(filepath, "w", encoding="utf-8") as f:
        for p in pair_results:
            for g_num, g_data in [(1, p["game1"]), (2, p["game2"])]:
                f.write(f'[Event "{event_name}"]\n')
                f.write(f'[Site "EvilTwin Lab"]\n')
                f.write(f'[Date "{time.strftime("%Y.%m.%d")}"]\n')
                f.write(f'[Round "{p["pair_index"]}.{g_num}"]\n')
                f.write(f'[White "{g_data["white"]}"]\n')
                f.write(f'[Black "{g_data["black"]}"]\n')
                f.write(f'[Result "{g_data["result"]}"]\n')
                f.write(f'[Opening "{p["opening_name"]}"]\n')
                f.write(f'[ECO "{p["eco"]}"]\n')
                f.write(f'[Termination "{g_data["termination"]}"]\n')
                f.write(f'[PlyCount "{g_data["ply_count"]}"]\n\n')

                move_text = ""
                for idx, san in enumerate(g_data["moves"]):
                    if idx % 2 == 0:
                        move_text += f"{idx // 2 + 1}. "
                    move_text += f"{san} "
                move_text += g_data["result"]
                f.write(move_text + "\n\n")


def run_tournament(matchup_name: str, num_pairs: int = 50, movetime_ms: int = 250, concurrency: int = 4):
    print("=" * 85)
    print(f"MILESTONE 6 TOURNAMENT (SYMMETRIC TERMINATION POLICY): {matchup_name.upper()}")
    print(f"Pairs: {num_pairs} ({num_pairs * 2} games) | Time: {movetime_ms}ms/move | Concurrency: {concurrency}")
    print("=" * 85)

    if matchup_name == "t1_vs_egs":
        eng_a_type = "dlr_t1"
        eng_a_name = "Fixed-T1 (Compiled)"
        eng_b_type = "egs_full"
        eng_b_name = "Mahix-EGS-Full (Compiled)"
        event_title = "Milestone 6: Fixed-T1 vs Mahix-EGS-Full (Symmetric Termination)"
        out_prefix = "milestone6_t1_vs_egs"
    elif matchup_name == "t1_vs_tactical":
        eng_a_type = "dlr_t1"
        eng_a_name = "Fixed-T1 (Compiled)"
        eng_b_type = "tactical_adaptive"
        eng_b_name = "Tactical-Adaptive (Compiled)"
        event_title = "Milestone 6: Fixed-T1 vs Tactical-Adaptive (Symmetric Termination)"
        out_prefix = "milestone6_t1_vs_tactical_adaptive"
    elif matchup_name == "t1_vs_stockfish":
        eng_a_type = "dlr_t1"
        eng_a_name = "Fixed-T1 (Compiled + Book + Tablebase)"
        eng_b_type = "stockfish_1320"
        eng_b_name = "Stockfish 19 (Calibrated Elo 1320)"
        event_title = "Milestone 6: Fixed-T1 (Book/TB) vs Stockfish 19 (Calibrated 1320)"
        out_prefix = "milestone6_t1_vs_stockfish"
    else:
        raise ValueError(f"Unknown matchup: {matchup_name}")

    openings_subset = TOURNAMENT_OPENINGS_50[:num_pairs]
    pair_results = []
    t_start = time.perf_counter()

    print(f"Starting {num_pairs} opening pairs ({num_pairs * 2} games) using ThreadPoolExecutor(max_workers={concurrency})...", flush=True)

    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = {
            executor.submit(
                play_opening_pair,
                idx + 1,
                openings_subset[idx],
                eng_a_type,
                eng_b_type,
                eng_a_name,
                eng_b_name,
                movetime_ms,
            ): idx for idx in range(num_pairs)
        }

        completed_count = 0
        for future in as_completed(futures):
            res = future.result()
            pair_results.append(res)
            completed_count += 1
            pair_results.sort(key=lambda x: x["pair_index"])

            cum_a = sum(p["pair_score_a"] for p in pair_results)
            cum_b = sum(p["pair_score_b"] for p in pair_results)
            g_done = completed_count * 2

            print(
                f"  [Pair {res['pair_index']:02d}/{num_pairs}] {res['opening_name']:28s} | "
                f"G1: {res['game1']['result']:7s} G2: {res['game2']['result']:7s} | "
                f"Pair Score: {res['pair_score_a']:.1f}-{res['pair_score_b']:.1f} | "
                f"Total: {cum_a:.1f} - {cum_b:.1f} ({g_done}/{num_pairs*2} games)",
                flush=True,
            )

    elapsed_total_sec = time.perf_counter() - t_start
    print(f"\nTournament completed in {elapsed_total_sec / 60.0:.2f} minutes.")

    pair_scores_a = [p["pair_score_a"] for p in pair_results]
    stats_summary = compute_cluster_statistics(pair_scores_a)

    print("\n" + "=" * 80)
    print("MATCH RESULTS & CLUSTER-LEVEL STATISTICAL ANALYSIS")
    print("=" * 80)
    print(f"Total Games Played:     {stats_summary['total_games']}")
    print(f"Engine A ({eng_a_name}): {stats_summary['total_score_a']:.1f} / {stats_summary['total_games']} ({stats_summary['score_rate_a']*100:.2f}%)")
    print(f"Cluster std dev (s_Y):  {stats_summary['cluster_s_Y']:.4f}")
    print(f"Cluster SE of rate:     {stats_summary['se_score_rate']*100:.2f}%")
    print(f"95% Confidence Interval:{stats_summary['score_rate_a']*100:.2f}% ± {stats_summary['ci_half_width']*100:.2f}% -> [{stats_summary['ci_lower']*100:.2f}%, {stats_summary['ci_upper']*100:.2f}%]")
    if not np.isnan(stats_summary['elo_point']):
        print(f"Point Elo Advantage:    {stats_summary['elo_point']:+.1f} Elo")
        print(f"95% Elo CI:             [{stats_summary['elo_lower']:+.1f}, {stats_summary['elo_upper']:+.1f}] Elo")
    print(f"Paired t-test:          t({stats_summary['pairs_count']-1}) = {stats_summary['paired_t_statistic']:+.4f}, p = {stats_summary['p_value']:.6e}")

    all_times_a = []
    all_times_b = []
    terminations_count = {}
    for p in pair_results:
        for g in [p["game1"], p["game2"]]:
            terminations_count[g["termination"]] = terminations_count.get(g["termination"], 0) + 1
        all_times_a.extend([p["game1"]["mean_white_time_ms"], p["game2"]["mean_black_time_ms"]])
        all_times_b.extend([p["game1"]["mean_black_time_ms"], p["game2"]["mean_white_time_ms"]])

    timing_summary = {
        "engine_a_mean_movetime_ms": float(np.mean(all_times_a)),
        "engine_a_max_movetime_ms": float(np.max(all_times_a)),
        "engine_b_mean_movetime_ms": float(np.mean(all_times_b)),
        "engine_b_max_movetime_ms": float(np.max(all_times_b)),
    }
    print(f"Mean Movetime: {eng_a_name} = {timing_summary['engine_a_mean_movetime_ms']:.1f} ms | {eng_b_name} = {timing_summary['engine_b_mean_movetime_ms']:.1f} ms")
    print(f"Terminations: {terminations_count}")

    out_dir = os.path.join(PROJECT_ROOT, "experiments", "E011_milestone6_tournament_and_search_optimization")
    os.makedirs(out_dir, exist_ok=True)

    json_path = os.path.join(out_dir, f"{out_prefix}_results.json")
    pgn_path = os.path.join(out_dir, f"{out_prefix}.pgn")

    output_payload = {
        "matchup": matchup_name,
        "engine_a": eng_a_name,
        "engine_b": eng_b_name,
        "time_control_ms": movetime_ms,
        "elapsed_seconds": elapsed_total_sec,
        "termination_policy": {
            "max_moves": 200,
            "material_lead_threshold": 7,
            "adjudication_plies_required": 16,
        },
        "statistics": stats_summary,
        "timing": timing_summary,
        "terminations": terminations_count,
        "pair_results": pair_results,
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=2)

    write_pgn_file(pgn_path, pair_results, event_title)
    print(f"\nSaved results JSON: {json_path}")
    print(f"Saved complete PGN: {pgn_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--matchup", choices=["t1_vs_egs", "t1_vs_tactical", "t1_vs_stockfish"], required=True)
    parser.add_argument("--pairs", type=int, default=50)
    parser.add_argument("--movetime", type=int, default=250)
    parser.add_argument("--concurrency", type=int, default=4)
    args = parser.parse_args()

    run_tournament(args.matchup, args.pairs, args.movetime, args.concurrency)
