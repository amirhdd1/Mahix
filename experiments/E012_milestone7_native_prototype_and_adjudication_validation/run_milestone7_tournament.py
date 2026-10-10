"""
Milestone 7 Tournament Runner: Symmetric Termination Policy Validation (EGS-Full vs Tactical-Adaptive).
Reruns the central architectural ablation matchup:
- Engine A: Mahix-EGS-Full (Compiled)
- Engine B: Tactical-Adaptive (Compiled)
Under the revised, pre-registered symmetric termination policy:
- 100 games across 50 opening pairs (ECO A00-E99), colors reversed.
- 250 ms hard wall-clock budget per move (MoveOverhead = 25 ms).
- max_moves = 200 full moves (400 plies).
- Symmetric material adjudication: |mat_diff| >= 7 pawns held for 16 consecutive plies.
- Cluster-level Student's t statistical analysis (df=49) and bootstrap distribution.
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
    """Spawns and configures Mahix UCI engine with specified evaluator."""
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
    termination = "unknown"

    material_lead_player = None
    material_lead_counter = 0

    try:
        while not board.is_game_over(claim_draw=True):
            if board.fullmove_number > max_moves:
                result = "1/2-1/2"
                termination = "max_moves_adjudication"
                break

            current_engine = eng_w if board.turn == chess.WHITE else eng_b
            current_times = white_times if board.turn == chess.WHITE else black_times

            t_start = time.perf_counter()
            play_res = current_engine.play(
                board,
                chess.engine.Limit(time=movetime_ms / 1000.0),
            )
            t_elapsed_ms = (time.perf_counter() - t_start) * 1000.0
            current_times.append(t_elapsed_ms)

            best_move = play_res.move
            if best_move is None or best_move not in board.legal_moves:
                result = "0-1" if board.turn == chess.WHITE else "1-0"
                termination = "illegal_move"
                break

            board.push(best_move)
            game_moves.append(best_move.uci())

            w_mat = sum(len(board.pieces(pt, chess.WHITE)) * val for pt, val in PIECE_VALUES.items())
            b_mat = sum(len(board.pieces(pt, chess.BLACK)) * val for pt, val in PIECE_VALUES.items())
            diff = w_mat - b_mat

            if diff >= adjudication_material_threshold:
                leader = chess.WHITE
            elif diff <= -adjudication_material_threshold:
                leader = chess.BLACK
            else:
                leader = None

            if leader is not None and leader == material_lead_player:
                material_lead_counter += 1
            elif leader is not None:
                material_lead_player = leader
                material_lead_counter = 1
            else:
                material_lead_player = None
                material_lead_counter = 0

            if material_lead_counter >= adjudication_plies_required:
                result = "1-0" if material_lead_player == chess.WHITE else "0-1"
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
            elif board.can_claim_fifty_moves() or board.is_fifty_moves():
                result = "1/2-1/2"
                termination = "50_move_rule"
            else:
                result = "1/2-1/2"
                termination = "adjudicated_draw"

    finally:
        try:
            eng_w.quit()
        except Exception:
            pass
        try:
            eng_b.quit()
        except Exception:
            pass

    score_w = 1.0 if result == "1-0" else (0.5 if result == "1/2-1/2" else 0.0)
    score_b = 1.0 if result == "0-1" else (0.5 if result == "1/2-1/2" else 0.0)

    return {
        "white": white_name,
        "black": black_name,
        "result": result,
        "score_white": score_w,
        "score_black": score_b,
        "termination": termination,
        "ply_count": len(game_moves),
        "mean_white_time_ms": float(np.mean(white_times)) if white_times else 0.0,
        "mean_black_time_ms": float(np.mean(black_times)) if black_times else 0.0,
        "max_white_time_ms": float(np.max(white_times)) if white_times else 0.0,
        "max_black_time_ms": float(np.max(black_times)) if black_times else 0.0,
        "moves": game_moves,
    }


def play_opening_pair(
    pair_idx: int,
    opening_name: str,
    eco: str,
    moves: List[str],
    type_a: str,
    name_a: str,
    type_b: str,
    name_b: str,
    movetime_ms: int = 250,
) -> Dict:
    """Plays an opening pair with reversed colors."""
    g1 = play_single_game(
        opening_name=opening_name,
        eco=eco,
        opening_moves=moves,
        white_type=type_a,
        black_type=type_b,
        white_name=name_a,
        black_name=name_b,
        movetime_ms=movetime_ms,
    )

    g2 = play_single_game(
        opening_name=opening_name,
        eco=eco,
        opening_moves=moves,
        white_type=type_b,
        black_type=type_a,
        white_name=name_b,
        black_name=name_a,
        movetime_ms=movetime_ms,
    )

    pair_score_a = g1["score_white"] + g2["score_black"]
    pair_score_b = g1["score_black"] + g2["score_white"]

    return {
        "pair_index": pair_idx,
        "opening_name": opening_name,
        "eco": eco,
        "game1": g1,
        "game2": g2,
        "pair_score_a": pair_score_a,
        "pair_score_b": pair_score_b,
    }


def compute_cluster_statistics(pair_scores_a: List[float]) -> Dict:
    """
    Computes rigorous paired cluster-level Student's t and bootstrap statistics.
    """
    K = len(pair_scores_a)
    Y = np.array(pair_scores_a, dtype=np.float64)

    total_score_a = float(np.sum(Y))
    score_rate_a = total_score_a / (2.0 * K)

    s_Y = float(np.std(Y, ddof=1))
    se_score_rate = s_Y / (2.0 * np.sqrt(K))

    df = K - 1
    t_crit = float(stats.t.ppf(0.975, df=df))
    ci_half_width = t_crit * se_score_rate

    ci_lower = max(0.0, score_rate_a - ci_half_width)
    ci_upper = min(1.0, score_rate_a + ci_half_width)

    d_k = Y - 1.0
    mean_d = float(np.mean(d_k))
    s_d = float(np.std(d_k, ddof=1))
    se_d = s_d / np.sqrt(K)
    t_stat = mean_d / se_d if se_d > 1e-12 else 0.0
    p_val = float(2.0 * (1.0 - stats.t.cdf(abs(t_stat), df=df)))

    elo_point = elo_from_score_rate(score_rate_a)
    elo_lower = elo_from_score_rate(ci_lower)
    elo_upper = elo_from_score_rate(ci_upper)

    np.random.seed(42)
    boot_rates = []
    for _ in range(5000):
        boot_sample = np.random.choice(Y, size=K, replace=True)
        boot_rates.append(np.sum(boot_sample) / (2.0 * K))
    boot_elo = [elo_from_score_rate(r) for r in boot_rates]
    boot_ci = [float(np.percentile(boot_elo, 2.5)), float(np.percentile(boot_elo, 97.5))]

    return {
        "pairs_count": K,
        "total_games": 2 * K,
        "total_score_a": total_score_a,
        "score_rate_a": score_rate_a,
        "cluster_s_Y": s_Y,
        "se_score_rate": se_score_rate,
        "ci_half_width": ci_half_width,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "method": "cluster_student_t",
        "elo_point": elo_point,
        "elo_lower": elo_lower,
        "elo_upper": elo_upper,
        "paired_t_statistic": t_stat,
        "p_value": p_val,
        "bootstrap_elo_ci": boot_ci,
    }


def write_pgn_file(filepath: str, pair_results: List[Dict], event_title: str):
    """Writes standard PGN record of all completed tournament games."""
    with open(filepath, "w", encoding="utf-8") as f:
        for p in pair_results:
            for g_num, g in [("1", p["game1"]), ("2", p["game2"])]:
                f.write(f'[Event "{event_title}"]\n')
                f.write(f'[Site "Localhost Antigravity Runner"]\n')
                f.write(f'[Date "{time.strftime("%Y.%m.%d")}"]\n')
                f.write(f'[Round "{p["pair_index"]}.{g_num}"]\n')
                f.write(f'[White "{g["white"]}"]\n')
                f.write(f'[Black "{g["black"]}"]\n')
                f.write(f'[Result "{g["result"]}"]\n')
                f.write(f'[ECO "{p["eco"]}"]\n')
                f.write(f'[Opening "{p["opening_name"]}"]\n')
                f.write(f'[Termination "{g["termination"]}"]\n')
                f.write(f'[PlyCount "{g["ply_count"]}"]\n')
                f.write("\n")

                moves = g["moves"]
                move_texts = []
                for i in range(0, len(moves), 2):
                    mn = i // 2 + 1
                    w_m = moves[i]
                    b_m = moves[i + 1] if i + 1 < len(moves) else ""
                    if b_m:
                        move_texts.append(f"{mn}. {w_m} {b_m}")
                    else:
                        move_texts.append(f"{mn}. {w_m}")
                f.write(" ".join(move_texts) + f" {g['result']}\n\n")


def run_tournament(pairs: int = 50, movetime_ms: int = 250, concurrency: int = 4):
    eng_a_type = "egs_full"
    eng_a_name = "Mahix-EGS-Full (Compiled)"
    eng_b_type = "tactical_adaptive"
    eng_b_name = "Tactical-Adaptive (Compiled)"
    event_title = "Milestone 7: Mahix-EGS-Full vs Tactical-Adaptive (Symmetric Adjudication)"
    out_prefix = "milestone7_egs_vs_tactical"

    print("=" * 90, flush=True)
    print(f"STARTING TOURNAMENT: {event_title}", flush=True)
    print(f"Engine A: {eng_a_name} ({eng_a_type})", flush=True)
    print(f"Engine B: {eng_b_name} ({eng_b_type})", flush=True)
    print(f"Openings: {pairs} pairs (Total {pairs * 2} games, colors reversed)", flush=True)
    print(f"Time Control: {movetime_ms} ms/move (MoveOverhead = 25 ms, Search Target = 225 ms)", flush=True)
    print(f"Termination Policy: max_moves = 200, material lead >= 7 for 16 plies", flush=True)
    print(f"Concurrency: {concurrency} worker threads", flush=True)
    print("=" * 90, flush=True)

    selected_openings = TOURNAMENT_OPENINGS_50[:pairs]
    pair_results = [None] * pairs
    start_total_time = time.perf_counter()

    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        future_map = {
            executor.submit(
                play_opening_pair,
                idx,
                op[0],
                op[1],
                op[2],
                eng_a_type,
                eng_a_name,
                eng_b_type,
                eng_b_name,
                movetime_ms,
            ): idx
            for idx, op in enumerate(selected_openings)
        }

        completed_count = 0
        for future in as_completed(future_map):
            idx = future_map[future]
            try:
                res = future.result()
                pair_results[idx] = res
                completed_count += 1
                g1_res = res["game1"]["result"]
                g2_res = res["game2"]["result"]
                print(
                    f"[{completed_count:02d}/{pairs:02d}] Pair #{idx+1:02d} ({res['opening_name']}): "
                    f"G1={g1_res} ({res['game1']['termination']}, {res['game1']['ply_count']}p), "
                    f"G2={g2_res} ({res['game2']['termination']}, {res['game2']['ply_count']}p) -> "
                    f"Score A: {res['pair_score_a']:.1f} / 2.0",
                    flush=True
                )
            except Exception as e:
                print(f"[ERROR] Failed pair #{idx+1}: {e}", flush=True)

    elapsed_total_sec = time.perf_counter() - start_total_time
    pair_scores_a = [p["pair_score_a"] for p in pair_results]
    stats_summary = compute_cluster_statistics(pair_scores_a)

    print("\n" + "=" * 90)
    print("TOURNAMENT COMPLETE — FINAL STATISTICAL ANALYSIS")
    print("=" * 90)
    print(f"Total Wall-Clock Time:  {elapsed_total_sec:.2f} s ({elapsed_total_sec/60:.1f} min)")
    print(f"Score {eng_a_name}: {stats_summary['total_score_a']:.1f} / {stats_summary['total_games']} ({stats_summary['score_rate_a']*100:.2f}%)")
    print(f"Score {eng_b_name}: {stats_summary['total_games'] - stats_summary['total_score_a']:.1f} / {stats_summary['total_games']} ({(1.0 - stats_summary['score_rate_a'])*100:.2f}%)")
    print(f"Cluster Standard Error: {stats_summary['se_score_rate']*100:.2f}%")
    print(f"95% Score Rate CI:      [{stats_summary['ci_lower']*100:.2f}%, {stats_summary['ci_upper']*100:.2f}%]")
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

    out_dir = os.path.join(PROJECT_ROOT, "experiments", "E012_milestone7_native_prototype_and_adjudication_validation")
    os.makedirs(out_dir, exist_ok=True)

    json_path = os.path.join(out_dir, f"{out_prefix}_results.json")
    pgn_path = os.path.join(out_dir, f"{out_prefix}.pgn")

    output_payload = {
        "matchup": "egs_vs_tactical",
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
    parser.add_argument("--pairs", type=int, default=50)
    parser.add_argument("--movetime", type=int, default=250)
    parser.add_argument("--concurrency", type=int, default=4)
    args = parser.parse_args()

    run_tournament(args.pairs, args.movetime, args.concurrency)
