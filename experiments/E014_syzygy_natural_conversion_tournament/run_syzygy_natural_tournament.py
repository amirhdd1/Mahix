"""
Milestone 9 Decisive Tournament: Syzygy-Enabled Natural-Rules Tournament with Conversion Telemetry.
Executes 100-game paired matches (50 opening pairs, colors reversed) under:
1. Strict 250 ms/move wall-clock budget (MoveOverhead = 25 ms).
2. Pure Natural Chess Rules:
   - Checkmate, stalemate, 50-move rule, threefold repetition, insufficient material.
   - Max moves = 200 full moves (400 plies) to prevent infinite loops.
   - NO EARLY MATERIAL ADJUDICATION: all games play to natural completion.
3. Complete Syzygy 3-man and 4-man tablebases (65 WDL + 65 DTZ tables) and mop-up endgame evaluator active.
4. Material Threshold Telemetry:
   - Tracks when and if |mat_diff| >= 7 held for 16 consecutive plies.
   - Evaluates whether material advantages translate into natural checkmate conversion.
5. Cluster-level Student's t statistical analysis (df=49) and Wilson score confidence intervals.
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
    material_threshold: int = 7,
    material_plies_required: int = 16,
) -> Dict:
    """
    Plays a single game under pure natural rules, logging material threshold telemetry.
    """
    board = chess.Board()
    for m in opening_moves:
        try:
            board.push_san(m)
        except Exception:
            try:
                board.push(chess.Move.from_uci(m))
            except Exception:
                pass

    eng_w = spawn_engine_process(white_type)
    eng_b = spawn_engine_process(black_type)

    game_moves = []
    white_times = []
    black_times = []
    result = "*"
    termination = "unknown"

    material_leader = None
    material_leader_counter = 0

    threshold_achieved = False
    threshold_leader_color = None
    threshold_ply = None

    try:
        while not board.is_game_over(claim_draw=True):
            if board.fullmove_number > max_moves:
                result = "1/2-1/2"
                termination = "move_200_cap"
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

            # Material tracking (Telemetry only — do NOT stop the game!)
            w_mat = sum(len(board.pieces(pt, chess.WHITE)) * val for pt, val in PIECE_VALUES.items())
            b_mat = sum(len(board.pieces(pt, chess.BLACK)) * val for pt, val in PIECE_VALUES.items())
            diff = w_mat - b_mat

            if diff >= material_threshold:
                cur_leader = chess.WHITE
            elif diff <= -material_threshold:
                cur_leader = chess.BLACK
            else:
                cur_leader = None

            if cur_leader is not None and cur_leader == material_leader:
                material_leader_counter += 1
            elif cur_leader is not None:
                material_leader = cur_leader
                material_leader_counter = 1
            else:
                material_leader = None
                material_leader_counter = 0

            if not threshold_achieved and material_leader_counter >= material_plies_required:
                threshold_achieved = True
                threshold_leader_color = "white" if material_leader == chess.WHITE else "black"
                threshold_ply = len(game_moves)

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
                termination = "natural_draw"

    finally:
        try: eng_w.quit()
        except Exception: pass
        try: eng_b.quit()
        except Exception: pass

    score_w = 1.0 if result == "1-0" else (0.5 if result == "1/2-1/2" else 0.0)
    score_b = 1.0 if result == "0-1" else (0.5 if result == "1/2-1/2" else 0.0)

    # Conversion assessment: did the threshold leader win?
    converted = None
    if threshold_achieved:
        if threshold_leader_color == "white":
            converted = (result == "1-0")
        else:
            converted = (result == "0-1")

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
        "material_telemetry": {
            "threshold_achieved": threshold_achieved,
            "threshold_leader": white_name if threshold_leader_color == "white" else (black_name if threshold_leader_color == "black" else None),
            "threshold_ply": threshold_ply,
            "converted_to_natural_win": converted,
        },
        "moves": game_moves,
    }


def play_opening_pair(
    pair_idx: int,
    opening_tuple: Tuple[str, str, List[str]],
    type_a: str,
    name_a: str,
    type_b: str,
    name_b: str,
    movetime_ms: int = 250,
) -> Dict:
    op_name, eco, moves = opening_tuple

    g1 = play_single_game(
        opening_name=op_name,
        eco=eco,
        opening_moves=moves,
        white_type=type_a,
        black_type=type_b,
        white_name=name_a,
        black_name=name_b,
        movetime_ms=movetime_ms,
    )

    g2 = play_single_game(
        opening_name=op_name,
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
        "opening_name": op_name,
        "eco": eco,
        "game1": g1,
        "game2": g2,
        "pair_score_a": pair_score_a,
        "pair_score_b": pair_score_b,
    }


def compute_cluster_statistics(pair_scores_a: List[float]) -> Dict:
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

    return {
        "pairs_count": K,
        "total_games": 2 * K,
        "total_score_a": total_score_a,
        "score_rate_a": score_rate_a,
        "cluster_s_Y": s_Y,
        "se_score_rate": se_score_rate,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "elo_point": elo_point,
        "elo_lower": elo_lower,
        "elo_upper": elo_upper,
        "paired_t_statistic": t_stat,
        "p_value": p_val,
    }


def run_tournament(pairs: int = 50, movetime_ms: int = 250, concurrency: int = 4):
    eng_a_type = "egs_full"
    eng_a_name = "Mahix-EGS-Full (Compiled + Syzygy)"
    eng_b_type = "tactical_adaptive"
    eng_b_name = "Tactical-Adaptive (Compiled)"
    event_title = "Milestone 9: Syzygy-Enabled Natural Conversion Tournament (100 Games)"
    out_prefix = "syzygy_natural_conversion_results"

    print("=" * 95, flush=True)
    print(f"STARTING MILESTONE 9 DECISIVE TOURNAMENT: {event_title}", flush=True)
    print(f"Engine A: {eng_a_name} ({eng_a_type})", flush=True)
    print(f"Engine B: {eng_b_name} ({eng_b_type})", flush=True)
    print(f"Openings: {pairs} pairs (Total {pairs * 2} games, colors reversed)", flush=True)
    print(f"Time Control: {movetime_ms} ms/move (MoveOverhead = 25 ms, Search Target = 225 ms)", flush=True)
    print(f"Termination Policy: PURE NATURAL RULES (Checkmate, Stalemate, 50m, 3-fold, Insuff, Move 200)", flush=True)
    print(f"Syzygy Tablebases: 65 WDL + 65 DTZ tables loaded (all 3-man & 4-man) + Mop-up Evaluator", flush=True)
    print(f"Material Telemetry: >= 7 pawns for 16 plies logged without early termination", flush=True)
    print(f"Concurrency: {concurrency} worker threads", flush=True)
    print("=" * 95, flush=True)

    selected_openings = TOURNAMENT_OPENINGS_50[:pairs]
    pair_results = [None] * pairs
    start_total_time = time.perf_counter()

    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        future_map = {
            executor.submit(
                play_opening_pair,
                idx + 1,
                op,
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
                g1_term = res["game1"]["termination"]
                g2_term = res["game2"]["termination"]

                # Telemetry indicators
                t1 = " [TH-A]" if res["game1"]["material_telemetry"]["threshold_leader"] == eng_a_name else (" [TH-B]" if res["game1"]["material_telemetry"]["threshold_leader"] == eng_b_name else "")
                t2 = " [TH-A]" if res["game2"]["material_telemetry"]["threshold_leader"] == eng_a_name else (" [TH-B]" if res["game2"]["material_telemetry"]["threshold_leader"] == eng_b_name else "")

                # Conversion indicator
                c1 = " -> CONV!" if res["game1"]["material_telemetry"]["converted_to_natural_win"] else ""
                c2 = " -> CONV!" if res["game2"]["material_telemetry"]["converted_to_natural_win"] else ""

                print(
                    f"[{completed_count:02d}/{pairs:02d}] Pair #{idx+1:02d} ({res['opening_name']}): "
                    f"G1={g1_res} ({g1_term}{t1}{c1}, {res['game1']['ply_count']}p), "
                    f"G2={g2_res} ({g2_term}{t2}{c2}, {res['game2']['ply_count']}p) -> "
                    f"Score A: {res['pair_score_a']:.1f} / 2.0",
                    flush=True
                )
            except Exception as e:
                print(f"[ERROR] Failed pair #{idx+1}: {e}", flush=True)

    elapsed_total_sec = time.perf_counter() - start_total_time
    pair_scores_a = [p["pair_score_a"] for p in pair_results]
    stats_summary = compute_cluster_statistics(pair_scores_a)

    # Conversion telemetry breakdown
    total_games = 2 * pairs
    th_events_a = 0
    th_converted_a = 0
    th_events_b = 0
    th_converted_b = 0
    terminations_count = {}
    all_white_times = []
    all_black_times = []

    for p in pair_results:
        for g in [p["game1"], p["game2"]]:
            t = g["termination"]
            terminations_count[t] = terminations_count.get(t, 0) + 1
            tel = g["material_telemetry"]
            if tel["threshold_achieved"]:
                if tel["threshold_leader"] == eng_a_name:
                    th_events_a += 1
                    if tel["converted_to_natural_win"]:
                        th_converted_a += 1
                elif tel["threshold_leader"] == eng_b_name:
                    th_events_b += 1
                    if tel["converted_to_natural_win"]:
                        th_converted_b += 1
            all_white_times.append(g["mean_white_time_ms"])
            all_black_times.append(g["mean_black_time_ms"])

    print("\n" + "=" * 95, flush=True)
    print("MILESTONE 9 NATURAL CONVERSION TOURNAMENT COMPLETE — FINAL REPORT", flush=True)
    print("=" * 95, flush=True)
    print(f"Total Wall-Clock Time:   {elapsed_total_sec:.2f} s ({elapsed_total_sec/60:.1f} min)", flush=True)
    print(f"Natural Score {eng_a_name}: {stats_summary['total_score_a']:.1f} / {total_games} ({stats_summary['score_rate_a']*100:.2f}%)", flush=True)
    print(f"Natural Score {eng_b_name}: {total_games - stats_summary['total_score_a']:.1f} / {total_games} ({(1.0 - stats_summary['score_rate_a'])*100:.2f}%)", flush=True)
    print(f"Point Elo Advantage:     {stats_summary['elo_point']:+.1f} Elo", flush=True)
    print(f"95% Elo CI:              [{stats_summary['elo_lower']:+.1f}, {stats_summary['elo_upper']:+.1f}] Elo", flush=True)
    print(f"Paired t-test:           t({pairs-1}) = {stats_summary['paired_t_statistic']:+.4f}, p = {stats_summary['p_value']:.6e}", flush=True)
    print("-" * 95, flush=True)
    print(f"Natural Terminations:    {terminations_count}", flush=True)
    print(f"Material Advantage Events (>=7 pawns for 16 plies):", flush=True)
    print(f"  {eng_a_name}: Achieved in {th_events_a} games | Converted to Natural Checkmate in {th_converted_a} games ({th_converted_a/th_events_a*100 if th_events_a else 0:.1f}%)", flush=True)
    print(f"  {eng_b_name}: Achieved in {th_events_b} games | Converted to Natural Checkmate in {th_converted_b} games ({th_converted_b/th_events_b*100 if th_events_b else 0:.1f}%)", flush=True)
    print(f"Timing Audit: Mean White Time = {np.mean(all_white_times):.1f} ms, Mean Black Time = {np.mean(all_black_times):.1f} ms", flush=True)

    out_dir = os.path.join(PROJECT_ROOT, "experiments", "E014_syzygy_natural_conversion_tournament")
    os.makedirs(out_dir, exist_ok=True)

    json_path = os.path.join(out_dir, f"{out_prefix}.json")
    output_payload = {
        "matchup": "syzygy_natural_conversion_egs_vs_tactical",
        "engine_a": eng_a_name,
        "engine_b": eng_b_name,
        "time_control_ms": movetime_ms,
        "elapsed_seconds": elapsed_total_sec,
        "termination_policy": "PURE NATURAL RULES (Max 200 moves)",
        "syzygy_enabled": True,
        "mopup_enabled": True,
        "statistics": stats_summary,
        "terminations": terminations_count,
        "conversion_telemetry": {
            "engine_a": {"achieved": th_events_a, "converted": th_converted_a, "conversion_rate": th_converted_a / th_events_a if th_events_a else 0.0},
            "engine_b": {"achieved": th_events_b, "converted": th_converted_b, "conversion_rate": th_converted_b / th_events_b if th_events_b else 0.0},
        },
        "pair_results": pair_results,
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=2)

    print(f"\nSaved natural tournament results to: {json_path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=50)
    parser.add_argument("--movetime", type=int, default=250)
    parser.add_argument("--concurrency", type=int, default=4)
    args = parser.parse_args()

    run_tournament(args.pairs, args.movetime, args.concurrency)
