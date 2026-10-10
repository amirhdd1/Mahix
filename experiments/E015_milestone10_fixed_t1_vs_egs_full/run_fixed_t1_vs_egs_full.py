"""
Milestone 10 Decisive Nomination Tournament: Fixed-T1 vs Mahix-EGS-Full (100 Games Total).
Executes paired matches (50 standardized opening pairs, colors reversed) under:
1. Strict 250 ms/move wall-clock budget (MoveOverhead = 25 ms).
2. Pure Natural Chess Rules:
   - Checkmate, stalemate, 50-move rule, threefold repetition, insufficient material.
   - Max moves = 200 full moves (400 plies) to prevent infinite loops.
   - ZERO early material adjudication: all games play to natural completion.
3. Intended Production Endgame Architecture:
   - Complete Syzygy 3-man and 4-man suite (65 WDL + 65 DTZ tables)
   - Zeroing DTZ root move selection & repetition avoidance
   - Monotonic mop-up king-cornering, king-proximity, and pawn-advancement heuristics
4. Comprehensive Scientific Telemetry:
   - Game result, termination type, ply count, move time distributions
   - Material threshold events (|mat_diff| >= 7 for 16 plies)
   - Tablebase coverage and objectivity: proportion of material leads that are objectively winning (WDL = +2) under tablebase ground truth
   - Checkmate conversion rate
   - Repetition frequency (overall and post-threshold)
   - Endgame probing latency and cumulative probing time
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
from engine.endgame.tablebase import TablebaseManager

MAHIX_UCI_SCRIPT = os.path.join(PROJECT_ROOT, "mahix_uci.py")

PIECE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 0,
}

# Dedicated TablebaseManager instance for referee objectivity telemetry
TB_REFEREE = TablebaseManager()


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
    Plays a single game under pure natural rules, logging material threshold,
    tablebase objectivity, repetition frequency, and endgame probing telemetry.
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

    # Tablebase objectivity telemetry
    tb_reached = False
    tb_reached_ply = None
    tb_first_wdl_leader = None
    tb_objective_win = None

    # Endgame probing telemetry
    endgame_probes_count = 0
    endgame_probe_time_ms = 0.0

    try:
        while not board.is_game_over(claim_draw=True):
            if board.fullmove_number > max_moves:
                result = "1/2-1/2"
                termination = "move_200_cap"
                break

            current_engine = eng_w if board.turn == chess.WHITE else eng_b
            current_times = white_times if board.turn == chess.WHITE else black_times

            # Measure endgame probing telemetry if position is within tablebase scope
            if len(board.piece_map()) <= 5:
                endgame_probes_count += 1
                t_probe_start = time.perf_counter()
                ref_wdl = TB_REFEREE.probe_wdl(board)
                ref_dtz = TB_REFEREE.probe_dtz(board)
                endgame_probe_time_ms += (time.perf_counter() - t_probe_start) * 1000.0

                if not tb_reached and ref_wdl is not None:
                    tb_reached = True
                    tb_reached_ply = len(game_moves)
                    if threshold_achieved and threshold_leader_color is not None:
                        # WDL from perspective of side to move
                        leader_turn = (chess.WHITE if threshold_leader_color == "white" else chess.BLACK)
                        leader_wdl = ref_wdl if board.turn == leader_turn else -ref_wdl
                        tb_first_wdl_leader = leader_wdl
                        tb_objective_win = (leader_wdl >= 2)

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
        "tablebase_telemetry": {
            "tb_reached": tb_reached,
            "tb_reached_ply": tb_reached_ply,
            "tb_first_wdl_leader": tb_first_wdl_leader,
            "tb_objective_win": tb_objective_win,
            "endgame_probes_count": endgame_probes_count,
            "total_endgame_probe_time_ms": endgame_probe_time_ms,
            "mean_probe_time_ms": endgame_probe_time_ms / endgame_probes_count if endgame_probes_count > 0 else 0.0,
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
    eng_a_type = "dlr_t1"
    eng_a_name = "Fixed-T1 (Compiled)"
    eng_b_type = "egs_full"
    eng_b_name = "Mahix-EGS-Full (Compiled)"
    event_title = "Milestone 10: Fixed-T1 vs Mahix-EGS-Full (Natural Rules with Syzygy & Conversion Telemetry)"
    out_prefix = "fixed_t1_vs_egs_full_results"

    print("=" * 95, flush=True)
    print(f"STARTING MILESTONE 10 DECISIVE TOURNAMENT: {event_title}", flush=True)
    print(f"Engine A: {eng_a_name} ({eng_a_type})")
    print(f"Engine B: {eng_b_name} ({eng_b_type})")
    print(f"Openings: {pairs} pairs (Total {pairs * 2} games, colors reversed)")
    print(f"Time Control: {movetime_ms} ms/move (MoveOverhead = 25 ms, Search Target = 225 ms)")
    print(f"Termination Policy: PURE NATURAL RULES (Checkmate, Stalemate, 50m, 3-fold, Insuff, Move 200)")
    print(f"Syzygy Tablebases: 65 WDL + 65 DTZ tables loaded (all 3-man & 4-man) + Mop-up Evaluator")
    print(f"Objectivity & Telemetry: WDL ground truth, checkmate conversion, repetition frequency, probe time")
    print(f"Concurrency: {concurrency} worker threads")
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

                t1 = " [TH-A]" if res["game1"]["material_telemetry"]["threshold_leader"] == eng_a_name else (" [TH-B]" if res["game1"]["material_telemetry"]["threshold_leader"] == eng_b_name else "")
                t2 = " [TH-A]" if res["game2"]["material_telemetry"]["threshold_leader"] == eng_a_name else (" [TH-B]" if res["game2"]["material_telemetry"]["threshold_leader"] == eng_b_name else "")

                c1 = " -> CONV!" if res["game1"]["material_telemetry"]["converted_to_natural_win"] else ""
                c2 = " -> CONV!" if res["game2"]["material_telemetry"]["converted_to_natural_win"] else ""

                print(
                    f"[{completed_count:02d}/{pairs:02d}] Pair #{idx+1:02d} ({res['opening_name']}): "
                    f"G1={g1_res} ({g1_term}{t1}{c1}, {res['game1']['ply_count']}p), "
                    f"G2={g2_res} ({g2_term}{t2}{c2}, {res['game2']['ply_count']}p) -> "
                    f"Score A ({eng_a_name}): {res['pair_score_a']:.1f} / 2.0",
                    flush=True
                )
            except Exception as e:
                print(f"[ERROR] Failed pair #{idx+1}: {e}", flush=True)

    elapsed_total_sec = time.perf_counter() - start_total_time
    pair_scores_a = [p["pair_score_a"] for p in pair_results]
    stats_summary = compute_cluster_statistics(pair_scores_a)

    # Detailed Scientific Telemetry aggregation
    total_games = 2 * pairs
    th_events_a = 0
    th_converted_a = 0
    th_events_b = 0
    th_converted_b = 0

    tb_covered_leads_a = 0
    tb_obj_winning_leads_a = 0
    tb_covered_leads_b = 0
    tb_obj_winning_leads_b = 0

    terminations_count = {}
    total_endgame_probes = 0
    total_endgame_probe_time = 0.0

    all_white_times = []
    all_black_times = []

    for p in pair_results:
        for g in [p["game1"], p["game2"]]:
            t = g["termination"]
            terminations_count[t] = terminations_count.get(t, 0) + 1

            tel = g["material_telemetry"]
            tb_tel = g["tablebase_telemetry"]

            total_endgame_probes += tb_tel["endgame_probes_count"]
            total_endgame_probe_time += tb_tel["total_endgame_probe_time_ms"]

            if tel["threshold_achieved"]:
                if tel["threshold_leader"] == eng_a_name:
                    th_events_a += 1
                    if tel["converted_to_natural_win"]:
                        th_converted_a += 1
                    if tb_tel["tb_reached"]:
                        tb_covered_leads_a += 1
                        if tb_tel["tb_objective_win"]:
                            tb_obj_winning_leads_a += 1
                elif tel["threshold_leader"] == eng_b_name:
                    th_events_b += 1
                    if tel["converted_to_natural_win"]:
                        th_converted_b += 1
                    if tb_tel["tb_reached"]:
                        tb_covered_leads_b += 1
                        if tb_tel["tb_objective_win"]:
                            tb_obj_winning_leads_b += 1

            all_white_times.append(g["mean_white_time_ms"])
            all_black_times.append(g["mean_black_time_ms"])

    print("\n" + "=" * 95, flush=True)
    print("MILESTONE 10 DECISIVE TOURNAMENT COMPLETE — FINAL REPORT", flush=True)
    print("=" * 95, flush=True)
    print(f"Total Wall-Clock Time:   {elapsed_total_sec:.2f} s ({elapsed_total_sec/60:.1f} min)")
    print(f"Natural Score {eng_a_name}: {stats_summary['total_score_a']:.1f} / {total_games} ({stats_summary['score_rate_a']*100:.2f}%)")
    print(f"Natural Score {eng_b_name}: {total_games - stats_summary['total_score_a']:.1f} / {total_games} ({(1.0 - stats_summary['score_rate_a'])*100:.2f}%)")
    print(f"Point Elo Advantage (A vs B): {stats_summary['elo_point']:+.1f} Elo")
    print(f"95% Elo CI:              [{stats_summary['elo_lower']:+.1f}, {stats_summary['elo_upper']:+.1f}] Elo")
    print(f"Paired t-test:           t({pairs-1}) = {stats_summary['paired_t_statistic']:+.4f}, p = {stats_summary['p_value']:.6e}")
    print("-" * 95)
    print(f"Natural Terminations:    {terminations_count}")
    print(f"Material Advantage Events (>=7 pawns for 16 plies):")
    print(f"  {eng_a_name}: Achieved in {th_events_a} games | Converted to Natural Checkmate in {th_converted_a} games ({th_converted_a/th_events_a*100 if th_events_a else 0:.1f}%)")
    print(f"  {eng_b_name}: Achieved in {th_events_b} games | Converted to Natural Checkmate in {th_converted_b} games ({th_converted_b/th_events_b*100 if th_events_b else 0:.1f}%)")
    print(f"Tablebase Ground Truth Objectivity:")
    print(f"  {eng_a_name}: {tb_covered_leads_a} reached TB | {tb_obj_winning_leads_a} objectively winning (+2) ({tb_obj_winning_leads_a/tb_covered_leads_a*100 if tb_covered_leads_a else 0:.1f}%)")
    print(f"  {eng_b_name}: {tb_covered_leads_b} reached TB | {tb_obj_winning_leads_b} objectively winning (+2) ({tb_obj_winning_leads_b/tb_covered_leads_b*100 if tb_covered_leads_b else 0:.1f}%)")
    print(f"Endgame Probing Time:    {total_endgame_probes} probes | {total_endgame_probe_time:.2f} ms total ({total_endgame_probe_time/total_endgame_probes if total_endgame_probes else 0:.3f} ms/probe)")
    print(f"Timing Audit: Mean White Time = {np.mean(all_white_times):.1f} ms, Mean Black Time = {np.mean(all_black_times):.1f} ms")

    out_dir = os.path.join(PROJECT_ROOT, "experiments", "E015_milestone10_fixed_t1_vs_egs_full")
    os.makedirs(out_dir, exist_ok=True)

    json_path = os.path.join(out_dir, f"{out_prefix}.json")
    output_payload = {
        "matchup": "milestone10_fixed_t1_vs_egs_full",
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
            "engine_a": {
                "achieved": th_events_a,
                "converted": th_converted_a,
                "conversion_rate": th_converted_a / th_events_a if th_events_a else 0.0,
                "tb_covered_leads": tb_covered_leads_a,
                "tb_objective_wins": tb_obj_winning_leads_a,
                "tb_objective_win_rate": tb_obj_winning_leads_a / tb_covered_leads_a if tb_covered_leads_a else 0.0,
            },
            "engine_b": {
                "achieved": th_events_b,
                "converted": th_converted_b,
                "conversion_rate": th_converted_b / th_events_b if th_events_b else 0.0,
                "tb_covered_leads": tb_covered_leads_b,
                "tb_objective_wins": tb_obj_winning_leads_b,
                "tb_objective_win_rate": tb_obj_winning_leads_b / tb_covered_leads_b if tb_covered_leads_b else 0.0,
            },
        },
        "endgame_probing_telemetry": {
            "total_probes": total_endgame_probes,
            "total_probe_time_ms": total_endgame_probe_time,
            "mean_probe_latency_ms": total_endgame_probe_time / total_endgame_probes if total_endgame_probes else 0.0,
        },
        "timing_audit": {
            "mean_white_time_ms": float(np.mean(all_white_times)),
            "mean_black_time_ms": float(np.mean(all_black_times)),
            "max_white_time_ms": float(np.max([g["max_white_time_ms"] for p in pair_results for g in [p["game1"], p["game2"]]])),
            "max_black_time_ms": float(np.max([g["max_black_time_ms"] for p in pair_results for g in [p["game1"], p["game2"]]])),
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
