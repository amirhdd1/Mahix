"""
Milestone 7: Retrospective Re-scoring of Original E010 Matchup 2 Games.
Properly reconstructs all 100 game records from E010 Matchup 2:
1. Pushes opening moves from TOURNAMENT_OPENINGS_50.
2. Replays moves via board.push_san(m).
3. Applies the symmetric material adjudication policy (|mat_diff| >= 7 held for 16 consecutive plies).
4. Tracks natural checkmate, stalemate, repetition, and 50-move rule.
"""

import os
import sys
import json
import chess
import numpy as np
from scipy import stats

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from experiments.E010_powered_paired_tournaments.openings import TOURNAMENT_OPENINGS_50

E010_JSON_PATH = os.path.join(PROJECT_ROOT, "experiments", "E010_powered_paired_tournaments", "matchup2_egs_vs_tactical_adaptive_results.json")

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


def rescore_single_game(game_dict: dict, opening_moves: list, threshold: int = 7, required_plies: int = 16) -> dict:
    white_name = game_dict["white"]
    black_name = game_dict["black"]
    original_result = game_dict["result"]
    original_term = game_dict["termination"]
    san_moves = game_dict["moves"]

    board = chess.Board()
    for m in opening_moves:
        try:
            board.push_san(m)
        except Exception:
            try:
                board.push(chess.Move.from_uci(m))
            except Exception:
                pass

    adjudicated_result = None
    adjudicated_term = None
    adjudicated_ply = None

    leader = None
    leader_counter = 0

    for ply_idx, m_san in enumerate(san_moves):
        try:
            mv = board.parse_san(m_san)
            board.push(mv)
        except Exception:
            break

        # Calculate material difference
        w_mat = sum(len(board.pieces(pt, chess.WHITE)) * val for pt, val in PIECE_VALUES.items())
        b_mat = sum(len(board.pieces(pt, chess.BLACK)) * val for pt, val in PIECE_VALUES.items())
        diff = w_mat - b_mat

        if diff >= threshold:
            current_leader = chess.WHITE
        elif diff <= -threshold:
            current_leader = chess.BLACK
        else:
            current_leader = None

        if current_leader is not None and current_leader == leader:
            leader_counter += 1
        elif current_leader is not None:
            leader = current_leader
            leader_counter = 1
        else:
            leader = None
            leader_counter = 0

        # Check if symmetric material adjudication threshold reached
        if leader_counter >= required_plies:
            adjudicated_result = "1-0" if leader == chess.WHITE else "0-1"
            adjudicated_term = "material_adjudication"
            adjudicated_ply = len(board.move_stack)
            break

    # If no material adjudication was reached during the moves played
    if adjudicated_result is None:
        if board.is_checkmate():
            adjudicated_result = "0-1" if board.turn == chess.WHITE else "1-0"
            adjudicated_term = "checkmate"
            adjudicated_ply = len(board.move_stack)
        elif board.is_stalemate():
            adjudicated_result = "1/2-1/2"
            adjudicated_term = "stalemate"
            adjudicated_ply = len(board.move_stack)
        elif board.is_insufficient_material():
            adjudicated_result = "1/2-1/2"
            adjudicated_term = "insufficient_material"
            adjudicated_ply = len(board.move_stack)
        elif board.can_claim_threefold_repetition() or board.is_repetition(3):
            adjudicated_result = "1/2-1/2"
            adjudicated_term = "threefold_repetition"
            adjudicated_ply = len(board.move_stack)
        elif board.can_claim_fifty_moves() or board.is_fifty_moves():
            adjudicated_result = "1/2-1/2"
            adjudicated_term = "50_move_rule"
            adjudicated_ply = len(board.move_stack)
        else:
            # Reached move 120 (ply 240) in original tournament
            # Check terminal position material lead
            w_mat = sum(len(board.pieces(pt, chess.WHITE)) * val for pt, val in PIECE_VALUES.items())
            b_mat = sum(len(board.pieces(pt, chess.BLACK)) * val for pt, val in PIECE_VALUES.items())
            diff = w_mat - b_mat
            if diff >= threshold and leader_counter >= 8:
                adjudicated_result = "1-0"
                adjudicated_term = "terminal_material_lead"
                adjudicated_ply = len(board.move_stack)
            elif diff <= -threshold and leader_counter >= 8:
                adjudicated_result = "0-1"
                adjudicated_term = "terminal_material_lead"
                adjudicated_ply = len(board.move_stack)
            else:
                adjudicated_result = "1/2-1/2"
                adjudicated_term = "adjudicated_draw"
                adjudicated_ply = len(board.move_stack)

    score_w = 1.0 if adjudicated_result == "1-0" else (0.5 if adjudicated_result == "1/2-1/2" else 0.0)
    score_b = 1.0 if adjudicated_result == "0-1" else (0.5 if adjudicated_result == "1/2-1/2" else 0.0)

    return {
        "white": white_name,
        "black": black_name,
        "original_result": original_result,
        "original_termination": original_term,
        "original_moves_count": len(san_moves),
        "rescored_result": adjudicated_result,
        "rescored_termination": adjudicated_term,
        "rescored_ply": adjudicated_ply,
        "score_white": score_w,
        "score_black": score_b,
    }


def compute_cluster_stats(pair_scores_a: list) -> dict:
    K = len(pair_scores_a)
    Y = np.array(pair_scores_a, dtype=np.float64)
    total_score = float(np.sum(Y))
    score_rate = total_score / (2.0 * K)
    s_Y = float(np.std(Y, ddof=1))
    se_score_rate = s_Y / (2.0 * np.sqrt(K))
    df = K - 1
    t_crit = float(stats.t.ppf(0.975, df=df))
    ci_half = t_crit * se_score_rate
    ci_lower = max(0.0, score_rate - ci_half)
    ci_upper = min(1.0, score_rate + ci_half)

    d_k = Y - 1.0
    mean_d = float(np.mean(d_k))
    s_d = float(np.std(d_k, ddof=1))
    se_d = s_d / np.sqrt(K)
    t_stat = mean_d / se_d if se_d > 1e-12 else 0.0
    p_val = float(2.0 * (1.0 - stats.t.cdf(abs(t_stat), df=df)))

    elo_pt = elo_from_score_rate(score_rate)
    elo_lo = elo_from_score_rate(ci_lower)
    elo_hi = elo_from_score_rate(ci_upper)

    return {
        "total_score_a": total_score,
        "score_rate_a": score_rate,
        "se_score_rate": se_score_rate,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "elo_point": elo_pt,
        "elo_lower": elo_lo,
        "elo_upper": elo_hi,
        "t_stat": t_stat,
        "p_val": p_val,
    }


def run_rescoring():
    print("=" * 90)
    print("RETROSPECTIVE RE-SCORING: ORIGINAL E010 MATCHUP 2 (100 GAMES)")
    print("Testing the move-cap hypothesis directly on the original game records")
    print("=" * 90)

    with open(E010_JSON_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    eng_a = data["engine_a"]  # Mahix-EGS-Full (Compiled)
    eng_b = data["engine_b"]  # Tactical-Adaptive (Compiled)

    rescored_pairs = []
    pair_scores_orig_a = []
    pair_scores_rescore_a = []

    terminations_orig = {}
    terminations_rescored = {}

    changed_pairs = 0

    for pair in data["pair_results"]:
        p_idx = pair["pair_index"]
        op_name = pair["opening_name"]
        eco = pair["eco"]
        op_moves = TOURNAMENT_OPENINGS_50[p_idx - 1][2]

        # Rescore Game 1 and Game 2
        g1_res = rescore_single_game(pair["game1"], op_moves)
        g2_res = rescore_single_game(pair["game2"], op_moves)

        orig_sc_a = pair["pair_score_a"]
        pair_scores_orig_a.append(orig_sc_a)

        sc_a_g1 = g1_res["score_white"] if g1_res["white"] == eng_a else g1_res["score_black"]
        sc_a_g2 = g2_res["score_white"] if g2_res["white"] == eng_a else g2_res["score_black"]
        rescore_sc_a = sc_a_g1 + sc_a_g2
        pair_scores_rescore_a.append(rescore_sc_a)

        for g in [pair["game1"], pair["game2"]]:
            terminations_orig[g["termination"]] = terminations_orig.get(g["termination"], 0) + 1
        for g in [g1_res, g2_res]:
            terminations_rescored[g["rescored_termination"]] = terminations_rescored.get(g["rescored_termination"], 0) + 1

        if rescore_sc_a != orig_sc_a:
            changed_pairs += 1

        rescored_pairs.append({
            "pair_index": p_idx,
            "opening_name": op_name,
            "eco": eco,
            "game1": g1_res,
            "game2": g2_res,
            "original_score_a": orig_sc_a,
            "rescored_score_a": rescore_sc_a,
        })

    stats_orig = compute_cluster_stats(pair_scores_orig_a)
    stats_rescore = compute_cluster_stats(pair_scores_rescore_a)

    print("\n" + "=" * 90)
    print("SIDE-BY-SIDE STATISTICAL COMPARISON: E010 ORIGINAL VS RETROSPECTIVE RESCORE")
    print("=" * 90)
    print(f"Metric                      E010 Original (120m cap)     E010 Retrospective Rescore")
    print("-" * 90)
    print(f"Score {eng_a}: {stats_orig['total_score_a']:.1f} / 100 ({stats_orig['score_rate_a']*100:.1f}%)        {stats_rescore['total_score_a']:.1f} / 100 ({stats_rescore['score_rate_a']*100:.1f}%)")
    print(f"Score {eng_b}: {100.0 - stats_orig['total_score_a']:.1f} / 100 ({(1.0-stats_orig['score_rate_a'])*100:.1f}%)        {100.0 - stats_rescore['total_score_a']:.1f} / 100 ({(1.0-stats_rescore['score_rate_a'])*100:.1f}%)")
    print(f"Score Rate Difference:      {(stats_orig['score_rate_a'] - 0.5)*200:+.1f}%                      {(stats_rescore['score_rate_a'] - 0.5)*200:+.1f}%")
    print(f"Point Elo Advantage:        {stats_orig['elo_point']:+.1f} Elo                  {stats_rescore['elo_point']:+.1f} Elo")
    print(f"95% Confidence Interval:    [{stats_orig['elo_lower']:+.1f}, {stats_orig['elo_upper']:+.1f}] Elo         [{stats_rescore['elo_lower']:+.1f}, {stats_rescore['elo_upper']:+.1f}] Elo")
    print(f"Paired t-test:              t(49) = {stats_orig['t_stat']:+.4f}              t(49) = {stats_rescore['t_stat']:+.4f}")
    print(f"p-value:                    p = {stats_orig['p_val']:.6e}            p = {stats_rescore['p_val']:.6e}")
    print(f"Pairs with Changed Scores:  0 / 50                       {changed_pairs} / 50 pairs")
    print("=" * 90)

    print("\nTERMINATIONS BREAKDOWN:")
    print(f"Original E010:   {terminations_orig}")
    print(f"Rescored E010:   {terminations_rescored}")

    out_json = os.path.join(PROJECT_ROOT, "experiments", "E012_milestone7_native_prototype_and_adjudication_validation", "e010_retrospective_rescore_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({
            "original_statistics": stats_orig,
            "rescored_statistics": stats_rescore,
            "original_terminations": terminations_orig,
            "rescored_terminations": terminations_rescored,
            "changed_pairs_count": changed_pairs,
            "pairs": rescored_pairs,
        }, f, indent=2)

    print(f"\nSaved retrospective rescoring to: {out_json}")


if __name__ == "__main__":
    run_rescoring()
