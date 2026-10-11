"""
experiments/E017_egs_ta_native_revival/run_fresh_openings_tournament.py
Generalization Test: Replicates the strongest result (TA-V2 vs Variant D)
on a completely fresh, disjoint 25-opening suite (50 games, colors reversed).

Evaluates:
- Candidate: Mahix-TA-V2 (Native Tactical-Adaptive + Model V2)
- Baseline: Mahix 1.1-D (Native Fixed-T1 + Model V2)

Under:
- Strict 250 ms/move fixed wall-clock budget
- Pure natural FIDE rules
- Clustered paired statistics (95% Elo CI, paired t-test)
"""

import os
import sys
import time
import math
import json
import argparse
from typing import Dict, List, Tuple, Any, Optional
from concurrent.futures import ProcessPoolExecutor, as_completed
import chess
import chess.pgn
import numpy as np
from scipy import stats

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from experiments.E017_egs_ta_native_revival.fresh_openings import FRESH_OPENINGS_50
from engine.book.opening_book import OpeningBookManager
from engine.endgame.tablebase import TablebaseManager
from engine.search.native_search import NativeSearchEngine

V2_ONNX = os.path.join(PROJECT_ROOT, "models", "fixed_t1_v2.onnx")
PGN_DIR = os.path.join(PROJECT_ROOT, "experiments", "E017_egs_ta_native_revival", "pgn")
os.makedirs(PGN_DIR, exist_ok=True)

VARIANTS = {
    "TA_V2": {
        "name": "Mahix-TA-V2 (Native Tactical-Adaptive + V2)",
        "model": V2_ONNX,
        "policy": "tactical_adaptive",
    },
    "EGS_V2": {
        "name": "Mahix-EGS-V2 (Native EGS + V2)",
        "model": V2_ONNX,
        "policy": "egs",
    },
    "D": {
        "name": "Mahix 1.1-D (Native Fixed-T1 + V2)",
        "model": V2_ONNX,
        "policy": "fixed_t1",
    },
}

_worker_book: Optional[OpeningBookManager] = None
_worker_tb: Optional[TablebaseManager] = None

def get_worker_resources() -> Tuple[OpeningBookManager, TablebaseManager]:
    global _worker_book, _worker_tb
    if _worker_book is None:
        _worker_book = OpeningBookManager()
    if _worker_tb is None:
        _worker_tb = TablebaseManager()
    return _worker_book, _worker_tb

def play_fresh_game(
    white_var: str,
    black_var: str,
    opening_name: str,
    eco: str,
    opening_moves: List[str],
    game_round: str,
    time_limit_s: float = 0.250,
    max_moves: int = 200,
) -> Dict[str, Any]:
    book, tb = get_worker_resources()
    b = chess.Board()
    for om in opening_moves:
        try:
            b.push_san(om)
        except Exception:
            try:
                b.push(chess.Move.from_uci(om))
            except Exception:
                pass

    eng_white = NativeSearchEngine(
        model_path=VARIANTS[white_var]["model"],
        hash_size_mb=32,
        book=book,
        tablebase=tb,
        search_policy=VARIANTS[white_var]["policy"],
    )
    eng_black = NativeSearchEngine(
        model_path=VARIANTS[black_var]["model"],
        hash_size_mb=32,
        book=book,
        tablebase=tb,
        search_policy=VARIANTS[black_var]["policy"],
    )

    moves_played = []
    white_times = []
    black_times = []
    white_nodes = []
    black_nodes = []
    white_depths = []
    black_depths = []

    while not b.is_game_over() and b.fullmove_number <= max_moves:
        side = b.turn
        eng = eng_white if side == chess.WHITE else eng_black

        t0 = time.perf_counter()
        res = eng.search(b, time_limit=time_limit_s)
        elapsed = time.perf_counter() - t0

        mv = res.best_move
        if mv is None or mv not in b.legal_moves:
            legal = list(b.legal_moves)
            if not legal:
                break
            mv = legal[0]

        if side == chess.WHITE:
            white_times.append(elapsed)
            white_nodes.append(res.nodes)
            white_depths.append(res.depth)
        else:
            black_times.append(elapsed)
            black_nodes.append(res.nodes)
            black_depths.append(res.depth)

        moves_played.append(mv.uci())
        b.push(mv)

    if b.is_checkmate():
        result = "0-1" if b.turn == chess.WHITE else "1-0"
        termination = "checkmate"
    elif b.is_stalemate():
        result = "1/2-1/2"
        termination = "stalemate"
    elif b.is_insufficient_material():
        result = "1/2-1/2"
        termination = "insufficient_material"
    elif b.is_fifty_moves():
        result = "1/2-1/2"
        termination = "fifty_move_rule"
    elif b.is_repetition(3):
        result = "1/2-1/2"
        termination = "threefold_repetition"
    elif b.fullmove_number > max_moves:
        result = "1/2-1/2"
        termination = "truncated_unresolved_200_moves"
    else:
        result = "1/2-1/2"
        termination = "adjudicated_draw"

    score_white = 1.0 if result == "1-0" else (0.5 if result == "1/2-1/2" else 0.0)
    score_black = 1.0 - score_white

    pgn_game = chess.pgn.Game()
    pgn_game.headers["Event"] = f"Fresh Opening Suite: {VARIANTS[white_var]['name']} vs {VARIANTS[black_var]['name']}"
    pgn_game.headers["Site"] = "EvilTwin Lab"
    pgn_game.headers["Date"] = time.strftime("%Y.%m.%d")
    pgn_game.headers["Round"] = str(game_round)
    pgn_game.headers["White"] = VARIANTS[white_var]["name"]
    pgn_game.headers["Black"] = VARIANTS[black_var]["name"]
    pgn_game.headers["Result"] = result
    pgn_game.headers["Opening"] = opening_name
    pgn_game.headers["ECO"] = eco
    pgn_game.headers["Termination"] = termination
    pgn_game.headers["PlyCount"] = str(len(moves_played))
    pgn_game.headers["WhiteMeanTimeMs"] = f"{float(np.mean(white_times))*1000.0:.1f}" if white_times else "0.0"
    pgn_game.headers["BlackMeanTimeMs"] = f"{float(np.mean(black_times))*1000.0:.1f}" if black_times else "0.0"
    pgn_game.headers["WhiteMaxTimeMs"] = f"{float(np.max(white_times))*1000.0:.1f}" if white_times else "0.0"
    pgn_game.headers["BlackMaxTimeMs"] = f"{float(np.max(black_times))*1000.0:.1f}" if black_times else "0.0"
    pgn_game.headers["WhiteOvershoots255"] = str(sum(1 for t in white_times if t > 0.255))
    pgn_game.headers["BlackOvershoots255"] = str(sum(1 for t in black_times if t > 0.255))
    pgn_game.headers["WhiteOvershoots"] = str(sum(1 for t in white_times if t > 0.280))
    pgn_game.headers["BlackOvershoots"] = str(sum(1 for t in black_times if t > 0.280))
    pgn_game.headers["WhiteMeanNodes"] = f"{float(np.mean(white_nodes)):.1f}" if white_nodes else "0.0"
    pgn_game.headers["BlackMeanNodes"] = f"{float(np.mean(black_nodes)):.1f}" if black_nodes else "0.0"
    pgn_game.headers["WhiteMeanDepth"] = f"{float(np.mean(white_depths)):.1f}" if white_depths else "0.0"
    pgn_game.headers["BlackMeanDepth"] = f"{float(np.mean(black_depths)):.1f}" if black_depths else "0.0"

    node = pgn_game
    replay_board = chess.Board()
    for om in opening_moves:
        try:
            m = replay_board.parse_san(om)
            node = node.add_variation(m)
            replay_board.push(m)
        except Exception:
            try:
                m = chess.Move.from_uci(om)
                node = node.add_variation(m)
                replay_board.push(m)
            except Exception:
                pass

    for uci_m in moves_played:
        try:
            m = chess.Move.from_uci(uci_m)
            node = node.add_variation(m)
            replay_board.push(m)
        except Exception:
            break

    return {
        "white_var": white_var,
        "black_var": black_var,
        "round": game_round,
        "result": result,
        "termination": termination,
        "score_white": score_white,
        "score_black": score_black,
        "ply_count": len(moves_played),
        "white_mean_time": float(np.mean(white_times)) if white_times else 0.0,
        "black_mean_time": float(np.mean(black_times)) if black_times else 0.0,
        "white_max_time": float(np.max(white_times)) if white_times else 0.0,
        "black_max_time": float(np.max(black_times)) if black_times else 0.0,
        "white_overshoots_250": sum(1 for t in white_times if t > 0.250),
        "black_overshoots_250": sum(1 for t in black_times if t > 0.250),
        "white_overshoots_255": sum(1 for t in white_times if t > 0.255),
        "black_overshoots_255": sum(1 for t in black_times if t > 0.255),
        "white_overshoots_280": sum(1 for t in white_times if t > 0.280),
        "black_overshoots_280": sum(1 for t in black_times if t > 0.280),
        "white_moves": len(white_times),
        "black_moves": len(black_times),
        "white_mean_nodes": float(np.mean(white_nodes)) if white_nodes else 0.0,
        "black_mean_nodes": float(np.mean(black_nodes)) if black_nodes else 0.0,
        "white_mean_depth": float(np.mean(white_depths)) if white_depths else 0.0,
        "black_mean_depth": float(np.mean(black_depths)) if black_depths else 0.0,
        "pgn_text": str(pgn_game),
    }

def play_fresh_pair_worker(
    pair_idx: int,
    cand_var: str,
    base_var: str,
    opening_name: str,
    eco: str,
    opening_moves: List[str],
    time_limit_s: float = 0.250,
) -> Dict[str, Any]:
    # Game 1: Cand White, Base Black
    g1 = play_fresh_game(
        white_var=cand_var,
        black_var=base_var,
        opening_name=opening_name,
        eco=eco,
        opening_moves=opening_moves,
        game_round=f"{pair_idx}.1",
        time_limit_s=time_limit_s,
    )

    # Game 2: Base White, Cand Black
    g2 = play_fresh_game(
        white_var=base_var,
        black_var=cand_var,
        opening_name=opening_name,
        eco=eco,
        opening_moves=opening_moves,
        game_round=f"{pair_idx}.2",
        time_limit_s=time_limit_s,
    )

    cand_pts = g1["score_white"] + g2["score_black"]
    base_pts = g1["score_black"] + g2["score_white"]
    diff = (cand_pts - base_pts) / 2.0

    return {
        "pair_index": pair_idx,
        "opening_name": opening_name,
        "eco": eco,
        "candidate_points": cand_pts,
        "baseline_points": base_pts,
        "score_diff": diff,
        "game1": g1,
        "game2": g2,
    }

def run_fresh_matchup(
    cand_var: str,
    base_var: str,
    n_pairs: int = 50,
    max_workers: int = 6,
    time_limit_s: float = 0.250,
) -> Dict[str, Any]:
    suite = FRESH_OPENINGS_50[:n_pairs]
    matchup_slug = f"{cand_var.lower()}_vs_{base_var.lower()}_fresh{n_pairs}"
    pgn_path = os.path.join(PGN_DIR, f"matchup_{matchup_slug}.pgn")

    print("\n" + "=" * 80)
    print(f"FRESH OPENING SUITE GENERALIZATION MATCHUP: {VARIANTS[cand_var]['name']} vs {VARIANTS[base_var]['name']}")
    print(f"Configuration: {len(suite)} Fresh Opening Pairs ({len(suite) * 2} Games, Colors Reversed)")
    print(f"Time Budget: {int(time_limit_s * 1000)} ms/move fixed")
    print(f"Workers: {max_workers}")
    print("=" * 80 + "\n")

    t_start = time.perf_counter()
    tasks = []
    for idx, op_info in enumerate(suite):
        tasks.append((idx + 1, cand_var, base_var, op_info[0], op_info[1], op_info[2], time_limit_s))

    completed_pairs = []
    with open(pgn_path, "w", encoding="utf-8") as pgn_file:
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(play_fresh_pair_worker, t[0], t[1], t[2], t[3], t[4], t[5], t[6]): t[0]
                for t in tasks
            }
            done_count = 0
            for fut in as_completed(futures):
                res = fut.result()
                completed_pairs.append(res)
                done_count += 1
                pgn_file.write(res["game1"]["pgn_text"] + "\n\n")
                pgn_file.write(res["game2"]["pgn_text"] + "\n\n")
                pgn_file.flush()
                g1_res = res["game1"]["result"]
                g2_res = res["game2"]["result"]
                print(f"[{done_count:2d}/25] Pair #{res['pair_index']:02d} ({res['eco']} {res['opening_name'][:25]:25s}): G1={g1_res} G2={g2_res} (Cand pts: {res['candidate_points']:.1f}/2.0)")

    elapsed = time.perf_counter() - t_start

    cand_total = sum(p["candidate_points"] for p in completed_pairs)
    base_total = sum(p["baseline_points"] for p in completed_pairs)
    pair_diffs = [p["score_diff"] for p in completed_pairs]
    cand_wins = sum(1 for p in completed_pairs for g in [p["game1"], p["game2"]] if (g["white_var"] == cand_var and g["result"] == "1-0") or (g["black_var"] == cand_var and g["result"] == "0-1"))
    base_wins = sum(1 for p in completed_pairs for g in [p["game1"], p["game2"]] if (g["white_var"] == base_var and g["result"] == "1-0") or (g["black_var"] == base_var and g["result"] == "0-1"))
    draws = sum(1 for p in completed_pairs for g in [p["game1"], p["game2"]] if g["result"] == "1/2-1/2")

    mean_diff = float(np.mean(pair_diffs))
    std_diff = float(np.std(pair_diffs, ddof=1))
    se_diff = std_diff / math.sqrt(len(pair_diffs))
    t_stat = mean_diff / se_diff if se_diff > 0 else 0.0
    p_val = float(2 * (1 - stats.t.cdf(abs(t_stat), df=len(pair_diffs) - 1)))

    total_games = len(pair_diffs) * 2
    score_pct = (cand_total / total_games) * 100.0

    p_cand = max(0.001, min(0.999, cand_total / total_games))
    net_elo = -400.0 * math.log10(1.0 / p_cand - 1.0)
    se_p = math.sqrt(p_cand * (1.0 - p_cand) / total_games)
    ci_low_p = max(0.001, p_cand - 1.96 * se_p)
    ci_high_p = min(0.999, p_cand + 1.96 * se_p)
    ci_low_elo = -400.0 * math.log10(1.0 / ci_low_p - 1.0)
    ci_high_elo = -400.0 * math.log10(1.0 / ci_high_p - 1.0)

    all_games = [g for p in completed_pairs for g in [p["game1"], p["game2"]]]
    total_moves = sum(g.get("white_moves", 0) + g.get("black_moves", 0) for g in all_games)
    total_overshoots_250 = sum(g.get("white_overshoots_250", 0) + g.get("black_overshoots_250", 0) for g in all_games)
    peak_move_time_ms = max(max(g["white_max_time"], g["black_max_time"]) for g in all_games) * 1000.0 if all_games else 0.0

    print("\n" + "=" * 80)
    print(f"FRESH SUITE SUMMARY: {cand_var} vs {base_var}")
    print(f"Total Games: {total_games} | Score: {cand_total:.1f} - {base_total:.1f} ({score_pct:.2f}%)")
    print(f"Record: +{cand_wins} ={draws} -{base_wins}")
    print(f"Net Elo: {net_elo:+.1f} [95% CI: {ci_low_elo:+.1f}, {ci_high_elo:+.1f}]")
    print(f"Paired t({len(pair_diffs)-1}) = {t_stat:.2f} (p = {p_val:.4e})")
    print(f"Timing Compliance: {total_overshoots_250}/{total_moves} moves > 250.0 ms (Peak latency: {peak_move_time_ms:.1f} ms)")
    print(f"Elapsed Time: {elapsed:.1f} s")
    print("=" * 80 + "\n")

    return {
        "candidate": cand_var,
        "baseline": base_var,
        "opening_suite": f"FRESH_OPENINGS_{len(completed_pairs)}",
        "total_pairs": len(completed_pairs),
        "total_games": total_games,
        "candidate_points": cand_total,
        "baseline_points": base_total,
        "score_percentage": score_pct,
        "timing_compliance": {
            "total_moves": total_moves,
            "moves_exceeding_250ms": total_overshoots_250,
            "compliance_rate_pct": ((total_moves - total_overshoots_250) / max(1, total_moves)) * 100.0,
            "peak_latency_ms": peak_move_time_ms,
        },
        "record": {
            "candidate_wins": cand_wins,
            "draws": draws,
            "baseline_wins": base_wins,
        },
        "paired_statistics": {
            "mean_score_diff_per_pair": mean_diff,
            "std_score_diff": std_diff,
            "standard_error": se_diff,
            "t_statistic": t_stat,
            "degrees_of_freedom": len(pair_diffs) - 1,
            "p_value": p_val,
            "significant_at_05": p_val < 0.05,
        },
        "elo": {
            "net_elo": net_elo,
            "ci_95_low": ci_low_elo,
            "ci_95_high": ci_high_elo,
        },
        "elapsed_seconds": elapsed,
        "pgn_file": pgn_path,
    }

def main():
    parser = argparse.ArgumentParser(description="Fresh Opening Suite Generalization Runner")
    parser.add_argument("--candidate", type=str, default="TA_V2", choices=list(VARIANTS.keys()))
    parser.add_argument("--baseline", type=str, default="D", choices=list(VARIANTS.keys()))
    parser.add_argument("--pairs", type=int, default=50)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--time_limit", type=float, default=0.250)
    args = parser.parse_args()

    results_file = os.path.join(PROJECT_ROOT, "experiments", "E017_egs_ta_native_revival", "fresh_openings_results.json")
    results_doc = {}
    if os.path.exists(results_file):
        try:
            with open(results_file, "r") as f:
                results_doc = json.load(f)
        except Exception:
            pass

    key = f"{args.candidate.lower()}_vs_{args.baseline.lower()}_fresh{args.pairs}"
    res = run_fresh_matchup(
        cand_var=args.candidate,
        base_var=args.baseline,
        n_pairs=args.pairs,
        max_workers=args.workers,
        time_limit_s=args.time_limit,
    )

    results_doc.setdefault("fresh_matchups", {})[key] = res
    with open(results_file, "w") as f:
        json.dump(results_doc, f, indent=2)

    print(f"Fresh openings results updated in: {results_file}")

if __name__ == "__main__":
    main()
