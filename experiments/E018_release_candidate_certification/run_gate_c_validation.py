#!/usr/bin/env python3
"""
experiments/E018_release_candidate_certification/run_gate_c_validation.py
Gate C: Validate TA vs EGS on post-freeze fresh opening suite (CERTIFICATION_OPENINGS_50).
Also compares TA-V2 vs D and EGS-V2 vs D as controls.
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

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from experiments.E018_release_candidate_certification.certification_openings import CERTIFICATION_OPENINGS_50
from engine.book.opening_book import OpeningBookManager
from engine.endgame.tablebase import TablebaseManager
from engine.search.native_search import NativeSearchEngine

V2_ONNX = os.path.join(PROJECT_ROOT, "models", "fixed_t1_v2.onnx")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "experiments", "E018_release_candidate_certification")
PGN_DIR = os.path.join(OUTPUT_DIR, "pgn")
os.makedirs(PGN_DIR, exist_ok=True)
RESULTS_JSON = os.path.join(OUTPUT_DIR, "gate_c_validation_results.json")

VARIANTS = {
    "TA_V2": {
        "name": "Mahix-TA-V2 (Native Tactical-Adaptive + V2)",
        "model": V2_ONNX,
        "policy": "tactical_adaptive",
        "use_see": True,
    },
    "EGS_V2": {
        "name": "Mahix-EGS-V2 (Native EGS + V2)",
        "model": V2_ONNX,
        "policy": "egs",
        "use_see": True,
    },
    "D": {
        "name": "Mahix 1.1-D (Native Fixed-T1 + V2)",
        "model": V2_ONNX,
        "policy": "fixed_t1",
        "use_see": True,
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

def play_game(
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
        use_see=VARIANTS[white_var]["use_see"],
    )
    eng_black = NativeSearchEngine(
        model_path=VARIANTS[black_var]["model"],
        hash_size_mb=32,
        book=book,
        tablebase=tb,
        search_policy=VARIANTS[black_var]["policy"],
        use_see=VARIANTS[black_var]["use_see"],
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
    else:
        result = "1/2-1/2"
        termination = "adjudicated_draw"

    score_white = 1.0 if result == "1-0" else (0.5 if result == "1/2-1/2" else 0.0)
    score_black = 1.0 - score_white

    pgn_game = chess.pgn.Game()
    pgn_game.headers["Event"] = f"Gate C Validation: {VARIANTS[white_var]['name']} vs {VARIANTS[black_var]['name']}"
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

    node = pgn_game
    replay = chess.Board()
    for om in opening_moves:
        try:
            m = replay.parse_san(om)
            node = node.add_variation(m)
            replay.push(m)
        except Exception:
            try:
                m = chess.Move.from_uci(om)
                node = node.add_variation(m)
                replay.push(m)
            except Exception:
                pass

    for uci_m in moves_played:
        try:
            m = chess.Move.from_uci(uci_m)
            node = node.add_variation(m)
            replay.push(m)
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
        "white_moves": len(white_times),
        "black_moves": len(black_times),
        "white_mean_time": float(np.mean(white_times)) if white_times else 0.0,
        "black_mean_time": float(np.mean(black_times)) if black_times else 0.0,
        "white_max_time": float(np.max(white_times)) if white_times else 0.0,
        "black_max_time": float(np.max(black_times)) if black_times else 0.0,
        "white_overshoots_250": sum(1 for t in white_times if t > 0.250),
        "black_overshoots_250": sum(1 for t in black_times if t > 0.250),
        "white_mean_nodes": float(np.mean(white_nodes)) if white_nodes else 0.0,
        "black_mean_nodes": float(np.mean(black_nodes)) if black_nodes else 0.0,
        "white_mean_depth": float(np.mean(white_depths)) if white_depths else 0.0,
        "black_mean_depth": float(np.mean(black_depths)) if black_depths else 0.0,
        "move_times_white": white_times,
        "move_times_black": black_times,
        "pgn_text": str(pgn_game),
    }

def play_pair_worker(pair_idx: int, cand_var: str, base_var: str, opening_info: Tuple[str, str, List[str]], time_limit_s: float) -> Dict[str, Any]:
    op_name, eco, moves = opening_info
    g1 = play_game(
        white_var=cand_var,
        black_var=base_var,
        opening_name=op_name,
        eco=eco,
        opening_moves=moves,
        game_round=f"{pair_idx}.1",
        time_limit_s=time_limit_s,
    )
    g2 = play_game(
        white_var=base_var,
        black_var=cand_var,
        opening_name=op_name,
        eco=eco,
        opening_moves=moves,
        game_round=f"{pair_idx}.2",
        time_limit_s=time_limit_s,
    )

    cand_pts = g1["score_white"] + g2["score_black"]
    base_pts = g1["score_black"] + g2["score_white"]
    diff = cand_pts - base_pts

    return {
        "pair_index": pair_idx,
        "opening_name": op_name,
        "eco": eco,
        "candidate_points": cand_pts,
        "baseline_points": base_pts,
        "score_diff": diff,
        "game1": g1,
        "game2": g2,
    }

def run_matchup(cand_var: str, base_var: str, n_pairs: int = 50, max_workers: int = 6, time_limit_s: float = 0.250) -> Dict[str, Any]:
    print("=" * 80)
    print(f"GATE C VALIDATION: {VARIANTS[cand_var]['name']} vs {VARIANTS[base_var]['name']}")
    print(f"Suite: CERTIFICATION_OPENINGS_50 | Pairs: {n_pairs} ({n_pairs * 2} games, colors reversed)")
    print(f"Clock: {time_limit_s * 1000:.0f} ms/move fixed | Workers: {max_workers}")
    print("=" * 80)

    openings = CERTIFICATION_OPENINGS_50[:n_pairs]
    completed_pairs = []
    pgn_path = os.path.join(PGN_DIR, f"matchup_{cand_var.lower()}_vs_{base_var.lower()}_gate_c_{n_pairs}p.pgn")
    t_start = time.perf_counter()

    with open(pgn_path, "w", encoding="utf-8") as pgn_file:
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(play_pair_worker, i + 1, cand_var, base_var, openings[i], time_limit_s): i
                for i in range(len(openings))
            }
            done_count = 0
            for fut in as_completed(futures):
                res = fut.result()
                completed_pairs.append(res)
                done_count += 1
                pgn_file.write(res["game1"]["pgn_text"] + "\n\n")
                pgn_file.write(res["game2"]["pgn_text"] + "\n\n")
                pgn_file.flush()
                print(f"[{done_count:2d}/{n_pairs}] Pair #{res['pair_index']:02d} ({res['eco']} {res['opening_name'][:20]:20s}): G1={res['game1']['result']} G2={res['game2']['result']} (Cand pts: {res['candidate_points']:.1f}/2.0)")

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
    ci_low_elo = -400.0 * math.log10(1.0 / max(0.001, p_cand - 1.96 * se_p) - 1.0)
    ci_high_elo = -400.0 * math.log10(1.0 / min(0.999, p_cand + 1.96 * se_p) - 1.0)

    all_games = [g for p in completed_pairs for g in [p["game1"], p["game2"]]]
    all_latencies = [t for g in all_games for t in (g["move_times_white"] + g["move_times_black"])]
    total_moves = len(all_latencies)
    total_overshoots = sum(1 for t in all_latencies if t > 0.250)
    peak_latency = float(np.max(all_latencies)) * 1000.0 if all_latencies else 0.0
    p50_latency = float(np.percentile(all_latencies, 50)) * 1000.0 if all_latencies else 0.0
    p95_latency = float(np.percentile(all_latencies, 95)) * 1000.0 if all_latencies else 0.0
    p99_latency = float(np.percentile(all_latencies, 99)) * 1000.0 if all_latencies else 0.0

    print("\n" + "=" * 80)
    print(f"GATE C MATCH SUMMARY: {cand_var} vs {base_var}")
    print(f"Total Games: {total_games} | Score: {cand_total:.1f} - {base_total:.1f} ({score_pct:.2f}%)")
    print(f"Record: +{cand_wins} ={draws} -{base_wins}")
    print(f"Net Elo: {net_elo:+.1f} [95% CI: {ci_low_elo:+.1f}, {ci_high_elo:+.1f}]")
    print(f"Paired t({len(pair_diffs)-1}) = {t_stat:.2f} (p = {p_val:.4e})")
    print(f"Timing Compliance: {total_overshoots}/{total_moves} moves > 250ms (Peak: {peak_latency:.1f} ms, p50: {p50_latency:.1f} ms, p95: {p95_latency:.1f} ms, p99: {p99_latency:.1f} ms)")
    print(f"Elapsed Time: {elapsed:.1f} s")
    print("=" * 80 + "\n")

    return {
        "candidate": cand_var,
        "baseline": base_var,
        "suite": "CERTIFICATION_OPENINGS_50",
        "total_pairs": len(completed_pairs),
        "total_games": total_games,
        "candidate_points": cand_total,
        "baseline_points": base_total,
        "score_percentage": score_pct,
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
        "timing_certification": {
            "total_moves": total_moves,
            "moves_exceeding_250ms": total_overshoots,
            "compliance_rate_pct": ((total_moves - total_overshoots) / max(1, total_moves)) * 100.0,
            "peak_latency_ms": peak_latency,
            "p50_latency_ms": p50_latency,
            "p95_latency_ms": p95_latency,
            "p99_latency_ms": p99_latency,
        },
        "elapsed_seconds": elapsed,
        "pgn_file": pgn_path,
    }

def main():
    parser = argparse.ArgumentParser(description="Gate C Final Certification Runner")
    parser.add_argument("--candidate", type=str, default="TA_V2", choices=list(VARIANTS.keys()))
    parser.add_argument("--baseline", type=str, default="EGS_V2", choices=list(VARIANTS.keys()))
    parser.add_argument("--pairs", type=int, default=50)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--time_limit", type=float, default=0.250)
    args = parser.parse_args()

    results_doc = {}
    if os.path.exists(RESULTS_JSON):
        try:
            with open(RESULTS_JSON, "r", encoding="utf-8") as f:
                results_doc = json.load(f)
        except Exception:
            pass

    key = f"{args.candidate.lower()}_vs_{args.baseline.lower()}_gate_c_{args.pairs}p"
    res = run_matchup(
        cand_var=args.candidate,
        base_var=args.baseline,
        n_pairs=args.pairs,
        max_workers=args.workers,
        time_limit_s=args.time_limit,
    )

    results_doc.setdefault("matchups", {})[key] = res
    with open(RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(results_doc, f, indent=2)

    print(f"Gate C results updated in: {RESULTS_JSON}")

if __name__ == "__main__":
    main()
