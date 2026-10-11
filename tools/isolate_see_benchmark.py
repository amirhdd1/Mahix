#!/usr/bin/env python3
"""
tools/isolate_see_benchmark.py
Gate B: Isolate Static Exchange Evaluation (SEE)'s contribution.
1. Fixed-nodes and fixed-time benchmark on 36-position Failure Corpus (SEE ON vs SEE OFF).
2. Regression analysis (positions gained vs positions lost).
3. Paired-opening tournament: Variant D (SEE ON) vs Variant D (SEE OFF) under 250ms clock.
"""

import os
import sys
import time
import math
import json
from typing import Dict, List, Any, Optional
import chess
import chess.pgn
import numpy as np
from scipy import stats

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from engine.search.native_search import NativeSearchEngine
from engine.book.opening_book import OpeningBookManager
from engine.endgame.tablebase import TablebaseManager
from experiments.E010_powered_paired_tournaments.openings import TOURNAMENT_OPENINGS_50

CORPUS_PATH = os.path.join(PROJECT_ROOT, "data", "failure_corpus.json")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "experiments", "E018_release_candidate_certification")
os.makedirs(OUTPUT_DIR, exist_ok=True)
OUTPUT_JSON = os.path.join(OUTPUT_DIR, "see_isolation_results.json")
PGN_PATH = os.path.join(OUTPUT_DIR, "pgn", "matchup_d_see_on_vs_see_off.pgn")

V2_ONNX = os.path.join(PROJECT_ROOT, "models", "fixed_t1_v2.onnx")

def load_corpus() -> List[Dict[str, Any]]:
    with open(CORPUS_PATH, "r", encoding="utf-8") as f:
        doc = json.load(f)
        return doc.get("positions", [])

def run_corpus_benchmarks(corpus: List[Dict[str, Any]]) -> Dict[str, Any]:
    print("=" * 80)
    print("GATE B: FAILURE CORPUS BENCHMARK (SEE ON vs SEE OFF)")
    print(f"Corpus size: {len(corpus)} positions")
    print("=" * 80)

    book = OpeningBookManager()
    tb = TablebaseManager()

    NODE_BUDGETS = [500, 1000, 2500, 5000]
    TIME_BUDGETS = [0.050, 0.100, 0.250]

    eng_on = NativeSearchEngine(model_path=V2_ONNX, hash_size_mb=32, book=book, tablebase=tb, search_policy="fixed_t1", use_see=True)
    eng_off = NativeSearchEngine(model_path=V2_ONNX, hash_size_mb=32, book=book, tablebase=tb, search_policy="fixed_t1", use_see=False)

    bench_results = {
        "fixed_nodes": {},
        "fixed_time": {},
        "regressions_at_250ms": {
            "gained_by_see": [],
            "lost_by_see": [],
            "identical": []
        }
    }

    # 1. Fixed Nodes
    print("\n--- 1. Fixed Node Limits ---")
    for n in NODE_BUDGETS:
        bench_results["fixed_nodes"][str(n)] = {}
        for name, eng in [("SEE_ON", eng_on), ("SEE_OFF", eng_off)]:
            solved = 0
            depths, nodes_list, times_list = [], [], []
            for p in corpus:
                board = chess.Board(p["fen"])
                acceptable = [chess.Move.from_uci(m) for m in p.get("acceptable_moves", [p["best_move"]])]
                res = eng.search(board, max_depth=20, max_nodes=n, time_limit=5.0)
                if res.best_move in acceptable:
                    solved += 1
                depths.append(res.depth)
                nodes_list.append(res.nodes)
                times_list.append(res.time_taken * 1000.0)

            solve_pct = (solved / len(corpus)) * 100.0
            mean_d = float(np.mean(depths))
            mean_n = float(np.mean(nodes_list))
            mean_t = float(np.mean(times_list))
            bench_results["fixed_nodes"][str(n)][name] = {
                "solved": solved,
                "total": len(corpus),
                "solve_rate_pct": solve_pct,
                "mean_depth": mean_d,
                "mean_nodes": mean_n,
                "mean_time_ms": mean_t,
            }
            print(f"  Nodes {n:>4} | {name:<7}: Solved {solved:>2}/{len(corpus)} ({solve_pct:>5.1f}%) | Depth {mean_d:.1f} | Time {mean_t:.1f} ms")

    # 2. Fixed Time
    print("\n--- 2. Fixed Time Limits ---")
    for t_s in TIME_BUDGETS:
        t_ms = int(t_s * 1000)
        bench_results["fixed_time"][str(t_ms)] = {}
        solved_sets = {}
        for name, eng in [("SEE_ON", eng_on), ("SEE_OFF", eng_off)]:
            solved = 0
            depths, nodes_list, solved_ids = [], [], []
            for p in corpus:
                board = chess.Board(p["fen"])
                acceptable = [chess.Move.from_uci(m) for m in p.get("acceptable_moves", [p["best_move"]])]
                res = eng.search(board, max_depth=25, time_limit=t_s)
                if res.best_move in acceptable:
                    solved += 1
                    solved_ids.append(p["id"])
                depths.append(res.depth)
                nodes_list.append(res.nodes)

            solve_pct = (solved / len(corpus)) * 100.0
            mean_d = float(np.mean(depths))
            mean_n = float(np.mean(nodes_list))
            nps = int(mean_n / max(0.001, t_s))
            solved_sets[name] = set(solved_ids)
            bench_results["fixed_time"][str(t_ms)][name] = {
                "solved": solved,
                "total": len(corpus),
                "solve_rate_pct": solve_pct,
                "mean_depth": mean_d,
                "mean_nodes": mean_n,
                "nps": nps,
                "solved_ids": solved_ids
            }
            print(f"  Time {t_ms:>3}ms | {name:<7}: Solved {solved:>2}/{len(corpus)} ({solve_pct:>5.1f}%) | Depth {mean_d:.1f} | Nodes {mean_n:.0f} | NPS {nps}")

        if t_ms == 250:
            gained = sorted(list(solved_sets["SEE_ON"] - solved_sets["SEE_OFF"]))
            lost = sorted(list(solved_sets["SEE_OFF"] - solved_sets["SEE_ON"]))
            identical = sorted(list(solved_sets["SEE_ON"] & solved_sets["SEE_OFF"]))
            bench_results["regressions_at_250ms"]["gained_by_see"] = gained
            bench_results["regressions_at_250ms"]["lost_by_see"] = lost
            bench_results["regressions_at_250ms"]["identical"] = identical
            print(f"\n  [250ms Detailed Regression Audit]")
            print(f"  Gained by SEE (+{len(gained)}): {gained}")
            print(f"  Lost by SEE   (-{len(lost)}): {lost}")
            print(f"  Identical Solves ({len(identical)}): {identical}")

    return bench_results

def play_game(
    eng_white: NativeSearchEngine,
    eng_black: NativeSearchEngine,
    white_name: str,
    black_name: str,
    opening_name: str,
    eco: str,
    opening_moves: List[str],
    round_num: str,
    time_limit_s: float = 0.250,
    max_moves: int = 200,
) -> Dict[str, Any]:
    b = chess.Board()
    for om in opening_moves:
        try:
            b.push_san(om)
        except Exception:
            try:
                b.push(chess.Move.from_uci(om))
            except Exception:
                pass

    moves_played = []
    white_times = []
    black_times = []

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
        else:
            black_times.append(elapsed)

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
    pgn_game.headers["Event"] = f"SEE Isolation Match: {white_name} vs {black_name}"
    pgn_game.headers["Site"] = "EvilTwin Lab"
    pgn_game.headers["Date"] = time.strftime("%Y.%m.%d")
    pgn_game.headers["Round"] = str(round_num)
    pgn_game.headers["White"] = white_name
    pgn_game.headers["Black"] = black_name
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
        "white_name": white_name,
        "black_name": black_name,
        "round": round_num,
        "result": result,
        "termination": termination,
        "score_white": score_white,
        "score_black": score_black,
        "ply_count": len(moves_played),
        "white_moves": len(white_times),
        "black_moves": len(black_times),
        "white_max_time": float(np.max(white_times)) if white_times else 0.0,
        "black_max_time": float(np.max(black_times)) if black_times else 0.0,
        "white_overshoots_250": sum(1 for t in white_times if t > 0.250),
        "black_overshoots_250": sum(1 for t in black_times if t > 0.250),
        "pgn_text": str(pgn_game),
    }

def run_paired_match(n_pairs: int = 25) -> Dict[str, Any]:
    print("\n" + "=" * 80)
    print(f"GATE B: PAIRED TOURNAMENT (D_SEE_ON vs D_SEE_OFF)")
    print(f"Pairs: {n_pairs} ({n_pairs * 2} games, colors reversed) | Time: 250ms/move")
    print("=" * 80)

    book = OpeningBookManager()
    tb = TablebaseManager()

    eng_see_on = NativeSearchEngine(model_path=V2_ONNX, hash_size_mb=32, book=book, tablebase=tb, search_policy="fixed_t1", use_see=True)
    eng_see_off = NativeSearchEngine(model_path=V2_ONNX, hash_size_mb=32, book=book, tablebase=tb, search_policy="fixed_t1", use_see=False)

    openings = TOURNAMENT_OPENINGS_50[:n_pairs]
    completed_pairs = []
    t_start = time.perf_counter()

    with open(PGN_PATH, "w", encoding="utf-8") as pgn_out:
        for p_idx, (op_name, eco, moves) in enumerate(openings):
            # Game 1: SEE_ON as White, SEE_OFF as Black
            g1 = play_game(
                eng_white=eng_see_on,
                eng_black=eng_see_off,
                white_name="Variant_D_SEE_ON",
                black_name="Variant_D_SEE_OFF",
                opening_name=op_name,
                eco=eco,
                opening_moves=moves,
                round_num=f"{p_idx+1}.1",
            )
            # Game 2: SEE_OFF as White, SEE_ON as Black
            g2 = play_game(
                eng_white=eng_see_off,
                eng_black=eng_see_on,
                white_name="Variant_D_SEE_OFF",
                black_name="Variant_D_SEE_ON",
                opening_name=op_name,
                eco=eco,
                opening_moves=moves,
                round_num=f"{p_idx+1}.2",
            )

            pts_on = g1["score_white"] + g2["score_black"]
            pts_off = g1["score_black"] + g2["score_white"]
            score_diff = pts_on - pts_off

            completed_pairs.append({
                "pair_index": p_idx + 1,
                "opening": op_name,
                "eco": eco,
                "pts_see_on": pts_on,
                "pts_see_off": pts_off,
                "score_diff": score_diff,
                "game1": g1,
                "game2": g2,
            })

            pgn_out.write(g1["pgn_text"] + "\n\n")
            pgn_out.write(g2["pgn_text"] + "\n\n")
            pgn_out.flush()

            print(f"[{p_idx+1:2d}/{n_pairs}] Pair #{p_idx+1:02d} ({eco} {op_name[:20]:20s}): G1={g1['result']} G2={g2['result']} (SEE_ON pts: {pts_on:.1f}/2.0)")

    elapsed = time.perf_counter() - t_start

    pts_on_tot = sum(p["pts_see_on"] for p in completed_pairs)
    pts_off_tot = sum(p["pts_see_off"] for p in completed_pairs)
    total_games = len(completed_pairs) * 2
    score_pct = (pts_on_tot / total_games) * 100.0

    wins_on = sum(1 for p in completed_pairs for g in [p["game1"], p["game2"]] if (g["white_name"] == "Variant_D_SEE_ON" and g["result"] == "1-0") or (g["black_name"] == "Variant_D_SEE_ON" and g["result"] == "0-1"))
    wins_off = sum(1 for p in completed_pairs for g in [p["game1"], p["game2"]] if (g["white_name"] == "Variant_D_SEE_OFF" and g["result"] == "1-0") or (g["black_name"] == "Variant_D_SEE_OFF" and g["result"] == "0-1"))
    draws = sum(1 for p in completed_pairs for g in [p["game1"], p["game2"]] if g["result"] == "1/2-1/2")

    pair_diffs = [p["score_diff"] for p in completed_pairs]
    mean_diff = float(np.mean(pair_diffs))
    std_diff = float(np.std(pair_diffs, ddof=1))
    se_diff = std_diff / math.sqrt(len(pair_diffs))
    t_stat = mean_diff / se_diff if se_diff > 0 else 0.0
    p_val = float(2 * (1 - stats.t.cdf(abs(t_stat), df=len(pair_diffs) - 1)))

    p_cand = max(0.001, min(0.999, pts_on_tot / total_games))
    net_elo = -400.0 * math.log10(1.0 / p_cand - 1.0)
    se_p = math.sqrt(p_cand * (1.0 - p_cand) / total_games)
    ci_low_elo = -400.0 * math.log10(1.0 / max(0.001, p_cand - 1.96 * se_p) - 1.0)
    ci_high_elo = -400.0 * math.log10(1.0 / min(0.999, p_cand + 1.96 * se_p) - 1.0)

    all_games = [g for p in completed_pairs for g in [p["game1"], p["game2"]]]
    total_moves = sum(g["white_moves"] + g["black_moves"] for g in all_games)
    total_overshoots = sum(g["white_overshoots_250"] + g["black_overshoots_250"] for g in all_games)
    peak_latency = max(max(g["white_max_time"], g["black_max_time"]) for g in all_games) * 1000.0

    print("\n" + "=" * 80)
    print(f"GATE B MATCH SUMMARY: Variant_D (SEE ON) vs Variant_D (SEE OFF)")
    print(f"Total Games: {total_games} | Score: {pts_on_tot:.1f} - {pts_off_tot:.1f} ({score_pct:.2f}%)")
    print(f"Record: +{wins_on} ={draws} -{wins_off}")
    print(f"Net Elo Gain from SEE: {net_elo:+.1f} [95% CI: {ci_low_elo:+.1f}, {ci_high_elo:+.1f}]")
    print(f"Paired t({len(pair_diffs)-1}) = {t_stat:.2f} (p = {p_val:.4f})")
    print(f"Timing Compliance: {total_overshoots}/{total_moves} moves > 250ms (Peak: {peak_latency:.1f} ms)")
    print(f"Elapsed Time: {elapsed:.1f} s")
    print("=" * 80 + "\n")

    return {
        "candidate": "Variant_D_SEE_ON",
        "baseline": "Variant_D_SEE_OFF",
        "total_pairs": len(completed_pairs),
        "total_games": total_games,
        "score_see_on": pts_on_tot,
        "score_see_off": pts_off_tot,
        "score_percentage": score_pct,
        "record": {
            "wins_see_on": wins_on,
            "draws": draws,
            "wins_see_off": wins_off,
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
        "timing_compliance": {
            "total_moves": total_moves,
            "moves_exceeding_250ms": total_overshoots,
            "compliance_rate_pct": ((total_moves - total_overshoots) / max(1, total_moves)) * 100.0,
            "peak_latency_ms": peak_latency,
        },
        "elapsed_seconds": elapsed,
        "pgn_file": PGN_PATH,
    }

def main():
    corpus = load_corpus()
    bench_results = run_corpus_benchmarks(corpus)
    match_results = run_paired_match(n_pairs=25)

    full_output = {
        "metadata": {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "model": "fixed_t1_v2.onnx",
            "search_policy": "fixed_t1",
            "time_budget_ms": 250,
        },
        "corpus_benchmark": bench_results,
        "paired_match": match_results,
    }

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(full_output, f, indent=2)

    print(f"Gate B Results saved to: {OUTPUT_JSON}")

if __name__ == "__main__":
    main()
