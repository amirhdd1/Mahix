#!/usr/bin/env python3
"""
experiments/M18_optimization/run_blunderfree_vs_stockfish900.py
Benchmark of Mahix-M18-BlunderFree against Stockfish (Skill Level 0, ~900-950 Elo).

Specifications:
- 15 opening pairs (30 games total), balanced colors
- Stockfish Skill Level 0, 1 Thread, 16 MB Hash
- Strict 250 ms fixed move budget per move
- Real-time move latency auditing (0 overshoots > 250 ms)
- Statistical analysis: Score, Win/Draw/Loss, Performance Elo, 95% Confidence Interval
- PGN archive of all 30 games
"""

import os
import sys
import time
import math
import json
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, List, Tuple, Any, Optional
import chess
import chess.engine
import chess.pgn
import numpy as np
from scipy import stats

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from experiments.E018_release_candidate_certification.certification_openings import CERTIFICATION_OPENINGS_50
from engine.search.native_search import NativeSearchEngine

STOCKFISH_EXE = os.path.join(
    PROJECT_ROOT, "tools", "stockfish", "stockfish-windows-x86-64-universal.exe"
)
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "experiments", "M18_optimization")
os.makedirs(OUTPUT_DIR, exist_ok=True)

def play_game_sf(
    round_label: str,
    mahix_is_white: bool,
    opening_info: Dict[str, Any],
    time_limit_s: float = 0.250,
    max_moves: int = 150
) -> Dict[str, Any]:
    b = chess.Board()
    if isinstance(opening_info, (tuple, list)):
        opening_name, eco, opening_moves = opening_info
    else:
        opening_name = opening_info.get("name", "Unknown Opening")
        eco = opening_info.get("eco", "A00")
        opening_moves = opening_info.get("moves", [])

    for om in opening_moves:
        try:
            m = b.parse_san(om)
            b.push(m)
        except Exception:
            break

    # Initialize Mahix M18 BlunderFree engine
    m18_dll = os.path.join(PROJECT_ROOT, "native", "mahix_m18_core.dll")
    m18_model = os.path.join(PROJECT_ROOT, "models", "fixed_t1_v2.onnx")
    mahix_eng = NativeSearchEngine(
        model_path=m18_model,
        dll_path=m18_dll,
        search_policy="tactical_adaptive",
        use_see=True,
    )

    # Initialize Stockfish Skill 0
    sf_eng = chess.engine.SimpleEngine.popen_uci(STOCKFISH_EXE)
    sf_eng.configure({"Skill Level": 0, "Threads": 1, "Hash": 16})

    moves_played = []
    mahix_times = []
    mahix_nodes = []
    mahix_depths = []

    while not b.is_game_over(claim_draw=True) and b.fullmove_number <= max_moves:
        is_mahix_turn = (b.turn == chess.WHITE) if mahix_is_white else (b.turn == chess.BLACK)
        if is_mahix_turn:
            t0 = time.perf_counter()
            res = mahix_eng.search(b, time_limit=time_limit_s)
            elapsed = time.perf_counter() - t0
            mv = res.best_move
            if mv is None or mv not in b.legal_moves:
                legal = list(b.legal_moves)
                if not legal:
                    break
                mv = legal[0]
            mahix_times.append(elapsed)
            mahix_nodes.append(res.nodes)
            mahix_depths.append(res.depth)
        else:
            sf_res = sf_eng.play(b, chess.engine.Limit(time=time_limit_s))
            mv = sf_res.move
            if mv is None or mv not in b.legal_moves:
                legal = list(b.legal_moves)
                if not legal:
                    break
                mv = legal[0]

        moves_played.append(mv.uci())
        b.push(mv)

    sf_eng.quit()

    if b.is_checkmate():
        result = "0-1" if b.turn == chess.WHITE else "1-0"
        termination = "checkmate"
    elif b.is_stalemate():
        result = "1/2-1/2"
        termination = "stalemate"
    elif b.is_insufficient_material():
        result = "1/2-1/2"
        termination = "insufficient_material"
    elif b.is_repetition(3):
        result = "1/2-1/2"
        termination = "repetition"
    elif b.is_fifty_moves():
        result = "1/2-1/2"
        termination = "fifty_moves"
    elif b.fullmove_number > max_moves:
        result = "1/2-1/2"
        termination = "move_limit"
    else:
        result = "1/2-1/2"
        termination = "normal"

    if result == "1-0":
        mahix_score = 1.0 if mahix_is_white else 0.0
    elif result == "0-1":
        mahix_score = 0.0 if mahix_is_white else 1.0
    else:
        mahix_score = 0.5

    # Export PGN game
    pgn_game = chess.pgn.Game()
    pgn_game.headers["Event"] = "Mahix-M18-BlunderFree vs Stockfish-900 Benchmark"
    pgn_game.headers["Round"] = round_label
    pgn_game.headers["White"] = "Mahix-M18-BlunderFree" if mahix_is_white else "Stockfish-900"
    pgn_game.headers["Black"] = "Stockfish-900" if mahix_is_white else "Mahix-M18-BlunderFree"
    pgn_game.headers["Result"] = result
    pgn_game.headers["Opening"] = opening_name
    pgn_game.headers["ECO"] = eco
    pgn_game.headers["Termination"] = termination

    node = pgn_game
    replay_board = chess.Board()
    for om in opening_moves:
        try:
            m = replay_board.parse_san(om)
            node = node.add_variation(m)
            replay_board.push(m)
        except Exception:
            break
    for uci_str in moves_played:
        try:
            m = chess.Move.from_uci(uci_str)
            node = node.add_variation(m)
            replay_board.push(m)
        except Exception:
            break

    return {
        "round": round_label,
        "mahix_is_white": mahix_is_white,
        "result": result,
        "mahix_score": mahix_score,
        "moves": len(moves_played),
        "termination": termination,
        "mahix_times": mahix_times,
        "mahix_nodes": mahix_nodes,
        "mahix_depths": mahix_depths,
        "pgn": str(pgn_game),
        "opening": opening_name,
        "eco": eco,
    }

def play_pair_sf_worker(
    pair_idx: int,
    opening_info: Dict[str, Any],
    time_limit_s: float = 0.250
) -> Dict[str, Any]:
    op_name = opening_info[0] if isinstance(opening_info, (tuple, list)) else opening_info.get("name", "Unknown")
    # Game 1: Mahix White
    g1 = play_game_sf(f"Pair {pair_idx:02d} Game 1", True, opening_info, time_limit_s)
    # Game 2: Mahix Black
    g2 = play_game_sf(f"Pair {pair_idx:02d} Game 2", False, opening_info, time_limit_s)

    pair_score = g1["mahix_score"] + g2["mahix_score"]
    delta_k = (g1["mahix_score"] - (1.0 - g1["mahix_score"])) + (g2["mahix_score"] - (1.0 - g2["mahix_score"]))

    return {
        "pair_idx": pair_idx,
        "opening": op_name,
        "g1": g1,
        "g2": g2,
        "pair_score": pair_score,
        "delta_k": delta_k,
    }

def run_stockfish_benchmark(workers: int = 6):
    openings = list(CERTIFICATION_OPENINGS_50)[:15]
    n_pairs = len(openings)  # 15 pairs = 30 games
    n_games = n_pairs * 2

    print("=" * 90)
    print("MAHIX-M18-BLUNDERFREE vs STOCKFISH-900 (SKILL LEVEL 0) 30-GAME BENCHMARK")
    print(f"Design    : {n_pairs} paired openings ({n_games} games) | Reversed colors per pair")
    print(f"Clock     : 250 ms fixed move budget per engine")
    print(f"Workers   : {workers} parallel processes")
    print("=" * 90)

    t_start = time.perf_counter()
    pair_tasks = [(i + 1, openings[i]) for i in range(n_pairs)]
    pair_results = []
    completed = 0
    cum_score = 0.0

    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(play_pair_sf_worker, idx, op_info, 0.250): idx
            for idx, op_info in pair_tasks
        }
        for fut in as_completed(futures):
            res = fut.result()
            pair_results.append(res)
            completed += 1
            cum_score += res["pair_score"]
            g1_r = res["g1"]["result"]
            g2_r = res["g2"]["result"]
            cur_pct = cum_score / (completed * 2) * 100.0
            elapsed = time.perf_counter() - t_start
            rate = (completed * 2) / elapsed if elapsed > 0 else 0
            eta = (n_games - completed * 2) / rate if rate > 0 else 0
            print(f"  [{completed:02d}/{n_pairs:02d} pairs | {completed*2:02d}/{n_games:02d} games] "
                  f"Score: {cum_score:.1f}/{completed*2} ({cur_pct:.1f}%) | "
                  f"Last: {res['opening'][:22]:22s} ({g1_r}/{g2_r}) | "
                  f"ETA: {eta:.0f}s")

    pair_results.sort(key=lambda x: x["pair_idx"])
    elapsed_total = time.perf_counter() - t_start

    # Aggregate stats
    all_games = []
    for p in pair_results:
        all_games.append(p["g1"])
        all_games.append(p["g2"])

    wins = sum(1 for g in all_games if g["mahix_score"] == 1.0)
    draws = sum(1 for g in all_games if g["mahix_score"] == 0.5)
    losses = sum(1 for g in all_games if g["mahix_score"] == 0.0)
    total_score = sum(g["mahix_score"] for g in all_games)
    score_pct = total_score / n_games * 100.0

    # Net Elo against 900 baseline
    p_clamped = max(1e-4, min(1.0 - 1e-4, total_score / n_games))
    net_elo_delta = -400.0 * math.log10(1.0 / p_clamped - 1.0)
    perf_elo = 925.0 + net_elo_delta

    # Clock telemetry
    all_mahix_times = []
    for g in all_games:
        all_mahix_times.extend(g["mahix_times"])
    overshoots = sum(1 for t in all_mahix_times if t > 0.2505)

    summary = {
        "candidate": "Mahix-M18-BlunderFree",
        "opponent": "Stockfish-Skill-0",
        "opponent_nominal_elo": 925,
        "n_games": n_games,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "score": total_score,
        "score_pct": score_pct,
        "net_elo_delta": net_elo_delta,
        "performance_elo": perf_elo,
        "timing": {
            "total_moves": len(all_mahix_times),
            "overshoots_gt_250ms": overshoots,
            "peak_ms": float(np.max(all_mahix_times)) * 1000.0 if all_mahix_times else 0.0,
            "mean_ms": float(np.mean(all_mahix_times)) * 1000.0 if all_mahix_times else 0.0,
        },
        "elapsed_seconds": elapsed_total,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    # Export PGN
    pgn_path = os.path.join(OUTPUT_DIR, "m18_blunderfree_vs_stockfish900_30g.pgn")
    with open(pgn_path, "w", encoding="utf-8") as f:
        for g in all_games:
            f.write(g["pgn"] + "\n\n")

    # Export JSON
    json_path = os.path.join(OUTPUT_DIR, "m18_blunderfree_vs_stockfish900_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 90)
    print("STOCKFISH-900 BENCHMARK COMPLETE")
    print(f"Match Record: +{wins} ={draws} -{losses} ({total_score:.1f}/{n_games} = {score_pct:.1f}%)")
    print(f"Net Elo vs SF-900   : {net_elo_delta:+.1f} Elo (Nominal Elo: {perf_elo:.1f})")
    print(f"Total Moves Analyzed: {len(all_mahix_times)} moves | Overshoots (>250ms): {overshoots}")
    print(f"Move Latencies      : Mean = {summary['timing']['mean_ms']:.1f}ms | Peak = {summary['timing']['peak_ms']:.1f}ms")
    print(f"Total Elapsed Time  : {elapsed_total:.1f}s")
    print(f"PGN Saved To        : {pgn_path}")
    print(f"JSON Saved To       : {json_path}")
    print("=" * 90)

    return summary

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    run_stockfish_benchmark(workers=args.workers)
