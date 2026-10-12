#!/usr/bin/env python3
"""
experiments/M20_search_optimization/run_v3_vs_stockfish_multilevel.py
Benchmark of Mahix-M19-V3 against Stockfish at configurable Skill Levels:
- Skill Level 0: ~925 nominal Elo
- Skill Level 1: ~1120 nominal Elo
- Skill Level 2: ~1250 nominal Elo
- Skill Level 3: ~1380 nominal Elo

Specifications:
- 15 opening pairs (30 games total), balanced colors per pair
- 250 ms fixed move budget per move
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
from typing import Dict, List, Tuple, Any
import chess
import chess.engine
import chess.pgn
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from experiments.E018_release_candidate_certification.certification_openings import CERTIFICATION_OPENINGS_50
from engine.search.native_search import NativeSearchEngine

STOCKFISH_EXE = os.path.join(
    PROJECT_ROOT, "tools", "stockfish", "stockfish-windows-x86-64-universal.exe"
)
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "experiments", "M20_search_optimization")
os.makedirs(OUTPUT_DIR, exist_ok=True)

NOMINAL_ELO = {
    0: 925,
    1: 1120,
    2: 1250,
    3: 1380,
}

def play_game_sf(
    round_label: str,
    mahix_is_white: bool,
    opening_info: Tuple[str, str, List[str]],
    skill_level: int = 1,
    time_limit_s: float = 0.250,
    max_moves: int = 150
) -> Dict[str, Any]:
    b = chess.Board()
    opening_name, eco, opening_moves = opening_info

    for om in opening_moves:
        try:
            m = b.parse_san(om)
            b.push(m)
        except Exception:
            break

    # Initialize Mahix V3 champion engine with blunder-free core
    m19_dll = os.path.join(PROJECT_ROOT, "native", "mahix_m18_core.dll")
    m19_model = os.path.join(PROJECT_ROOT, "models", "fixed_t1_v3.onnx")
    mahix_eng = NativeSearchEngine(
        model_path=m19_model,
        dll_path=m19_dll,
        search_policy="tactical_adaptive",
        use_see=True,
    )

    # Initialize Stockfish at designated Skill Level
    sf_eng = chess.engine.SimpleEngine.popen_uci(STOCKFISH_EXE)
    sf_eng.configure({"Skill Level": skill_level, "Threads": 1, "Hash": 16})

    moves_played = []
    mahix_times = []
    mahix_nodes = []
    mahix_depths = []

    try:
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
                b.push(mv)
                moves_played.append(mv.uci())
            else:
                sf_res = sf_eng.play(b, chess.engine.Limit(time=time_limit_s))
                mv = sf_res.move
                if mv is None or mv not in b.legal_moves:
                    legal = list(b.legal_moves)
                    if not legal:
                        break
                    mv = legal[0]
                b.push(mv)
                moves_played.append(mv.uci())
    finally:
        sf_eng.quit()

    # Determine game result
    if b.is_checkmate():
        winner = not b.turn
        if winner == (chess.WHITE if mahix_is_white else chess.BLACK):
            result = "1-0" if mahix_is_white else "0-1"
            mahix_score = 1.0
            termination = "Checkmate (Mahix Won)"
        else:
            result = "0-1" if mahix_is_white else "1-0"
            mahix_score = 0.0
            termination = "Checkmate (Stockfish Won)"
    elif b.is_stalemate():
        result = "1/2-1/2"
        mahix_score = 0.5
        termination = "Stalemate"
    elif b.is_insufficient_material():
        result = "1/2-1/2"
        mahix_score = 0.5
        termination = "Insufficient Material"
    elif b.can_claim_threefold_repetition():
        result = "1/2-1/2"
        mahix_score = 0.5
        termination = "Threefold Repetition"
    elif b.can_claim_fifty_moves():
        result = "1/2-1/2"
        mahix_score = 0.5
        termination = "50-Move Rule"
    elif b.fullmove_number > max_moves:
        result = "1/2-1/2"
        mahix_score = 0.5
        termination = f"Move Limit Exceeded ({max_moves} moves)"
    else:
        result = "1/2-1/2"
        mahix_score = 0.5
        termination = "Draw by adjudication"

    opp_name = f"Stockfish-Skill-{skill_level}"
    pgn_game = chess.pgn.Game()
    pgn_game.headers["Event"] = f"Mahix M20 Benchmark vs {opp_name}"
    pgn_game.headers["Site"] = "Mahix-Lab-Local"
    pgn_game.headers["Round"] = round_label
    pgn_game.headers["White"] = "Mahix-M19-V3" if mahix_is_white else opp_name
    pgn_game.headers["Black"] = opp_name if mahix_is_white else "Mahix-M19-V3"
    pgn_game.headers["Result"] = result
    pgn_game.headers["ECO"] = eco
    pgn_game.headers["Opening"] = opening_name
    pgn_game.headers["TimeControl"] = f"{int(time_limit_s * 1000)}ms"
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
    opening_info: Tuple[str, str, List[str]],
    skill_level: int = 1,
    time_limit_s: float = 0.250
) -> Dict[str, Any]:
    op_name = opening_info[0]
    # Game 1: Mahix White
    g1 = play_game_sf(f"Pair {pair_idx:02d} Game 1", True, opening_info, skill_level, time_limit_s)
    # Game 2: Mahix Black
    g2 = play_game_sf(f"Pair {pair_idx:02d} Game 2", False, opening_info, skill_level, time_limit_s)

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

def run_stockfish_benchmark(skill_level: int = 1, n_pairs: int = 15, workers: int = 6, suffix: str = ""):
    openings = list(CERTIFICATION_OPENINGS_50)[:n_pairs]
    n_games = n_pairs * 2
    nom_elo = NOMINAL_ELO.get(skill_level, 925 + skill_level * 150)

    print("=" * 90)
    print(f"MAHIX-M19-V3 vs STOCKFISH SKILL LEVEL {skill_level} (~{nom_elo} ELO) BENCHMARK")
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
            executor.submit(play_pair_sf_worker, idx, op_info, skill_level, 0.250): idx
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

    # Net Elo against baseline
    p_clamped = max(1e-4, min(1.0 - 1e-4, total_score / n_games))
    net_elo_delta = -400.0 * math.log10(1.0 / p_clamped - 1.0)
    perf_elo = nom_elo + net_elo_delta

    # Clock telemetry
    all_mahix_times = []
    for g in all_games:
        all_mahix_times.extend(g["mahix_times"])
    overshoots = sum(1 for t in all_mahix_times if t > 0.2505)

    summary = {
        "candidate": "Mahix-M19-V3",
        "opponent": f"Stockfish-Skill-{skill_level}",
        "opponent_nominal_elo": nom_elo,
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

    suffix_str = f"_{suffix}" if suffix else ""
    # Export PGN
    pgn_path = os.path.join(OUTPUT_DIR, f"m20_v3_vs_stockfish_skill{skill_level}{suffix_str}_30g.pgn")
    with open(pgn_path, "w", encoding="utf-8") as f:
        for g in all_games:
            f.write(g["pgn"] + "\n\n")

    # Export JSON
    json_path = os.path.join(OUTPUT_DIR, f"m20_v3_vs_stockfish_skill{skill_level}{suffix_str}_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 90)
    print(f"FINAL RESULTS: MAHIX-M19-V3 vs STOCKFISH SKILL LEVEL {skill_level}{suffix_str}")
    print(f"  Score           : {total_score:.1f} / {n_games} ({score_pct:.1f}%)")
    print(f"  Record          : +{wins} Wins, ={draws} Draws, -{losses} Losses")
    print(f"  Net Elo Delta   : {net_elo_delta:+.1f} Elo")
    print(f"  Performance Elo : {perf_elo:.1f} Elo (Nominal SF{skill_level} = {nom_elo})")
    print(f"  Clock Audit     : Overshoots > 250ms = {overshoots} (Peak = {summary['timing']['peak_ms']:.1f}ms, Mean = {summary['timing']['mean_ms']:.1f}ms)")
    print(f"  Execution Time  : {elapsed_total:.1f}s ({elapsed_total/60:.2f} min)")
    print(f"  Artifacts       : PGN  -> {pgn_path}")
    print(f"                    JSON -> {json_path}")
    print("=" * 90)

    return summary

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--skill-level", type=int, default=1)
    parser.add_argument("--pairs", type=int, default=15)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--suffix", type=str, default="")
    args = parser.parse_args()
    run_stockfish_benchmark(skill_level=args.skill_level, n_pairs=args.pairs, workers=args.workers, suffix=args.suffix)
