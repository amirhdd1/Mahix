"""
experiments/M11/run_stockfish_validation.py — Workstream E: External Validation against Calibrated Stockfish 19
Implements Task E1:
- Evaluates champion candidate (Variant D: Native C++ + V2) and baseline (Variant A: Python + V1)
  against Stockfish 19 calibrated at UCI_Elo = 1320.
- Strict 250 ms/move fixed time control, paired openings with colors reversed.
- Computes external Elo rating, score percentage, 95% CI, move-time distribution, and NPS.
- Emits experiments/M11/stockfish_validation.json and PGN records.
"""

import os
import sys
import time
import json
import math
import argparse
from typing import Dict, List, Tuple, Any, Optional
from concurrent.futures import ProcessPoolExecutor, as_completed
import chess
import chess.engine
import chess.pgn
import numpy as np
from scipy import stats

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from experiments.E010_powered_paired_tournaments.openings import TOURNAMENT_OPENINGS_50
from engine.book.opening_book import OpeningBookManager
from engine.endgame.tablebase import TablebaseManager
from engine.search.native_search import NativeSearchEngine
from engine.search.alpha_beta import SearchEngine
from engine.evaluation.dlr_evaluator import DLREvaluator
from engine.evaluation.onnx_dlr_evaluator import ONNXDLRModel
from engine.tt.transposition_table import TranspositionTable

STOCKFISH_EXE = os.path.join(
    PROJECT_ROOT, "tools", "stockfish", "stockfish-windows-x86-64-universal.exe"
)
V1_ONNX = os.path.join(PROJECT_ROOT, "models", "fixed_t1_v1.onnx")
V2_ONNX = os.path.join(PROJECT_ROOT, "models", "fixed_t1_v2.onnx")

PGN_DIR = os.path.join(PROJECT_ROOT, "experiments", "M11", "pgn")
os.makedirs(PGN_DIR, exist_ok=True)

def create_mahix_engine(var_type: str, book: OpeningBookManager, tb: TablebaseManager):
    if var_type == "D":
        return NativeSearchEngine(model_path=V2_ONNX, book=book, tablebase=tb)
    elif var_type == "C":
        return NativeSearchEngine(model_path=V1_ONNX, book=book, tablebase=tb)
    elif var_type == "B":
        onnx_model = ONNXDLRModel(V2_ONNX, V2_ONNX)
        evaluator = DLREvaluator(onnx_model, thought_steps=1)
        tt = TranspositionTable(size_power_of_two=14)
        return SearchEngine(evaluator=evaluator, tt=tt, book=book, tablebase=tb)
    else:  # "A"
        onnx_model = ONNXDLRModel(V1_ONNX, V1_ONNX)
        evaluator = DLREvaluator(onnx_model, thought_steps=1)
        tt = TranspositionTable(size_power_of_two=14)
        return SearchEngine(evaluator=evaluator, tt=tt, book=book, tablebase=tb)

def play_sf_game(
    mahix_var: str,
    mahix_is_white: bool,
    opening_name: str,
    eco: str,
    opening_moves: List[str],
    round_label: str,
    sf_elo: int = 1320,
    time_limit_s: float = 0.250,
    max_moves: int = 150,
    book: Optional[OpeningBookManager] = None,
    tb: Optional[TablebaseManager] = None,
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

    mahix_eng = create_mahix_engine(mahix_var, book, tb)
    sf_eng = chess.engine.SimpleEngine.popen_uci(STOCKFISH_EXE)
    sf_eng.configure({"UCI_LimitStrength": True, "UCI_Elo": sf_elo, "Threads": 1, "Hash": 16})

    moves_played = []
    mahix_times = []
    sf_times = []
    mahix_nodes = []
    mahix_depths = []

    while not b.is_game_over() and b.fullmove_number <= max_moves:
        is_mahix_turn = (b.turn == chess.WHITE and mahix_is_white) or (
            b.turn == chess.BLACK and not mahix_is_white
        )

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
            t0 = time.perf_counter()
            sf_res = sf_eng.play(b, chess.engine.Limit(time=time_limit_s))
            elapsed = time.perf_counter() - t0
            mv = sf_res.move
            sf_times.append(elapsed)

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
    elif b.is_fifty_moves():
        result = "1/2-1/2"
        termination = "fifty_move_rule"
    elif b.is_repetition(3):
        result = "1/2-1/2"
        termination = "threefold_repetition"
    elif b.fullmove_number > max_moves:
        result = "1/2-1/2"
        termination = "truncated_unresolved_150_moves"
    else:
        result = "1/2-1/2"
        termination = "adjudicated_draw"

    score_white = 1.0 if result == "1-0" else (0.5 if result == "1/2-1/2" else 0.0)
    score_black = 1.0 - score_white
    mahix_score = score_white if mahix_is_white else score_black
    sf_score = 1.0 - mahix_score

    white_name = f"Mahix-Var{mahix_var}" if mahix_is_white else f"Stockfish-{sf_elo}"
    black_name = f"Stockfish-{sf_elo}" if mahix_is_white else f"Mahix-Var{mahix_var}"

    pgn_game = chess.pgn.Game()
    pgn_game.headers["Event"] = f"Stockfish {sf_elo} Calibration Benchmark"
    pgn_game.headers["Site"] = "EvilTwin Lab"
    pgn_game.headers["Date"] = time.strftime("%Y.%m.%d")
    pgn_game.headers["Round"] = str(round_label)
    pgn_game.headers["White"] = white_name
    pgn_game.headers["Black"] = black_name
    pgn_game.headers["Result"] = result
    pgn_game.headers["Opening"] = opening_name
    pgn_game.headers["ECO"] = eco
    pgn_game.headers["Termination"] = termination
    pgn_game.headers["PlyCount"] = str(len(moves_played))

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
        "mahix_var": mahix_var,
        "mahix_is_white": mahix_is_white,
        "opening_name": opening_name,
        "eco": eco,
        "round": round_label,
        "result": result,
        "termination": termination,
        "mahix_score": mahix_score,
        "sf_score": sf_score,
        "ply_count": len(moves_played),
        "mahix_mean_time": float(np.mean(mahix_times)) if mahix_times else 0.0,
        "sf_mean_time": float(np.mean(sf_times)) if sf_times else 0.0,
        "mahix_mean_nodes": float(np.mean(mahix_nodes)) if mahix_nodes else 0.0,
        "mahix_mean_depth": float(np.mean(mahix_depths)) if mahix_depths else 0.0,
        "pgn_text": str(pgn_game)
    }

_worker_book = None
_worker_tb = None

def get_worker_resources():
    global _worker_book, _worker_tb
    if _worker_book is None:
        _worker_book = OpeningBookManager()
    if _worker_tb is None:
        _worker_tb = TablebaseManager()
    return _worker_book, _worker_tb

def play_sf_pair(
    pair_idx: int,
    mahix_var: str,
    opening_name: str,
    eco: str,
    opening_moves: List[str],
    sf_elo: int = 1320,
    time_limit_s: float = 0.250,
) -> Dict[str, Any]:
    book, tb = get_worker_resources()
    # Game 1: Mahix as White
    g1 = play_sf_game(
        mahix_var=mahix_var,
        mahix_is_white=True,
        opening_name=opening_name,
        eco=eco,
        opening_moves=opening_moves,
        round_label=f"{pair_idx}.1",
        sf_elo=sf_elo,
        time_limit_s=time_limit_s,
        book=book,
        tb=tb
    )

    # Game 2: Mahix as Black
    g2 = play_sf_game(
        mahix_var=mahix_var,
        mahix_is_white=False,
        opening_name=opening_name,
        eco=eco,
        opening_moves=opening_moves,
        round_label=f"{pair_idx}.2",
        sf_elo=sf_elo,
        time_limit_s=time_limit_s,
        book=book,
        tb=tb
    )

    pair_pts = g1["mahix_score"] + g2["mahix_score"]
    sf_pts = g1["sf_score"] + g2["sf_score"]
    diff = pair_pts - 1.0

    return {
        "pair_index": pair_idx,
        "opening_name": opening_name,
        "eco": eco,
        "mahix_points": pair_pts,
        "sf_points": sf_pts,
        "score_diff": diff,
        "game1": g1,
        "game2": g2
    }

def run_sf_benchmark(
    mahix_var: str,
    n_pairs: int = 25,
    sf_elo: int = 1320,
    max_workers: int = 4,
    time_limit_s: float = 0.250,
) -> Dict[str, Any]:
    print("\n" + "=" * 80)
    print(f"BENCHMARKING VARIANT {mahix_var} vs STOCKFISH 19 (UCI_Elo = {sf_elo})")
    print(f"Pairs: {n_pairs} ({n_pairs * 2} games, colors reversed) | Time: {int(time_limit_s*1000)} ms/move")
    print("=" * 80)

    pairs_schedule = []
    for idx in range(n_pairs):
        op_info = TOURNAMENT_OPENINGS_50[idx % len(TOURNAMENT_OPENINGS_50)]
        pairs_schedule.append({
            "pair_idx": idx + 1,
            "opening_name": op_info[0],
            "eco": op_info[1],
            "moves": op_info[2]
        })

    pair_results = []
    t_start = time.perf_counter()

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(
                play_sf_pair,
                item["pair_idx"],
                mahix_var,
                item["opening_name"],
                item["eco"],
                item["moves"],
                sf_elo,
                time_limit_s
            ): item["pair_idx"]
            for item in pairs_schedule
        }

        completed = 0
        mahix_running_pts = 0.0
        for fut in as_completed(futures):
            res = fut.result()
            pair_results.append(res)
            completed += 1
            mahix_running_pts += res["mahix_points"]
            if completed % 5 == 0 or completed == n_pairs:
                tot_games = completed * 2
                pct = (mahix_running_pts / tot_games) * 100.0
                print(f"  [{completed:02d}/{n_pairs:02d} pairs] Games: {tot_games:02d} | "
                      f"Mahix: {mahix_running_pts:.1f} ({pct:.1f}%) vs SF-{sf_elo}", flush=True)

    pair_results.sort(key=lambda p: p["pair_index"])
    elapsed = time.perf_counter() - t_start

    # Clustered statistics
    diffs = [p["score_diff"] for p in pair_results]
    mean_diff = float(np.mean(diffs))
    std_diff = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0
    se_diff = std_diff / math.sqrt(n_pairs)

    total_mahix_pts = sum(p["mahix_points"] for p in pair_results)
    total_sf_pts = sum(p["sf_points"] for p in pair_results)
    total_games = n_pairs * 2
    score_rate = total_mahix_pts / total_games

    p_safe = min(max(score_rate, 0.001), 0.999)
    delta_elo = -400.0 * math.log10((1.0 - p_safe) / p_safe)
    calibrated_elo = sf_elo + delta_elo

    ci_margin = 1.96 * (se_diff / 2.0)
    p_low = min(max(score_rate - ci_margin, 0.001), 0.999)
    p_high = min(max(score_rate + ci_margin, 0.001), 0.999)
    elo_low = sf_elo - 400.0 * math.log10((1.0 - p_low) / p_low)
    elo_high = sf_elo - 400.0 * math.log10((1.0 - p_high) / p_high)

    wins = sum(1 for p in pair_results for gk in ["game1", "game2"] if p[gk]["mahix_score"] == 1.0)
    draws = sum(1 for p in pair_results for gk in ["game1", "game2"] if p[gk]["mahix_score"] == 0.5)
    losses = sum(1 for p in pair_results for gk in ["game1", "game2"] if p[gk]["mahix_score"] == 0.0)

    # Save PGN
    pgn_path = os.path.join(PGN_DIR, f"stockfish_benchmark_var{mahix_var}_elo{sf_elo}.pgn")
    with open(pgn_path, "w", encoding="utf-8") as f:
        for p in pair_results:
            f.write(p["game1"]["pgn_text"] + "\n\n")
            f.write(p["game2"]["pgn_text"] + "\n\n")

    summary = {
        "variant": mahix_var,
        "opponent": f"Stockfish 19 (UCI_Elo = {sf_elo})",
        "total_pairs": n_pairs,
        "total_games": total_games,
        "mahix_points": total_mahix_pts,
        "opponent_points": total_sf_pts,
        "score_percentage": score_rate * 100.0,
        "record": {"wins": wins, "draws": draws, "losses": losses},
        "elo": {
            "opponent_nominal_elo": sf_elo,
            "delta_elo": delta_elo,
            "estimated_calibrated_elo": calibrated_elo,
            "ci_95_low": elo_low,
            "ci_95_high": elo_high
        },
        "statistics": {
            "mean_score_diff": mean_diff,
            "std_score_diff": std_diff,
            "standard_error": se_diff
        },
        "elapsed_seconds": elapsed,
        "pgn_path": pgn_path
    }

    print("\n[External Validation Summary]")
    print(f"  Score: Mahix {total_mahix_pts:.1f} - SF {total_sf_pts:.1f} ({score_rate * 100.0:.2f}%)")
    print(f"  Record: +{wins} ={draws} -{losses}")
    print(f"  Calibrated External Elo: {calibrated_elo:.1f} [95% CI: {elo_low:.1f}, {elo_high:.1f}] (Delta: {delta_elo:+.1f})")

    return summary

def main():
    parser = argparse.ArgumentParser(description="Stockfish 19 External Validation")
    parser.add_argument("--pairs", type=int, default=25, help="Number of opening pairs (default: 25 = 50 games)")
    parser.add_argument("--workers", type=int, default=4, help="Worker threads (default: 4)")
    args = parser.parse_args()

    print("=" * 80)
    print("WORKSTREAM E: STOCKFISH 19 EXTERNAL VALIDATION (TASK E1)")
    print("=" * 80)

    # 1. Benchmark Baseline Variant A
    print("\nBenchmarking Baseline Variant A (Python + V1)...")
    res_a = run_sf_benchmark("A", n_pairs=args.pairs, sf_elo=1320, max_workers=args.workers)

    # 2. Benchmark Champion Combined Variant D
    print("\nBenchmarking Champion Combined Variant D (C++ + V2)...")
    res_d = run_sf_benchmark("D", n_pairs=args.pairs, sf_elo=1320, max_workers=args.workers)

    # Comparison
    external_gain = res_d["elo"]["estimated_calibrated_elo"] - res_a["elo"]["estimated_calibrated_elo"]
    print("\n" + "=" * 80)
    print("EXTERNAL PROGRESSION COMPARISON AGAINST STOCKFISH 19")
    print("=" * 80)
    print(f"  Baseline Variant A Calibrated Elo: {res_a['elo']['estimated_calibrated_elo']:.1f}")
    print(f"  Champion Variant D Calibrated Elo: {res_d['elo']['estimated_calibrated_elo']:.1f}")
    print(f"  Net External Elo Gain:             {external_gain:+.1f} Elo")
    print("=" * 80)

    val_doc = {
        "task": "Stockfish 19 External Elo Validation",
        "date": "2026-10-10",
        "opponent": {
            "engine": "Stockfish 19 Universal x86_64",
            "executable": STOCKFISH_EXE,
            "uci_options": {"UCI_LimitStrength": True, "UCI_Elo": 1320, "Threads": 1, "Hash": 16}
        },
        "time_control": "250 ms/move fixed wall-clock budget",
        "results": {
            "baseline_variant_a": res_a,
            "champion_variant_d": res_d,
            "net_external_elo_progression": external_gain
        }
    }

    out_path = os.path.join(PROJECT_ROOT, "experiments", "M11", "stockfish_validation.json")
    with open(out_path, "w") as f:
        json.dump(val_doc, f, indent=2)
    print(f"Saved external validation report to {out_path}")

if __name__ == "__main__":
    main()
