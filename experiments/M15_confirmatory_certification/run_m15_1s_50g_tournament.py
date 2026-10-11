#!/usr/bin/env python3
"""
experiments/M15_confirmatory_certification/run_m15_1s_50g_tournament.py
Executes a 50-game (25 paired openings) tournament at 1.0 second per move fixed budget.
Tests whether deeper search depth (1.0s vs 250ms) allows Milestone 15 Move Ordering
(Counter-Move History + Staged SEE) to capitalize on search tree pruning.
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

OUTPUT_DIR = os.path.join(PROJECT_ROOT, "experiments", "M15_confirmatory_certification")
os.makedirs(OUTPUT_DIR, exist_ok=True)

_worker_book: Optional[OpeningBookManager] = None
_worker_tb: Optional[TablebaseManager] = None

def get_worker_resources() -> Tuple[OpeningBookManager, TablebaseManager]:
    global _worker_book, _worker_tb
    if _worker_book is None:
        _worker_book = OpeningBookManager()
    if _worker_tb is None:
        _worker_tb = TablebaseManager()
    return _worker_book, _worker_tb

def play_game_1s(
    cand_cfg: Dict[str, Any],
    base_cfg: Dict[str, Any],
    white_is_cand: bool,
    opening_name: str,
    eco: str,
    opening_moves: List[str],
    game_round: str,
    time_limit_s: float = 1.000,
    max_moves: int = 150,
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

    white_cfg = cand_cfg if white_is_cand else base_cfg
    black_cfg = base_cfg if white_is_cand else cand_cfg

    eng_white = NativeSearchEngine(
        model_path=os.path.join(PROJECT_ROOT, white_cfg["model_path"]),
        hash_size_mb=white_cfg.get("hash_size_mb", 64),
        book=book,
        tablebase=tb,
        search_policy=white_cfg["search_policy"],
        use_see=white_cfg["use_see"],
        dll_path=os.path.join(PROJECT_ROOT, white_cfg.get("binary_path", "native/mahix_core.dll")),
        ablation_config=white_cfg.get("ablation_config")
    )
    eng_black = NativeSearchEngine(
        model_path=os.path.join(PROJECT_ROOT, black_cfg["model_path"]),
        hash_size_mb=black_cfg.get("hash_size_mb", 64),
        book=book,
        tablebase=tb,
        search_policy=black_cfg["search_policy"],
        use_see=black_cfg["use_see"],
        dll_path=os.path.join(PROJECT_ROOT, black_cfg.get("binary_path", "native/mahix_core.dll")),
        ablation_config=black_cfg.get("ablation_config")
    )

    moves_played = []
    white_times, black_times = [], []

    while not b.is_game_over() and b.fullmove_number <= max_moves:
        side = b.turn
        curr_eng = eng_white if side == chess.WHITE else eng_black
        t0 = time.perf_counter()
        res = curr_eng.search(b, max_depth=30, time_limit=time_limit_s)
        elapsed = time.perf_counter() - t0

        if side == chess.WHITE:
            white_times.append(elapsed)
        else:
            black_times.append(elapsed)

        move = res.best_move
        if not move or move not in b.legal_moves:
            legal = list(b.legal_moves)
            if not legal:
                break
            move = legal[0]

        moves_played.append(move)
        b.push(move)

    res_str = b.result(claim_draw=True)
    if res_str == "*":
        res_str = "1/2-1/2"

    if res_str == "1-0":
        cand_score = 1.0 if white_is_cand else 0.0
    elif res_str == "0-1":
        cand_score = 0.0 if white_is_cand else 1.0
    else:
        cand_score = 0.5

    # Build PGN
    pgn_game = chess.pgn.Game()
    pgn_game.headers["Event"] = "Mahix Milestone 15 1-Second Match"
    pgn_game.headers["Site"] = "Mahix-Lab-Local"
    pgn_game.headers["Round"] = game_round
    pgn_game.headers["White"] = cand_cfg["name"] if white_is_cand else base_cfg["name"]
    pgn_game.headers["Black"] = base_cfg["name"] if white_is_cand else cand_cfg["name"]
    pgn_game.headers["Result"] = res_str
    pgn_game.headers["ECO"] = eco
    pgn_game.headers["Opening"] = opening_name
    pgn_game.headers["TimeControl"] = f"{int(time_limit_s * 1000)}ms"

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

    for m in moves_played:
        try:
            node = node.add_variation(m)
            replay_board.push(m)
        except Exception:
            pass

    cand_times = white_times if white_is_cand else black_times
    base_times = black_times if white_is_cand else white_times

    return {
        "round": game_round,
        "opening": opening_name,
        "eco": eco,
        "white": pgn_game.headers["White"],
        "black": pgn_game.headers["Black"],
        "result": res_str,
        "cand_score": cand_score,
        "plies": len(moves_played),
        "cand_times": cand_times,
        "base_times": base_times,
        "pgn": str(pgn_game)
    }

def play_pair_worker_1s(
    pair_idx: int,
    cand_cfg: Dict[str, Any],
    base_cfg: Dict[str, Any],
    opening_info: Tuple[str, str, List[str]],
    time_limit_s: float = 1.000
) -> Dict[str, Any]:
    op_name, eco, moves = opening_info
    # Game 1: Cand is White
    g1 = play_game_1s(cand_cfg, base_cfg, True, op_name, eco, moves, f"Pair {pair_idx:02d} Game 1", time_limit_s)
    # Game 2: Cand is Black
    g2 = play_game_1s(cand_cfg, base_cfg, False, op_name, eco, moves, f"Pair {pair_idx:02d} Game 2", time_limit_s)

    pair_score = g1["cand_score"] + g2["cand_score"]
    delta_k = (g1["cand_score"] - (1.0 - g1["cand_score"])) + (g2["cand_score"] - (1.0 - g2["cand_score"]))

    return {
        "pair_idx": pair_idx,
        "opening": op_name,
        "eco": eco,
        "g1": g1,
        "g2": g2,
        "pair_score": pair_score,
        "delta_k": delta_k,
    }

def run_1s_tournament(n_pairs: int = 25, workers: int = 6):
    cand_cfg = {
        "candidate_id": "M15-Ord",
        "name": "Mahix-M15-Ordering",
        "binary_path": "native/mahix_m15_core.dll",
        "model_path": "models/fixed_t1_v2.onnx",
        "search_policy": "tactical_adaptive",
        "use_see": True,
        "hash_size_mb": 64,
        "ablation_config": {
            "counter_moves": True,
            "see_stage_mode": 1
        }
    }
    
    base_cfg = {
        "candidate_id": "TA-V2",
        "name": "Mahix-TA-V2",
        "binary_path": "native/mahix_core.dll",
        "model_path": "models/fixed_t1_v2.onnx",
        "search_policy": "tactical_adaptive",
        "use_see": True,
        "hash_size_mb": 64
    }

    openings = CERTIFICATION_OPENINGS_50[:n_pairs]
    n_games = n_pairs * 2

    print("=" * 90)
    print("MAHIX 1.0-SECOND FIXED BUDGET TOURNAMENT (50 GAMES)")
    print(f"Candidate : {cand_cfg['name']} ({cand_cfg['binary_path']})")
    print(f"Baseline  : {base_cfg['name']} ({base_cfg['binary_path']})")
    print(f"Design    : {n_pairs} paired openings ({n_games} games) | Reversed colors per pair")
    print(f"Clock     : 1.000 s (1000 ms) fixed move budget | Workers: {workers}")
    print("=" * 90)

    pair_tasks = [(i + 1, openings[i]) for i in range(n_pairs)]
    pair_results = []
    t_start = time.perf_counter()

    completed_count = 0
    cum_cand_pts = 0.0

    with ProcessPoolExecutor(max_workers=workers) as executor:
        future_map = {
            executor.submit(play_pair_worker_1s, idx, cand_cfg, base_cfg, op_info, 1.000): idx
            for idx, op_info in pair_tasks
        }
        for fut in as_completed(future_map):
            res = fut.result()
            pair_results.append(res)
            completed_count += 1
            cum_cand_pts += res["pair_score"]
            idx = res["pair_idx"]
            g1_res = res["g1"]["result"]
            g2_res = res["g2"]["result"]
            pts = res["pair_score"]

            cur_rate = cum_cand_pts / (completed_count * 2) * 100.0
            elapsed = time.perf_counter() - t_start
            rate_per_sec = (completed_count * 2) / elapsed
            remaining_sec = (n_games - completed_count * 2) / rate_per_sec if rate_per_sec > 0 else 0
            print(f"  [Pair {idx:02d}/{n_pairs:02d} | {completed_count*2:02d}/{n_games:02d} games] "
                  f"Score: {pts:.1f}/2.0 (Total: {cum_cand_pts:.1f}/{completed_count*2} [{cur_rate:.1f}%]) | "
                  f"{res['opening'][:26]:26s} (G1: {g1_res} / G2: {g2_res}) | ETA: {remaining_sec:.0f}s")

    pair_results.sort(key=lambda x: x["pair_idx"])
    elapsed_total = time.perf_counter() - t_start

    # Clustered statistics
    deltas = [p["delta_k"] for p in pair_results]
    n = len(deltas)
    mean_delta = np.mean(deltas)
    std_delta = np.std(deltas, ddof=1) if n > 1 else 0.0
    se_delta = std_delta / math.sqrt(n) if n > 1 else 0.0

    if se_delta > 1e-9:
        t_stat = mean_delta / se_delta
        p_val = 2.0 * (1.0 - stats.t.cdf(abs(t_stat), df=n - 1))
        t_crit = stats.t.ppf(0.975, df=n - 1)
        ci_low = mean_delta - t_crit * se_delta
        ci_high = mean_delta + t_crit * se_delta
    else:
        t_stat, p_val = 0.0, 1.0
        ci_low, ci_high = mean_delta, mean_delta

    def delta_to_elo(d):
        p = (d + 2.0) / 4.0
        p = max(0.001, min(0.999, p))
        return -400.0 * math.log10(1.0 / p - 1.0)

    net_elo = delta_to_elo(mean_delta)
    elo_ci_low = delta_to_elo(ci_low)
    elo_ci_high = delta_to_elo(ci_high)

    wins = sum(1 for p in pair_results for g in [p["g1"], p["g2"]] if g["cand_score"] == 1.0)
    draws = sum(1 for p in pair_results for g in [p["g1"], p["g2"]] if g["cand_score"] == 0.5)
    losses = sum(1 for p in pair_results for g in [p["g1"], p["g2"]] if g["cand_score"] == 0.0)

    all_cand_times = []
    for p in pair_results:
        all_cand_times.extend(p["g1"]["cand_times"])
        all_cand_times.extend(p["g2"]["cand_times"])

    overshoots = sum(1 for t in all_cand_times if t > 1.000)
    peak_lat = max(all_cand_times) * 1000.0 if all_cand_times else 0.0
    p50_lat = np.percentile(all_cand_times, 50) * 1000.0 if all_cand_times else 0.0
    p95_lat = np.percentile(all_cand_times, 95) * 1000.0 if all_cand_times else 0.0

    summary = {
        "candidate": cand_cfg["name"],
        "baseline": base_cfg["name"],
        "time_control": "1000ms",
        "n_pairs": n_pairs,
        "n_games": n_games,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "cand_score": cum_cand_pts,
        "score_pct": cum_cand_pts / n_games * 100.0,
        "net_elo": net_elo,
        "elo_95_ci": [elo_ci_low, elo_ci_high],
        "t_stat": float(t_stat),
        "df": n - 1,
        "p_value": float(p_val),
        "mean_delta": float(mean_delta),
        "timing": {
            "total_moves": len(all_cand_times),
            "overshoots_gt_1000ms": overshoots,
            "peak_ms": float(peak_lat),
            "p50_ms": float(p50_lat),
            "p95_ms": float(p95_lat),
        },
        "elapsed_seconds": elapsed_total,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
    }

    # Save PGN
    pgn_path = os.path.join(OUTPUT_DIR, "m15_vs_tav2_1s_50g.pgn")
    with open(pgn_path, "w", encoding="utf-8") as f:
        for p in pair_results:
            f.write(p["g1"]["pgn"] + "\n\n")
            f.write(p["g2"]["pgn"] + "\n\n")

    # Save JSON
    json_path = os.path.join(OUTPUT_DIR, "m15_vs_tav2_1s_50g_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 90)
    print("FINAL 1-SECOND TOURNAMENT RESULTS (50 GAMES):")
    print(f"  Candidate Score : {summary['cand_score']:.1f} / {summary['n_games']} ({summary['score_pct']:.2f}%)")
    print(f"  Match Record    : +{summary['wins']} Wins, ={summary['draws']} Draws, -{summary['losses']} Losses")
    print(f"  Net Elo Delta   : {summary['net_elo']:+.1f} Elo")
    print(f"  95% Conf Int    : [{summary['elo_95_ci'][0]:+.1f}, {summary['elo_95_ci'][1]:+.1f}]")
    print(f"  Paired-t Stat   : t = {summary['t_stat']:.3f}, p = {summary['p_value']:.4f} (df={summary['df']})")
    print(f"  Clock Audit     : Overshoots > 1000ms = {summary['timing']['overshoots_gt_1000ms']} "
          f"(Peak = {summary['timing']['peak_ms']:.1f}ms, p50 = {summary['timing']['p50_ms']:.1f}ms, p95 = {summary['timing']['p95_ms']:.1f}ms)")
    print(f"  Total Moves     : {summary['timing']['total_moves']} moves played")
    print(f"  Execution Time  : {elapsed_total:.1f}s ({elapsed_total/60:.2f} min)")
    print(f"  Artifacts       : PGN  -> {pgn_path}")
    print(f"                    JSON -> {json_path}")
    print("=" * 90)

    return summary

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=25)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    run_1s_tournament(args.pairs, args.workers)
