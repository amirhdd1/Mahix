#!/usr/bin/env python3
"""
experiments/M14_tactical_search/run_tactical_tournament.py
Executes controlled head-to-head ablation tournaments against the frozen TA-V2 baseline.
Uses:
- Paired openings with reversed colors (50 games / 25 pairs per matchup)
- Balanced colors (White and Black for both sides)
- Predefined statistical analysis (Clustered Paired-t test, 95% CI, p-value, Elo delta)
- 250 ms fixed clock per move
- Move latency & deadline compliance audit (zero overshoots > 250.0 ms)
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

CONFIG_DIR = os.path.join(PROJECT_ROOT, "configs", "candidates")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "experiments", "M14_tactical_search")
PGN_DIR = os.path.join(OUTPUT_DIR, "pgn")
os.makedirs(PGN_DIR, exist_ok=True)

def load_candidate_config(cand_id: str) -> Dict[str, Any]:
    cand_id_clean = cand_id.lower().replace("-", "_")
    if not cand_id_clean.endswith(".json"):
        cfg_file = os.path.join(CONFIG_DIR, f"{cand_id_clean}.json")
    else:
        cfg_file = os.path.join(CONFIG_DIR, cand_id_clean)
    if not os.path.exists(cfg_file):
        raise FileNotFoundError(f"Configuration file not found: {cfg_file}")
    with open(cfg_file, "r", encoding="utf-8") as f:
        return json.load(f)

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
    cand_cfg: Dict[str, Any],
    base_cfg: Dict[str, Any],
    white_is_cand: bool,
    opening_name: str,
    eco: str,
    opening_moves: List[str],
    game_round: str,
    time_limit_s: float = 0.250,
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
        hash_size_mb=white_cfg.get("hash_size_mb", 32),
        book=book,
        tablebase=tb,
        search_policy=white_cfg["search_policy"],
        use_see=white_cfg["use_see"],
        dll_path=os.path.join(PROJECT_ROOT, white_cfg.get("binary_path", "native/mahix_core.dll")),
        ablation_config=white_cfg.get("ablation_config")
    )
    eng_black = NativeSearchEngine(
        model_path=os.path.join(PROJECT_ROOT, black_cfg["model_path"]),
        hash_size_mb=black_cfg.get("hash_size_mb", 32),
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
        res = curr_eng.search(b, time_limit=time_limit_s)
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
    pgn_game.headers["Event"] = "Mahix Milestone 14 Controlled Search Ablation"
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

def play_pair_worker(
    pair_idx: int,
    cand_cfg: Dict[str, Any],
    base_cfg: Dict[str, Any],
    opening_info: Tuple[str, str, List[str]],
    time_limit_s: float = 0.250
) -> Dict[str, Any]:
    op_name, eco, moves = opening_info
    # Game 1: Cand is White
    g1 = play_game(cand_cfg, base_cfg, True, op_name, eco, moves, f"Pair {pair_idx:02d} Game 1", time_limit_s)
    # Game 2: Cand is Black
    g2 = play_game(cand_cfg, base_cfg, False, op_name, eco, moves, f"Pair {pair_idx:02d} Game 2", time_limit_s)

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

def analyze_tournament_results(pair_results: List[Dict[str, Any]], cand_name: str, base_name: str) -> Dict[str, Any]:
    n_pairs = len(pair_results)
    n_games = n_pairs * 2

    deltas = np.array([p["delta_k"] for p in pair_results])
    total_cand_score = sum(p["pair_score"] for p in pair_results)
    score_pct = (total_cand_score / n_games) * 100.0

    wins = sum(1 for p in pair_results for g in [p["g1"], p["g2"]] if g["cand_score"] == 1.0)
    draws = sum(1 for p in pair_results for g in [p["g1"], p["g2"]] if g["cand_score"] == 0.5)
    losses = sum(1 for p in pair_results for g in [p["g1"], p["g2"]] if g["cand_score"] == 0.0)

    mean_delta = np.mean(deltas)
    std_delta = np.std(deltas, ddof=1) if n_pairs > 1 else 0.0
    se_delta = std_delta / math.sqrt(n_pairs) if n_pairs > 0 else 0.0

    if se_delta > 0:
        t_stat, p_val = stats.ttest_1samp(deltas, 0.0)
        t_crit = stats.t.ppf(0.975, df=n_pairs - 1)
        ci_delta_low = mean_delta - t_crit * se_delta
        ci_delta_high = mean_delta + t_crit * se_delta
    else:
        t_stat, p_val = 0.0, 1.0
        ci_delta_low, ci_delta_high = mean_delta, mean_delta

    def delta_to_elo(d):
        p = (d + 2.0) / 4.0
        p = max(0.001, min(0.999, p))
        return -400.0 * math.log10(1.0 / p - 1.0)

    net_elo = delta_to_elo(mean_delta)
    elo_ci_low = delta_to_elo(ci_delta_low)
    elo_ci_high = delta_to_elo(ci_delta_high)

    # Timing analysis
    all_cand_times = []
    for p in pair_results:
        all_cand_times.extend(p["g1"]["cand_times"])
        all_cand_times.extend(p["g2"]["cand_times"])

    overshoots = sum(1 for t in all_cand_times if t > 0.250)
    peak_lat = max(all_cand_times) * 1000.0 if all_cand_times else 0.0
    p50_lat = np.percentile(all_cand_times, 50) * 1000.0 if all_cand_times else 0.0
    p95_lat = np.percentile(all_cand_times, 95) * 1000.0 if all_cand_times else 0.0

    return {
        "candidate": cand_name,
        "baseline": base_name,
        "n_pairs": n_pairs,
        "n_games": n_games,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "cand_score": total_cand_score,
        "score_pct": score_pct,
        "net_elo": net_elo,
        "elo_95_ci": [elo_ci_low, elo_ci_high],
        "t_stat": float(t_stat),
        "df": n_pairs - 1,
        "p_value": float(p_val),
        "mean_delta": float(mean_delta),
        "timing": {
            "total_moves": len(all_cand_times),
            "overshoots_gt_250ms": overshoots,
            "peak_ms": float(peak_lat),
            "p50_ms": float(p50_lat),
            "p95_ms": float(p95_lat),
        }
    }

def run_matchup(cand_cfg_name: str, base_cfg_name: str, n_pairs: int = 25, workers: int = 6):
    cand_cfg = load_candidate_config(cand_cfg_name)
    base_cfg = load_candidate_config(base_cfg_name)

    print("=" * 85)
    print(f"CONTROLLED ABLATION TOURNAMENT: {cand_cfg['name']} vs {base_cfg['name']}")
    print(f"Pairs: {n_pairs} ({n_pairs * 2} games) | Workers: {workers} | TC: 250 ms fixed")
    print("=" * 85)

    openings = CERTIFICATION_OPENINGS_50[:n_pairs]
    pair_tasks = [(i + 1, openings[i]) for i in range(n_pairs)]

    pair_results = []
    t_start = time.perf_counter()

    with ProcessPoolExecutor(max_workers=workers) as executor:
        future_map = {
            executor.submit(play_pair_worker, idx, cand_cfg, base_cfg, op_info, 0.250): idx
            for idx, op_info in pair_tasks
        }

        for fut in as_completed(future_map):
            idx = future_map[fut]
            try:
                res = fut.result()
                pair_results.append(res)
                g1_res = res["g1"]["result"]
                g2_res = res["g2"]["result"]
                pts = res["pair_score"]
                print(f"  [Pair {idx:02d}/{n_pairs:02d}] {res['opening'][:28]:28s} | G1: {g1_res:7s} | G2: {g2_res:7s} | Score: {pts:.1f}/2.0")
            except Exception as e:
                print(f"  [Pair {idx:02d}] ERROR: {e}")

    pair_results.sort(key=lambda x: x["pair_idx"])
    elapsed = time.perf_counter() - t_start

    # Save PGN
    pgn_path = os.path.join(PGN_DIR, f"matchup_{cand_cfg['candidate_id'].lower()}_vs_{base_cfg['candidate_id'].lower()}.pgn")
    with open(pgn_path, "w", encoding="utf-8") as pf:
        for p in pair_results:
            pf.write(p["g1"]["pgn"] + "\n\n")
            pf.write(p["g2"]["pgn"] + "\n\n")

    summary = analyze_tournament_results(pair_results, cand_cfg["name"], base_cfg["name"])
    summary["elapsed_seconds"] = elapsed
    summary["pgn_path"] = pgn_path

    print("=" * 85)
    print(f"MATCHUP COMPLETED: {summary['cand_score']}/{summary['n_games']} ({summary['score_pct']:.2f}%)")
    print(f"Record: +{summary['wins']} ={summary['draws']} -{summary['losses']}")
    print(f"Net Elo: {summary['net_elo']:+.1f} [95% CI: {summary['elo_95_ci'][0]:+.1f}, {summary['elo_95_ci'][1]:+.1f}]")
    print(f"Statistical Significance: t({summary['df']}) = {summary['t_stat']:.2f}, p = {summary['p_value']:.4e}")
    tm = summary["timing"]
    print(f"Clock Discipline: Overshoots > 250ms = {tm['overshoots_gt_250ms']}, Peak = {tm['peak_ms']:.1f}ms, p95 = {tm['p95_ms']:.1f}ms")
    print(f"Elapsed Time: {elapsed:.1f}s | PGN saved to: {pgn_path}")
    print("=" * 85)

    return summary

def main():
    parser = argparse.ArgumentParser(description="Run controlled ablation tournament")
    parser.add_argument("--candidate", type=str, default="m14_ta_v2_see_ordering", help="Candidate configuration name")
    parser.add_argument("--baseline", type=str, default="ta_v2", help="Baseline configuration name (default: ta_v2)")
    parser.add_argument("--pairs", type=int, default=25, help="Number of opening pairs (default: 25)")
    parser.add_argument("--workers", type=int, default=6, help="Process pool workers (default: 6)")
    args = parser.parse_args()

    summary = run_matchup(args.candidate, args.baseline, args.pairs, args.workers)

    out_file = os.path.join(OUTPUT_DIR, f"tournament_{summary['candidate'].lower().replace(' ', '_')}.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

if __name__ == "__main__":
    main()
