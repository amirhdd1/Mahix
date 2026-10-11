#!/usr/bin/env python3
"""
experiments/E018_release_candidate_certification/run_preregistered_tournament.py
Executes the Phase 2 Preregistered Strength Tournament directly from configuration files.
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
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "experiments", "E018_release_candidate_certification")
PGN_DIR = os.path.join(OUTPUT_DIR, "pgn")
os.makedirs(PGN_DIR, exist_ok=True)
RESULTS_JSON = os.path.join(OUTPUT_DIR, "preregistered_tournament_results.json")

def load_candidate_config(cand_id: str) -> Dict[str, Any]:
    cand_id_clean = cand_id.lower().replace("-", "_")
    cfg_file = os.path.join(CONFIG_DIR, f"{cand_id_clean}.json")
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

    white_cfg = cand_cfg if white_is_cand else base_cfg
    black_cfg = base_cfg if white_is_cand else cand_cfg

    eng_white = NativeSearchEngine(
        model_path=os.path.join(PROJECT_ROOT, white_cfg["model_path"]),
        hash_size_mb=white_cfg["hash_size_mb"],
        book=book,
        tablebase=tb,
        search_policy=white_cfg["search_policy"],
        use_see=white_cfg["use_see"],
    )
    eng_black = NativeSearchEngine(
        model_path=os.path.join(PROJECT_ROOT, black_cfg["model_path"]),
        hash_size_mb=black_cfg["hash_size_mb"],
        book=book,
        tablebase=tb,
        search_policy=black_cfg["search_policy"],
        use_see=black_cfg["use_see"],
    )

    moves_played = []
    white_times, black_times = [], []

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

    score_cand = score_white if white_is_cand else score_black
    score_base = score_black if white_is_cand else score_white

    pgn_game = chess.pgn.Game()
    pgn_game.headers["Event"] = f"Preregistered Match: {white_cfg['name']} vs {black_cfg['name']}"
    pgn_game.headers["Site"] = "EvilTwin Lab"
    pgn_game.headers["Date"] = time.strftime("%Y.%m.%d")
    pgn_game.headers["Round"] = str(game_round)
    pgn_game.headers["White"] = white_cfg["name"]
    pgn_game.headers["Black"] = black_cfg["name"]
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
        "round": game_round,
        "result": result,
        "score_cand": score_cand,
        "score_base": score_base,
        "cand_moves": len(white_times if white_is_cand else black_times),
        "base_moves": len(black_times if white_is_cand else white_times),
        "cand_times": white_times if white_is_cand else black_times,
        "base_times": black_times if white_is_cand else white_times,
        "pgn_text": str(pgn_game),
    }

def play_pair_worker(pair_idx: int, cand_cfg: Dict[str, Any], base_cfg: Dict[str, Any], opening_info: Tuple[str, str, List[str]], time_limit_s: float) -> Dict[str, Any]:
    op_name, eco, moves = opening_info
    # Game 1: Candidate is White
    g1 = play_game(cand_cfg, base_cfg, True, op_name, eco, moves, f"{pair_idx}.1", time_limit_s)
    # Game 2: Candidate is Black (colors reversed)
    g2 = play_game(cand_cfg, base_cfg, False, op_name, eco, moves, f"{pair_idx}.2", time_limit_s)

    cand_pts = g1["score_cand"] + g2["score_cand"]
    base_pts = g1["score_base"] + g2["score_base"]
    diff = cand_pts - base_pts # in [-2, +2]

    return {
        "pair_index": pair_idx,
        "opening_name": op_name,
        "eco": eco,
        "cand_pts": cand_pts,
        "base_pts": base_pts,
        "score_diff": diff,
        "game1": g1,
        "game2": g2,
    }

def run_matchup(cand_id: str, base_id: str, n_pairs: int = 50, max_workers: int = 6) -> Dict[str, Any]:
    cand_cfg = load_candidate_config(cand_id)
    base_cfg = load_candidate_config(base_id)

    print("=" * 80)
    print(f"PREREGISTERED TOURNAMENT: {cand_cfg['name']} vs {base_cfg['name']}")
    print(f"Cand Config: policy={cand_cfg['search_policy']}, use_see={cand_cfg['use_see']}")
    print(f"Base Config: policy={base_cfg['search_policy']}, use_see={base_cfg['use_see']}")
    print(f"Pairs: {n_pairs} ({n_pairs * 2} games, colors reversed) | Time: 250ms fixed | Workers: {max_workers}")
    print("=" * 80)

    openings = CERTIFICATION_OPENINGS_50[:n_pairs]
    completed_pairs = []
    slug = f"prereg_{cand_id.lower().replace('-','_')}_vs_{base_id.lower().replace('-','_')}"
    pgn_path = os.path.join(PGN_DIR, f"{slug}.pgn")
    t_start = time.perf_counter()

    with open(pgn_path, "w", encoding="utf-8") as pgn_file:
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(play_pair_worker, i + 1, cand_cfg, base_cfg, openings[i], 0.250): i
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
                print(f"[{done_count:2d}/{n_pairs}] Pair #{res['pair_index']:02d} ({res['eco']} {res['opening_name'][:20]:20s}): G1={res['game1']['result']} G2={res['game2']['result']} (Cand pts: {res['cand_pts']:.1f}/2.0)")

    elapsed = time.perf_counter() - t_start
    total_games = len(completed_pairs) * 2
    cand_pts = sum(p["cand_pts"] for p in completed_pairs)
    base_pts = sum(p["base_pts"] for p in completed_pairs)
    diffs = np.array([p["score_diff"] for p in completed_pairs])

    cand_wins = sum(1 for p in completed_pairs for g in [p["game1"], p["game2"]] if g["score_cand"] == 1.0)
    base_wins = sum(1 for p in completed_pairs for g in [p["game1"], p["game2"]] if g["score_base"] == 1.0)
    draws = sum(1 for p in completed_pairs for g in [p["game1"], p["game2"]] if g["score_cand"] == 0.5)

    mean_d = float(np.mean(diffs))
    std_d = float(np.std(diffs, ddof=1))
    se_d = std_d / math.sqrt(len(diffs))
    df = len(diffs) - 1
    t_stat = mean_d / se_d if se_d > 0 else 0.0
    p_val = float(2 * (1 - stats.t.cdf(abs(t_stat), df=df)))

    # Paired Student-t Elo CI
    t_crit = stats.t.ppf(0.975, df=df)
    p_hat = (mean_d + 2.0) / 4.0
    p_low = (mean_d - t_crit * se_d + 2.0) / 4.0
    p_high = (mean_d + t_crit * se_d + 2.0) / 4.0

    net_elo = -400.0 * math.log10(1.0 / p_hat - 1.0)
    elo_ci_low = -400.0 * math.log10(1.0 / max(0.001, min(0.999, p_low)) - 1.0)
    elo_ci_high = -400.0 * math.log10(1.0 / max(0.001, min(0.999, p_high)) - 1.0)

    all_times = [t for p in completed_pairs for g in [p["game1"], p["game2"]] for t in (g["cand_times"] + g["base_times"])]
    overshoots = sum(1 for t in all_times if t > 0.250)
    peak_lat = float(np.max(all_times)) * 1000.0 if all_times else 0.0

    print("\n" + "=" * 80)
    print(f"MATCHUP RESULT: {cand_cfg['name']} vs {base_cfg['name']}")
    print(f"Score: {cand_pts:.1f} - {base_pts:.1f} ({(cand_pts/total_games)*100.0:.2f}%) | Record: +{cand_wins} ={draws} -{base_wins}")
    print(f"Net Elo: {net_elo:+.1f} [95% Paired-t CI: {elo_ci_low:+.1f}, {elo_ci_high:+.1f}]")
    print(f"Paired t({df}) = {t_stat:.2f} (p = {p_val:.4e})")
    print(f"Timing: {overshoots}/{len(all_times)} moves > 250ms (Peak: {peak_lat:.1f} ms)")
    print(f"Elapsed: {elapsed:.1f} s")
    print("=" * 80 + "\n")

    return {
        "candidate": cand_id,
        "baseline": base_id,
        "candidate_config": cand_cfg,
        "baseline_config": base_cfg,
        "pairs": len(completed_pairs),
        "total_games": total_games,
        "candidate_points": cand_pts,
        "baseline_points": base_pts,
        "score_pct": (cand_pts / total_games) * 100.0,
        "record": {
            "cand_wins": cand_wins,
            "draws": draws,
            "base_wins": base_wins,
        },
        "paired_statistics": {
            "mean_diff": mean_d,
            "std_diff": std_d,
            "se_diff": se_d,
            "t_statistic": t_stat,
            "df": df,
            "p_value": p_val,
        },
        "elo": {
            "net_elo": net_elo,
            "ci_95_low_paired_t": elo_ci_low,
            "ci_95_high_paired_t": elo_ci_high,
        },
        "timing": {
            "total_moves": len(all_times),
            "overshoots_250": overshoots,
            "compliance_rate_pct": ((len(all_times) - overshoots) / max(1, len(all_times))) * 100.0,
            "peak_latency_ms": peak_lat,
        },
        "pgn_file": pgn_path,
    }

def main():
    parser = argparse.ArgumentParser(description="Preregistered strength tournament runner")
    parser.add_argument("--matchup", type=str, default="all", choices=["ta_vs_egs", "ta_vs_d", "egs_vs_d", "all"])
    parser.add_argument("--pairs", type=int, default=50)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    matches = []
    if args.matchup in ["ta_vs_egs", "all"]:
        matches.append(("ta_v2", "egs_v2"))
    if args.matchup in ["ta_vs_d", "all"]:
        matches.append(("ta_v2", "d_baseline"))
    if args.matchup in ["egs_vs_d", "all"]:
        matches.append(("egs_v2", "d_baseline"))

    results = {}
    if os.path.exists(RESULTS_JSON):
        try:
            with open(RESULTS_JSON, "r", encoding="utf-8") as f:
                results = json.load(f)
        except Exception:
            pass

    for c, b in matches:
        key = f"{c}_vs_{b}"
        res = run_matchup(c, b, n_pairs=args.pairs, max_workers=args.workers)
        results[key] = res

        with open(RESULTS_JSON, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

    print(f"\nAll preregistered tournament results saved to: {RESULTS_JSON}\n")

if __name__ == "__main__":
    main()
