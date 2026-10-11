"""
experiments/E017_egs_ta_native_revival/run_stockfish_ladder.py
External Calibration Benchmark for Mahix against Stockfish Opponent Ladder.

Evaluates:
- Mahix-TA-V2 (Native Tactical-Adaptive + Model V2)
- Mahix-EGS-V2 (Native EGS + Model V2)
- Mahix 1.1-D (Native Fixed-T1 + Model V2, Baseline Control)

Against:
- Stockfish Skill Level 0 (Nominal ~900-1000 Elo)
- Stockfish UCI_Elo 1320 (Nominal 1320 Elo)

Under:
- Strict 250 ms/move fixed wall-clock budget
- Standardized opening pairs with colors reversed
- Move-level clock compliance telemetry
- Clustered paired statistics: Student's paired t-test, 95% Elo CI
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
import chess.engine
import chess.pgn
import numpy as np
from scipy import stats

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from experiments.E010_powered_paired_tournaments.openings import TOURNAMENT_OPENINGS_50
from engine.book.opening_book import OpeningBookManager
from engine.endgame.tablebase import TablebaseManager
from engine.search.native_search import NativeSearchEngine

STOCKFISH_EXE = os.path.join(
    PROJECT_ROOT, "tools", "stockfish", "stockfish-windows-x86-64-universal.exe"
)
V2_ONNX = os.path.join(PROJECT_ROOT, "models", "fixed_t1_v2.onnx")

PGN_DIR = os.path.join(PROJECT_ROOT, "experiments", "E017_egs_ta_native_revival", "pgn", "stockfish_ladder")
os.makedirs(PGN_DIR, exist_ok=True)

MAHIX_CONFIGS = {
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

OPPONENT_CONFIGS = {
    "SF_SKILL_0": {
        "name": "Stockfish-Skill-0",
        "options": {"Skill Level": 0, "Threads": 1, "Hash": 16},
        "nominal_elo": 950,
    },
    "SF_ELO_1320": {
        "name": "Stockfish-Elo-1320",
        "options": {"UCI_LimitStrength": True, "UCI_Elo": 1320, "Threads": 1, "Hash": 16},
        "nominal_elo": 1320,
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

def play_sf_game(
    mahix_key: str,
    mahix_is_white: bool,
    opp_key: str,
    opening_name: str,
    eco: str,
    opening_moves: List[str],
    round_label: str,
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

    mahix_cfg = MAHIX_CONFIGS[mahix_key]
    mahix_eng = NativeSearchEngine(
        model_path=mahix_cfg["model"],
        hash_size_mb=32,
        book=book,
        tablebase=tb,
        search_policy=mahix_cfg["policy"],
    )

    opp_cfg = OPPONENT_CONFIGS[opp_key]
    sf_eng = chess.engine.SimpleEngine.popen_uci(STOCKFISH_EXE)
    sf_eng.configure(opp_cfg["options"])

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
        termination = "truncated_150_moves"
    else:
        result = "1/2-1/2"
        termination = "adjudicated_draw"

    score_white = 1.0 if result == "1-0" else (0.5 if result == "1/2-1/2" else 0.0)
    score_black = 1.0 - score_white
    mahix_score = score_white if mahix_is_white else score_black
    sf_score = 1.0 - mahix_score

    white_name = mahix_cfg["name"] if mahix_is_white else opp_cfg["name"]
    black_name = opp_cfg["name"] if mahix_is_white else mahix_cfg["name"]

    pgn_game = chess.pgn.Game()
    pgn_game.headers["Event"] = f"Stockfish Benchmark: {mahix_cfg['name']} vs {opp_cfg['name']}"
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
    pgn_game.headers["MahixMeanTimeMs"] = f"{float(np.mean(mahix_times))*1000.0:.1f}" if mahix_times else "0.0"
    pgn_game.headers["MahixMaxTimeMs"] = f"{float(np.max(mahix_times))*1000.0:.1f}" if mahix_times else "0.0"
    pgn_game.headers["MahixOvershoots255"] = str(sum(1 for t in mahix_times if t > 0.255))
    pgn_game.headers["MahixOvershoots280"] = str(sum(1 for t in mahix_times if t > 0.280))
    pgn_game.headers["MahixMeanNodes"] = f"{float(np.mean(mahix_nodes)):.1f}" if mahix_nodes else "0.0"
    pgn_game.headers["MahixMeanDepth"] = f"{float(np.mean(mahix_depths)):.1f}" if mahix_depths else "0.0"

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
        "round": round_label,
        "mahix_is_white": mahix_is_white,
        "result": result,
        "termination": termination,
        "mahix_score": mahix_score,
        "sf_score": sf_score,
        "ply_count": len(moves_played),
        "mahix_mean_time": float(np.mean(mahix_times)) if mahix_times else 0.0,
        "mahix_max_time": float(np.max(mahix_times)) if mahix_times else 0.0,
        "mahix_overshoots_255": sum(1 for t in mahix_times if t > 0.255),
        "mahix_overshoots_280": sum(1 for t in mahix_times if t > 0.280),
        "mahix_mean_nodes": float(np.mean(mahix_nodes)) if mahix_nodes else 0.0,
        "mahix_mean_depth": float(np.mean(mahix_depths)) if mahix_depths else 0.0,
        "pgn_text": str(pgn_game),
    }

def play_sf_pair_worker(
    pair_idx: int,
    mahix_key: str,
    opp_key: str,
    opening_name: str,
    eco: str,
    opening_moves: List[str],
    time_limit_s: float = 0.250,
) -> Dict[str, Any]:
    # Game 1: Mahix White, Stockfish Black
    g1 = play_sf_game(
        mahix_key=mahix_key,
        mahix_is_white=True,
        opp_key=opp_key,
        opening_name=opening_name,
        eco=eco,
        opening_moves=opening_moves,
        round_label=f"{pair_idx}.1",
        time_limit_s=time_limit_s,
    )

    # Game 2: Stockfish White, Mahix Black
    g2 = play_sf_game(
        mahix_key=mahix_key,
        mahix_is_white=False,
        opp_key=opp_key,
        opening_name=opening_name,
        eco=eco,
        opening_moves=opening_moves,
        round_label=f"{pair_idx}.2",
        time_limit_s=time_limit_s,
    )

    mahix_pts = g1["mahix_score"] + g2["mahix_score"]
    sf_pts = g1["sf_score"] + g2["sf_score"]
    diff = (mahix_pts - sf_pts) / 2.0

    return {
        "pair_index": pair_idx,
        "opening_name": opening_name,
        "eco": eco,
        "mahix_points": mahix_pts,
        "sf_points": sf_pts,
        "score_diff": diff,
        "game1": g1,
        "game2": g2,
    }

def run_sf_benchmark(
    mahix_key: str,
    opp_key: str,
    n_pairs: int = 25,
    max_workers: int = 6,
    time_limit_s: float = 0.250,
) -> Dict[str, Any]:
    matchup_slug = f"{mahix_key.lower()}_vs_{opp_key.lower()}"
    pgn_path = os.path.join(PGN_DIR, f"sf_bench_{matchup_slug}.pgn")

    print("\n" + "=" * 80)
    print(f"STOCKFISH LADDER BENCHMARK: {MAHIX_CONFIGS[mahix_key]['name']} vs {OPPONENT_CONFIGS[opp_key]['name']}")
    print(f"Configuration: {n_pairs} Opening Pairs ({n_pairs * 2} Games, Colors Reversed)")
    print(f"Time Budget: {int(time_limit_s * 1000)} ms/move fixed")
    print(f"Workers: {max_workers}")
    print("=" * 80 + "\n")

    # Resumption support
    existing_pairs = set()
    if os.path.exists(pgn_path):
        try:
            with open(pgn_path, "r", encoding="utf-8") as f:
                while True:
                    g = chess.pgn.read_game(f)
                    if not g:
                        break
                    rnd = g.headers.get("Round", "")
                    if "." in rnd:
                        try:
                            pidx = int(rnd.split(".")[0])
                            existing_pairs.add(pidx)
                        except Exception:
                            pass
        except Exception:
            pass

    if existing_pairs:
        print(f"Resuming: {len(existing_pairs)} pairs already recorded in PGN.")

    tasks = []
    for idx in range(n_pairs):
        pair_num = idx + 1
        if pair_num in existing_pairs:
            continue
        op_info = TOURNAMENT_OPENINGS_50[idx % len(TOURNAMENT_OPENINGS_50)]
        tasks.append((pair_num, mahix_key, opp_key, op_info[0], op_info[1], op_info[2], time_limit_s))

    t_start = time.perf_counter()
    completed_pairs = []

    with open(pgn_path, "a", encoding="utf-8") as pgn_file:
        if tasks:
            with ProcessPoolExecutor(max_workers=max_workers) as executor:
                futures = {
                    executor.submit(play_sf_pair_worker, t[0], t[1], t[2], t[3], t[4], t[5], t[6]): t[0]
                    for t in tasks
                }
                done_count = len(existing_pairs)
                for fut in as_completed(futures):
                    res = fut.result()
                    completed_pairs.append(res)
                    done_count += 1
                    pgn_file.write(res["game1"]["pgn_text"] + "\n\n")
                    pgn_file.write(res["game2"]["pgn_text"] + "\n\n")
                    pgn_file.flush()
                    g1_res = res["game1"]["result"]
                    g2_res = res["game2"]["result"]
                    print(f"[{done_count:2d}/{n_pairs}] Pair #{res['pair_index']:02d} ({res['eco']} {res['opening_name'][:25]:25s}): G1={g1_res} G2={g2_res} (Mahix pts: {res['mahix_points']:.1f}/2.0)")

    elapsed = time.perf_counter() - t_start

    # Read all games from PGN to compute accurate statistics
    pair_map: Dict[int, List[Any]] = {}
    with open(pgn_path, "r", encoding="utf-8") as f:
        while True:
            g = chess.pgn.read_game(f)
            if not g:
                break
            rnd = g.headers.get("Round", "")
            if "." in rnd:
                try:
                    pidx = int(rnd.split(".")[0])
                    pair_map.setdefault(pidx, []).append(g)
                except Exception:
                    pass

    mahix_total = 0.0
    sf_total = 0.0
    mahix_wins = 0
    sf_wins = 0
    draws = 0
    pair_diffs = []

    m_times = []
    m_max_times = []
    m_nodes = []
    m_depths = []
    m_overshoots_255 = 0
    m_overshoots_280 = 0

    for pidx, games in sorted(pair_map.items()):
        p_m_pts = 0.0
        p_s_pts = 0.0
        for g in games:
            res = g.headers.get("Result", "*")
            white = g.headers.get("White", "")
            mahix_is_white = MAHIX_CONFIGS[mahix_key]["name"] in white

            if "MahixMeanTimeMs" in g.headers:
                m_times.append(float(g.headers["MahixMeanTimeMs"]))
                m_max_times.append(float(g.headers["MahixMaxTimeMs"]))
                m_nodes.append(float(g.headers["MahixMeanNodes"]))
                m_depths.append(float(g.headers["MahixMeanDepth"]))
                m_overshoots_255 += int(g.headers.get("MahixOvershoots255", 0))
                m_overshoots_280 += int(g.headers.get("MahixOvershoots280", 0))

            if res == "1-0":
                if mahix_is_white:
                    p_m_pts += 1.0
                    mahix_wins += 1
                else:
                    p_s_pts += 1.0
                    sf_wins += 1
            elif res == "0-1":
                if mahix_is_white:
                    p_s_pts += 1.0
                    sf_wins += 1
                else:
                    p_m_pts += 1.0
                    mahix_wins += 1
            else:
                p_m_pts += 0.5
                p_s_pts += 0.5
                draws += 1

        mahix_total += p_m_pts
        sf_total += p_s_pts
        diff = (p_m_pts - p_s_pts) / 2.0
        pair_diffs.append(diff)

    mean_diff = float(np.mean(pair_diffs)) if pair_diffs else 0.0
    std_diff = float(np.std(pair_diffs, ddof=1)) if len(pair_diffs) > 1 else 0.0
    se_diff = std_diff / math.sqrt(len(pair_diffs)) if len(pair_diffs) > 1 else 0.0
    t_stat = mean_diff / se_diff if se_diff > 0 else 0.0
    p_val = float(2 * (1 - stats.t.cdf(abs(t_stat), df=len(pair_diffs) - 1))) if len(pair_diffs) > 1 else 1.0

    total_games = len(pair_diffs) * 2
    score_pct = (mahix_total / total_games) * 100.0 if total_games > 0 else 0.0

    p_cand = max(0.001, min(0.999, mahix_total / total_games))
    net_elo = -400.0 * math.log10(1.0 / p_cand - 1.0)
    se_p = math.sqrt(p_cand * (1.0 - p_cand) / total_games)
    ci_low_p = max(0.001, p_cand - 1.96 * se_p)
    ci_high_p = min(0.999, p_cand + 1.96 * se_p)
    ci_low_elo = -400.0 * math.log10(1.0 / ci_low_p - 1.0)
    ci_high_elo = -400.0 * math.log10(1.0 / ci_high_p - 1.0)

    nominal_opp_elo = OPPONENT_CONFIGS[opp_key]["nominal_elo"]
    calibrated_mahix_elo = nominal_opp_elo + net_elo
    calibrated_ci_low = nominal_opp_elo + ci_low_elo
    calibrated_ci_high = nominal_opp_elo + ci_high_elo

    m_mean_t = float(np.mean(m_times)) if m_times else 0.0
    m_peak_t = float(np.max(m_max_times)) if m_max_times else 0.0
    m_mean_n = float(np.mean(m_nodes)) if m_nodes else 0.0
    m_mean_d = float(np.mean(m_depths)) if m_depths else 0.0

    print("\n" + "=" * 80)
    print(f"BENCHMARK SUMMARY: {mahix_key} vs {opp_key}")
    print(f"Total Games: {total_games} | Score: {mahix_total:.1f} - {sf_total:.1f} ({score_pct:.2f}%)")
    print(f"Record: +{mahix_wins} ={draws} -{sf_wins}")
    print(f"Net Elo vs Opponent: {net_elo:+.1f} [95% CI: {ci_low_elo:+.1f}, {ci_high_elo:+.1f}]")
    print(f"Estimated Calibrated Elo: {calibrated_mahix_elo:.1f} [95% CI: {calibrated_ci_low:.1f}, {calibrated_ci_high:.1f}]")
    print(f"Paired t({len(pair_diffs)-1}) = {t_stat:.2f} (p = {p_val:.4e})")
    print(f"Mahix Move Time: mean {m_mean_t:.1f} ms (max {m_peak_t:.1f} ms, overshoots >255ms: {m_overshoots_255}, >280ms: {m_overshoots_280})")
    print(f"Mahix Throughput: mean {m_mean_n:.0f} nodes/move (depth {m_mean_d:.1f})")
    print(f"Elapsed Time: {elapsed:.1f} s")
    print("=" * 80 + "\n")

    return {
        "mahix": mahix_key,
        "opponent": opp_key,
        "opponent_nominal_elo": nominal_opp_elo,
        "total_pairs": len(pair_map),
        "total_games": total_games,
        "mahix_points": mahix_total,
        "sf_points": sf_total,
        "score_percentage": score_pct,
        "record": {
            "wins": mahix_wins,
            "draws": draws,
            "losses": sf_wins,
        },
        "paired_statistics": {
            "mean_score_diff": mean_diff,
            "std_score_diff": std_diff,
            "standard_error": se_diff,
            "t_statistic": t_stat,
            "degrees_of_freedom": len(pair_diffs) - 1,
            "p_value": p_val,
        },
        "elo": {
            "net_elo_vs_opponent": net_elo,
            "ci_95_low": ci_low_elo,
            "ci_95_high": ci_high_elo,
            "calibrated_elo": calibrated_mahix_elo,
            "calibrated_ci_low": calibrated_ci_low,
            "calibrated_ci_high": calibrated_ci_high,
        },
        "timing_and_search": {
            "mean_time_ms": m_mean_t,
            "max_time_ms": m_peak_t,
            "overshoots_gt_255ms": m_overshoots_255,
            "overshoots_gt_280ms": m_overshoots_280,
            "mean_nodes": m_mean_n,
            "mean_depth": m_mean_d,
        },
        "elapsed_seconds": elapsed,
        "pgn_file": pgn_path,
    }

def main():
    parser = argparse.ArgumentParser(description="Stockfish Ladder Benchmark Runner")
    parser.add_argument("--mahix", type=str, default="TA_V2", choices=list(MAHIX_CONFIGS.keys()))
    parser.add_argument("--opponent", type=str, default="SF_SKILL_0", choices=list(OPPONENT_CONFIGS.keys()))
    parser.add_argument("--pairs", type=int, default=25, help="Number of opening pairs (default: 25 = 50 games)")
    parser.add_argument("--workers", type=int, default=6, help="Process pool workers (default: 6)")
    parser.add_argument("--time_limit", type=float, default=0.250, help="Time limit per move in seconds")
    args = parser.parse_args()

    results_file = os.path.join(PROJECT_ROOT, "experiments", "E017_egs_ta_native_revival", "stockfish_ladder_results.json")
    results_doc = {}
    if os.path.exists(results_file):
        try:
            with open(results_file, "r") as f:
                results_doc = json.load(f)
        except Exception:
            pass

    key = f"{args.mahix.lower()}_vs_{args.opponent.lower()}"
    res = run_sf_benchmark(
        mahix_key=args.mahix,
        opp_key=args.opponent,
        n_pairs=args.pairs,
        max_workers=args.workers,
        time_limit_s=args.time_limit,
    )

    results_doc.setdefault("benchmarks", {})[key] = res
    with open(results_file, "w") as f:
        json.dump(results_doc, f, indent=2)

    print(f"Updated results in: {results_file}")

if __name__ == "__main__":
    main()
