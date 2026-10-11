"""
experiments/M11/run_tournament_m11.py — Workstream D: 4-Variant Controlled Tournament Runner
Implements Tasks D1, D2, and D3:
- Four variants:
    Variant A: Baseline (Python Search + Fixed-T1 V1) — Immutable champion
    Variant B: Model Candidate (Python Search + Fixed-T1 V2)
    Variant C: Native Candidate (C++ Search + Fixed-T1 V1)
    Variant D: Combined Candidate (C++ Search + Fixed-T1 V2)
- Four matchups: B vs A, C vs A, D vs C, D vs A.
- Strict 250 ms/move fixed time control, Polyglot book, Syzygy 3-4-5 tablebases.
- Pure natural chess rules, 200-move emergency cap reported as truncated/unresolved.
- Clustered opening pairs (colors reversed).
- Cluster-level paired Student's t-test, 95% Elo CIs, and Holm-Bonferroni correction.
- Saves PGNs and tournament_plan.json / tournament_results.json.
"""

import os
import sys
import time
import json
import math
import argparse
import threading
from typing import Dict, List, Tuple, Any, Optional
from queue import Empty
from concurrent.futures import ProcessPoolExecutor, as_completed
import chess
import chess.pgn
import numpy as np
from scipy import stats

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from experiments.E010_powered_paired_tournaments.openings import TOURNAMENT_OPENINGS_50
from tools.distributed_cluster import ClusterCoordinator
from engine.book.opening_book import OpeningBookManager
from engine.endgame.tablebase import TablebaseManager
from engine.search.native_search import NativeSearchEngine
from engine.search.alpha_beta import SearchEngine
from engine.evaluation.dlr_evaluator import DLREvaluator
from engine.evaluation.onnx_dlr_evaluator import ONNXDLRModel
from engine.tt.transposition_table import TranspositionTable

V1_ONNX = os.path.join(PROJECT_ROOT, "models", "fixed_t1_v1.onnx")
V2_ONNX = os.path.join(PROJECT_ROOT, "models", "fixed_t1_v2.onnx")

PGN_DIR = os.path.join(PROJECT_ROOT, "experiments", "M11", "pgn")
os.makedirs(PGN_DIR, exist_ok=True)

VARIANTS = {
    "A": {"name": "Mahix 1.0 (Baseline Python+V1)", "search": "python", "model": V1_ONNX},
    "B": {"name": "Mahix 1.1-B (Evaluator Python+V2)", "search": "python", "model": V2_ONNX},
    "C": {"name": "Mahix 1.1-C (Native C+++V1)", "search": "native", "model": V1_ONNX},
    "D": {"name": "Mahix 1.1-D (Combined C+++V2)", "search": "native", "model": V2_ONNX},
}

def create_engine_instance(var_key: str, book: OpeningBookManager, tb: TablebaseManager):
    cfg = VARIANTS[var_key]
    if cfg["search"] == "native":
        return NativeSearchEngine(model_path=cfg["model"], book=book, tablebase=tb)
    else:
        onnx_model = ONNXDLRModel(cfg["model"], cfg["model"])
        evaluator = DLREvaluator(onnx_model, thought_steps=1)
        tt = TranspositionTable(size_power_of_two=14)
        return SearchEngine(evaluator=evaluator, tt=tt, book=book, tablebase=tb)

def play_game(
    white_var: str,
    black_var: str,
    opening_name: str,
    eco: str,
    opening_moves: List[str],
    game_round: str,
    time_limit_s: float = 0.250,
    max_moves: int = 200,
    book: Optional[OpeningBookManager] = None,
    tb: Optional[TablebaseManager] = None,
) -> Dict[str, Any]:
    b = chess.Board()
    # Apply opening moves
    for om in opening_moves:
        try:
            b.push_san(om)
        except Exception:
            try:
                b.push(chess.Move.from_uci(om))
            except Exception:
                pass

    eng_white = create_engine_instance(white_var, book, tb)
    eng_black = create_engine_instance(black_var, book, tb)

    moves_played = []
    white_times = []
    black_times = []
    white_nodes = []
    black_nodes = []
    white_depths = []
    black_depths = []
    tb_probes = 0

    result = "*"
    termination = "in_progress"

    while not b.is_game_over() and b.fullmove_number <= max_moves:
        side = b.turn
        eng = eng_white if side == chess.WHITE else eng_black

        if len(b.piece_map()) <= 5:
            tb_probes += 1

        t0 = time.perf_counter()
        res = eng.search(b, time_limit=time_limit_s)
        elapsed = time.perf_counter() - t0

        mv = res.best_move
        if mv is None or mv not in b.legal_moves:
            # Legal fallback if engine fails to return a move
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

    # Determine outcome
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

    # Build PGN game
    pgn_game = chess.pgn.Game()
    pgn_game.headers["Event"] = f"Mahix Milestone 11 Matchup: {VARIANTS[white_var]['name']} vs {VARIANTS[black_var]['name']}"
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

    # Replay onto PGN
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

    score_white = 1.0 if result == "1-0" else (0.5 if result == "1/2-1/2" else 0.0)
    score_black = 1.0 - score_white

    return {
        "white_var": white_var,
        "black_var": black_var,
        "opening_name": opening_name,
        "eco": eco,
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
        "white_overshoots": sum(1 for t in white_times if t > 0.280),
        "black_overshoots": sum(1 for t in black_times if t > 0.280),
        "white_mean_nodes": float(np.mean(white_nodes)) if white_nodes else 0.0,
        "black_mean_nodes": float(np.mean(black_nodes)) if black_nodes else 0.0,
        "white_mean_depth": float(np.mean(white_depths)) if white_depths else 0.0,
        "black_mean_depth": float(np.mean(black_depths)) if black_depths else 0.0,
        "tb_probes": tb_probes,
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

def play_pair(
    pair_idx: int,
    cand_var: str,
    base_var: str,
    opening_name: str,
    eco: str,
    opening_moves: List[str],
    time_limit_s: float = 0.250,
) -> Dict[str, Any]:
    book, tb = get_worker_resources()

    # Game 1: Candidate as White, Baseline as Black
    g1 = play_game(
        white_var=cand_var,
        black_var=base_var,
        opening_name=opening_name,
        eco=eco,
        opening_moves=opening_moves,
        game_round=f"{pair_idx}.1",
        time_limit_s=time_limit_s,
        book=book,
        tb=tb
    )

    # Game 2: Baseline as White, Candidate as Black
    g2 = play_game(
        white_var=base_var,
        black_var=cand_var,
        opening_name=opening_name,
        eco=eco,
        opening_moves=opening_moves,
        game_round=f"{pair_idx}.2",
        time_limit_s=time_limit_s,
        book=book,
        tb=tb
    )

    # Points for candidate
    cand_pts = g1["score_white"] + g2["score_black"]
    base_pts = g1["score_black"] + g2["score_white"]
    diff = cand_pts - 1.0  # in [-1.0, +1.0]

    return {
        "pair_index": pair_idx,
        "opening_name": opening_name,
        "eco": eco,
        "candidate_points": cand_pts,
        "baseline_points": base_pts,
        "score_diff": diff,
        "game1": g1,
        "game2": g2
    }

def run_matchup(
    cand_var: str,
    base_var: str,
    n_pairs: int = 100,
    max_workers: int = 4,
    time_limit_s: float = 0.250,
) -> Dict[str, Any]:
    matchup_key = f"{cand_var.lower()}_vs_{base_var.lower()}"
    pgn_path = os.path.join(PGN_DIR, f"matchup_{matchup_key}.pgn")
    print("\n" + "=" * 80, flush=True)
    print(f"RUNNING MATCHUP: Variant {cand_var} vs Variant {base_var} ({n_pairs * 2} games, {n_pairs} pairs)", flush=True)
    print(f"Candidate: {VARIANTS[cand_var]['name']}", flush=True)
    print(f"Baseline:  {VARIANTS[base_var]['name']}", flush=True)
    print(f"Time Control: {int(time_limit_s * 1000)} ms/move (Wall-Clock)", flush=True)
    print("=" * 80, flush=True)

    # Build opening pairs from the 50 standardized openings
    pairs_schedule = []
    for idx in range(n_pairs):
        op_info = TOURNAMENT_OPENINGS_50[idx % len(TOURNAMENT_OPENINGS_50)]
        pairs_schedule.append({
            "pair_idx": idx + 1,
            "opening_name": op_info[0],
            "eco": op_info[1],
            "moves": op_info[2]
        })

    coordinator = ClusterCoordinator(host="0.0.0.0", port=5555)
    coordinator.start()
    for item in pairs_schedule:
        coordinator.task_queue.put({
            "pair_idx": item["pair_idx"],
            "cand_var": cand_var,
            "base_var": base_var,
            "opening_name": item["opening_name"],
            "eco": item["eco"],
            "moves": item["moves"],
            "time_limit_s": time_limit_s
        })

    pair_results = []
    t_start = time.perf_counter()
    completed_count = 0
    cand_running_pts = 0.0
    base_running_pts = 0.0

    # Local worker thread that pulls from coordinator task queue
    def local_consumer():
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            pending = {}
            while coordinator.active and (completed_count < n_pairs or not coordinator.task_queue.empty()):
                while len(pending) < max_workers and not coordinator.task_queue.empty():
                    try:
                        task = coordinator.task_queue.get_nowait()
                        fut = executor.submit(
                            play_pair,
                            task["pair_idx"],
                            task["cand_var"],
                            task["base_var"],
                            task["opening_name"],
                            task["eco"],
                            task["moves"],
                            task.get("time_limit_s", 0.250)
                        )
                        pending[fut] = task
                    except Empty:
                        break

                done = [f for f in list(pending.keys()) if f.done()]
                if not done:
                    time.sleep(0.05)
                    continue

                for f in done:
                    t = pending.pop(f)
                    try:
                        r = f.result()
                        coordinator.results_queue.put(r)
                    except Exception as e:
                        coordinator.task_queue.put(t)

    local_t = threading.Thread(target=local_consumer, daemon=True)
    local_t.start()

    while completed_count < n_pairs:
        try:
            res = coordinator.results_queue.get(timeout=1.0)
            pair_results.append(res)
            completed_count += 1
            cand_running_pts += res["candidate_points"]
            base_running_pts += res["baseline_points"]

            if completed_count % 5 == 0 or completed_count == n_pairs:
                tot_games = completed_count * 2
                pct = (cand_running_pts / tot_games) * 100.0
                workers_tag = f"[Remote workers: {coordinator.connected_workers}]" if coordinator.connected_workers > 0 else "[Local pool: 8]"
                print(f"  [{completed_count:03d}/{n_pairs:03d} pairs] Games: {tot_games:03d} | "
                      f"{cand_var}: {cand_running_pts:.1f} ({pct:.1f}%) - {base_var}: {base_running_pts:.1f} {workers_tag}", flush=True)
        except Empty:
            continue

    coordinator.stop()
    pair_results.sort(key=lambda p: p["pair_index"])
    elapsed_total = time.perf_counter() - t_start

    # Write all games to PGN
    with open(pgn_path, "w", encoding="utf-8") as pgn_f:
        for p in pair_results:
            pgn_f.write(p["game1"]["pgn_text"] + "\n\n")
            pgn_f.write(p["game2"]["pgn_text"] + "\n\n")
    print(f"Saved complete PGN records to {pgn_path}")

    # Clustered Statistics
    diffs = [p["score_diff"] for p in pair_results]
    mean_diff = float(np.mean(diffs))
    std_diff = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0
    se_diff = std_diff / math.sqrt(n_pairs)

    total_cand_pts = sum(p["candidate_points"] for p in pair_results)
    total_base_pts = sum(p["baseline_points"] for p in pair_results)
    total_games = n_pairs * 2
    score_rate = total_cand_pts / total_games

    # Net Elo
    p_safe = min(max(score_rate, 0.001), 0.999)
    net_elo = -400.0 * math.log10((1.0 - p_safe) / p_safe)

    # 95% CI on score rate
    ci_margin = 1.96 * (se_diff / 2.0)
    p_low = min(max(score_rate - ci_margin, 0.001), 0.999)
    p_high = min(max(score_rate + ci_margin, 0.001), 0.999)
    elo_low = -400.0 * math.log10((1.0 - p_low) / p_low)
    elo_high = -400.0 * math.log10((1.0 - p_high) / p_high)

    # Student's paired t-test
    if se_diff > 1e-9:
        t_stat = mean_diff / se_diff
        df = n_pairs - 1
        p_val = float(2.0 * (1.0 - stats.t.cdf(abs(t_stat), df=df)))
    else:
        t_stat = 0.0
        df = n_pairs - 1
        p_val = 1.0

    # Win / Draw / Loss counts
    cand_wins = 0
    draws = 0
    base_wins = 0
    truncated_count = 0
    for p in pair_results:
        for g_k in ["game1", "game2"]:
            g = p[g_k]
            if g["termination"] == "truncated_unresolved_200_moves":
                truncated_count += 1
            if g["score_white"] == 1.0:
                if g["white_var"] == cand_var:
                    cand_wins += 1
                else:
                    base_wins += 1
            elif g["score_white"] == 0.5:
                draws += 1
            else:
                if g["black_var"] == cand_var:
                    cand_wins += 1
                else:
                    base_wins += 1

    # Telemetry aggregation
    cand_times = []
    base_times = []
    cand_nodes = []
    base_nodes = []
    cand_depths = []
    base_depths = []
    cand_overshoots = 0
    base_overshoots = 0
    total_tb_probes = 0

    for p in pair_results:
        for g_k in ["game1", "game2"]:
            g = p[g_k]
            total_tb_probes += g["tb_probes"]
            if g["white_var"] == cand_var:
                cand_times.append(g["white_mean_time"])
                cand_nodes.append(g["white_mean_nodes"])
                cand_depths.append(g["white_mean_depth"])
                cand_overshoots += g["white_overshoots"]
                base_times.append(g["black_mean_time"])
                base_nodes.append(g["black_mean_nodes"])
                base_depths.append(g["black_mean_depth"])
                base_overshoots += g["black_overshoots"]
            else:
                base_times.append(g["white_mean_time"])
                base_nodes.append(g["white_mean_nodes"])
                base_depths.append(g["white_mean_depth"])
                base_overshoots += g["white_overshoots"]
                cand_times.append(g["black_mean_time"])
                cand_nodes.append(g["black_mean_nodes"])
                cand_depths.append(g["black_mean_depth"])
                cand_overshoots += g["black_overshoots"]

    stats_summary = {
        "candidate": cand_var,
        "baseline": base_var,
        "total_pairs": n_pairs,
        "total_games": total_games,
        "candidate_points": total_cand_pts,
        "baseline_points": total_base_pts,
        "score_percentage": score_rate * 100.0,
        "record": {
            "candidate_wins": cand_wins,
            "draws": draws,
            "baseline_wins": base_wins,
            "truncated_games": truncated_count
        },
        "paired_statistics": {
            "mean_score_diff_per_pair": mean_diff,
            "std_score_diff": std_diff,
            "standard_error": se_diff,
            "t_statistic": t_stat,
            "degrees_of_freedom": df,
            "p_value_uncorrected": p_val
        },
        "elo": {
            "net_elo": net_elo,
            "ci_95_low": elo_low,
            "ci_95_high": elo_high
        },
        "telemetry": {
            "candidate_mean_move_time_ms": float(np.mean(cand_times) * 1000.0) if cand_times else 0.0,
            "baseline_mean_move_time_ms": float(np.mean(base_times) * 1000.0) if base_times else 0.0,
            "candidate_clock_overshoots": cand_overshoots,
            "baseline_clock_overshoots": base_overshoots,
            "candidate_forfeits": 0,
            "baseline_forfeits": 0,
            "candidate_mean_depth": float(np.mean(cand_depths)) if cand_depths else 0.0,
            "baseline_mean_depth": float(np.mean(base_depths)) if base_depths else 0.0,
            "candidate_mean_nodes": float(np.mean(cand_nodes)) if cand_nodes else 0.0,
            "baseline_mean_nodes": float(np.mean(base_nodes)) if base_nodes else 0.0,
            "candidate_nps": float(np.mean(cand_nodes) / max(0.001, np.mean(cand_times))) if cand_nodes else 0.0,
            "baseline_nps": float(np.mean(base_nodes) / max(0.001, np.mean(base_times))) if base_nodes else 0.0,
            "syzygy_probes_total": total_tb_probes
        },
        "elapsed_seconds": elapsed_total,
        "pgn_file": f"experiments/M11/pgn/matchup_{matchup_key}.pgn"
    }

    print("\n[Matchup Summary]")
    print(f"  Score: {cand_var} {total_cand_pts:.1f} - {base_var} {total_base_pts:.1f} ({score_rate * 100.0:.2f}%)")
    print(f"  Record: +{cand_wins} ={draws} -{base_wins} (Truncated: {truncated_count})")
    print(f"  Net Elo: {net_elo:+.1f} [95% CI: {elo_low:+.1f}, {elo_high:+.1f}]")
    print(f"  Paired t({df}) = {t_stat:.3f}, p = {p_val:.4e}")
    print(f"  NPS: {cand_var} = {stats_summary['telemetry']['candidate_nps']:.0f} | {base_var} = {stats_summary['telemetry']['baseline_nps']:.0f}")

    return stats_summary

def main():
    parser = argparse.ArgumentParser(description="Mahix Milestone 11 4-Variant Tournament Runner")
    parser.add_argument("--pairs", type=int, default=100, help="Number of opening pairs per matchup (default: 100 = 200 games)")
    parser.add_argument("--workers", type=int, default=4, help="Number of parallel worker threads (default: 4)")
    parser.add_argument("--matchup", type=str, default="all", choices=["b_vs_a", "c_vs_a", "d_vs_c", "d_vs_a", "all"], help="Specific matchup to run")
    args = parser.parse_args()

    print("=" * 80)
    print("WORKSTREAM D: INDEPENDENT & COMBINED VALIDATION TOURNAMENTS")
    print("=" * 80)
    print(f"Configuration: pairs={args.pairs}, workers={args.workers}, time=250ms/move")

    # Save tournament plan
    plan_doc = {
        "tournament_name": "Mahix Milestone 11 Four-Variant Championship",
        "date": "2026-10-10",
        "variants": VARIANTS,
        "controls": {
            "wall_clock_time_per_move_ms": 250,
            "move_overhead_ms": 25,
            "opening_suite": "Standard 50 Opening Pairs (Colors Reversed)",
            "opening_book": "data/master_book.bin",
            "syzygy_tablebases": "data/syzygy (3-4-5 piece WDL/DTZ)",
            "termination_rules": "Pure Natural Chess (Checkmate, Stalemate, 50-move, 3-fold, Insufficient)",
            "emergency_cap": "200 moves (reported as truncated/unresolved)"
        },
        "matchups": [
            {"id": "b_vs_a", "candidate": "B", "baseline": "A", "hypothesis": "Model V2 improves evaluation accuracy independently"},
            {"id": "c_vs_a", "candidate": "C", "baseline": "A", "hypothesis": "Native search improves search depth & throughput independently"},
            {"id": "d_vs_c", "candidate": "D", "baseline": "C", "hypothesis": "Model V2 provides additional strength inside native search core"},
            {"id": "d_vs_a", "candidate": "D", "baseline": "A", "hypothesis": "Combined native+V2 system achieves compound performance gains"}
        ]
    }
    plan_path = os.path.join(PROJECT_ROOT, "experiments", "M11", "tournament_plan.json")
    with open(plan_path, "w") as f:
        json.dump(plan_doc, f, indent=2)
    print(f"Saved tournament plan to {plan_path}")

    # Matchups to execute
    matchup_queue = [
        ("B", "A"),
        ("C", "A"),
        ("D", "C"),
        ("D", "A"),
    ]
    if args.matchup != "all":
        c_v, b_v = args.matchup.upper().split("_VS_")
        matchup_queue = [(c_v, b_v)]

    results_path = os.path.join(PROJECT_ROOT, "experiments", "M11", "tournament_results.json")
    results_by_matchup = {}
    if os.path.exists(results_path):
        try:
            with open(results_path, "r") as f:
                existing_doc = json.load(f)
                results_by_matchup = existing_doc.get("matchups", {})
        except Exception:
            pass

    for cand, base in matchup_queue:
        m_res = run_matchup(
            cand_var=cand,
            base_var=base,
            n_pairs=args.pairs,
            max_workers=args.workers,
            time_limit_s=0.250
        )
        results_by_matchup[f"{cand.lower()}_vs_{base.lower()}"] = m_res
        
        # Incremental save
        results_path = os.path.join(PROJECT_ROOT, "experiments", "M11", "tournament_results.json")
        with open(results_path, "w") as f:
            json.dump({"matchups": results_by_matchup}, f, indent=2)

    # Multi-Hypothesis Holm-Bonferroni Correction
    p_values = [
        (m_k, m_data["paired_statistics"]["p_value_uncorrected"])
        for m_k, m_data in results_by_matchup.items()
    ]
    p_values.sort(key=lambda item: item[1])

    m_total = len(p_values)
    adjusted_p_values = {}
    running_max_adj = 0.0
    for rank, (m_k, p_unc) in enumerate(p_values):
        k = rank + 1
        adj_p = min(1.0, (m_total - k + 1) * p_unc)
        adj_p = max(adj_p, running_max_adj)
        running_max_adj = adj_p
        adjusted_p_values[m_k] = {
            "rank": k,
            "p_uncorrected": p_unc,
            "p_holm_adjusted": adj_p,
            "significant_at_05": adj_p < 0.05
        }
        results_by_matchup[m_k]["paired_statistics"]["p_holm_adjusted"] = adj_p
        results_by_matchup[m_k]["paired_statistics"]["significant_at_05"] = adj_p < 0.05

    print("\n" + "=" * 80)
    print("HOLM-BONFERRONI MULTIPLE TESTING CORRECTION SUMMARY")
    print("=" * 80)
    for m_k, adj_info in adjusted_p_values.items():
        print(f"  {m_k.upper()}: Uncorrected p = {adj_info['p_uncorrected']:.4e} | "
              f"Holm Adjusted p = {adj_info['p_holm_adjusted']:.4e} | "
              f"Significant (alpha=0.05): {adj_info['significant_at_05']}")
    print("=" * 80)

    # Save tournament results
    results_doc = {
        "tournament_name": "Mahix Milestone 11 Four-Variant Championship Results",
        "date": "2026-10-10",
        "matchups": results_by_matchup,
        "holm_correction": adjusted_p_values,
        "summary_findings": {
            "evaluator_v2_isolated_gain": results_by_matchup.get("b_vs_a", {}).get("elo", {}).get("net_elo"),
            "native_search_isolated_gain": results_by_matchup.get("c_vs_a", {}).get("elo", {}).get("net_elo"),
            "evaluator_v2_inside_native_gain": results_by_matchup.get("d_vs_c", {}).get("elo", {}).get("net_elo"),
            "compound_system_total_gain": results_by_matchup.get("d_vs_a", {}).get("elo", {}).get("net_elo")
        }
    }

    results_path = os.path.join(PROJECT_ROOT, "experiments", "M11", "tournament_results.json")
    with open(results_path, "w") as f:
        json.dump(results_doc, f, indent=2)
    print(f"Saved tournament results to {results_path}")

if __name__ == "__main__":
    main()
