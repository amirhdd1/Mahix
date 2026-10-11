"""
experiments/E017_egs_ta_native_revival/run_revival_tournament.py
Revival Tournament Runner for Native EGS, Tactical-Adaptive, and Fixed-T1.

Evaluates challengers against Variant D (Champion) under:
- Strict 250 ms/move fixed wall-clock budget
- Pure Natural FIDE Chess rules (checkmate, stalemate, 50-move, 3-fold repetition, insufficient material)
- Standardized opening pairs (colors reversed)
- Clustered paired statistics: Student's paired t-test, 95% Elo CI, Holm-Bonferroni correction
- Dual-node cluster acceleration (Coordinator on 5555 + local workers + remote worker on 192.168.50.2)
"""

import os
import sys
import time
import math
import json
import socket
import argparse
import threading
from typing import Dict, List, Any, Optional, Tuple
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from scipy import stats
import chess
import chess.pgn

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from engine.search.native_search import NativeSearchEngine
from engine.book.opening_book import OpeningBookManager
from engine.endgame.tablebase import TablebaseManager
from queue import Empty
from tools.distributed_cluster import ClusterCoordinator
from experiments.E010_powered_paired_tournaments.openings import TOURNAMENT_OPENINGS_50

V1_ONNX = os.path.join(PROJECT_ROOT, "models", "fixed_t1_v1.onnx")
V2_ONNX = os.path.join(PROJECT_ROOT, "models", "fixed_t1_v2.onnx")
T4_V1_ONNX = os.path.join(PROJECT_ROOT, "models", "fixed_t4_v1.onnx")
T4_V2_ONNX = os.path.join(PROJECT_ROOT, "models", "fixed_t4_v2.onnx")

PGN_DIR = os.path.join(PROJECT_ROOT, "experiments", "E017_egs_ta_native_revival", "pgn")
os.makedirs(PGN_DIR, exist_ok=True)

VARIANTS = {
    "D": {
        "name": "Mahix 1.1-D (Native C++ Fixed-T1 + Model V2)",
        "model": V2_ONNX,
        "policy": "fixed_t1",
    },
    "C": {
        "name": "Mahix 1.1-C (Native C++ Fixed-T1 + Model V1)",
        "model": V1_ONNX,
        "policy": "fixed_t1",
    },
    "FIXED_T4_V2": {
        "name": "Mahix-Fixed-T4-V2 (Native C++ Fixed-T4 + Model V2)",
        "model": T4_V2_ONNX,
        "policy": "fixed_t1",
    },
    "FIXED_T4_V1": {
        "name": "Mahix-Fixed-T4-V1 (Native C++ Fixed-T4 + Model V1)",
        "model": T4_V1_ONNX,
        "policy": "fixed_t1",
    },
    "EGS_V2": {
        "name": "Mahix-EGS-V2 (Native C++ EGS + Model V2)",
        "model": V2_ONNX,
        "policy": "egs",
    },
    "TA_V2": {
        "name": "Mahix-TA-V2 (Native C++ Tactical-Adaptive + Model V2)",
        "model": V2_ONNX,
        "policy": "tactical_adaptive",
    },
    "EGS_V1": {
        "name": "Mahix-EGS-V1 (Native C++ EGS + Model V1)",
        "model": V1_ONNX,
        "policy": "egs",
    },
    "TA_V1": {
        "name": "Mahix-TA-V1 (Native C++ Tactical-Adaptive + Model V1)",
        "model": V1_ONNX,
        "policy": "tactical_adaptive",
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


def create_engine(var_key: str, book: OpeningBookManager, tb: TablebaseManager) -> NativeSearchEngine:
    cfg = VARIANTS[var_key]
    return NativeSearchEngine(
        model_path=cfg["model"],
        hash_size_mb=64,
        book=book,
        tablebase=tb,
        search_policy=cfg["policy"],
    )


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

    # Apply opening suite moves
    for om in opening_moves:
        try:
            b.push_san(om)
        except Exception:
            try:
                b.push(chess.Move.from_uci(om))
            except Exception:
                pass

    eng_white = create_engine(white_var, book, tb)
    eng_black = create_engine(black_var, book, tb)

    moves_played = []
    white_times = []
    black_times = []
    white_nodes = []
    black_nodes = []
    white_depths = []
    black_depths = []
    move_telemetry = []

    result = "*"
    termination = "in_progress"

    while not b.is_game_over() and b.fullmove_number <= max_moves:
        side = b.turn
        eng = eng_white if side == chess.WHITE else eng_black

        # DEFINITION OF EXACT TIMING MEASUREMENT:
        # Start: Immediately prior to invoking engine move selection
        t0 = time.perf_counter()
        res = eng.search(b, time_limit=time_limit_s)
        # End: Immediately upon return of chosen move and object construction
        t1 = time.perf_counter()
        elapsed = t1 - t0
        elapsed_ms = elapsed * 1000.0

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
        move_telemetry.append({
            "ply": len(moves_played),
            "side": "white" if side == chess.WHITE else "black",
            "uci": mv.uci(),
            "elapsed_ms": elapsed_ms,
            "nodes": res.nodes,
            "depth": res.depth,
        })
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
    pgn_game.headers["Event"] = f"Mahix Revival: {VARIANTS[white_var]['name']} vs {VARIANTS[black_var]['name']}"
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
    pgn_game.headers["WhiteMeanTimeMs"] = f"{float(np.mean(white_times))*1000.0:.1f}" if white_times else "0.0"
    pgn_game.headers["BlackMeanTimeMs"] = f"{float(np.mean(black_times))*1000.0:.1f}" if black_times else "0.0"
    pgn_game.headers["WhiteMaxTimeMs"] = f"{float(np.max(white_times))*1000.0:.1f}" if white_times else "0.0"
    pgn_game.headers["BlackMaxTimeMs"] = f"{float(np.max(black_times))*1000.0:.1f}" if black_times else "0.0"
    pgn_game.headers["WhiteMeanNodes"] = f"{float(np.mean(white_nodes)):.1f}" if white_nodes else "0.0"
    pgn_game.headers["BlackMeanNodes"] = f"{float(np.mean(black_nodes)):.1f}" if black_nodes else "0.0"
    pgn_game.headers["WhiteMeanDepth"] = f"{float(np.mean(white_depths)):.1f}" if white_depths else "0.0"
    pgn_game.headers["BlackMeanDepth"] = f"{float(np.mean(black_depths)):.1f}" if black_depths else "0.0"
    pgn_game.headers["WhiteOvershoots250"] = str(sum(1 for t in white_times if t > 0.250))
    pgn_game.headers["BlackOvershoots250"] = str(sum(1 for t in black_times if t > 0.250))
    pgn_game.headers["WhiteOvershoots255"] = str(sum(1 for t in white_times if t > 0.255))
    pgn_game.headers["BlackOvershoots255"] = str(sum(1 for t in black_times if t > 0.255))
    pgn_game.headers["WhiteOvershoots280"] = str(sum(1 for t in white_times if t > 0.280))
    pgn_game.headers["BlackOvershoots280"] = str(sum(1 for t in black_times if t > 0.280))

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

    for idx, uci_m in enumerate(moves_played):
        try:
            m = chess.Move.from_uci(uci_m)
            rec = move_telemetry[idx]
            cmt = f"[%emt {rec['elapsed_ms']/1000.0:.3f}] [%clk {rec['elapsed_ms']:.1f}ms] [nodes: {rec['nodes']}] [depth: {rec['depth']}]"
            node = node.add_variation(m)
            node.comment = cmt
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
        "pgn_text": str(pgn_game),
    }


def play_pair_worker(
    pair_idx: int,
    cand_var: str,
    base_var: str,
    opening_name: str,
    eco: str,
    opening_moves: List[str],
    time_limit_s: float = 0.250,
) -> Dict[str, Any]:
    book, tb = get_worker_resources()

    # Game 1: Candidate White, Baseline Black
    g1 = play_game(
        white_var=cand_var,
        black_var=base_var,
        opening_name=opening_name,
        eco=eco,
        opening_moves=opening_moves,
        game_round=f"{pair_idx}.1",
        time_limit_s=time_limit_s,
        book=book,
        tb=tb,
    )

    # Game 2: Baseline White, Candidate Black
    g2 = play_game(
        white_var=base_var,
        black_var=cand_var,
        opening_name=opening_name,
        eco=eco,
        opening_moves=opening_moves,
        game_round=f"{pair_idx}.2",
        time_limit_s=time_limit_s,
        book=book,
        tb=tb,
    )

    cand_pts = g1["score_white"] + g2["score_black"]
    base_pts = g1["score_black"] + g2["score_white"]
    diff = (cand_pts - base_pts) / 2.0  # normalized to [-1.0, +1.0]

    return {
        "pair_index": pair_idx,
        "opening_name": opening_name,
        "eco": eco,
        "candidate_points": cand_pts,
        "baseline_points": base_pts,
        "score_diff": diff,
        "game1": g1,
        "game2": g2,
    }


def run_matchup(
    cand_var: str,
    base_var: str,
    n_pairs: int = 50,
    max_workers: int = 6,
    time_limit_s: float = 0.250,
    local_only: bool = False,
    force: bool = False,
) -> Dict[str, Any]:
    time_suffix = f"_{int(time_limit_s * 1000)}ms" if abs(time_limit_s - 0.250) > 1e-4 else ""
    matchup_key = f"{cand_var.lower()}_vs_{base_var.lower()}{time_suffix}"
    pgn_path = os.path.join(PGN_DIR, f"matchup_{matchup_key}.pgn")

    if force and os.path.exists(pgn_path):
        try:
            os.remove(pgn_path)
            print(f"[Force Rerun] Deleted previous PGN: {pgn_path}", flush=True)
        except Exception:
            pass

    print("\n" + "=" * 80, flush=True)
    print(f"RUNNING MATCHUP: {VARIANTS[cand_var]['name']} vs {VARIANTS[base_var]['name']}", flush=True)
    print(f"Configuration: {n_pairs} Opening Pairs ({n_pairs * 2} Games, Colors Reversed)", flush=True)
    print(f"Time Budget: {int(time_limit_s * 1000)} ms/move fixed", flush=True)
    print(f"Local Workers: {max_workers} (Local only: {local_only})", flush=True)
    print("=" * 80 + "\n", flush=True)

    # Check existing completed pairs from PGN for seamless resumption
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
        print(f"Resuming matchup: {len(existing_pairs)} pairs already recorded in PGN.", flush=True)

    task_list = []
    for idx in range(n_pairs):
        pair_num = idx + 1
        if pair_num in existing_pairs:
            continue
        op_info = TOURNAMENT_OPENINGS_50[idx % len(TOURNAMENT_OPENINGS_50)]
        task_list.append({
            "pair_idx": pair_num,
            "cand_var": cand_var,
            "base_var": base_var,
            "opening_name": op_info[0],
            "eco": op_info[1],
            "opening_moves": op_info[2],
            "time_limit_s": time_limit_s,
        })

    coord_host = "127.0.0.1" if local_only else "0.0.0.0"
    coordinator = ClusterCoordinator(host=coord_host, port=5555)
    try:
        coordinator.start()
        if local_only:
            print("[Coordinator] Running in LOCAL ONLY mode (bound to 127.0.0.1)...", flush=True)
        else:
            print("Cluster Coordinator listening on port 5555 (Laptop 2 remote workers welcome)...", flush=True)
    except Exception as e:
        print(f"Coordinator socket warning: {e}", flush=True)

    for t in task_list:
        coordinator.task_queue.put({
            "pair_idx": t["pair_idx"],
            "cand_var": t["cand_var"],
            "base_var": t["base_var"],
            "opening_name": t["opening_name"],
            "eco": t["eco"],
            "moves": t["opening_moves"],
            "time_limit_s": t["time_limit_s"],
        })

    completed_in_run = []
    t_start = time.perf_counter()

    # Local consumer pool that pulls from coordinator task queue
    def local_consumer():
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            pending = {}
            while coordinator.active and (len(completed_in_run) < len(task_list) or not coordinator.task_queue.empty()):
                while len(pending) < max_workers and not coordinator.task_queue.empty():
                    try:
                        task = coordinator.task_queue.get_nowait()
                        fut = executor.submit(
                            play_pair_worker,
                            task["pair_idx"],
                            task["cand_var"],
                            task["base_var"],
                            task["opening_name"],
                            task["eco"],
                            task["moves"],
                            task.get("time_limit_s", 0.250),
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
                        import traceback
                        print(f"[Worker Exception] Task {t.get('pair_idx')}: {e}", flush=True)
                        traceback.print_exc()
                        coordinator.task_queue.put(t)

    local_thread = threading.Thread(target=local_consumer, daemon=True)
    local_thread.start()

    with open(pgn_path, "a", encoding="utf-8") as pgn_file:
        while len(completed_in_run) < len(task_list):
            try:
                pair_res = coordinator.results_queue.get(timeout=1.0)
                completed_in_run.append(pair_res)

                # Write PGN incrementally
                pgn_file.write(pair_res["game1"]["pgn_text"] + "\n\n")
                pgn_file.write(pair_res["game2"]["pgn_text"] + "\n\n")
                pgn_file.flush()

                p_idx = pair_res["pair_index"]
                total_done = len(existing_pairs) + len(completed_in_run)
                workers_tag = f"[Remote workers: {coordinator.connected_workers}]" if coordinator.connected_workers > 0 else f"[Local pool: {max_workers}]"

                print(
                    f"[{total_done:>2}/{n_pairs}] Pair #{p_idx:>2} ({pair_res['eco']:<3} {pair_res['opening_name']:<25}): "
                    f"G1={pair_res['game1']['result']} G2={pair_res['game2']['result']} {workers_tag}",
                    flush=True,
                )
            except Empty:
                continue

    coordinator.stop()
    elapsed = time.perf_counter() - t_start

    # Reload all games from PGN to compute authoritative match statistics
    all_games = []
    with open(pgn_path, "r", encoding="utf-8") as f:
        while True:
            g = chess.pgn.read_game(f)
            if not g:
                break
            all_games.append(g)

    # Reconstruct pairs
    pair_map = {}
    for g in all_games:
        rnd = g.headers.get("Round", "")
        if "." in rnd:
            pidx = int(rnd.split(".")[0])
            pair_map.setdefault(pidx, []).append(g)

    cand_name = VARIANTS[cand_var]["name"]
    pair_diffs = []
    cand_total = 0.0
    base_total = 0.0
    cand_wins = 0
    base_wins = 0
    draws = 0
    truncated = 0

    cand_times = []
    base_times = []
    cand_max_times = []
    base_max_times = []
    cand_nodes = []
    base_nodes = []
    cand_depths = []
    base_depths = []
    cand_overshoots = 0
    base_overshoots = 0
    cand_overshoots_250 = 0
    base_overshoots_250 = 0
    cand_overshoots_255 = 0
    base_overshoots_255 = 0

    for pidx, games in sorted(pair_map.items()):
        p_cand_pts = 0.0
        p_base_pts = 0.0
        for g in games:
            res = g.headers.get("Result", "*")
            white = g.headers.get("White", "")
            cand_is_white = cand_name in white
            if "truncated" in g.headers.get("Termination", ""):
                truncated += 1

            if "WhiteMeanTimeMs" in g.headers:
                w_t = float(g.headers["WhiteMeanTimeMs"])
                b_t = float(g.headers["BlackMeanTimeMs"])
                w_max = float(g.headers["WhiteMaxTimeMs"])
                b_max = float(g.headers["BlackMaxTimeMs"])
                w_n = float(g.headers["WhiteMeanNodes"])
                b_n = float(g.headers["BlackMeanNodes"])
                w_d = float(g.headers["WhiteMeanDepth"])
                b_d = float(g.headers["BlackMeanDepth"])
                w_o250 = int(g.headers.get("WhiteOvershoots250", 0))
                b_o250 = int(g.headers.get("BlackOvershoots250", 0))
                w_o255 = int(g.headers.get("WhiteOvershoots255", 0))
                b_o255 = int(g.headers.get("BlackOvershoots255", 0))
                w_o = int(g.headers.get("WhiteOvershoots280", g.headers.get("WhiteOvershoots", 0)))
                b_o = int(g.headers.get("BlackOvershoots280", g.headers.get("BlackOvershoots", 0)))
                if cand_is_white:
                    cand_times.append(w_t)
                    base_times.append(b_t)
                    cand_max_times.append(w_max)
                    base_max_times.append(b_max)
                    cand_nodes.append(w_n)
                    base_nodes.append(b_n)
                    cand_depths.append(w_d)
                    base_depths.append(b_d)
                    cand_overshoots_250 += w_o250
                    base_overshoots_250 += b_o250
                    cand_overshoots_255 += w_o255
                    base_overshoots_255 += b_o255
                    cand_overshoots += w_o
                    base_overshoots += b_o
                else:
                    cand_times.append(b_t)
                    base_times.append(w_t)
                    cand_max_times.append(b_max)
                    base_max_times.append(w_max)
                    cand_nodes.append(b_n)
                    base_nodes.append(w_n)
                    cand_depths.append(b_d)
                    base_depths.append(w_d)
                    cand_overshoots_250 += b_o250
                    base_overshoots_250 += w_o250
                    cand_overshoots_255 += b_o255
                    base_overshoots_255 += w_o255
                    cand_overshoots += b_o
                    base_overshoots += w_o

            if res == "1-0":
                if cand_is_white:
                    p_cand_pts += 1.0
                    cand_wins += 1
                else:
                    p_base_pts += 1.0
                    base_wins += 1
            elif res == "0-1":
                if cand_is_white:
                    p_base_pts += 1.0
                    base_wins += 1
                else:
                    p_cand_pts += 1.0
                    cand_wins += 1
            else:
                p_cand_pts += 0.5
                p_base_pts += 0.5
                draws += 1

        cand_total += p_cand_pts
        base_total += p_base_pts
        diff = (p_cand_pts - p_base_pts) / 2.0
        pair_diffs.append(diff)

    mean_diff = float(np.mean(pair_diffs)) if pair_diffs else 0.0
    std_diff = float(np.std(pair_diffs, ddof=1)) if len(pair_diffs) > 1 else 0.0
    se_diff = std_diff / math.sqrt(len(pair_diffs)) if len(pair_diffs) > 1 else 0.0
    t_stat = mean_diff / se_diff if se_diff > 0 else 0.0
    p_val = float(2 * (1 - stats.t.cdf(abs(t_stat), df=len(pair_diffs) - 1))) if len(pair_diffs) > 1 else 1.0

    total_games = len(pair_diffs) * 2
    score_pct = (cand_total / total_games) * 100.0 if total_games > 0 else 0.0

    p_cand = max(0.001, min(0.999, cand_total / total_games))
    net_elo = -400.0 * math.log10(1.0 / p_cand - 1.0)
    se_p = math.sqrt(p_cand * (1.0 - p_cand) / total_games)
    ci_low_p = max(0.001, p_cand - 1.96 * se_p)
    ci_high_p = min(0.999, p_cand + 1.96 * se_p)
    ci_low_elo = -400.0 * math.log10(1.0 / ci_low_p - 1.0)
    ci_high_elo = -400.0 * math.log10(1.0 / ci_high_p - 1.0)

    cand_mean_t = float(np.mean(cand_times)) if cand_times else 0.0
    base_mean_t = float(np.mean(base_times)) if base_times else 0.0
    cand_peak_t = float(np.max(cand_max_times)) if cand_max_times else 0.0
    base_peak_t = float(np.max(base_max_times)) if base_max_times else 0.0
    cand_mean_n = float(np.mean(cand_nodes)) if cand_nodes else 0.0
    base_mean_n = float(np.mean(base_nodes)) if base_nodes else 0.0
    cand_mean_d = float(np.mean(cand_depths)) if cand_depths else 0.0
    base_mean_d = float(np.mean(base_depths)) if base_depths else 0.0

    # Outcomes breakdown
    print("\n" + "=" * 80)
    print(f"MATCHUP SUMMARY: {cand_var} vs {base_var}")
    print(f"Total Games: {total_games} | Score: {cand_total:.1f} - {base_total:.1f} ({score_pct:.2f}%)")
    print(f"Record: +{cand_wins} ={draws} -{base_wins} (Truncated: {truncated})")
    print(f"Net Elo: {net_elo:+.1f} [95% CI: {ci_low_elo:+.1f}, {ci_high_elo:+.1f}]")
    print(f"Paired t({len(pair_diffs)-1}) = {t_stat:.2f} (p = {p_val:.4e})")
    if cand_times:
        print(f"Timing Compliance: {cand_var} mean {cand_mean_t:.1f} ms (max {cand_peak_t:.1f} ms, overshoots >250ms: {cand_overshoots_250}, >255ms: {cand_overshoots_255}, >280ms: {cand_overshoots}) | {base_var} mean {base_mean_t:.1f} ms (max {base_peak_t:.1f} ms, overshoots >250ms: {base_overshoots_250}, >255ms: {base_overshoots_255}, >280ms: {base_overshoots})")
        print(f"Search Throughput: {cand_var} mean {cand_mean_n:.0f} nodes/move (depth {cand_mean_d:.1f}) | {base_var} mean {base_mean_n:.0f} nodes/move (depth {base_mean_d:.1f})")
    print(f"Elapsed Time: {elapsed:.1f} s")
    print("=" * 80 + "\n")

    return {
        "candidate": cand_var,
        "baseline": base_var,
        "total_pairs": len(pair_map),
        "total_games": total_games,
        "candidate_points": cand_total,
        "baseline_points": base_total,
        "score_percentage": score_pct,
        "record": {
            "candidate_wins": cand_wins,
            "draws": draws,
            "baseline_wins": base_wins,
            "truncated_games": truncated,
        },
        "paired_statistics": {
            "mean_score_diff_per_pair": mean_diff,
            "std_score_diff": std_diff,
            "standard_error": se_diff,
            "t_statistic": t_stat,
            "degrees_of_freedom": len(pair_diffs) - 1,
            "p_value_uncorrected": p_val,
        },
        "elo": {
            "net_elo": net_elo,
            "ci_95_low": ci_low_elo,
            "ci_95_high": ci_high_elo,
        },
        "timing_and_search": {
            "timing_protocol": "External wall-clock measured immediately prior to search invocation to move return",
            "candidate_mean_movetime_ms": cand_mean_t,
            "candidate_max_movetime_ms": cand_peak_t,
            "candidate_overshoots_gt_250ms": cand_overshoots_250,
            "candidate_overshoots_gt_255ms": cand_overshoots_255,
            "candidate_overshoots_gt_280ms": cand_overshoots,
            "candidate_mean_nodes": cand_mean_n,
            "candidate_mean_depth": cand_mean_d,
            "baseline_mean_movetime_ms": base_mean_t,
            "baseline_max_movetime_ms": base_peak_t,
            "baseline_overshoots_gt_250ms": base_overshoots_250,
            "baseline_overshoots_gt_255ms": base_overshoots_255,
            "baseline_overshoots_gt_280ms": base_overshoots,
            "baseline_mean_nodes": base_mean_n,
            "baseline_mean_depth": base_mean_d,
        },
        "elapsed_seconds": elapsed,
        "pgn_file": pgn_path,
    }


def main():
    parser = argparse.ArgumentParser(description="Mahix Revival Tournament")
    parser.add_argument("--candidate", type=str, default="EGS_V2", choices=list(VARIANTS.keys()))
    parser.add_argument("--baseline", type=str, default="D", choices=list(VARIANTS.keys()))
    parser.add_argument("--pairs", type=int, default=50, help="Number of opening pairs (default: 50 = 100 games)")
    parser.add_argument("--workers", type=int, default=6, help="Process pool workers (default: 6)")
    parser.add_argument("--time_limit", type=float, default=0.250, help="Time limit per move in seconds")
    parser.add_argument("--local_only", action="store_true", help="Restrict execution to local workers on this host only")
    parser.add_argument("--force", action="store_true", help="Force clean rerun, deleting any existing PGN file")
    args = parser.parse_args()

    results_path = os.path.join(PROJECT_ROOT, "experiments", "E017_egs_ta_native_revival", "tournament_results.json")
    results_by_matchup = {}
    if os.path.exists(results_path):
        try:
            with open(results_path, "r") as f:
                doc = json.load(f)
                results_by_matchup = doc.get("matchups", {})
        except Exception:
            pass

    matchup_res = run_matchup(
        cand_var=args.candidate,
        base_var=args.baseline,
        n_pairs=args.pairs,
        max_workers=args.workers,
        time_limit_s=args.time_limit,
        local_only=args.local_only,
        force=args.force,
    )

    time_suffix = f"_{int(args.time_limit * 1000)}ms" if abs(args.time_limit - 0.250) > 1e-4 else ""
    matchup_id = f"{args.candidate.lower()}_vs_{args.baseline.lower()}{time_suffix}"
    results_by_matchup[matchup_id] = matchup_res

    # Holm-Bonferroni correction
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
            "significant_at_05": adj_p < 0.05,
        }
        results_by_matchup[m_k]["paired_statistics"]["p_holm_adjusted"] = adj_p
        results_by_matchup[m_k]["paired_statistics"]["significant_at_05"] = adj_p < 0.05

    out_doc = {
        "tournament_name": "Mahix Native Revival Championship Results",
        "date": time.strftime("%Y-%m-%d"),
        "matchups": results_by_matchup,
        "holm_correction": adjusted_p_values,
    }

    with open(results_path, "w") as f:
        json.dump(out_doc, f, indent=2)

    print(f"Tournament results updated in: {results_path}")


if __name__ == "__main__":
    main()
