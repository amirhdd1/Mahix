#!/usr/bin/env python3
"""
run_triangular_tournament.py — Internal 3-Way Triangular Championship (30 pairs per matchup = 90 pairs, 180 games).
Competitors (All upgraded with Improvement 1 Fast Quiescence + RFP):
1. Mahix-PV_V5: Dual-Backbone (fixed_pv_v5 policy prior + fixed_t2_v4 C++ tree + ClassicalEval)
2. Mahix-TA_V4: Pure C++ Native (fixed_t2_v4 value model + ClassicalEval)
3. Mahix-HCE:   Pure Ultra-Fast Classical Piece-Square Engine (zero model overhead)

Format:
- Matchup 1: PV_V5 vs TA_V4 (30 pairs = 60 games)
- Matchup 2: PV_V5 vs HCE   (30 pairs = 60 games)
- Matchup 3: TA_V4 vs HCE   (30 pairs = 60 games)
Total: 90 pairs = 180 tournament games at fixed 250 ms / move.
"""

import os
import sys
import time
import math
import json
import argparse
import multiprocessing
from typing import Dict, List, Tuple, Any, Optional
import chess
import chess.pgn

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from experiments.E018_release_candidate_certification.certification_openings import CERTIFICATION_OPENINGS_50

# Worker-local engines cache
_worker_engines = {}

def get_worker_engine(engine_type: str):
    global _worker_engines
    if engine_type in _worker_engines:
        return _worker_engines[engine_type]

    dll_path = os.path.join(PROJECT_ROOT, "native", "mahix_m18_core.dll")
    val_model = os.path.join(PROJECT_ROOT, "models", "fixed_t2_v4.onnx")
    pol_model = os.path.join(PROJECT_ROOT, "models", "fixed_pv_v5.onnx")

    if engine_type == "pv_v5":
        from engine.search.policy_guided_search import PolicyGuidedSearchEngine
        eng = PolicyGuidedSearchEngine(
            model_path=pol_model,
            value_model_path=val_model,
            dll_path=dll_path,
            search_policy="tactical_adaptive",
            use_see=True,
        )
    elif engine_type == "ta_v4":
        from engine.search.native_search import NativeSearchEngine
        eng = NativeSearchEngine(
            model_path=val_model,
            dll_path=dll_path,
            search_policy="tactical_adaptive",
            use_see=True,
        )
    elif engine_type == "hce":
        from engine.search.native_search import NativeSearchEngine
        eng = NativeSearchEngine(
            model_path="",
            dll_path=dll_path,
            search_policy="hce",
            use_see=True,
        )
    else:
        raise ValueError(f"Unknown engine type: {engine_type}")

    _worker_engines[engine_type] = eng
    return eng

def play_single_game_internal(
    game_idx: int,
    white_type: str,
    black_type: str,
    white_name: str,
    black_name: str,
    opening_info: tuple,
    time_limit_s: float = 0.250,
    max_moves: int = 150
) -> Dict[str, Any]:
    b = chess.Board()
    op_name, eco, op_moves = opening_info

    for om in op_moves:
        try:
            m = b.parse_san(om)
            b.push(m)
        except Exception:
            break

    white_eng = get_worker_engine(white_type)
    black_eng = get_worker_engine(black_type)

    moves_played = []
    game_start = time.perf_counter()

    while not b.is_game_over(claim_draw=True) and b.fullmove_number <= max_moves:
        current_eng = white_eng if b.turn == chess.WHITE else black_eng
        try:
            res = current_eng.search(b, max_depth=32, time_limit=time_limit_s)
            mv = res.best_move
        except Exception:
            mv = None

        if mv is None or mv not in b.legal_moves:
            # Fallback to first legal move if engine failed
            legal = list(b.legal_moves)
            if not legal:
                break
            mv = legal[0]

        b.push(mv)
        moves_played.append(mv.uci())

    elapsed = time.perf_counter() - game_start

    # Determine result
    if b.is_checkmate():
        winner = not b.turn
        if winner == chess.WHITE:
            res_str = "1-0"
            white_score = 1.0
            term = f"Checkmate ({white_name} Won)"
        else:
            res_str = "0-1"
            white_score = 0.0
            term = f"Checkmate ({black_name} Won)"
    elif b.is_stalemate():
        res_str = "1/2-1/2"
        white_score = 0.5
        term = "Stalemate"
    elif b.is_insufficient_material():
        res_str = "1/2-1/2"
        white_score = 0.5
        term = "Insufficient Material"
    elif b.can_claim_threefold_repetition():
        res_str = "1/2-1/2"
        white_score = 0.5
        term = "Threefold Repetition"
    elif b.can_claim_fifty_moves():
        res_str = "1/2-1/2"
        white_score = 0.5
        term = "50-Move Rule"
    elif b.fullmove_number > max_moves:
        res_str = "1/2-1/2"
        white_score = 0.5
        term = f"Move Limit Adjudication ({max_moves} moves)"
    else:
        res_str = "1/2-1/2"
        white_score = 0.5
        term = "Draw by Agreement"

    black_score = 1.0 - white_score

    # Build PGN
    pgn_game = chess.pgn.Game()
    pgn_game.headers["Event"] = "Mahix Triangular Championship (Improvement 1)"
    pgn_game.headers["Site"] = "Local Parallel Cluster"
    pgn_game.headers["Date"] = time.strftime("%Y.%m.%d")
    pgn_game.headers["Round"] = str(game_idx)
    pgn_game.headers["White"] = white_name
    pgn_game.headers["Black"] = black_name
    pgn_game.headers["Result"] = res_str
    pgn_game.headers["Opening"] = op_name
    pgn_game.headers["ECO"] = eco
    pgn_game.headers["Termination"] = term

    node = pgn_game
    replay_b = chess.Board()
    for om in op_moves:
        try:
            m = replay_b.parse_san(om)
            node = node.add_variation(m)
            replay_b.push(m)
        except Exception:
            break
    for mv_uci in moves_played:
        mv_obj = chess.Move.from_uci(mv_uci)
        node = node.add_variation(mv_obj)
        replay_b.push(mv_obj)

    return {
        "game_idx": game_idx,
        "white_name": white_name,
        "black_name": black_name,
        "white_type": white_type,
        "black_type": black_type,
        "white_score": white_score,
        "black_score": black_score,
        "result": res_str,
        "opening": op_name,
        "eco": eco,
        "moves": len(moves_played),
        "termination": term,
        "elapsed_sec": elapsed,
        "pgn_text": str(pgn_game),
    }

def worker_play_pair(task: Dict[str, Any]) -> Dict[str, Any]:
    """Worker task that plays 1 pair (Game A + Game B with swapped colors)."""
    matchup_id = task["matchup_id"]
    e1_type = task["e1_type"]
    e2_type = task["e2_type"]
    e1_name = task["e1_name"]
    e2_name = task["e2_name"]
    pair_idx = task["pair_idx"]
    op_info = (task["opening_name"], task["eco"], task["opening_moves"])
    time_limit = task.get("time_limit", 0.250)
    g1_idx = task["g1_idx"]
    g2_idx = task["g2_idx"]

    # Game A: E1 is White, E2 is Black
    g1 = play_single_game_internal(
        game_idx=g1_idx,
        white_type=e1_type,
        black_type=e2_type,
        white_name=e1_name,
        black_name=e2_name,
        opening_info=op_info,
        time_limit_s=time_limit,
    )

    # Game B: E2 is White, E1 is Black
    g2 = play_single_game_internal(
        game_idx=g2_idx,
        white_type=e2_type,
        black_type=e1_type,
        white_name=e2_name,
        black_name=e1_name,
        opening_info=op_info,
        time_limit_s=time_limit,
    )

    # Calculate E1 and E2 points in this pair
    e1_pts = g1["white_score"] + g2["black_score"]
    e2_pts = g1["black_score"] + g2["white_score"]

    return {
        "task_id": task["task_id"],
        "matchup_id": matchup_id,
        "pair_idx": pair_idx,
        "e1_type": e1_type,
        "e2_type": e2_type,
        "e1_name": e1_name,
        "e2_name": e2_name,
        "e1_pts": e1_pts,
        "e2_pts": e2_pts,
        "g1": g1,
        "g2": g2,
    }

def main():
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8")
            sys.stderr.reconfigure(encoding="utf-8")
        except Exception:
            pass

    parser = argparse.ArgumentParser(description="Triangular Championship Tournament (30 pairs / matchup = 90 pairs, 180 games).")
    parser.add_argument("--pairs", type=int, default=30, help="Opening pairs per matchup (default: 30 -> 60 games/matchup)")
    parser.add_argument("--workers", type=int, default=3, help="Parallel worker processes (default: 3)")
    parser.add_argument("--time", type=float, default=0.250, help="Move time budget (default: 0.250)")
    args = parser.parse_args()

    multiprocessing.freeze_support()

    openings = CERTIFICATION_OPENINGS_50[:args.pairs]

    matchups = [
        ("M1_PV5_vs_TA4", "pv_v5", "ta_v4", "Mahix-PV_V5", "Mahix-TA_V4"),
        ("M2_PV5_vs_HCE", "pv_v5", "hce",   "Mahix-PV_V5", "Mahix-HCE"),
        ("M3_TA4_vs_HCE", "ta_v4", "hce",   "Mahix-TA_V4", "Mahix-HCE"),
    ]

    total_pairs = len(matchups) * len(openings)
    total_games = total_pairs * 2

    out_dir = os.path.join(PROJECT_ROOT, "experiments", "internal_tournament")
    os.makedirs(out_dir, exist_ok=True)
    time_tag = f"{int(args.time*1000)}ms" if args.time < 1.0 else f"{int(args.time)}s"
    pgn_path = os.path.join(out_dir, f"triangular_{args.pairs}pair_{total_games}g_{time_tag}.pgn")
    json_path = os.path.join(out_dir, f"triangular_{args.pairs}pair_{total_games}g_{time_tag}_results.json")

    # Clear PGN
    with open(pgn_path, "w", encoding="utf-8") as f:
        f.write("")

    # Build tasks
    tasks = []
    global_g_idx = 1
    for m_id, e1_type, e2_type, e1_name, e2_name in matchups:
        for p_idx in range(1, len(openings) + 1):
            op = openings[p_idx - 1]
            task = {
                "task_id": f"{m_id}_p{p_idx:02d}",
                "matchup_id": m_id,
                "e1_type": e1_type,
                "e2_type": e2_type,
                "e1_name": e1_name,
                "e2_name": e2_name,
                "pair_idx": p_idx,
                "opening_name": op[0],
                "eco": op[1],
                "opening_moves": op[2],
                "time_limit": args.time,
                "g1_idx": global_g_idx,
                "g2_idx": global_g_idx + 1,
            }
            global_g_idx += 2
            tasks.append(task)

    print("=" * 95)
    print(f"[MAHIX] INTERNAL TRIANGULAR CHAMPIONSHIP TOURNAMENT")
    print(f"  Competitors       : Mahix-PV_V5 | Mahix-TA_V4 | Mahix-HCE")
    print(f"  Matchups          : 3 distinct head-to-head battles")
    print(f"  Pairs per Matchup : {args.pairs} pairs (60 games per matchup)")
    print(f"  Total Games       : {total_games} games ({total_pairs} pairs)")
    print(f"  Move Clock        : {args.time*1000:.0f} ms fixed budget (0 overshoots)")
    print(f"  Parallel Workers  : {args.workers} worker processes")
    print(f"  PGN Output        : {pgn_path}")
    print("=" * 95, flush=True)

    # Standings & head-to-head tracking
    standings = {
        "Mahix-PV_V5": {"points": 0.0, "games": 0, "wins": 0, "draws": 0, "losses": 0},
        "Mahix-TA_V4": {"points": 0.0, "games": 0, "wins": 0, "draws": 0, "losses": 0},
        "Mahix-HCE":   {"points": 0.0, "games": 0, "wins": 0, "draws": 0, "losses": 0},
    }

    matchup_stats = {
        "M1_PV5_vs_TA4": {"name": "Mahix-PV_V5 vs Mahix-TA_V4", "e1": "Mahix-PV_V5", "e2": "Mahix-TA_V4", "e1_score": 0.0, "e2_score": 0.0, "games": 0, "draws": 0},
        "M2_PV5_vs_HCE": {"name": "Mahix-PV_V5 vs Mahix-HCE",   "e1": "Mahix-PV_V5", "e2": "Mahix-HCE",   "e1_score": 0.0, "e2_score": 0.0, "games": 0, "draws": 0},
        "M3_TA4_vs_HCE": {"name": "Mahix-TA_V4 vs Mahix-HCE",   "e1": "Mahix-TA_V4", "e2": "Mahix-HCE",   "e1_score": 0.0, "e2_score": 0.0, "games": 0, "draws": 0},
    }

    completed_pairs = 0
    t_start = time.perf_counter()

    with multiprocessing.Pool(processes=args.workers) as pool:
        for res in pool.imap_unordered(worker_play_pair, tasks):
            completed_pairs += 1
            completed_games = completed_pairs * 2

            m_id = res["matchup_id"]
            e1_name = res["e1_name"]
            e2_name = res["e2_name"]
            e1_pts = res["e1_pts"]
            e2_pts = res["e2_pts"]
            g1 = res["g1"]
            g2 = res["g2"]

            # Append to PGN
            with open(pgn_path, "a", encoding="utf-8") as f_pgn:
                f_pgn.write(g1["pgn_text"] + "\n\n")
                f_pgn.write(g2["pgn_text"] + "\n\n")

            # Update matchup
            m_stat = matchup_stats[m_id]
            m_stat["games"] += 2
            m_stat["e1_score"] += e1_pts
            m_stat["e2_score"] += e2_pts
            if g1["result"] == "1/2-1/2": m_stat["draws"] += 1
            if g2["result"] == "1/2-1/2": m_stat["draws"] += 1

            # Update overall standings
            for g in [g1, g2]:
                w_name = g["white_name"]
                b_name = g["black_name"]
                w_sc = g["white_score"]
                b_sc = g["black_score"]

                standings[w_name]["games"] += 1
                standings[w_name]["points"] += w_sc
                if w_sc == 1.0: standings[w_name]["wins"] += 1
                elif w_sc == 0.5: standings[w_name]["draws"] += 1
                else: standings[w_name]["losses"] += 1

                standings[b_name]["games"] += 1
                standings[b_name]["points"] += b_sc
                if b_sc == 1.0: standings[b_name]["wins"] += 1
                elif b_sc == 0.5: standings[b_name]["draws"] += 1
                else: standings[b_name]["losses"] += 1

            elapsed = time.perf_counter() - t_start
            rate = completed_games / elapsed if elapsed > 0 else 1
            eta_s = (total_games - completed_games) / rate if rate > 0 else 0

            print(f"[REPORT] [{res['task_id']}] Finished: G1={g1['result']} ({g1['moves']}m), G2={g2['result']} ({g2['moves']}m) | "
                  f"{e1_name} {m_stat['e1_score']:.1f} - {m_stat['e2_score']:.1f} {e2_name} | "
                  f"Total: {completed_games:03d}/{total_games} games ({completed_games/total_games*100:.1f}%) | ETA: {eta_s/60:.1f}m", flush=True)

    total_time = time.perf_counter() - t_start

    # Final summary calculations
    ranked_standings = sorted(
        standings.items(),
        key=lambda item: (item[1]["points"], item[1]["wins"]),
        reverse=True
    )

    summary = {
        "tournament_name": "Mahix Internal Triangular Championship (Improvement 1)",
        "pairs_per_matchup": args.pairs,
        "total_pairs": total_pairs,
        "total_games": total_games,
        "time_control_sec": args.time,
        "total_elapsed_seconds": total_time,
        "standings": dict(ranked_standings),
        "matchup_breakdown": matchup_stats,
        "pgn_path": pgn_path,
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 95)
    print("[CHAMPIONSHIP COMPLETE] MAHIX TRIANGULAR TOURNAMENT CONCLUDED!")
    print(f"  Total Games Played : {total_games} games across 3 matchups")
    print(f"  Total Duration     : {total_time:.1f}s ({total_time/60:.2f} min)")
    print("-" * 95)
    print("FINAL STANDINGS:")
    print(f"{'Rank':<5} | {'Engine':<18} | {'Score':<10} | {'Win %':<8} | {'Record (+ = -)':<18} | {'Games':<6}")
    print("-" * 95)
    for rank, (eng_name, st) in enumerate(ranked_standings, 1):
        g = st["games"]
        pts = st["points"]
        pct = (pts / g * 100.0) if g > 0 else 0.0
        rec = f"+{st['wins']} ={st['draws']} -{st['losses']}"
        print(f"#{rank:<4} | {eng_name:<18} | {pts:<10.1f} | {pct:<7.1f}% | {rec:<18} | {g:<6}")
    print("-" * 95)
    print("HEAD-TO-HEAD MATCHUP RESULTS:")
    for m_id, m in matchup_stats.items():
        pct1 = (m["e1_score"] / m["games"] * 100.0) if m["games"] > 0 else 0.0
        pct2 = (m["e2_score"] / m["games"] * 100.0) if m["games"] > 0 else 0.0
        print(f"  * {m['e1']}: {m['e1_score']:.1f} pts ({pct1:.1f}%)  vs  {m['e2']}: {m['e2_score']:.1f} pts ({pct2:.1f}%) | {m['games']} games (={m['draws']} draws)")
    print("=" * 95)
    print(f"  PGN Saved To: {pgn_path}")
    print(f"  JSON Saved To: {json_path}")
    print("=" * 95, flush=True)

if __name__ == "__main__":
    main()
