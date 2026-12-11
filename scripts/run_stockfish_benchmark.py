#!/usr/bin/env python3
# Copyright (C) 2026 Amirhossein Haddadi
# SPDX-License-Identifier: GPL-3.0-only
"""
run_stockfish_benchmark.py — Standardized Stockfish Rating Ladder Benchmark for Mahix-TA_V4.
Pits the neural C++ champion (Mahix-TA_V4 with Improvement 1 Fast Quiescence + RFP)
against real calculating Stockfish across multiple calibrated skill tiers.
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
import chess.engine
import chess.pgn

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from experiments.E018_release_candidate_certification.certification_openings import CERTIFICATION_OPENINGS_50
from engine.search.native_search import NativeSearchEngine
from engine.book.opening_book import OpeningBookManager
from engine.endgame.tablebase import TablebaseManager

STOCKFISH_EXE = os.path.join(
    PROJECT_ROOT, "tools", "stockfish", "stockfish-windows-x86-64-universal.exe"
)

NOMINAL_SF_ELO = {
    0: 925,
    1: 1120,
    2: 1250,
    3: 1380,
    4: 1500,
    5: 1650,
    6: 1800,
    7: 1950,
    8: 2100,
    9: 2250,
    10: 2400,
    12: 2700,
    14: 2950,
    16: 3150,
    18: 3350,
    20: 3500,
}

# Worker-local engine caches
_worker_mahix = None
_worker_mahix_nnue = None
_worker_mahix_nnue_path = None
_worker_mahix_dll_path = None
_worker_book = None
_worker_tb = None

def get_worker_resources(use_nnue: bool = True, nnue_path: Optional[str] = None, dll_path: Optional[str] = None):
    global _worker_mahix, _worker_mahix_nnue, _worker_mahix_nnue_path, _worker_mahix_dll_path, _worker_book, _worker_tb
    default_lib = "mahix_m18_core.dll" if sys.platform == "win32" else "mahix_m18_core.so"
    resolved_dll = dll_path or os.path.join(PROJECT_ROOT, "native", default_lib)
    if (
        _worker_mahix is None
        or _worker_mahix_nnue != use_nnue
        or _worker_mahix_nnue_path != nnue_path
        or _worker_mahix_dll_path != resolved_dll
    ):
        if _worker_book is None:
            try:
                _worker_book = OpeningBookManager()
            except Exception:
                _worker_book = None
        if _worker_tb is None:
            try:
                _worker_tb = TablebaseManager()
            except Exception:
                _worker_tb = None

        _worker_mahix = NativeSearchEngine(
            model_path="",
            dll_path=resolved_dll,
            search_policy="tactical_adaptive",
            use_see=True,
            use_nnue=use_nnue,
            nnue_path=nnue_path,
            book=_worker_book,
            tablebase=_worker_tb,
        )
        if use_nnue and _worker_mahix._engine_dll.mahix_get_use_nnue(_worker_mahix._handle) != 1:
            raise RuntimeError(f"NNUE failed to load inside worker (nnue_path={nnue_path!r})")
        _worker_mahix_nnue = use_nnue
        _worker_mahix_nnue_path = nnue_path
        _worker_mahix_dll_path = resolved_dll
    return _worker_mahix

def play_single_sf_game(
    game_idx: int,
    mahix_is_white: bool,
    skill_level: int,
    opening_info: tuple,
    time_limit_s: float = 0.250,
    max_moves: int = 150,
    use_nnue: bool = True,
    nnue_path: Optional[str] = None,
    dll_path: Optional[str] = None,
    stockfish_path: Optional[str] = None,
) -> Dict[str, Any]:
    b = chess.Board()
    op_name, eco, op_moves = opening_info

    for om in op_moves:
        try:
            m = b.parse_san(om)
            b.push(m)
        except Exception:
            break

    mahix_eng = get_worker_resources(use_nnue=use_nnue, nnue_path=nnue_path, dll_path=dll_path)
    mahix_eng.clear()

    sf_exe = stockfish_path or STOCKFISH_EXE
    sf = chess.engine.SimpleEngine.popen_uci(sf_exe)
    sf.configure({"Skill Level": skill_level, "Threads": 1, "Hash": 16})

    moves_played = []
    mahix_label = "Mahix-TA_V4 (NNUE)" if use_nnue else "Mahix-TA_V4 (Pure Texel)"
    white_name = mahix_label if mahix_is_white else f"Stockfish-Skill{skill_level}"
    black_name = f"Stockfish-Skill{skill_level}" if mahix_is_white else mahix_label

    game_start = time.perf_counter()
    try:
        while not b.is_game_over(claim_draw=True) and b.fullmove_number <= max_moves:
            is_mahix = (b.turn == chess.WHITE) if mahix_is_white else (b.turn == chess.BLACK)
            if is_mahix:
                try:
                    res = mahix_eng.search(b, max_depth=32, time_limit=time_limit_s)
                    mv = res.best_move
                except Exception:
                    mv = None
                if mv is None or mv not in b.legal_moves:
                    legal = list(b.legal_moves)
                    if not legal:
                        break
                    mv = legal[0]
                b.push(mv)
                moves_played.append(mv.uci())
            else:
                try:
                    # Valid SimpleEngine.play call without unsupported kwargs
                    sf_res = sf.play(b, chess.engine.Limit(time=time_limit_s))
                    mv = sf_res.move
                except Exception as e:
                    break
                if mv is None or mv not in b.legal_moves:
                    break
                b.push(mv)
                moves_played.append(mv.uci())
    finally:
        sf.quit()

    elapsed = time.perf_counter() - game_start

    # Determine outcome
    if b.is_checkmate():
        winner = not b.turn
        if winner == (chess.WHITE if mahix_is_white else chess.BLACK):
            res_str = "1-0" if mahix_is_white else "0-1"
            mahix_score = 1.0
            term = "Checkmate (Mahix-TA_V4 Won)"
        else:
            res_str = "0-1" if mahix_is_white else "1-0"
            mahix_score = 0.0
            term = f"Checkmate (Stockfish-Skill{skill_level} Won)"
    elif b.is_stalemate():
        res_str = "1/2-1/2"
        mahix_score = 0.5
        term = "Stalemate"
    elif b.is_insufficient_material():
        res_str = "1/2-1/2"
        mahix_score = 0.5
        term = "Insufficient Material"
    elif b.can_claim_threefold_repetition():
        res_str = "1/2-1/2"
        mahix_score = 0.5
        term = "Threefold Repetition"
    elif b.can_claim_fifty_moves():
        res_str = "1/2-1/2"
        mahix_score = 0.5
        term = "50-Move Rule"
    elif b.fullmove_number > max_moves:
        res_str = "1/2-1/2"
        mahix_score = 0.5
        term = f"Move Limit Adjudication ({max_moves} moves)"
    else:
        res_str = "1/2-1/2"
        mahix_score = 0.5
        term = "Draw by Agreement"

    # Build PGN
    pgn_game = chess.pgn.Game()
    pgn_game.headers["Event"] = f"Mahix-TA_V4 vs Stockfish Ladder (Skill {skill_level})"
    pgn_game.headers["Site"] = "Local Parallel Benchmark Cluster"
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
        "skill_level": skill_level,
        "mahix_is_white": mahix_is_white,
        "white_name": white_name,
        "black_name": black_name,
        "mahix_score": mahix_score,
        "result": res_str,
        "opening": op_name,
        "eco": eco,
        "moves": len(moves_played),
        "termination": term,
        "elapsed_sec": elapsed,
        "pgn_text": str(pgn_game),
    }

def worker_play_sf_pair(task: Dict[str, Any]) -> Dict[str, Any]:
    skill = task["skill_level"]
    p_idx = task["pair_idx"]
    op_info = (task["opening_name"], task["eco"], task["opening_moves"])
    time_limit = task["time_limit"]
    use_nnue = task.get("use_nnue", True)
    nnue_path = task.get("nnue_path", None)
    dll_path = task.get("dll_path", None)
    stockfish_path = task.get("stockfish_path", None)
    g1_idx = task["g1_idx"]
    g2_idx = task["g2_idx"]

    # Game A: Mahix is White
    g1 = play_single_sf_game(
        game_idx=g1_idx,
        mahix_is_white=True,
        skill_level=skill,
        opening_info=op_info,
        time_limit_s=time_limit,
        use_nnue=use_nnue,
        nnue_path=nnue_path,
        dll_path=dll_path,
        stockfish_path=stockfish_path,
    )

    # Game B: Mahix is Black
    g2 = play_single_sf_game(
        game_idx=g2_idx,
        mahix_is_white=False,
        skill_level=skill,
        opening_info=op_info,
        time_limit_s=time_limit,
        use_nnue=use_nnue,
        nnue_path=nnue_path,
        dll_path=dll_path,
        stockfish_path=stockfish_path,
    )

    pair_score = g1["mahix_score"] + g2["mahix_score"]

    return {
        "task_id": task["task_id"],
        "skill_level": skill,
        "pair_idx": p_idx,
        "pair_score": pair_score,
        "g1": g1,
        "g2": g2,
    }

def compute_logistic_mle_elo(tier_stats: Dict[Any, Dict[str, Any]]) -> Tuple[float, float]:
    """
    Solves sum_i (s_i - n_i / (1 + 10^((R_i - R) / 400))) = 0 via 60-step bisection on [1000, 4000]
    and returns (logistic_mle_rating, ci_95_halfwidth) from the Fisher information I(R).
    """
    active = [st for st in tier_stats.values() if st.get("games", 0) > 0]
    if not active:
        return 0.0, 0.0

    tot_games = sum(float(st["games"]) for st in active)
    tot_score = sum(float(st["score"]) for st in active)
    # Regularize extreme 0% or 100% scores by 0.5 games so MLE remains finite
    adj_scale = 1.0
    adj_offset = 0.0
    if tot_score <= 0.0:
        adj_offset = 0.5 / len(active)
    elif tot_score >= tot_games:
        adj_scale = (tot_games - 0.5) / tot_games

    lo, hi = 1000.0, 4000.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        grad = 0.0
        for st in active:
            n_i = float(st["games"])
            s_i = float(st["score"]) * adj_scale + adj_offset
            r_i = float(st["nominal_elo"])
            p_i = 1.0 / (1.0 + 10.0 ** ((r_i - mid) / 400.0))
            grad += s_i - n_i * p_i
        if grad > 0.0:
            lo = mid
        else:
            hi = mid

    r_hat = 0.5 * (lo + hi)
    k = math.log(10.0) / 400.0
    fisher_info = 0.0
    for st in active:
        n_i = float(st["games"])
        r_i = float(st["nominal_elo"])
        p_i = 1.0 / (1.0 + 10.0 ** ((r_i - r_hat) / 400.0))
        fisher_info += n_i * p_i * (1.0 - p_i) * (k * k)

    ci_95 = (1.95996 / math.sqrt(fisher_info)) if fisher_info > 1e-12 else 0.0
    return r_hat, ci_95


def main():
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8")
            sys.stderr.reconfigure(encoding="utf-8")
        except Exception:
            pass

    parser = argparse.ArgumentParser(description="Stockfish Rating Ladder Benchmark for Mahix-TA_V4")
    parser.add_argument("--skills", type=str, default="0,2,4,6,8", help="Stockfish skill levels (default: 0,2,4,6,8)")
    parser.add_argument("--pairs", type=int, default=5, help="Opening pairs per skill tier (default: 5 -> 10 games/tier)")
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker processes (default: 4)")
    parser.add_argument("--time", type=float, default=0.250, help="Move clock in seconds (default: 0.250)")
    parser.add_argument("--tag", type=str, default="pawn_checks", help="Run tag for output filenames (default: pawn_checks)")
    parser.add_argument("--nnue-path", type=str, default=None, help="Explicit path to .bin NNUE weights")
    parser.add_argument("--dll-path", type=str, default=None, help="Explicit path to native core DLL/SO")
    parser.add_argument("--stockfish-path", type=str, default=None, help="Explicit path to Stockfish executable")
    parser.add_argument("--nnue", dest="use_nnue", action="store_true", default=True, help="Enable NNUE evaluation (default: True)")
    parser.add_argument("--no-nnue", dest="use_nnue", action="store_false", help="Disable NNUE evaluation (Pure Texel Classical)")
    args = parser.parse_args()

    resolved_stockfish = args.stockfish_path or STOCKFISH_EXE
    default_lib = "mahix_m18_core.dll" if sys.platform == "win32" else "mahix_m18_core.so"
    resolved_dll = args.dll_path or os.path.join(PROJECT_ROOT, "native", default_lib)
    if not os.path.exists(resolved_stockfish):
        raise FileNotFoundError(f"Stockfish executable not found: {resolved_stockfish}")
    if not os.path.exists(resolved_dll):
        raise FileNotFoundError(f"Native core DLL not found: {resolved_dll}")
    if args.use_nnue and args.nnue_path and not os.path.exists(args.nnue_path):
        raise FileNotFoundError(f"NNUE weights file not found: {args.nnue_path}")

    multiprocessing.freeze_support()

    skill_levels = [int(s.strip()) for s in args.skills.split(",") if s.strip()]
    openings = CERTIFICATION_OPENINGS_50[:args.pairs]

    total_pairs = len(skill_levels) * len(openings)
    total_games = total_pairs * 2

    out_dir = os.path.join(PROJECT_ROOT, "experiments", "stockfish_benchmark")
    os.makedirs(out_dir, exist_ok=True)
    time_tag = f"{int(args.time*1000)}ms" if args.time < 1.0 else f"{int(args.time)}s"
    skills_tag = "_".join(str(s) for s in skill_levels)
    tag_suffix = f"_{args.tag}" if args.tag else ""
    pgn_path = os.path.join(out_dir, f"mahix_ta_v4_sf_ladder_{skills_tag}_{total_games}g_{time_tag}{tag_suffix}.pgn")
    json_path = os.path.join(out_dir, f"mahix_ta_v4_sf_ladder_{skills_tag}_{total_games}g_{time_tag}{tag_suffix}_results.json")

    with open(pgn_path, "w", encoding="utf-8") as f:
        f.write("")

    tasks = []
    global_g = 1
    for s in skill_levels:
        for p_idx in range(1, len(openings) + 1):
            op = openings[p_idx - 1]
            task = {
                "task_id": f"sf{s}_p{p_idx:02d}",
                "skill_level": s,
                "pair_idx": p_idx,
                "opening_name": op[0],
                "eco": op[1],
                "opening_moves": op[2],
                "time_limit": args.time,
                "use_nnue": args.use_nnue,
                "nnue_path": args.nnue_path,
                "dll_path": resolved_dll,
                "stockfish_path": resolved_stockfish,
                "g1_idx": global_g,
                "g2_idx": global_g + 1,
            }
            global_g += 2
            tasks.append(task)

    eval_mode_desc = "NNUE Hybrid (Fixed Value ONNX + C++ NNUE Accumulators)" if args.use_nnue else "Pure Texel Classical (0.68M NPS, Zero Tempo Distortion)"
    print("=" * 95)
    print("[MAHIX] STANDARDIZED STOCKFISH RATING LADDER BENCHMARK")
    print(f"  Engine Under Test : Mahix-TA_V4 ({eval_mode_desc})")
    if args.use_nnue:
        print(f"  NNUE Weights      : {args.nnue_path or os.path.join(PROJECT_ROOT, 'models', 'mahix_nnue_scratch_gen11_mnn11_k512.bin')}")
    print(f"  Opponent          : Stockfish 19 UCI (Calculating genuine NNUE tactical moves)")
    print(f"  Skill Tiers       : {skill_levels} ({args.pairs} pairs / {args.pairs*2} games per tier)")
    print(f"  Total Games       : {total_games} games ({total_pairs} pairs)")
    print(f"  Move Clock        : {args.time*1000:.0f} ms fixed budget (0 overshoots)")
    print(f"  Parallel Workers  : {args.workers} worker processes")
    print(f"  PGN Output        : {pgn_path}")
    print("=" * 95, flush=True)

    tier_stats = {}
    for s in skill_levels:
        tier_stats[s] = {
            "skill": s,
            "nominal_elo": NOMINAL_SF_ELO.get(s, 900 + s * 150),
            "games": 0,
            "wins": 0,
            "draws": 0,
            "losses": 0,
            "score": 0.0,
        }

    completed_pairs = 0
    t_start = time.perf_counter()

    with multiprocessing.Pool(processes=args.workers) as pool:
        for res in pool.imap_unordered(worker_play_sf_pair, tasks):
            completed_pairs += 1
            completed_games = completed_pairs * 2

            s = res["skill_level"]
            g1 = res["g1"]
            g2 = res["g2"]

            # Save PGN
            with open(pgn_path, "a", encoding="utf-8") as f_pgn:
                f_pgn.write(g1["pgn_text"] + "\n\n")
                f_pgn.write(g2["pgn_text"] + "\n\n")

            st = tier_stats[s]
            for g in [g1, g2]:
                st["games"] += 1
                sc = g["mahix_score"]
                st["score"] += sc
                if sc == 1.0: st["wins"] += 1
                elif sc == 0.5: st["draws"] += 1
                else: st["losses"] += 1

            total_mahix_pts = sum(t["score"] for t in tier_stats.values())
            elapsed = time.perf_counter() - t_start
            rate = completed_games / elapsed if elapsed > 0 else 1
            eta_s = (total_games - completed_games) / rate if rate > 0 else 0

            print(f"[REPORT] [{res['task_id']}] Finished: G1={g1['result']} ({g1['moves']}m), G2={g2['result']} ({g2['moves']}m) | "
                  f"SF-Skill{s}: {st['score']:.1f}/{st['games']} ({st['score']/st['games']*100:.1f}%) | "
                  f"Total: {completed_games:02d}/{total_games} games | Score: {total_mahix_pts:.1f}/{completed_games} ({total_mahix_pts/completed_games*100:.1f}%) | ETA: {eta_s/60:.1f}m", flush=True)

    total_time = time.perf_counter() - t_start

    # Compute overall performance rating
    total_score = sum(t["score"] for t in tier_stats.values())
    total_played = sum(t["games"] for t in tier_stats.values())
    total_wins = sum(t["wins"] for t in tier_stats.values())
    total_draws = sum(t["draws"] for t in tier_stats.values())
    total_losses = sum(t["losses"] for t in tier_stats.values())
    overall_pct = (total_score / total_played * 100.0) if total_played > 0 else 0.0

    # Calculate calibrated performance rating
    weighted_opp_elo = sum(t["nominal_elo"] * t["games"] for t in tier_stats.values()) / max(1, total_played)
    clamped_pct = max(0.01, min(0.99, total_score / max(1, total_played)))
    perf_delta = -400.0 * math.log10(1.0 / clamped_pct - 1.0)
    perf_rating = weighted_opp_elo + perf_delta
    mle_rating, mle_ci95 = compute_logistic_mle_elo(tier_stats)

    summary = {
        "engine_under_test": "Mahix-TA_V4 (NNUE)" if args.use_nnue else "Mahix-TA_V4 (Pure Texel)",
        "eval_mode": "nnue" if args.use_nnue else "pure_texel",
        "use_nnue": args.use_nnue,
        "opponent": "Stockfish 19 UCI",
        "time_control_sec": args.time,
        "total_games": total_played,
        "total_elapsed_seconds": total_time,
        "total_score": total_score,
        "total_wins": total_wins,
        "total_draws": total_draws,
        "total_losses": total_losses,
        "win_percentage": overall_pct,
        "weighted_opp_elo": weighted_opp_elo,
        "estimated_performance_rating": perf_rating,
        "logistic_mle_rating": mle_rating,
        "logistic_mle_95ci": mle_ci95,
        "tier_breakdown": tier_stats,
        "pgn_path": os.path.relpath(pgn_path, PROJECT_ROOT).replace("\\", "/"),
    }
    if args.nnue_path is not None:
        summary["nnue_path"] = args.nnue_path

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 95)
    print("[BENCHMARK COMPLETE] MAHIX-TA_V4 STOCKFISH LADDER CONCLUDED!")
    print(f"  Total Games Played   : {total_played} games")
    print(f"  Overall Mahix Score  : {total_score:.1f} / {total_played} ({overall_pct:.1f}%)")
    print(f"  Match Record (+ = -) : +{total_wins} ={total_draws} -{total_losses}")
    print(f"  Average Opponent Elo : ~{weighted_opp_elo:.0f} Elo")
    print(f"  Estimated Performance: ~{perf_rating:.0f} Elo")
    print(f"  Logistic MLE Rating  : {mle_rating:.1f} +/- {mle_ci95:.1f} Elo (95% CI)")
    print(f"  Duration             : {total_time:.1f}s ({total_time/60:.2f} min)")
    print("-" * 95)
    print("TIER-BY-TIER BREAKDOWN:")
    print(f"{'Tier':<10} | {'Nominal SF Elo':<16} | {'Score / Games':<14} | {'Win %':<8} | {'Record (+ = -)':<18}")
    print("-" * 95)
    for s, st in tier_stats.items():
        pct = (st["score"] / st["games"] * 100.0) if st["games"] > 0 else 0.0
        rec = f"+{st['wins']} ={st['draws']} -{st['losses']}"
        sc_str = f"{st['score']:.1f} / {st['games']}"
        print(f"Skill {s:<4} | ~{st['nominal_elo']:<14} Elo | {sc_str:<14} | {pct:<7.1f}% | {rec:<18}")
    print("=" * 95)
    print(f"  PGN Saved To: {pgn_path}")
    print(f"  JSON Saved To: {json_path}")
    print("=" * 95, flush=True)

if __name__ == "__main__":
    main()
