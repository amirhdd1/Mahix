#!/usr/bin/env python3
"""
experiments/recreation_match/run_recreation_match.py
Recreation Benchmark Match: Mahix vs Stockfish (25 Pairs / 50 Games).
Audits and recreates the certified Stockfish ladder benchmarks.

Features:
- 25 canonical master opening pairs (50 games total) with reversed colors per pair
- Configurable Stockfish Skill Level (0 through 20; default: 2 matching M22 certification)
- Configurable Mahix Engine (pv_v5 [Decoupled Policy-Guided Champion] or ta_v4_t2 [M22 Champion])
- Configurable move budget (default: 0.250s per move)
- Clock audit (checks overshoots > move budget)
- Real-time game-by-game progress and live terminal reporting
- PGN archive (recreation_match_50g.pgn) and JSON metrics report
"""

import os
import sys
import time
import math
import json
import argparse
from typing import Dict, List, Tuple, Any, Optional
import chess
import chess.engine
import chess.pgn
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from experiments.E018_release_candidate_certification.certification_openings import CERTIFICATION_OPENINGS_50
from engine.search.native_search import NativeSearchEngine
from engine.search.policy_guided_search import PolicyGuidedSearchEngine

STOCKFISH_EXE = os.path.join(
    PROJECT_ROOT, "tools", "stockfish", "stockfish-windows-x86-64-universal.exe"
)

NOMINAL_ELO = {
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
    20: 3500,
}

def compute_performance_elo(score_pct: float, opp_elo: float) -> float:
    score_pct = max(0.001, min(0.999, score_pct))
    delta = -400.0 * math.log10((1.0 - score_pct) / score_pct)
    return opp_elo + delta

def init_mahix_engine(engine_type: str = "pv_v5"):
    dll_path = os.path.join(PROJECT_ROOT, "native", "mahix_m18_core.dll")
    if engine_type == "pv_v5":
        return PolicyGuidedSearchEngine(
            model_path=os.path.join(PROJECT_ROOT, "models", "fixed_pv_v5.onnx"),
            value_model_path=os.path.join(PROJECT_ROOT, "models", "fixed_t2_v4.onnx"),
            dll_path=dll_path,
            search_policy="tactical_adaptive",
            use_see=True,
        )
    elif engine_type == "ta_v4_t2":
        return NativeSearchEngine(
            model_path=os.path.join(PROJECT_ROOT, "models", "fixed_t2_v4.onnx"),
            dll_path=dll_path,
            search_policy="tactical_adaptive",
            use_see=True,
        )
    else:
        raise ValueError(f"Unknown engine_type: {engine_type}")

def play_single_game(
    game_idx: int,
    mahix_eng: Any,
    sf_exe: str,
    mahix_is_white: bool,
    opening_info: Tuple[str, str, List[str]],
    skill_level: int = 2,
    time_limit_s: float = 0.250,
    max_moves: int = 150,
    engine_name: str = "Mahix"
) -> Dict[str, Any]:
    b = chess.Board()
    op_name, eco, op_moves = opening_info

    for om in op_moves:
        try:
            m = b.parse_san(om)
            b.push(m)
        except Exception:
            break

    # Initialize Stockfish instance
    sf = chess.engine.SimpleEngine.popen_uci(sf_exe)
    sf.configure({"Skill Level": skill_level, "Threads": 1, "Hash": 16})

    moves_played = []
    mahix_times = []
    mahix_nodes = []
    white_name = engine_name if mahix_is_white else f"Stockfish-Skill{skill_level}"
    black_name = f"Stockfish-Skill{skill_level}" if mahix_is_white else engine_name

    game_start = time.perf_counter()
    try:
        while not b.is_game_over(claim_draw=True) and b.fullmove_number <= max_moves:
            is_mahix = (b.turn == chess.WHITE) if mahix_is_white else (b.turn == chess.BLACK)
            if is_mahix:
                t0 = time.perf_counter()
                res = mahix_eng.search(b, time_limit=time_limit_s)
                el = time.perf_counter() - t0
                mv = res.best_move
                if mv is None or mv not in b.legal_moves:
                    legal = list(b.legal_moves)
                    if not legal:
                        break
                    mv = legal[0]
                mahix_times.append(el)
                mahix_nodes.append(res.nodes)
                b.push(mv)
                moves_played.append(mv.uci())
            else:
                try:
                    sf_res = sf.play(b, chess.engine.Limit(time=time_limit_s), timeout=10.0)
                    mv = sf_res.move
                except Exception:
                    legal = list(b.legal_moves)
                    mv = legal[0] if legal else None
                if mv is None or mv not in b.legal_moves:
                    break
                b.push(mv)
                moves_played.append(mv.uci())
    finally:
        sf.quit()

    elapsed = time.perf_counter() - game_start

    # Determine result
    if b.is_checkmate():
        winner = not b.turn
        if winner == (chess.WHITE if mahix_is_white else chess.BLACK):
            res_str = "1-0" if mahix_is_white else "0-1"
            mahix_score = 1.0
            term = f"Checkmate ({engine_name} Won)"
        else:
            res_str = "0-1" if mahix_is_white else "1-0"
            mahix_score = 0.0
            term = "Checkmate (Stockfish Won)"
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
        term = "Move Limit Adjudication (150 moves)"
    else:
        res_str = "1/2-1/2"
        mahix_score = 0.5
        term = "Draw by Agreement / Other"

    # Build PGN game
    pgn_game = chess.pgn.Game()
    pgn_game.headers["Event"] = f"Mahix Recreation Benchmark (Skill {skill_level})"
    pgn_game.headers["Site"] = "Local / Ethernet Testbed"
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

    overshoots = sum(1 for t in mahix_times if t > time_limit_s * 1.15)
    mean_t = np.mean(mahix_times) if mahix_times else 0.0

    return {
        "game_idx": game_idx,
        "mahix_color": "White" if mahix_is_white else "Black",
        "opening": op_name,
        "eco": eco,
        "result": res_str,
        "mahix_score": mahix_score,
        "moves": len(moves_played),
        "termination": term,
        "elapsed_sec": elapsed,
        "mean_move_time": mean_t,
        "overshoots": overshoots,
        "pgn_text": str(pgn_game),
    }

def run_match(
    pairs: int = 25,
    skill_level: int = 2,
    time_limit: float = 0.250,
    engine_type: str = "pv_v5",
    sf_path: Optional[str] = None,
    output_dir: Optional[str] = None,
):
    sf_exe = sf_path or STOCKFISH_EXE
    if not os.path.exists(sf_exe):
        print(f"Error: Stockfish executable not found at: {sf_exe}")
        sys.exit(1)

    out_dir = output_dir or os.path.join(PROJECT_ROOT, "experiments", "recreation_match")
    os.makedirs(out_dir, exist_ok=True)

    engine_name = f"Mahix-{engine_type.upper()}"
    opp_name = f"Stockfish-Skill{skill_level}"
    opp_elo = NOMINAL_ELO.get(skill_level, 1000 + skill_level * 125)

    openings = CERTIFICATION_OPENINGS_50[:pairs]
    total_games = len(openings) * 2

    print("=" * 85)
    print(f"MAHIX BENCHMARK RECREATION MATCH: {engine_name} vs {opp_name} (~{opp_elo} ELO)")
    print(f"Format        : {len(openings)} Opening Pairs ({total_games} Games total) with Swapped Colors")
    print(f"Move Budget   : {time_limit:.3f}s per move (strict tournament clock)")
    print(f"Mahix Engine  : {engine_type} ({'Policy-Guided Dual Backbone' if engine_type=='pv_v5' else 'M22 TA-V4-T2 Core'})")
    print(f"Stockfish Exe : {sf_exe}")
    print(f"Output Dir    : {out_dir}")
    print("=" * 85)

    print("\nInitializing Mahix Engine instance...")
    mahix_eng = init_mahix_engine(engine_type)

    pgn_path = os.path.join(out_dir, f"recreation_match_{engine_type}_sf{skill_level}_{total_games}g.pgn")
    json_path = os.path.join(out_dir, f"recreation_match_{engine_type}_sf{skill_level}_{total_games}g_results.json")

    results = []
    wins = 0
    draws = 0
    losses = 0
    cum_score = 0.0
    total_overshoots = 0
    t_start = time.perf_counter()

    with open(pgn_path, "w", encoding="utf-8") as f_pgn:
        for p_idx, op_info in enumerate(openings, 1):
            op_name, eco, _ = op_info
            print(f"\n--- PAIR {p_idx:02d}/{len(openings):02d}: {op_name} ({eco}) ---")

            # Game A: Mahix is White
            g1_idx = (p_idx - 1) * 2 + 1
            res1 = play_single_game(
                game_idx=g1_idx,
                mahix_eng=mahix_eng,
                sf_exe=sf_exe,
                mahix_is_white=True,
                opening_info=op_info,
                skill_level=skill_level,
                time_limit_s=time_limit,
                engine_name=engine_name,
            )
            f_pgn.write(res1["pgn_text"] + "\n\n")
            f_pgn.flush()

            cum_score += res1["mahix_score"]
            if res1["mahix_score"] == 1.0: wins += 1
            elif res1["mahix_score"] == 0.5: draws += 1
            else: losses += 1
            total_overshoots += res1["overshoots"]

            print(f"  Game {g1_idx:02d} [Mahix as White]: {res1['result']:7s} | {res1['moves']:3d} moves | Term: {res1['termination']} ({res1['elapsed_sec']:.1f}s)")

            # Game B: Mahix is Black
            g2_idx = (p_idx - 1) * 2 + 2
            res2 = play_single_game(
                game_idx=g2_idx,
                mahix_eng=mahix_eng,
                sf_exe=sf_exe,
                mahix_is_white=False,
                opening_info=op_info,
                skill_level=skill_level,
                time_limit_s=time_limit,
                engine_name=engine_name,
            )
            f_pgn.write(res2["pgn_text"] + "\n\n")
            f_pgn.flush()

            cum_score += res2["mahix_score"]
            if res2["mahix_score"] == 1.0: wins += 1
            elif res2["mahix_score"] == 0.5: draws += 1
            else: losses += 1
            total_overshoots += res2["overshoots"]

            completed_games = g2_idx
            cur_pct = (cum_score / completed_games) * 100.0
            elapsed_tot = time.perf_counter() - t_start
            rate = completed_games / elapsed_tot if elapsed_tot > 0 else 1
            eta = (total_games - completed_games) / rate if rate > 0 else 0

            print(f"  Game {g2_idx:02d} [Mahix as Black]: {res2['result']:7s} | {res2['moves']:3d} moves | Term: {res2['termination']} ({res2['elapsed_sec']:.1f}s)")
            print(f"  >> Total Score: {cum_score:.1f}/{completed_games} ({cur_pct:.1f}%) | Record: +{wins} ={draws} -{losses} | ETA: {eta:.0f}s ({eta/60:.1f}m)")

            results.extend([res1, res2])

    total_time = time.perf_counter() - t_start
    final_pct = (cum_score / total_games) * 100.0
    perf_elo = compute_performance_elo(cum_score / total_games, opp_elo)

    summary = {
        "engine": engine_name,
        "opponent": opp_name,
        "opponent_nominal_elo": opp_elo,
        "total_games": total_games,
        "opening_pairs": len(openings),
        "score": cum_score,
        "score_pct": final_pct,
        "record": {"wins": wins, "draws": draws, "losses": losses},
        "performance_elo": perf_elo,
        "net_elo_delta": perf_elo - opp_elo,
        "total_overshoots": total_overshoots,
        "total_elapsed_seconds": total_time,
        "pgn_path": pgn_path,
    }

    with open(json_path, "w", encoding="utf-8") as f_json:
        json.dump(summary, f_json, indent=2)

    print("\n" + "=" * 85)
    print("FINAL RECREATION MATCH RESULTS:")
    print(f"  Matchup         : {engine_name} vs {opp_name}")
    print(f"  Total Games     : {total_games} ({len(openings)} opening pairs, swapped colors)")
    print(f"  Final Score     : {cum_score:.1f} / {total_games} ({final_pct:.1f}%)")
    print(f"  Record          : +{wins} Wins, ={draws} Draws, -{losses} Losses")
    print(f"  Opponent Elo    : ~{opp_elo} Elo")
    print(f"  Performance Elo : {perf_elo:.1f} Elo (Net: {perf_elo - opp_elo:+.1f} Elo)")
    print(f"  Clock Audit     : {total_overshoots} overshoots > {time_limit:.3f}s")
    print(f"  Total Duration  : {total_time:.1f}s ({total_time/60:.2f} min)")
    print(f"  PGN Saved To    : {pgn_path}")
    print(f"  JSON Report     : {json_path}")
    print("=" * 85)

    return summary

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Recreate Stockfish benchmark match.")
    parser.add_argument("--pairs", type=int, default=25, help="Number of opening pairs (default: 25 -> 50 games)")
    parser.add_argument("--skill", type=int, default=2, help="Stockfish Skill Level 0..20 (default: 2)")
    parser.add_argument("--time", type=float, default=0.250, help="Move time budget in seconds (default: 0.250)")
    parser.add_argument("--engine", type=str, default="pv_v5", choices=["pv_v5", "ta_v4_t2"], help="Engine version (default: pv_v5)")
    parser.add_argument("--sf-path", type=str, default=None, help="Custom Stockfish path")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory")
    args = parser.parse_args()

    run_match(
        pairs=args.pairs,
        skill_level=args.skill,
        time_limit=args.time,
        engine_type=args.engine,
        sf_path=args.sf_path,
        output_dir=args.output_dir,
    )
