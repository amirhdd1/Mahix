"""
Milestone 6 Objective 2: Search Hot-Path Profiling.
Profiles CPU time allocation across:
1. Move generation and board manipulation (python-chess)
2. Transposition table and Zobrist hashing
3. Move ordering heuristics (MVV-LVA, history, killers)
4. Alpha-Beta and Quiescence search control
5. ONNX Runtime neural evaluation
"""

import os
import sys
import time
import cProfile
import pstats
import io
import json
import chess
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from engine.evaluation.onnx_dlr_evaluator import ONNXDLRModel
from engine.evaluation.dlr_evaluator import DLREvaluator
from engine.search.alpha_beta import SearchEngine
from engine.tt.transposition_table import TranspositionTable
from experiments.E010_powered_paired_tournaments.openings import TOURNAMENT_OPENINGS_50

def run_hotpath_profiling():
    t1_onnx = os.path.join(PROJECT_ROOT, "experiments", "E009_compiled_inference_benchmark", "onnx_models", "dlr_t1.onnx")
    t4_onnx = os.path.join(PROJECT_ROOT, "experiments", "E009_compiled_inference_benchmark", "onnx_models", "dlr_t4.onnx")
    multi_onnx = os.path.join(PROJECT_ROOT, "experiments", "E009_compiled_inference_benchmark", "onnx_models", "dlr_multi.onnx")
    
    onnx_dlr = ONNXDLRModel(t1_onnx, t4_onnx, multi_onnx)
    evaluator_t1 = DLREvaluator(onnx_dlr, thought_steps=1)
    
    # Representative test positions
    positions = [
        ("Startpos", chess.STARTING_FEN),
        ("Ruy Lopez", "r1bqk2r/2ppbppp/p1n2n2/1p2p3/4P3/1B3N2/PPPP1PPP/RNBQR1K1 b kq - 3 7"),
        ("Sicilian Najdorf", "rnbqkb1r/1p2pppp/p2p1n2/8/3NP3/2N5/PPP2PPP/R1BQKB1R w KQkq - 0 6"),
        ("French Defense", "rnbqkbnr/pppp1ppp/4p3/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"),
        ("Endgame KRPvKR", "8/5pk1/4p1p1/7p/7P/4P1P1/5PK1/8 w - - 0 45"),
        ("Tactical Fork", "r1bqkb1r/pppp1ppp/2n5/4p3/2B1n3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 5"),
    ]

    print("=" * 80)
    print("PROFILING FIXED-T1 SEARCH HOT PATH (250 MS SEARCHES)")
    print("=" * 80)

    pr = cProfile.Profile()
    pr.enable()

    total_nodes = 0
    total_time = 0.0

    for name, fen in positions:
        board = chess.Board(fen)
        tt = TranspositionTable(size_power_of_two=16)
        searcher = SearchEngine(evaluator=evaluator_t1, tt=tt)
        
        t0 = time.perf_counter()
        res = searcher.search(board, max_depth=10, time_limit=0.225)
        dt = time.perf_counter() - t0
        
        total_nodes += res.nodes
        total_time += dt
        print(f"  {name:18s} | Completed Depth: {res.depth:2d} | Nodes: {res.nodes:5d} | NPS: {int(res.nodes/dt):5d} | Move: {res.best_move}")

    pr.disable()

    print("\n" + "=" * 80)
    print(f"OVERALL SEARCH STATS: {total_nodes} nodes searched in {total_time:.3f}s ({int(total_nodes/total_time)} NPS)")
    print("=" * 80)

    s = io.StringIO()
    ps = pstats.Stats(pr, stream=s).sort_stats("cumulative")
    ps.print_stats(35)
    profile_cumulative_str = s.getvalue()

    s_t = io.StringIO()
    ps_t = pstats.Stats(pr, stream=s_t).sort_stats("tottime")
    ps_t.print_stats(35)
    profile_tottime_str = s_t.getvalue()

    print("\nTOP 30 FUNCTIONS BY CUMULATIVE TIME:")
    print("-" * 80)
    for line in profile_cumulative_str.splitlines()[:35]:
        print(line)

    print("\nTOP 30 FUNCTIONS BY TOTAL INTERNAL (SELF) TIME:")
    print("-" * 80)
    for line in profile_tottime_str.splitlines()[:35]:
        print(line)

    # Breakdown by category
    categories = {
        "Python Board Manipulation & Legality": ["push", "pop", "legal_moves", "is_capture", "gives_check", "is_check", "is_game_over"],
        "Move Ordering & Heuristics": ["_get_ordered_moves", "_score_move"],
        "Alpha-Beta & Quiescence Recursion": ["_negamax", "_quiescence", "search"],
        "Transposition Table & Hashing": ["probe", "store", "get_hash", "polyglot"],
        "Neural Inference (ONNX Runtime)": ["evaluate_board", "run", "onnx", "predict"],
    }

    # Save summary
    out_dir = os.path.join(PROJECT_ROOT, "experiments", "E011_milestone6_tournament_and_search_optimization")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "hotpath_profile.txt"), "w", encoding="utf-8") as f:
        f.write("=== CUMULATIVE TIME ===\n" + profile_cumulative_str + "\n\n=== TOTAL SELF TIME ===\n" + profile_tottime_str)

    print(f"\nSaved profile details to: {os.path.join(out_dir, 'hotpath_profile.txt')}")

if __name__ == "__main__":
    run_hotpath_profiling()
