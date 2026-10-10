"""
Audit move-cap policy and collect search-cost telemetry for Milestone 5 Matchup 2.
1. Replays all 56 adjudicated games (ply 240) in Matchup 2 to evaluate position, material, and win/draw status at truncation.
2. Runs search-cost telemetry comparing Mahix-EGS-Full vs Tactical-Adaptive across representative positions at 250 ms.
"""

import os
import sys
import time
import json
import chess
import chess.engine
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from engine.evaluation.onnx_dlr_evaluator import ONNXDLRModel
from engine.search.efficient_grounded_search import EfficientGroundedEvaluator
from engine.search.alpha_beta import SearchEngine
from engine.tt.transposition_table import TranspositionTable

from experiments.E010_powered_paired_tournaments.openings import TOURNAMENT_OPENINGS_50

def audit_move_cap():
    m2_path = os.path.join(PROJECT_ROOT, "experiments", "E010_powered_paired_tournaments", "matchup2_egs_vs_tactical_adaptive_results.json")
    with open(m2_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    print("=" * 80)
    print("MOVE-CAP ADJUDICATION AUDIT (MATCHUP 2: 56 GAMES ADJUDICATED AT PLY 240)")
    print("=" * 80)

    adjudicated_games = []
    
    piece_values = {
        chess.PAWN: 1,
        chess.KNIGHT: 3,
        chess.BISHOP: 3,
        chess.ROOK: 5,
        chess.QUEEN: 9,
        chess.KING: 0,
    }

    for p in data["pair_results"]:
        pair_idx = p["pair_index"] - 1
        _, _, op_moves = TOURNAMENT_OPENINGS_50[pair_idx]
        
        for g_idx, g in [(1, p["game1"]), (2, p["game2"])]:
            if g["termination"] == "max_moves_adjudication":
                board = chess.Board()
                for op_m in op_moves:
                    try:
                        board.push_san(op_m)
                    except Exception:
                        board.push(chess.Move.from_uci(op_m))
                for san in g["moves"]:
                    board.push_san(san)
                
                # Material count
                white_mat = sum(len(board.pieces(pt, chess.WHITE)) * val for pt, val in piece_values.items())
                black_mat = sum(len(board.pieces(pt, chess.BLACK)) * val for pt, val in piece_values.items())
                mat_diff = white_mat - black_mat # positive: White ahead
                
                # Which engine was White / Black?
                white_eng = g["white"]
                black_eng = g["black"]
                
                # Material advantage for Engine A (EGS-Full)
                egs_mat_diff = mat_diff if "EGS-Full" in white_eng else -mat_diff
                
                adjudicated_games.append({
                    "pair": p["pair_index"],
                    "opening": p["opening_name"],
                    "game": g_idx,
                    "white": white_eng,
                    "black": black_eng,
                    "halfmove_clock": board.halfmove_clock,
                    "white_mat": white_mat,
                    "black_mat": black_mat,
                    "mat_diff": mat_diff,
                    "egs_mat_diff": egs_mat_diff,
                    "total_pieces": len(board.piece_map()),
                    "fen": board.fen(),
                })

    print(f"Total Adjudicated Games: {len(adjudicated_games)}")
    
    egs_ahead = sum(1 for g in adjudicated_games if g["egs_mat_diff"] >= 2)
    tac_ahead = sum(1 for g in adjudicated_games if g["egs_mat_diff"] <= -2)
    equal_mat = sum(1 for g in adjudicated_games if abs(g["egs_mat_diff"]) < 2)
    
    print(f"Material Breakdown at Ply 240 (Move 120):")
    print(f"  Material Equal (difference < 2 pawns): {equal_mat} ({equal_mat/len(adjudicated_games)*100:.1f}%)")
    print(f"  Tactical-Adaptive Ahead (>= +2 pawns):  {tac_ahead} ({tac_ahead/len(adjudicated_games)*100:.1f}%)")
    print(f"  Mahix-EGS-Full Ahead (>= +2 pawns):     {egs_ahead} ({egs_ahead/len(adjudicated_games)*100:.1f}%)")
    
    halfmoves = [g["halfmove_clock"] for g in adjudicated_games]
    print(f"Halfmove Clock Distribution at Ply 240: mean={np.mean(halfmoves):.1f}, min={min(halfmoves)}, max={max(halfmoves)}")
    print(f"  Games with halfmove_clock >= 40 (near 50-move rule): {sum(1 for h in halfmoves if h >= 40)}")
    print(f"  Games with halfmove_clock < 20 (frequent pawn moves/captures): {sum(1 for h in halfmoves if h < 20)}")
    
    total_pcs = [g["total_pieces"] for g in adjudicated_games]
    print(f"Total Remaining Pieces on Board: mean={np.mean(total_pcs):.1f} pieces (min {min(total_pcs)}, max {max(total_pcs)})")
    
    # Sample 5 endgames
    print("\nSample 5 Adjudicated Endgames at Move 120:")
    for g in adjudicated_games[:5]:
        print(f"  Pair {g['pair']:02d} ({g['opening']}) Game {g['game']}: White={g['white'][:18]} | Mat: W {g['white_mat']} - B {g['black_mat']} | EGS Delta: {g['egs_mat_diff']:+d} | Halfmoves: {g['halfmove_clock']} | Pieces: {g['total_pieces']}")
        print(f"    FEN: {g['fen']}")

    return adjudicated_games


def audit_search_cost():
    print("\n" + "=" * 80)
    print("SEARCH-COST & TELEMETRY AUDIT: EGS-FULL VS TACTICAL-ADAPTIVE @ 250 MS")
    print("=" * 80)

    # Initialize ONNX models
    t1_onnx = os.path.join(PROJECT_ROOT, "experiments", "E009_compiled_inference_benchmark", "onnx_models", "dlr_t1.onnx")
    t4_onnx = os.path.join(PROJECT_ROOT, "experiments", "E009_compiled_inference_benchmark", "onnx_models", "dlr_t4.onnx")
    multi_onnx = os.path.join(PROJECT_ROOT, "experiments", "E009_compiled_inference_benchmark", "onnx_models", "dlr_multi.onnx")
    
    onnx_dlr = ONNXDLRModel(t1_onnx, t4_onnx, multi_onnx)
    
    eval_egs = EfficientGroundedEvaluator(onnx_dlr, enable_verifier=True)
    eval_tac = EfficientGroundedEvaluator(onnx_dlr, enable_verifier=False, tactical_only_adaptive=True)
    
    test_positions = [
        ("Starting Position (Quiet)", chess.STARTING_FEN),
        ("Ruy Lopez Middlegame (Tactical Tension)", "r1bqk2r/2ppbppp/p1n2n2/1p2p3/4P3/1B3N2/PPPP1PPP/RNBQR1K1 b kq - 3 7"),
        ("Tactical Fork Position", "r1bqkb1r/pppp1ppp/2n5/4p3/2B1n3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 5"),
        ("Complex Endgame", "8/5pk1/4p1p1/7p/7P/4P1P1/5PK1/8 w - - 0 45"),
        ("Queen vs Rook Tactical", "2r3k1/5ppp/8/8/8/8/5PPP/1Q4K1 w - - 0 1"),
        ("King Under Attack", "r1b2rk1/pp1p1ppp/2n1p3/q7/2P1n3/2P1BN2/P1Q1PPPP/R3KB1R w KQ - 4 10"),
    ]

    results = []

    for name, fen in test_positions:
        print(f"\nEvaluating: {name}")
        board = chess.Board(fen)
        
        # 1. Mahix-EGS-Full
        eval_egs.reset_stats()
        tt_egs = TranspositionTable(size_power_of_two=16)
        searcher_egs = SearchEngine(evaluator=eval_egs, tt=tt_egs)
        
        t0 = time.perf_counter()
        res_egs = searcher_egs.search(board, max_depth=10, time_limit=0.225)
        dt_egs = (time.perf_counter() - t0) * 1000.0
        stats_egs = eval_egs.get_profiling_stats()
        
        # 2. Tactical-Adaptive
        eval_tac.reset_stats()
        tt_tac = TranspositionTable(size_power_of_two=16)
        searcher_tac = SearchEngine(evaluator=eval_tac, tt=tt_tac)
        
        t0 = time.perf_counter()
        res_tac = searcher_tac.search(board, max_depth=10, time_limit=0.225)
        dt_tac = (time.perf_counter() - t0) * 1000.0
        stats_tac = eval_tac.get_profiling_stats()
        
        depth_egs = res_egs.depth
        nodes_egs = res_egs.nodes
        nps_egs = int(nodes_egs / (dt_egs / 1000.0)) if dt_egs > 0 else 0
        
        depth_tac = res_tac.depth
        nodes_tac = res_tac.nodes
        nps_tac = int(nodes_tac / (dt_tac / 1000.0)) if dt_tac > 0 else 0
        
        depth_ratio = depth_tac - depth_egs
        nps_ratio = nps_tac / max(1, nps_egs)
        
        print(f"  EGS-Full:          Depth={depth_egs} | Nodes={nodes_egs:4d} | NPS={nps_egs:5d} | Move={res_egs.best_move} | Score={res_egs.score:+5d} cp | Verifier Calls={stats_egs['verifier_trigger_pct']:.1f}% ({stats_egs['verifier_time_ms']:.1f}ms)")
        print(f"  Tactical-Adaptive: Depth={depth_tac} | Nodes={nodes_tac:4d} | NPS={nps_tac:5d} | Move={res_tac.best_move} | Score={res_tac.score:+5d} cp | Verifier Calls=0.0% (0.0ms)")
        print(f"  Delta:             Depth Advantage = {depth_ratio:+d} plies | NPS Speedup = {nps_ratio:.2f}x")
        
        results.append({
            "name": name,
            "fen": fen,
            "egs": {
                "depth": depth_egs,
                "nodes": nodes_egs,
                "nps": nps_egs,
                "move": res_egs.best_move.uci() if res_egs.best_move else None,
                "score": res_egs.score,
                "verifier_calls": stats_egs["falsifications"],
                "verifier_time_ms": stats_egs["verifier_time_ms"],
                "eval_count": stats_egs["total_evals"],
            },
            "tactical_adaptive": {
                "depth": depth_tac,
                "nodes": nodes_tac,
                "nps": nps_tac,
                "move": res_tac.best_move.uci() if res_tac.best_move else None,
                "score": res_tac.score,
                "eval_count": stats_tac["total_evals"],
            },
            "depth_delta": depth_ratio,
            "nps_ratio": nps_ratio,
        })

    out_file = os.path.join(PROJECT_ROOT, "experiments", "E010_powered_paired_tournaments", "telemetry_audit.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved telemetry audit to: {out_file}")

if __name__ == "__main__":
    audit_move_cap()
    audit_search_cost()
