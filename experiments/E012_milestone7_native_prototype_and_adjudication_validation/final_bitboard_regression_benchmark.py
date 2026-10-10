"""
Milestone 8 Readiness: Final Controlled Regression Benchmark of the Deployed Bitboard Encoder.
Evaluates both Baseline (piece_map dict allocation) and Deployed (64-bit bitboard bit-scan)
under 100% identical conditions across the frozen 10-position benchmark suite:
- Identical search budget: 225 ms wall-clock.
- Identical transposition table: clean 65,536-entry table per position.
- Logs exact nodes, NPS, completed depth, best-move, and evaluation score.
"""

import os
import sys
import time
import json
import chess
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from engine.evaluation.onnx_dlr_evaluator import ONNXDLRModel, PIECE_OFFSETS
from engine.evaluation.dlr_evaluator import DLREvaluator
from engine.search.alpha_beta import SearchEngine
from engine.tt.transposition_table import TranspositionTable

FROZEN_10_POSITIONS = [
    ("Startpos", chess.STARTING_FEN, "Standard Opening"),
    ("Ruy Lopez", "r1bqk2r/2ppbppp/p1n2n2/1p2p3/4P3/1B3N2/PPPP1PPP/RNBQR1K1 b kq - 3 7", "Middlegame Open"),
    ("Sicilian Najdorf", "rnbqkb1r/1p2pppp/p2p1n2/8/3NP3/2N5/PPP2PPP/R1BQKB1R w KQkq - 0 6", "Sharp Asymmetric"),
    ("French Defense", "rnbqkbnr/pppp1ppp/4p3/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2", "Solid Closed"),
    ("Tactical Fork", "r1bqkb1r/pppp1ppp/2n5/4p3/2B1n3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 5", "Tactical Pin/Fork"),
    ("Queen vs Rook Tactical", "8/8/5k2/8/8/2K5/4Q3/6r1 w - - 0 1", "Major Piece Tension"),
    ("Endgame KRPvKR", "8/5pk1/4p1p1/7p/7P/4P1P1/5PK1/8 w - - 0 45", "Rook & Pawn Endgame"),
    ("King Under Attack", "r1b2rk1/pp1p1ppp/2p5/4q3/2B5/5Q2/P1P2PPP/R3R1K1 b - - 1 15", "Back-Rank / King Threat"),
    ("King's Indian Classical", "rnbq1rk1/ppp1ppbp/3p1np1/8/2PPP3/2N2N2/PP2BPPP/R1BQK2R b KQkq - 1 6", "Complex Maneuvering"),
    ("Slav Chebanenko", "r1bqkb1r/pp1n1ppp/2p1pn2/3p4/2PP4/2N1PN2/PP3PPP/R1BQKB1R w KQkq - 1 6", "Pawn Structure Tension"),
]


class LegacyPieceMapONNXModel(ONNXDLRModel):
    """Old baseline using piece_map() dict allocation."""
    def _encode_into_buffer(self, board: chess.Board):
        buf = self._input_buffer[0]
        buf.fill(0.0)
        for sq, piece in board.piece_map().items():
            base = PIECE_OFFSETS.get((piece.piece_type, piece.color))
            if base is not None:
                buf[base + sq] = 1.0
        buf[768] = 1.0 if board.turn == chess.WHITE else -1.0
        buf[769] = 1.0 if board.has_kingside_castling_rights(chess.WHITE) else 0.0
        buf[770] = 1.0 if board.has_queenside_castling_rights(chess.WHITE) else 0.0
        buf[771] = 1.0 if board.has_kingside_castling_rights(chess.BLACK) else 0.0
        buf[772] = 1.0 if board.has_queenside_castling_rights(chess.BLACK) else 0.0


def run_benchmark():
    t1_onnx = os.path.join(PROJECT_ROOT, "experiments", "E009_compiled_inference_benchmark", "onnx_models", "dlr_t1.onnx")
    t4_onnx = os.path.join(PROJECT_ROOT, "experiments", "E009_compiled_inference_benchmark", "onnx_models", "dlr_t4.onnx")
    multi_onnx = os.path.join(PROJECT_ROOT, "experiments", "E009_compiled_inference_benchmark", "onnx_models", "dlr_multi.onnx")

    legacy_model = LegacyPieceMapONNXModel(t1_onnx, t4_onnx, multi_onnx)
    deployed_model = ONNXDLRModel(t1_onnx, t4_onnx, multi_onnx)  # Production bitboard encoder

    eval_legacy = DLREvaluator(legacy_model, thought_steps=1)
    eval_deployed = DLREvaluator(deployed_model, thought_steps=1)

    print("=" * 105)
    print("CONTROLLED REGRESSION BENCHMARK: LEGACY PIECE-MAP VS DEPLOYED BITBOARD ENCODER")
    print("Equal Conditions: 225 ms hard budget, fresh 65k TT per position, identical FEN suite")
    print("=" * 105)
    print(f"{'Position Name':22s} | {'Legacy NPS':10s} | {'Deploy NPS':10s} | {'Throughput':10s} | {'Legacy D':8s} | {'Deploy D':8s} | {'Move Agreement'}")
    print("-" * 105)

    legacy_nps_list = []
    deployed_nps_list = []
    move_agreements = 0

    results = []

    for name, fen, desc in FROZEN_10_POSITIONS:
        b1 = chess.Board(fen)
        b2 = chess.Board(fen)

        s1 = SearchEngine(eval_legacy, tt=TranspositionTable(16))
        s2 = SearchEngine(eval_deployed, tt=TranspositionTable(16))

        # Legacy search
        t0 = time.perf_counter()
        r1 = s1.search(b1, max_depth=10, time_limit=0.225)
        dt1 = time.perf_counter() - t0
        nps1 = int(r1.nodes / dt1) if dt1 > 0 else 0

        # Deployed bitboard search
        t0 = time.perf_counter()
        r2 = s2.search(b2, max_depth=10, time_limit=0.225)
        dt2 = time.perf_counter() - t0
        nps2 = int(r2.nodes / dt2) if dt2 > 0 else 0

        legacy_nps_list.append(nps1)
        deployed_nps_list.append(nps2)

        ratio = nps2 / nps1 if nps1 > 0 else 1.0
        agrees = (r1.best_move == r2.best_move)
        if agrees:
            move_agreements += 1

        print(
            f"{name:22s} | {nps1:6d} NPS  | {nps2:6d} NPS  | {ratio:6.2f}×     | "
            f"D{r1.depth:2d}      | D{r2.depth:2d}      | "
            f"{str(r1.best_move):8s} == {str(r2.best_move):8s} ({'MATCH' if agrees else 'DIFF'})"
        )

        results.append({
            "name": name,
            "fen": fen,
            "legacy_nodes": r1.nodes,
            "deployed_nodes": r2.nodes,
            "legacy_nps": nps1,
            "deployed_nps": nps2,
            "ratio": ratio,
            "legacy_depth": r1.depth,
            "deployed_depth": r2.depth,
            "legacy_move": str(r1.best_move),
            "deployed_move": str(r2.best_move),
            "agrees": agrees,
        })

    mean_legacy_nps = np.mean(legacy_nps_list)
    mean_deployed_nps = np.mean(deployed_nps_list)
    mean_ratio = mean_deployed_nps / mean_legacy_nps

    print("\n" + "=" * 105)
    print("REGRESSION BENCHMARK SUMMARY")
    print("=" * 105)
    print(f"Mean Legacy Search Speed:    {mean_legacy_nps:,.0f} NPS")
    print(f"Mean Deployed Search Speed:  {mean_deployed_nps:,.0f} NPS")
    print(f"Net End-to-End Speedup:      {mean_ratio:.2f}× Throughput Gain (+{((mean_ratio-1.0)*100):.1f}%)")
    print(f"Move Agreement Rate:         {move_agreements}/{len(FROZEN_10_POSITIONS)} ({move_agreements/len(FROZEN_10_POSITIONS)*100:.1f}%)")

    out_file = os.path.join(PROJECT_ROOT, "experiments", "E012_milestone7_native_prototype_and_adjudication_validation", "final_bitboard_regression_results.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump({
            "mean_legacy_nps": float(mean_legacy_nps),
            "mean_deployed_nps": float(mean_deployed_nps),
            "net_speedup": float(mean_ratio),
            "move_agreement_rate": float(move_agreements / len(FROZEN_10_POSITIONS)),
            "positions": results,
        }, f, indent=2)

    print(f"Saved regression results to: {out_file}")


if __name__ == "__main__":
    run_benchmark()
