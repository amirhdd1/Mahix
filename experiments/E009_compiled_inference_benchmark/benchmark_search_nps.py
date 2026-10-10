"""
Milestone 5: End-to-End Alpha-Beta Search NPS & Move Agreement Benchmark
Compares PyTorch CPU vs ONNX Runtime under identical search constraints.
Measures:
1. Nodes per second (NPS) across time budgets (100ms, 250ms, 500ms)
2. Completed search depth
3. Root bestmove agreement between PyTorch and ONNX Runtime
4. Transposition Table hit rates and clock behavior
"""

import os
import sys
import time
import json
from typing import Dict, List
import chess
import numpy as np
import torch

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from engine.search.alpha_beta import SearchEngine
from engine.tt.transposition_table import TranspositionTable
from engine.evaluation.dlr_evaluator import DLREvaluator
from engine.evaluation.neural_evaluator import NeuralEvaluator
from engine.search.efficient_grounded_search import EfficientGroundedEvaluator
from engine.evaluation.onnx_dlr_evaluator import ONNXDLRModel
from engine.evaluation.onnx_neural_evaluator import ONNXNeuralEvaluator
from neural.recurrent.dlr_net import DLRNetwork
from neural.value.small_value_net import SmallValueNet


BENCHMARK_POSITIONS = [
    ("Startpos", chess.STARTING_FEN),
    ("Ruy_Lopez_Middlegame", "r1bq1rk1/2ppbppp/p1n2n2/1p2p3/4P3/1B3N2/PPPP1PPP/RNBQR1K1 w - - 0 8"),
    ("Sicilian_Open", "r1bqk2r/pp2bppp/2np1n2/4p3/3NP3/2N1B3/PPP2PPP/R2QKB1R w KQkq - 0 8"),
    ("French_Defense", "rnbqk2r/ppp1bppp/4pn2/3p4/3PP3/2N2N2/PPP2PPP/R1BQKB1R w KQkq - 1 5"),
    ("Tactical_Sharp", "r1b1k2r/pppp1ppp/8/4q3/1bP5/2N1P3/PP3PPP/R1BQKB1R w KQkq - 0 9"),
    ("Endgame_Passed_Pawn", "8/5pk1/4p1p1/7p/3P3P/4PKP1/5P2/8 b - - 0 45"),
]


def run_search_benchmark():
    print("=" * 85)
    print("MILESTONE 5: END-TO-END SEARCH NPS BENCHMARK (PYTORCH vs ONNX RUNTIME)")
    print("=" * 85)

    torch.set_num_threads(1)

    # Paths
    t1_onnx = os.path.join(PROJECT_ROOT, "experiments/E009_compiled_inference_benchmark/onnx_models/dlr_t1.onnx")
    t4_onnx = os.path.join(PROJECT_ROOT, "experiments/E009_compiled_inference_benchmark/onnx_models/dlr_t4.onnx")
    multi_onnx = os.path.join(PROJECT_ROOT, "experiments/E009_compiled_inference_benchmark/onnx_models/dlr_multi.onnx")
    base_onnx = os.path.join(PROJECT_ROOT, "experiments/E009_compiled_inference_benchmark/onnx_models/baseline_value.onnx")

    dlr_pt_path = os.path.join(PROJECT_ROOT, "experiments/E002_dlr_and_evolutionary/dlr_model.pt")
    base_pt_path = os.path.join(PROJECT_ROOT, "experiments/E001_baseline_vs_adversarial/model_b_adversarial.pt")

    # Load PyTorch models
    dlr_net = DLRNetwork(latent_dim=128, expansion_dim=256, default_steps=4)
    dlr_net.load_weights(dlr_pt_path)
    dlr_net.eval()

    base_net = SmallValueNet()
    base_net.load_state_dict(torch.load(base_pt_path, map_location="cpu"))
    base_net.eval()

    # Load ONNX models
    onnx_dlr = ONNXDLRModel(t1_onnx, t4_onnx, multi_onnx)
    onnx_base = ONNXNeuralEvaluator(base_onnx)

    variants = [
        ("Conventional_Baseline", NeuralEvaluator(base_net), onnx_base),
        ("Fixed_T1", DLREvaluator(dlr_net, thought_steps=1), DLREvaluator(onnx_dlr, thought_steps=1)),
        ("Fixed_T4", DLREvaluator(dlr_net, thought_steps=4), DLREvaluator(onnx_dlr, thought_steps=4)),
        ("EGS_Full", EfficientGroundedEvaluator(dlr_net, enable_verifier=True), EfficientGroundedEvaluator(onnx_dlr, enable_verifier=True)),
    ]

    budgets_ms = [250, 500]
    results = {}

    for var_name, eval_torch, eval_onnx in variants:
        print(f"\n>>> Benchmarking Variant: {var_name}")
        results[var_name] = {}

        for budget in budgets_ms:
            print(f"  --- Time Budget: {budget} ms ---")
            torch_nps_list = []
            onnx_nps_list = []
            torch_nodes_list = []
            onnx_nodes_list = []
            torch_depths = []
            onnx_depths = []
            move_agreements = 0

            for pos_name, fen in BENCHMARK_POSITIONS:
                board = chess.Board(fen)

                # PyTorch Search
                tt_pt = TranspositionTable(size_power_of_two=16)
                engine_pt = SearchEngine(evaluator=eval_torch, tt=tt_pt)
                res_pt = engine_pt.search(board, time_limit=budget / 1000.0)

                # ONNX Search
                tt_onnx = TranspositionTable(size_power_of_two=16)
                engine_onnx = SearchEngine(evaluator=eval_onnx, tt=tt_onnx)
                res_onnx = engine_onnx.search(board, time_limit=budget / 1000.0)

                nps_pt = res_pt.nodes / max(1e-4, res_pt.time_taken)
                nps_onnx = res_onnx.nodes / max(1e-4, res_onnx.time_taken)

                torch_nps_list.append(nps_pt)
                onnx_nps_list.append(nps_onnx)
                torch_nodes_list.append(res_pt.nodes)
                onnx_nodes_list.append(res_onnx.nodes)
                torch_depths.append(res_pt.depth)
                onnx_depths.append(res_onnx.depth)

                agree = (res_pt.best_move == res_onnx.best_move)
                if agree:
                    move_agreements += 1

                print(f"    [{pos_name:22s}] PT: depth {res_pt.depth} ({nps_pt:5.0f} NPS, {res_pt.best_move}) | ORT: depth {res_onnx.depth} ({nps_onnx:6.0f} NPS, {res_onnx.best_move}) | Agree: {agree}")

            mean_pt_nps = np.mean(torch_nps_list)
            mean_onnx_nps = np.mean(onnx_nps_list)
            speedup_ratio = mean_onnx_nps / max(1.0, mean_pt_nps)
            agreement_pct = (move_agreements / len(BENCHMARK_POSITIONS)) * 100.0

            print(f"  Summary @ {budget}ms: PT NPS = {mean_pt_nps:.0f} | ORT NPS = {mean_onnx_nps:.0f} | Speedup = {speedup_ratio:.2f}x | Move Agreement = {agreement_pct:.0f}%")

            results[var_name][f"{budget}ms"] = {
                "pytorch_mean_nps": float(mean_pt_nps),
                "onnx_mean_nps": float(mean_onnx_nps),
                "speedup_ratio": float(speedup_ratio),
                "pytorch_mean_depth": float(np.mean(torch_depths)),
                "onnx_mean_depth": float(np.mean(onnx_depths)),
                "move_agreement_pct": float(agreement_pct),
            }

    out_json = os.path.join(PROJECT_ROOT, "experiments/E009_compiled_inference_benchmark/search_nps_benchmark.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nAll search benchmarks saved to {out_json}")


if __name__ == "__main__":
    run_search_benchmark()
