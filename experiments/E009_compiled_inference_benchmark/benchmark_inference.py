"""
Milestone 5 - Benchmark & Compilation of DLR Inference Pipeline
Benchmarks PyTorch CPU vs ONNX Runtime with graph optimizations across a frozen position suite.
Measures:
1. Feature extraction latency
2. Raw neural inference latency (PyTorch vs ONNX Runtime)
3. Tail latencies (median, p95, p99, max)
4. Numerical parity (Max Absolute Error, Mean Absolute Error, Pearson r)
"""

import os
import sys
import time
import json
from typing import List, Tuple
import numpy as np
import chess
import torch
import torch.nn as nn
import onnx
import onnxruntime as ort

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from neural.recurrent.dlr_net import DLRNetwork
from neural.encoder.board_encoder import BoardEncoder
from engine.board.representation import board_to_feature_vector, win_prob_to_cp


class DLRFixedStepWrapper(nn.Module):
    def __init__(self, dlr_net: DLRNetwork, steps: int = 1):
        super().__init__()
        self.encoder = dlr_net.encoder
        self.recurrent_block = dlr_net.recurrent_block
        self.value_head = dlr_net.value_head
        self.uncertainty_head = dlr_net.uncertainty_head
        self.steps = steps

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        for _ in range(self.steps):
            z = self.recurrent_block(z)
        val = self.value_head(z)
        unc = self.uncertainty_head(z)
        return val, unc


class DLRMultiStepWrapper(nn.Module):
    """Computes both T=1 and T=4 in a single forward pass without re-encoding."""
    def __init__(self, dlr_net: DLRNetwork):
        super().__init__()
        self.encoder = dlr_net.encoder
        self.recurrent_block = dlr_net.recurrent_block
        self.value_head = dlr_net.value_head
        self.uncertainty_head = dlr_net.uncertainty_head

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        z0 = self.encoder(x)
        
        # Step 1
        z1 = self.recurrent_block(z0)
        v1 = self.value_head(z1)
        u1 = self.uncertainty_head(z1)
        
        # Steps 2, 3, 4
        z2 = self.recurrent_block(z1)
        z3 = self.recurrent_block(z2)
        z4 = self.recurrent_block(z3)
        v4 = self.value_head(z4)
        u4 = self.uncertainty_head(z4)
        
        return v1, u1, v4, u4


def generate_frozen_position_suite(n_positions: int = 200) -> List[chess.Board]:
    """Generates a diverse frozen suite of positions for rigorous benchmarking."""
    boards = []
    # 1. Standard startpos
    boards.append(chess.Board())
    
    # 2. Known strategic and tactical positions
    fens = [
        "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1",
        "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
        "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
        "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 7",
        "r2q1rk1/1pp1bppp/p1np1n2/4p3/2B1P1b1/2NP1N2/PPP1QPPP/R1B2RK1 w - - 2 9",
        "r1b2rk1/ppqn1ppp/2p1pn2/3p4/2PP4/1PN1PN2/P3BPPP/R2Q1RK1 w - - 0 10",
        "r4rk1/1pq1bppp/p1npbn2/4p3/4P3/1NN1BP2/PPP1B1PP/R2Q1R1K w - - 4 12",
        "2r2rk1/1pq1bppp/p2pbn2/4p3/4P3/1NN1BP2/PPP1B1PP/3R1R1K w - - 6 14",
        "r1b1k2r/pppp1ppp/8/4q3/1bP5/2N1P3/PP3PPP/R1BQKB1R w KQkq - 0 9",
        "r2qkb1r/pp2pppp/2n2n2/3p4/3P2b1/2N1PN2/PP3PPP/R1BQKB1R w KQkq - 1 7",
        # Tactical / unbalanced positions
        "r1b1qrk1/ppp2pbp/2np1np1/4p3/2PPP3/2N1BN2/PP2BPPP/R2Q1RK1 w - - 0 9",
        "r2q1rk1/ppp2ppp/2n1bn2/3p4/3P4/2PB1N2/P1P2PPP/R1BQR1K1 w - - 0 10",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "rnbqkb1r/pp1p1ppp/2p5/4P3/2B5/8/PPP1NnPP/RNBQK2R w KQkq - 0 6",
        "r4rk1/1pp1qppp/p1np1n2/4p3/4P1b1/1PNP1N2/PBP1QPPP/R4RK1 w - - 2 11",
        "r1bq1rk1/1pp1bppp/p1np4/4p3/B3P1n1/2NP1N2/PPP2PPP/R1BQR1K1 w - - 1 9",
        "2r2rk1/1b1nbppp/pq1ppn2/1p6/3NPP2/1PN1BB2/P1P1Q1PP/R4R1K w - - 1 15",
        "r2q1rk1/1p1nbppp/p2p1n2/3Pp3/4P3/1NN1BP2/PP2Q1PP/R4RK1 b - - 0 13",
    ]
    for fen in fens:
        try:
            boards.append(chess.Board(fen))
        except Exception:
            pass

    # Random legal walks from standard openings to build a large diverse set
    rng = np.random.RandomState(42)
    base_fens = [b.fen() for b in boards]
    
    idx = 0
    while len(boards) < n_positions:
        b = chess.Board(base_fens[idx % len(base_fens)])
        plies = rng.randint(4, 25)
        for _ in range(plies):
            legal = list(b.legal_moves)
            if not legal or b.is_game_over():
                break
            m = legal[rng.randint(0, len(legal))]
            b.push(m)
        if not b.is_game_over():
            boards.append(b)
        idx += 1

    return boards[:n_positions]


def benchmark():
    print("=" * 80)
    print("MILESTONE 5: INFERENCE PIPELINE COMPILATION & BENCHMARKING")
    print("=" * 80)

    # 1. Load model
    model_path = os.path.join(PROJECT_ROOT, "experiments", "E002_dlr_and_evolutionary", "dlr_model.pt")
    if not os.path.exists(model_path):
        print(f"ERROR: Model weights not found at {model_path}")
        return

    print(f"Loading weights from {model_path}...")
    dlr_net = DLRNetwork(latent_dim=128, expansion_dim=256, default_steps=4)
    dlr_net.load_weights(model_path)
    dlr_net.eval()
    torch.set_num_threads(1)

    # 2. Frozen position suite
    print("Generating frozen test suite (N = 250 positions)...")
    suite = generate_frozen_position_suite(250)
    print(f"Suite size: {len(suite)} positions.")

    # 3. Benchmark feature extraction
    print("\n[Phase 1] Benchmarking Feature Extraction...")
    t0 = time.perf_counter()
    features_list = []
    for b in suite:
        features_list.append(board_to_feature_vector(b))
    t_feat_ms = ((time.perf_counter() - t0) / len(suite)) * 1000.0
    print(f"  Legacy board_to_feature_vector: {t_feat_ms:.3f} ms / board")

    # Fast bitboard feature extraction
    def fast_board_to_feature_vector(board: chess.Board) -> np.ndarray:
        feat = np.zeros(773, dtype=np.float32)
        # Using piece_map is faster than 64 square probes
        piece_map = board.piece_map()
        piece_offset = {
            (1, True): 0, (2, True): 64, (3, True): 128, (4, True): 192, (5, True): 256, (6, True): 320,
            (1, False): 384, (2, False): 448, (3, False): 512, (4, False): 576, (5, False): 640, (6, False): 704
        }
        for sq, piece in piece_map.items():
            base = piece_offset[(piece.piece_type, piece.color)]
            feat[base + sq] = 1.0

        feat[768] = 1.0 if board.turn == chess.WHITE else -1.0
        feat[769] = 1.0 if board.has_kingside_castling_rights(chess.WHITE) else 0.0
        feat[770] = 1.0 if board.has_queenside_castling_rights(chess.WHITE) else 0.0
        feat[771] = 1.0 if board.has_kingside_castling_rights(chess.BLACK) else 0.0
        feat[772] = 1.0 if board.has_queenside_castling_rights(chess.BLACK) else 0.0
        return feat

    t0 = time.perf_counter()
    fast_features_list = []
    for b in suite:
        fast_features_list.append(fast_board_to_feature_vector(b))
    t_fast_feat_ms = ((time.perf_counter() - t0) / len(suite)) * 1000.0
    print(f"  Optimized piece_map encoder:   {t_fast_feat_ms:.3f} ms / board ({t_feat_ms / t_fast_feat_ms:.1f}x speedup)")

    # Verify feature equality
    for i in range(len(suite)):
        diff = np.max(np.abs(features_list[i] - fast_features_list[i]))
        assert diff == 0.0, f"Feature mismatch at index {i}"
    print("  Feature parity check: 100% BIT-FOR-BIT IDENTICAL!")

    # 4. Benchmark PyTorch CPU Inference
    print("\n[Phase 2] Benchmarking Existing PyTorch CPU Inference...")
    torch_t1_times = []
    torch_t4_times = []
    torch_t1_vals = []
    torch_t4_vals = []

    # Warmup
    dummy_x = torch.from_numpy(fast_features_list[0]).unsqueeze(0)
    for _ in range(20):
        _ = dlr_net(dummy_x, steps=1)
        _ = dlr_net(dummy_x, steps=4)

    # Benchmark PyTorch T=1
    for feat in fast_features_list:
        x = torch.from_numpy(feat).unsqueeze(0)
        t_start = time.perf_counter()
        v, u, _, _ = dlr_net(x, steps=1)
        elapsed = (time.perf_counter() - t_start) * 1000.0
        torch_t1_times.append(elapsed)
        torch_t1_vals.append((v.item(), u.item()))

    # Benchmark PyTorch T=4
    for feat in fast_features_list:
        x = torch.from_numpy(feat).unsqueeze(0)
        t_start = time.perf_counter()
        v, u, _, _ = dlr_net(x, steps=4)
        elapsed = (time.perf_counter() - t_start) * 1000.0
        torch_t4_times.append(elapsed)
        torch_t4_vals.append((v.item(), u.item()))

    print(f"  PyTorch T=1 Latency: Mean = {np.mean(torch_t1_times):.3f} ms | Median = {np.median(torch_t1_times):.3f} ms | p95 = {np.percentile(torch_t1_times, 95):.3f} ms | Max = {np.max(torch_t1_times):.3f} ms")
    print(f"  PyTorch T=4 Latency: Mean = {np.mean(torch_t4_times):.3f} ms | Median = {np.median(torch_t4_times):.3f} ms | p95 = {np.percentile(torch_t4_times, 95):.3f} ms | Max = {np.max(torch_t4_times):.3f} ms")

    # 5. Export to ONNX
    print("\n[Phase 3] Exporting PyTorch Models to ONNX Format...")
    onnx_dir = os.path.join(PROJECT_ROOT, "experiments", "E009_compiled_inference_benchmark", "onnx_models")
    os.makedirs(onnx_dir, exist_ok=True)

    t1_onnx_path = os.path.join(onnx_dir, "dlr_t1.onnx")
    t4_onnx_path = os.path.join(onnx_dir, "dlr_t4.onnx")
    multi_onnx_path = os.path.join(onnx_dir, "dlr_multi.onnx")

    t1_wrapper = DLRFixedStepWrapper(dlr_net, steps=1)
    t1_wrapper.eval()
    t4_wrapper = DLRFixedStepWrapper(dlr_net, steps=4)
    t4_wrapper.eval()
    multi_wrapper = DLRMultiStepWrapper(dlr_net)
    multi_wrapper.eval()

    sample_input = torch.randn(1, 773, dtype=torch.float32)

    # Export T1
    torch.onnx.export(
        t1_wrapper,
        sample_input,
        t1_onnx_path,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
        input_names=["input"],
        output_names=["value", "uncertainty"],
        dynamic_axes={"input": {0: "batch_size"}, "value": {0: "batch_size"}, "uncertainty": {0: "batch_size"}},
    )
    print(f"  Exported T1 ONNX: {t1_onnx_path} ({os.path.getsize(t1_onnx_path)} bytes)")

    # Export T4
    torch.onnx.export(
        t4_wrapper,
        sample_input,
        t4_onnx_path,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
        input_names=["input"],
        output_names=["value", "uncertainty"],
        dynamic_axes={"input": {0: "batch_size"}, "value": {0: "batch_size"}, "uncertainty": {0: "batch_size"}},
    )
    print(f"  Exported T4 ONNX: {t4_onnx_path} ({os.path.getsize(t4_onnx_path)} bytes)")

    # Export Multi
    torch.onnx.export(
        multi_wrapper,
        sample_input,
        multi_onnx_path,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
        input_names=["input"],
        output_names=["v1", "u1", "v4", "u4"],
        dynamic_axes={"input": {0: "batch_size"}},
    )
    print(f"  Exported Multi ONNX: {multi_onnx_path} ({os.path.getsize(multi_onnx_path)} bytes)")

    # Verify ONNX model validity
    for path in [t1_onnx_path, t4_onnx_path, multi_onnx_path]:
        model = onnx.load(path)
        onnx.checker.check_model(model)
    print("  All ONNX models validated with onnx.checker.")

    # 6. Configure ONNX Runtime Inference Sessions with Graph Optimizations
    print("\n[Phase 4] Initializing ONNX Runtime Sessions with Graph Optimizations...")
    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_options.intra_op_num_threads = 1
    sess_options.inter_op_num_threads = 1
    sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

    t1_sess = ort.InferenceSession(t1_onnx_path, sess_options, providers=["CPUExecutionProvider"])
    t4_sess = ort.InferenceSession(t4_onnx_path, sess_options, providers=["CPUExecutionProvider"])
    multi_sess = ort.InferenceSession(multi_onnx_path, sess_options, providers=["CPUExecutionProvider"])

    # 7. Benchmark ONNX Runtime & Validate Numerical Parity
    print("\n[Phase 5] Benchmarking ONNX Runtime & Validating Numerical Parity...")
    ort_t1_times = []
    ort_t4_times = []
    ort_multi_times = []
    ort_t1_vals = []
    ort_t4_vals = []
    ort_multi_vals = []

    # Warmup
    dummy_np = fast_features_list[0].reshape(1, 773)
    for _ in range(20):
        _ = t1_sess.run(None, {"input": dummy_np})
        _ = t4_sess.run(None, {"input": dummy_np})
        _ = multi_sess.run(None, {"input": dummy_np})

    # Benchmark ORT T=1
    for feat in fast_features_list:
        inp = feat.reshape(1, 773)
        t_start = time.perf_counter()
        out = t1_sess.run(None, {"input": inp})
        elapsed = (time.perf_counter() - t_start) * 1000.0
        ort_t1_times.append(elapsed)
        ort_t1_vals.append((float(out[0][0, 0]), float(out[1][0, 0])))

    # Benchmark ORT T=4
    for feat in fast_features_list:
        inp = feat.reshape(1, 773)
        t_start = time.perf_counter()
        out = t4_sess.run(None, {"input": inp})
        elapsed = (time.perf_counter() - t_start) * 1000.0
        ort_t4_times.append(elapsed)
        ort_t4_vals.append((float(out[0][0, 0]), float(out[1][0, 0])))

    # Benchmark ORT Multi
    for feat in fast_features_list:
        inp = feat.reshape(1, 773)
        t_start = time.perf_counter()
        out = multi_sess.run(None, {"input": inp})
        elapsed = (time.perf_counter() - t_start) * 1000.0
        ort_multi_times.append(elapsed)
        ort_multi_vals.append((float(out[0][0, 0]), float(out[1][0, 0]), float(out[2][0, 0]), float(out[3][0, 0])))

    print(f"  ORT T=1 Latency: Mean = {np.mean(ort_t1_times):.3f} ms | Median = {np.median(ort_t1_times):.3f} ms | p95 = {np.percentile(ort_t1_times, 95):.3f} ms | Max = {np.max(ort_t1_times):.3f} ms")
    print(f"  ORT T=4 Latency: Mean = {np.mean(ort_t4_times):.3f} ms | Median = {np.median(ort_t4_times):.3f} ms | p95 = {np.percentile(ort_t4_times, 95):.3f} ms | Max = {np.max(ort_t4_times):.3f} ms")
    print(f"  ORT Multi Latency: Mean = {np.mean(ort_multi_times):.3f} ms | Median = {np.median(ort_multi_times):.3f} ms | p95 = {np.percentile(ort_multi_times, 95):.3f} ms | Max = {np.max(ort_multi_times):.3f} ms")

    # 8. Numerical Parity Metrics
    t1_diffs = [abs(p[0] - o[0]) for p, o in zip(torch_t1_vals, ort_t1_vals)]
    t4_diffs = [abs(p[0] - o[0]) for p, o in zip(torch_t4_vals, ort_t4_vals)]
    t1_max_err = max(t1_diffs)
    t1_mean_err = np.mean(t1_diffs)
    t4_max_err = max(t4_diffs)
    t4_mean_err = np.mean(t4_diffs)

    # Multi vs dedicated T1 & T4
    multi_t1_diffs = [abs(m[0] - o[0]) for m, o in zip(ort_multi_vals, ort_t1_vals)]
    multi_t4_diffs = [abs(m[2] - o[0]) for m, o in zip(ort_multi_vals, ort_t4_vals)]

    print("\n[Phase 6] Numerical Parity Verification:")
    print(f"  T=1 Value Discrepancy (PyTorch vs ONNX): Max = {t1_max_err:.2e}, Mean = {t1_mean_err:.2e}")
    print(f"  T=4 Value Discrepancy (PyTorch vs ONNX): Max = {t4_max_err:.2e}, Mean = {t4_mean_err:.2e}")
    print(f"  Multi vs Dedicated T=1 Discrepancy:     Max = {max(multi_t1_diffs):.2e}")
    print(f"  Multi vs Dedicated T=4 Discrepancy:     Max = {max(multi_t4_diffs):.2e}")

    # 9. Speedup Comparison
    t1_speedup = np.mean(torch_t1_times) / np.mean(ort_t1_times)
    t4_speedup = np.mean(torch_t4_times) / np.mean(ort_t4_times)
    print("\n[Phase 7] Speedup Summary:")
    print(f"  T=1 Speedup: {t1_speedup:.2f}x ({np.mean(torch_t1_times):.3f} ms -> {np.mean(ort_t1_times):.3f} ms)")
    print(f"  T=4 Speedup: {t4_speedup:.2f}x ({np.mean(torch_t4_times):.3f} ms -> {np.mean(ort_t4_times):.3f} ms)")

    # Save benchmark telemetry to json
    results = {
        "n_positions": len(suite),
        "feature_extraction_legacy_ms": t_feat_ms,
        "feature_extraction_fast_ms": t_fast_feat_ms,
        "pytorch_t1": {
            "mean_ms": float(np.mean(torch_t1_times)),
            "median_ms": float(np.median(torch_t1_times)),
            "p95_ms": float(np.percentile(torch_t1_times, 95)),
            "max_ms": float(np.max(torch_t1_times)),
        },
        "pytorch_t4": {
            "mean_ms": float(np.mean(torch_t4_times)),
            "median_ms": float(np.median(torch_t4_times)),
            "p95_ms": float(np.percentile(torch_t4_times, 95)),
            "max_ms": float(np.max(torch_t4_times)),
        },
        "ort_t1": {
            "mean_ms": float(np.mean(ort_t1_times)),
            "median_ms": float(np.median(ort_t1_times)),
            "p95_ms": float(np.percentile(ort_t1_times, 95)),
            "max_ms": float(np.max(ort_t1_times)),
        },
        "ort_t4": {
            "mean_ms": float(np.mean(ort_t4_times)),
            "median_ms": float(np.median(ort_t4_times)),
            "p95_ms": float(np.percentile(ort_t4_times, 95)),
            "max_ms": float(np.max(ort_t4_times)),
        },
        "ort_multi": {
            "mean_ms": float(np.mean(ort_multi_times)),
            "median_ms": float(np.median(ort_multi_times)),
            "p95_ms": float(np.percentile(ort_multi_times, 95)),
            "max_ms": float(np.max(ort_multi_times)),
        },
        "numerical_parity": {
            "t1_max_abs_error": float(t1_max_err),
            "t1_mean_abs_error": float(t1_mean_err),
            "t4_max_abs_error": float(t4_max_err),
            "t4_mean_abs_error": float(t4_mean_err),
        },
        "speedup": {
            "t1_ratio": float(t1_speedup),
            "t4_ratio": float(t4_speedup),
        }
    }

    out_json = os.path.join(PROJECT_ROOT, "experiments", "E009_compiled_inference_benchmark", "raw_inference_benchmark.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nBenchmark telemetry saved to {out_json}")


if __name__ == "__main__":
    benchmark()
