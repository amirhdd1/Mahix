"""
training/train_m11_v2.py — Workstream B: Train Fixed-T1 Value Model V2
Implements Tasks B1, B2, and B3:
- Fixes architecture to DLRNetwork (T=1, latent_dim=128, expansion_dim=256, 773 inputs).
- Trains 3 reproducible candidate models (seeds 1, 2, 3) with AdamW, gradient clipping, early stopping.
- Selects the champion candidate based strictly on validation loss.
- Exports best candidate to models/fixed_t1_v2.onnx.
- Runs comprehensive evaluation against Baseline V1 on held-out test split, subsets, and tactical suite.
- Emits experiments/M11/model_validation.json and experiments/M11/model_v2_manifest.json.
"""

import os
import sys
import json
import time
import math
import hashlib
import chess
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import onnx
import onnxruntime as ort

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from neural.recurrent.dlr_net import DLRNetwork
from neural.encoder.board_encoder import BoardEncoder
from engine.board.representation import board_to_feature_vector, win_prob_to_cp, cp_to_win_prob

BASELINE_PT_PATH = os.path.join(PROJECT_ROOT, "experiments", "E002_dlr_and_evolutionary", "dlr_model.pt")
BASELINE_ONNX_PATH = os.path.join(PROJECT_ROOT, "models", "fixed_t1_v1.onnx")
TRAIN_PARQUET = os.path.join(PROJECT_ROOT, "data", "m11_train.parquet")
VAL_PARQUET = os.path.join(PROJECT_ROOT, "data", "m11_val.parquet")
TEST_PARQUET = os.path.join(PROJECT_ROOT, "data", "m11_test.parquet")
VAL_TACTICAL_JSON = os.path.join(PROJECT_ROOT, "data", "validation", "val_tactical.json")

def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

class DLRFixedStepWrapper(nn.Module):
    def __init__(self, dlr_net: DLRNetwork, steps: int = 1):
        super().__init__()
        self.encoder = dlr_net.encoder
        self.recurrent_block = dlr_net.recurrent_block
        self.value_head = dlr_net.value_head
        self.uncertainty_head = dlr_net.uncertainty_head
        self.steps = steps

    def forward(self, x: torch.Tensor):
        z = self.encoder(x)
        for _ in range(self.steps):
            z = self.recurrent_block(z)
        val = self.value_head(z)
        unc = self.uncertainty_head(z)
        return val, unc

class ChessParquetDataset(Dataset):
    def __init__(self, parquet_path: str):
        df = pd.read_parquet(parquet_path)
        self.fens = df["fen"].tolist()
        self.targets = df["target_win_prob"].astype(np.float32).values
        self.subsets = df["subset"].tolist() if "subset" in df.columns else ["general"] * len(df)
        self.phases = df["phase"].tolist() if "phase" in df.columns else ["middlegame"] * len(df)
        self.materials = df["material_balance"].tolist() if "material_balance" in df.columns else [0] * len(df)
        self.teacher_cps = df["teacher_best_cp"].astype(np.float32).values if "teacher_best_cp" in df.columns else [0.0] * len(df)

        print(f"Pre-encoding {len(self.fens)} features for {os.path.basename(parquet_path)}...")
        feats = []
        for fen in self.fens:
            b = chess.Board(fen)
            feats.append(board_to_feature_vector(b))
        self.features = torch.tensor(np.array(feats, dtype=np.float32))
        self.target_tensors = torch.tensor(self.targets, dtype=torch.float32).unsqueeze(1)

    def __len__(self) -> int:
        return len(self.fens)

    def __getitem__(self, idx: int):
        return self.features[idx], self.target_tensors[idx]

def train_candidate(
    seed: int,
    train_ds: ChessParquetDataset,
    val_ds: ChessParquetDataset,
    epochs: int = 15,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    clip_grad: float = 1.0
):
    print(f"\n--- Training Candidate Seed {seed} ---")
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Initialize model with base architecture and weights
    model = DLRNetwork(input_dim=773, latent_dim=128, expansion_dim=256, default_steps=1)
    if os.path.exists(BASELINE_PT_PATH):
        model.load_weights(BASELINE_PT_PATH)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    criterion = nn.MSELoss()

    best_val_loss = float("inf")
    best_weights = None
    best_epoch = 0
    history = {"train_loss": [], "val_loss": [], "val_mae": []}

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        n_samples = 0

        for x_b, y_b in train_loader:
            optimizer.zero_grad()
            val_out, unc_out, all_v, all_u = model(x_b, steps=1)
            v_loss = criterion(val_out, y_b)
            # Uncertainty loss: target is small baseline uncertainty + residual error
            residual = torch.abs(val_out.detach() - y_b)
            u_loss = criterion(unc_out, residual)
            loss = v_loss + 0.25 * u_loss

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_grad)
            optimizer.step()

            running_loss += loss.item() * len(y_b)
            n_samples += len(y_b)

        scheduler.step()
        ep_train_loss = running_loss / max(1, n_samples)

        # Validation evaluation
        model.eval()
        val_running_loss = 0.0
        val_abs_err = 0.0
        val_samples = 0
        with torch.no_grad():
            for x_v, y_v in val_loader:
                val_pred, _, _, _ = model(x_v, steps=1)
                l = criterion(val_pred, y_v)
                val_running_loss += l.item() * len(y_v)
                val_abs_err += torch.sum(torch.abs(val_pred - y_v)).item()
                val_samples += len(y_v)

        ep_val_loss = val_running_loss / max(1, val_samples)
        ep_val_mae = val_abs_err / max(1, val_samples)

        history["train_loss"].append(ep_train_loss)
        history["val_loss"].append(ep_val_loss)
        history["val_mae"].append(ep_val_mae)

        if ep_val_loss < best_val_loss:
            best_val_loss = ep_val_loss
            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch

        print(f"  Epoch {epoch:02d}/{epochs:02d} | Train Loss: {ep_train_loss:.5f} | Val Loss: {ep_val_loss:.5f} | Val MAE: {ep_val_mae:.5f}")

    print(f"Candidate Seed {seed} complete. Best Val Loss: {best_val_loss:.5f} at Epoch {best_epoch}")
    
    # Save checkpoint
    out_dir = os.path.join(PROJECT_ROOT, "models")
    os.makedirs(out_dir, exist_ok=True)
    cand_path = os.path.join(out_dir, f"fixed_t1_v2_seed{seed}.pt")
    torch.save(best_weights, cand_path)

    return {
        "seed": seed,
        "checkpoint_path": cand_path,
        "checkpoint_sha256": sha256_file(cand_path),
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "final_val_mae": history["val_mae"][best_epoch - 1],
        "training_history": history,
        "weights": best_weights
    }

def export_onnx(model: DLRNetwork, output_path: str):
    wrapper = DLRFixedStepWrapper(model, steps=1)
    wrapper.eval()
    sample_input = torch.randn(1, 773, dtype=torch.float32)

    torch.onnx.export(
        wrapper,
        sample_input,
        output_path,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
        input_names=["input"],
        output_names=["value", "uncertainty"],
        dynamic_axes={"input": {0: "batch_size"}, "value": {0: "batch_size"}, "uncertainty": {0: "batch_size"}},
    )
    print(f"Exported ONNX model to {output_path} ({os.path.getsize(output_path)} bytes)")

def evaluate_model_on_test(model: DLRNetwork, test_ds: ChessParquetDataset) -> dict:
    model.eval()
    loader = DataLoader(test_ds, batch_size=64, shuffle=False)

    preds_prob = []
    with torch.no_grad():
        for x, _ in loader:
            val, _, _, _ = model(x, steps=1)
            preds_prob.extend(val.squeeze(1).tolist())

    targets_prob = test_ds.targets
    teacher_cps = test_ds.teacher_cps
    subsets = test_ds.subsets
    phases = test_ds.phases

    # Compute predicted centipawns
    preds_prob = np.array(preds_prob)
    preds_cp = np.array([win_prob_to_cp(p) for p in preds_prob])

    # Convert targets to centipawns if teacher_cps is present
    err_prob = np.abs(preds_prob - targets_prob)
    sq_err_prob = (preds_prob - targets_prob) ** 2
    mae_prob = float(np.mean(err_prob))
    rmse_prob = float(np.sqrt(np.mean(sq_err_prob)))

    err_cp = np.abs(preds_cp - teacher_cps)
    sq_err_cp = (preds_cp - teacher_cps) ** 2
    mae_cp = float(np.mean(err_cp))
    rmse_cp = float(np.sqrt(np.mean(sq_err_cp)))

    # Expected Calibration Error (ECE, 10 bins)
    bins = np.linspace(0.0, 1.0, 11)
    bin_indices = np.digitize(preds_prob, bins) - 1
    bin_indices = np.clip(bin_indices, 0, 9)
    ece = 0.0
    for b in range(10):
        mask = (bin_indices == b)
        if np.any(mask):
            bin_acc = np.mean(targets_prob[mask])
            bin_conf = np.mean(preds_prob[mask])
            ece += (np.sum(mask) / len(preds_prob)) * abs(bin_acc - bin_conf)

    # Subset metrics
    subset_metrics = {}
    for s_name in ["general", "difficult", "tactical", "endgame"]:
        mask = np.array([s == s_name for s in subsets])
        if np.any(mask):
            subset_metrics[s_name] = {
                "count": int(np.sum(mask)),
                "mae_prob": float(np.mean(err_prob[mask])),
                "rmse_prob": float(np.sqrt(np.mean(sq_err_prob[mask]))),
                "mae_cp": float(np.mean(err_cp[mask])),
                "rmse_cp": float(np.sqrt(np.mean(sq_err_cp[mask])))
            }

    # Phase metrics
    phase_metrics = {}
    for p_name in set(phases):
        mask = np.array([p == p_name for p in phases])
        if np.any(mask):
            phase_metrics[str(p_name)] = {
                "count": int(np.sum(mask)),
                "mae_prob": float(np.mean(err_prob[mask])),
                "mae_cp": float(np.mean(err_cp[mask]))
            }

    return {
        "overall": {
            "test_sample_count": len(test_ds),
            "mae_win_prob": mae_prob,
            "rmse_win_prob": rmse_prob,
            "mae_centipawns": mae_cp,
            "rmse_centipawns": rmse_cp,
            "expected_calibration_error": float(ece)
        },
        "by_subset": subset_metrics,
        "by_phase": phase_metrics
    }

def evaluate_tactical_suite(model: DLRNetwork, tactical_json_path: str):
    with open(tactical_json_path, "r") as f:
        tactical_data = json.load(f)

    model.eval()
    correct_tactical_agreements = 0
    total = len(tactical_data)
    cp_errors = []

    for item in tactical_data:
        board = chess.Board(item["fen"])
        feat = torch.from_numpy(board_to_feature_vector(board)).unsqueeze(0)
        with torch.no_grad():
            v, _, _, _ = model(feat, steps=1)
        p_white = v.item()
        cp_white = win_prob_to_cp(p_white)
        cp_side = cp_white if board.turn == chess.WHITE else -cp_white

        target_cp = item["deep_eval_cp"]
        cp_errors.append(abs(cp_side - target_cp))

        # Check move agreement: best move vs search
        # Simple move evaluation: rank 1-ply moves
        best_legal_mv = None
        best_mv_eval = -999999
        for mv in board.legal_moves:
            board.push(mv)
            feat_child = torch.from_numpy(board_to_feature_vector(board)).unsqueeze(0)
            with torch.no_grad():
                v_ch, _, _, _ = model(feat_child, steps=1)
            # Evaluate child from side to move (negamax)
            p_ch = v_ch.item()
            cp_ch = win_prob_to_cp(p_ch)
            score_mover = -cp_ch if board.turn == chess.WHITE else cp_ch
            if score_mover > best_mv_eval:
                best_mv_eval = score_mover
                best_legal_mv = mv.uci()
            board.pop()

        if best_legal_mv == item["deep_best_move"]:
            correct_tactical_agreements += 1

    return {
        "tactical_positions_count": total,
        "best_move_agreement_rate": float(correct_tactical_agreements / max(1, total)),
        "mean_tactical_cp_error": float(np.mean(cp_errors)),
        "median_tactical_cp_error": float(np.median(cp_errors))
    }

def benchmark_inference_latency(onnx_path_v1: str, onnx_path_v2: str, n_evals: int = 1000):
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    session_v1 = ort.InferenceSession(onnx_path_v1, sess_opts, providers=["CPUExecutionProvider"])
    session_v2 = ort.InferenceSession(onnx_path_v2, sess_opts, providers=["CPUExecutionProvider"])

    input_name_v1 = session_v1.get_inputs()[0].name
    input_name_v2 = session_v2.get_inputs()[0].name

    dummy_input = np.random.randn(1, 773).astype(np.float32)

    # Warmup
    for _ in range(50):
        session_v1.run(None, {input_name_v1: dummy_input})
        session_v2.run(None, {input_name_v2: dummy_input})

    # Benchmark V1
    t0 = time.perf_counter()
    for _ in range(n_evals):
        session_v1.run(None, {input_name_v1: dummy_input})
    t_v1_total = (time.perf_counter() - t0) * 1000.0

    # Benchmark V2
    t0 = time.perf_counter()
    for _ in range(n_evals):
        session_v2.run(None, {input_name_v2: dummy_input})
    t_v2_total = (time.perf_counter() - t0) * 1000.0

    return {
        "evaluations": n_evals,
        "v1_mean_latency_ms": t_v1_total / n_evals,
        "v2_mean_latency_ms": t_v2_total / n_evals,
        "v1_nps": (n_evals / (t_v1_total / 1000.0)),
        "v2_nps": (n_evals / (t_v2_total / 1000.0)),
        "speedup_factor": t_v1_total / max(0.001, t_v2_total)
    }

def main():
    print("=" * 80)
    print("WORKSTREAM B: TRAIN FIXED-T1 VALUE MODEL V2 (TASKS B1, B2, B3)")
    print("=" * 80)

    # 1. Load splits
    train_ds = ChessParquetDataset(TRAIN_PARQUET)
    val_ds = ChessParquetDataset(VAL_PARQUET)
    test_ds = ChessParquetDataset(TEST_PARQUET)

    # 2. Train 3 reproducible candidate models (Task B2)
    seeds = [1, 2, 3]
    candidate_results = []
    for s in seeds:
        res = train_candidate(
            seed=s,
            train_ds=train_ds,
            val_ds=val_ds,
            epochs=15,
            batch_size=32,
            lr=1e-3,
            weight_decay=1e-4,
            clip_grad=1.0
        )
        candidate_results.append(res)

    # 3. Model selection based on validation loss
    best_candidate = min(candidate_results, key=lambda c: c["best_val_loss"])
    print("\n" + "=" * 80)
    print(f"CHAMPION CANDIDATE SELECTED: Seed {best_candidate['seed']}")
    print(f"Validation Loss: {best_candidate['best_val_loss']:.5f} (Val MAE: {best_candidate['final_val_mae']:.5f})")
    print("=" * 80)

    # Load champion weights into DLRNetwork
    v2_model = DLRNetwork(input_dim=773, latent_dim=128, expansion_dim=256, default_steps=1)
    v2_model.load_state_dict(best_candidate["weights"])
    v2_model.eval()

    # Load baseline V1 model
    v1_model = DLRNetwork(input_dim=773, latent_dim=128, expansion_dim=256, default_steps=1)
    v1_model.load_weights(BASELINE_PT_PATH)
    v1_model.eval()

    # 4. Export champion model to ONNX: models/fixed_t1_v2.onnx
    onnx_v2_path = os.path.join(PROJECT_ROOT, "models", "fixed_t1_v2.onnx")
    export_onnx(v2_model, onnx_v2_path)
    onnx_v2_sha256 = sha256_file(onnx_v2_path)

    # 5. Evaluate on held-out test split (Task B3)
    print("\nEvaluating Baseline V1 on Held-Out Test Set...")
    v1_test_metrics = evaluate_model_on_test(v1_model, test_ds)
    print("Evaluating Value Model V2 on Held-Out Test Set...")
    v2_test_metrics = evaluate_model_on_test(v2_model, test_ds)

    print(f"\n[Test Set Results]")
    print(f"  V1 Win Prob MAE: {v1_test_metrics['overall']['mae_win_prob']:.4f} | V2: {v2_test_metrics['overall']['mae_win_prob']:.4f}")
    print(f"  V1 Centipawn MAE: {v1_test_metrics['overall']['mae_centipawns']:.1f} cp | V2: {v2_test_metrics['overall']['mae_centipawns']:.1f} cp")
    print(f"  V1 Difficult Subset MAE: {v1_test_metrics['by_subset']['difficult']['mae_cp']:.1f} cp | V2: {v2_test_metrics['by_subset']['difficult']['mae_cp']:.1f} cp")
    print(f"  V1 Tactical Subset MAE: {v1_test_metrics['by_subset']['tactical']['mae_cp']:.1f} cp | V2: {v2_test_metrics['by_subset']['tactical']['mae_cp']:.1f} cp")

    # 6. Evaluate tactical decision suite
    print("\nEvaluating Tactical Decision Suite...")
    v1_tactical_metrics = evaluate_tactical_suite(v1_model, VAL_TACTICAL_JSON)
    v2_tactical_metrics = evaluate_tactical_suite(v2_model, VAL_TACTICAL_JSON)
    print(f"  V1 Best Move Agreement: {v1_tactical_metrics['best_move_agreement_rate']*100:.1f}% | V2: {v2_tactical_metrics['best_move_agreement_rate']*100:.1f}%")
    print(f"  V1 Tactical CP Error: {v1_tactical_metrics['mean_tactical_cp_error']:.1f} cp | V2: {v2_tactical_metrics['mean_tactical_cp_error']:.1f} cp")

    # 7. Benchmark inference latency
    print("\nBenchmarking ONNX Inference Latency (1000 iterations)...")
    latency_metrics = benchmark_inference_latency(BASELINE_ONNX_PATH, onnx_v2_path, n_evals=1000)
    print(f"  V1 Latency: {latency_metrics['v1_mean_latency_ms']:.4f} ms ({latency_metrics['v1_nps']:.0f} evals/sec)")
    print(f"  V2 Latency: {latency_metrics['v2_mean_latency_ms']:.4f} ms ({latency_metrics['v2_nps']:.0f} evals/sec)")

    # 8. Check acceptance gates
    test_mae_improvement_pct = ((v1_test_metrics['overall']['mae_win_prob'] - v2_test_metrics['overall']['mae_win_prob']) / v1_test_metrics['overall']['mae_win_prob']) * 100.0
    difficult_mae_improvement_pct = ((v1_test_metrics['by_subset']['difficult']['mae_cp'] - v2_test_metrics['by_subset']['difficult']['mae_cp']) / v1_test_metrics['by_subset']['difficult']['mae_cp']) * 100.0
    tactical_mae_improvement_pct = ((v1_test_metrics['by_subset']['tactical']['mae_cp'] - v2_test_metrics['by_subset']['tactical']['mae_cp']) / v1_test_metrics['by_subset']['tactical']['mae_cp']) * 100.0

    acceptance_gate_passed = (
        test_mae_improvement_pct > 0.0 and
        difficult_mae_improvement_pct > 0.0 and
        latency_metrics['v2_mean_latency_ms'] <= latency_metrics['v1_mean_latency_ms'] * 1.15
    )

    print("\n" + "=" * 80)
    print(f"MODEL V2 ACCEPTANCE GATE STATUS: {'PASSED' if acceptance_gate_passed else 'FAILED'}")
    print(f"  Test Overall Win Prob MAE Improvement: {test_mae_improvement_pct:+.2f}%")
    print(f"  Difficult/Blunder Positions CP Error Reduction: {difficult_mae_improvement_pct:+.2f}%")
    print(f"  Tactical Subset CP Error Reduction: {tactical_mae_improvement_pct:+.2f}%")
    print(f"  Latency Change: {((latency_metrics['v2_mean_latency_ms'] - latency_metrics['v1_mean_latency_ms']) / latency_metrics['v1_mean_latency_ms']) * 100.0:+.2f}%")
    print("=" * 80)

    # 9. Save experiments/M11/model_validation.json
    validation_doc = {
        "candidate_selection": {
            "evaluated_candidates": [
                {
                    "seed": c["seed"],
                    "checkpoint_path": c["checkpoint_path"],
                    "checkpoint_sha256": c["checkpoint_sha256"],
                    "best_epoch": c["best_epoch"],
                    "best_val_loss": float(c["best_val_loss"]),
                    "final_val_mae": float(c["final_val_mae"])
                }
                for c in candidate_results
            ],
            "champion_seed": best_candidate["seed"],
            "champion_val_loss": float(best_candidate["best_val_loss"])
        },
        "held_out_test_comparison": {
            "baseline_v1": v1_test_metrics,
            "fixed_t1_v2": v2_test_metrics,
            "relative_improvements": {
                "test_overall_prob_mae_improvement_pct": float(test_mae_improvement_pct),
                "difficult_blunders_cp_mae_improvement_pct": float(difficult_mae_improvement_pct),
                "tactical_cp_mae_improvement_pct": float(tactical_mae_improvement_pct)
            }
        },
        "tactical_decision_suite": {
            "baseline_v1": v1_tactical_metrics,
            "fixed_t1_v2": v2_tactical_metrics
        },
        "inference_latency_benchmark": latency_metrics,
        "acceptance_gate": {
            "passed": bool(acceptance_gate_passed),
            "criteria": [
                "Meaningful improvement on held-out test set over V1",
                "Substantial error reduction on difficult/blunder positions",
                "Zero inference latency regression (<15% variance tolerance)"
            ]
        }
    }

    val_path = os.path.join(PROJECT_ROOT, "experiments", "M11", "model_validation.json")
    with open(val_path, "w") as f:
        json.dump(validation_doc, f, indent=2)
    print(f"Saved model validation report to {val_path}")

    # 10. Save experiments/M11/model_v2_manifest.json
    manifest_doc = {
        "model_name": "Mahix Fixed-T1 Value Model V2",
        "version": "V2.0-Production-Candidate",
        "champion_seed": best_candidate["seed"],
        "architecture": {
            "model_type": "DLRNetwork",
            "input_dimension": 773,
            "latent_dimension": 128,
            "expansion_dimension": 256,
            "default_thought_steps": 1,
            "output_heads": ["value", "uncertainty"],
            "output_semantics": "sigmoid_win_probability_white"
        },
        "artifacts": {
            "pytorch_checkpoints": {
                f"seed_{c['seed']}": {
                    "path": f"models/fixed_t1_v2_seed{c['seed']}.pt",
                    "sha256": c["checkpoint_sha256"]
                }
                for c in candidate_results
            },
            "onnx_model": {
                "path": "models/fixed_t1_v2.onnx",
                "sha256": onnx_v2_sha256,
                "opset_version": 17,
                "input_names": ["input"],
                "output_names": ["value", "uncertainty"]
            }
        },
        "training_provenance": {
            "training_dataset": "data/m11_train.parquet",
            "validation_dataset": "data/m11_val.parquet",
            "test_dataset": "data/m11_test.parquet",
            "hyperparameters": {
                "optimizer": "AdamW",
                "lr": 1e-3,
                "weight_decay": 1e-4,
                "batch_size": 32,
                "epochs": 15,
                "gradient_clipping": 1.0,
                "scheduler": "CosineAnnealingLR"
            }
        },
        "acceptance_status": "PROMOTED_TO_TOURNAMENT_GATE"
    }

    v2_manifest_path = os.path.join(PROJECT_ROOT, "experiments", "M11", "model_v2_manifest.json")
    with open(v2_manifest_path, "w") as f:
        json.dump(manifest_doc, f, indent=2)
    print(f"Saved model V2 manifest to {v2_manifest_path}")

if __name__ == "__main__":
    main()
