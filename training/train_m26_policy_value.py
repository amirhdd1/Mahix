#!/usr/bin/env python3
"""
training/train_m26_policy_value.py — Milestone 26 Dual-Head Policy & Value Network Training
Trains DLRPolicyValueNetwork (T=2, 773 inputs, 256 latent, 512 expansion, 4544 policy logits)
on 100,000 positions with teacher best moves and Stockfish evaluations.

Supervision:
  L = 1.0 * L_value + 0.25 * L_uncertainty + 1.0 * L_policy
  where:
    L_value = MSE(V, y_win_prob)
    L_uncertainty = MSE(U, |V - y_win_prob|)
    L_policy = CrossEntropy(logits, target_move_idx)

Exports champion ONNX model: models/fixed_pv_v5.onnx with outputs ["value", "uncertainty", "policy"].
"""

import os
import sys
import json
import time
import math
import hashlib
import argparse
from typing import Dict, List, Tuple, Any, Optional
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

from neural.recurrent.dlr_policy_net import DLRPolicyValueNetwork
from neural.policy.move_mapping import MOVE_TO_IDX, encode_move, NUM_MOVES
from engine.board.representation import board_to_feature_vector

TRAIN_PARQUET = os.path.join(PROJECT_ROOT, "data", "m21_train.parquet")
VAL_PARQUET = os.path.join(PROJECT_ROOT, "data", "m21_val.parquet")
TEST_PARQUET = os.path.join(PROJECT_ROOT, "data", "m21_test.parquet")
WARM_START_CKPT = os.path.join(PROJECT_ROOT, "models", "fixed_t1_v4_seed3.pt")
OUTPUT_ONNX = os.path.join(PROJECT_ROOT, "models", "fixed_pv_v5.onnx")

class ChessPolicyValueDataset(Dataset):
    def __init__(self, parquet_path: str):
        df = pd.read_parquet(parquet_path)
        self.fens = df["fen"].tolist()
        self.targets = df["target_win_prob"].astype(np.float32).values
        self.best_moves = df["teacher_best_move"].tolist()

        print(f"Pre-encoding {len(self.fens)} board feature vectors & move targets for {os.path.basename(parquet_path)}...")
        t0 = time.perf_counter()
        feats = []
        move_targets = []
        for fen, mv in zip(self.fens, self.best_moves):
            b = chess.Board(fen)
            feats.append(board_to_feature_vector(b))
            idx = encode_move(mv) if mv else -1
            move_targets.append(idx)

        self.features = torch.tensor(np.array(feats, dtype=np.float32))
        self.target_tensors = torch.tensor(self.targets, dtype=torch.float32).unsqueeze(1)
        self.move_tensors = torch.tensor(move_targets, dtype=torch.long)
        print(f"Encoded {len(self.fens)} samples in {time.perf_counter() - t0:.1f}s.")

    def __len__(self) -> int:
        return len(self.fens)

    def __getitem__(self, idx: int):
        return self.features[idx], self.target_tensors[idx], self.move_tensors[idx]

def evaluate_model(
    model: DLRPolicyValueNetwork,
    loader: DataLoader,
    device: torch.device
) -> Dict[str, float]:
    model.eval()
    criterion_val = nn.MSELoss()
    criterion_pol = nn.CrossEntropyLoss(ignore_index=-1)

    total_val_loss = 0.0
    total_val_mae = 0.0
    total_pol_loss = 0.0
    top1_correct = 0
    top3_correct = 0
    top5_correct = 0
    valid_moves_count = 0
    total_samples = 0

    with torch.no_grad():
        for x, y_val, y_mv in loader:
            x = x.to(device)
            y_val = y_val.to(device)
            y_mv = y_mv.to(device)

            val_pred, unc_pred, pol_logits = model(x)

            loss_v = criterion_val(val_pred, y_val)
            loss_p = criterion_pol(pol_logits, y_mv)

            batch_sz = x.size(0)
            total_val_loss += loss_v.item() * batch_sz
            total_val_mae += torch.abs(val_pred - y_val).sum().item()
            total_pol_loss += loss_p.item() * batch_sz
            total_samples += batch_sz

            # Top-K accuracy on valid move targets (y_mv >= 0)
            valid_mask = (y_mv >= 0)
            if valid_mask.any():
                n_valid = valid_mask.sum().item()
                valid_moves_count += n_valid

                # Top-5 predictions
                _, top5_preds = pol_logits[valid_mask].topk(5, dim=-1)
                targets = y_mv[valid_mask].unsqueeze(1)

                top1_correct += (top5_preds[:, :1] == targets).sum().item()
                top3_correct += (top5_preds[:, :3] == targets).sum().item()
                top5_correct += (top5_preds[:, :5] == targets).sum().item()

    return {
        "val_loss": total_val_loss / total_samples,
        "val_mae": total_val_mae / total_samples,
        "pol_loss": total_pol_loss / total_samples,
        "top1_acc": (top1_correct / valid_moves_count * 100.0) if valid_moves_count > 0 else 0.0,
        "top3_acc": (top3_correct / valid_moves_count * 100.0) if valid_moves_count > 0 else 0.0,
        "top5_acc": (top5_correct / valid_moves_count * 100.0) if valid_moves_count > 0 else 0.0,
    }

def train_dual_head(
    epochs: int = 6,
    batch_size: int = 256,
    lr_backbone: float = 1e-4,
    lr_head: float = 1e-3,
    steps: int = 2,
    seed: int = 42
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cpu")

    print("=" * 80)
    print("MAHIX MILESTONE 26: DUAL-HEAD POLICY & VALUE NETWORK TRAINING")
    print(f"Architecture : DLRPolicyValueNetwork (T={steps}, 256 latent, 512 expansion, {NUM_MOVES} moves)")
    print(f"Epochs       : {epochs} | Batch Size: {batch_size}")
    print(f"Device       : {device}")
    print("=" * 80)

    # 1. Load datasets
    train_ds = ChessPolicyValueDataset(TRAIN_PARQUET)
    val_ds = ChessPolicyValueDataset(VAL_PARQUET)
    test_ds = ChessPolicyValueDataset(TEST_PARQUET)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    # 2. Instantiate model
    model = DLRPolicyValueNetwork(latent_dim=256, expansion_dim=512, default_steps=steps).to(device)

    # 3. Warm-start shared backbone from champion weights if available
    if os.path.exists(WARM_START_CKPT):
        print(f"Warm-starting backbone weights from: {WARM_START_CKPT}")
        ckpt = torch.load(WARM_START_CKPT, map_location="cpu")
        sd = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
        # Filter matching keys
        matched = {}
        for k, v in sd.items():
            if k in model.state_dict() and model.state_dict()[k].shape == v.shape:
                matched[k] = v
        model.load_state_dict(matched, strict=False)
        print(f"Loaded {len(matched)} layers into backbone.")

    # 4. Optimizer with differential learning rates
    backbone_params = list(model.encoder.parameters()) + list(model.recurrent_block.parameters()) + list(model.value_head.parameters()) + list(model.uncertainty_head.parameters())
    head_params = list(model.policy_head.parameters())

    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": lr_backbone},
        {"params": head_params, "lr": lr_head},
    ], weight_decay=1e-4)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    criterion_val = nn.MSELoss()
    criterion_unc = nn.MSELoss()
    criterion_pol = nn.CrossEntropyLoss(ignore_index=-1)

    print("\nStarting training loop...")
    t_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        running_val_loss = 0.0
        running_pol_loss = 0.0
        batches = 0

        e_t0 = time.perf_counter()
        for x, y_val, y_mv in train_loader:
            x = x.to(device)
            y_val = y_val.to(device)
            y_mv = y_mv.to(device)

            optimizer.zero_grad()
            val_pred, unc_pred, pol_logits = model(x)

            loss_v = criterion_val(val_pred, y_val)
            err = torch.abs(val_pred.detach() - y_val)
            loss_u = criterion_unc(unc_pred, err)
            loss_p = criterion_pol(pol_logits, y_mv)

            loss = 1.0 * loss_v + 0.25 * loss_u + 1.0 * loss_p
            loss.backward()

            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            running_loss += loss.item()
            running_val_loss += loss_v.item()
            running_pol_loss += loss_p.item()
            batches += 1

        scheduler.step()
        e_time = time.perf_counter() - e_t0

        # Validation evaluation
        val_metrics = evaluate_model(model, val_loader, device)

        print(f"Epoch [{epoch:02d}/{epochs:02d}] ({e_time:.1f}s) | "
              f"Train Loss: {running_loss/batches:.4f} (V: {running_val_loss/batches:.4f}, P: {running_pol_loss/batches:.4f}) | "
              f"Val MAE: {val_metrics['val_mae']:.4f} | "
              f"Policy Top-1: {val_metrics['top1_acc']:.2f}% | Top-3: {val_metrics['top3_acc']:.2f}% | Top-5: {val_metrics['top5_acc']:.2f}%", flush=True)

    total_time = time.perf_counter() - t_start
    print(f"\nTraining completed in {total_time:.1f}s ({total_time/60:.2f} min).")

    # Final test set evaluation
    print("\nRunning final test set evaluation...")
    test_metrics = evaluate_model(model, test_loader, device)
    print("=" * 80)
    print("FINAL TEST SET BENCHMARKS:")
    print(f"  Value Loss (MSE) : {test_metrics['val_loss']:.5f}")
    print(f"  Value MAE        : {test_metrics['val_mae']:.4f} win-probability units")
    print(f"  Policy Loss (CE) : {test_metrics['pol_loss']:.4f}")
    print(f"  Policy Top-1 Acc : {test_metrics['top1_acc']:.2f}% (Matches Stockfish Depth 16 move exactly)")
    print(f"  Policy Top-3 Acc : {test_metrics['top3_acc']:.2f}% (Stockfish move in top 3)")
    print(f"  Policy Top-5 Acc : {test_metrics['top5_acc']:.2f}% (Stockfish move in top 5)")
    print("=" * 80)

    # Save pytorch checkpoint
    pt_path = os.path.join(PROJECT_ROOT, "models", "fixed_pv_v5.pt")
    torch.save({
        "model_state_dict": model.state_dict(),
        "test_metrics": test_metrics,
        "epochs": epochs,
        "num_moves": NUM_MOVES,
    }, pt_path)
    print(f"Saved PyTorch weights to: {pt_path}")

    # 5. Export to ONNX with named outputs
    print(f"\nExporting to ONNX model: {OUTPUT_ONNX}...")
    model.eval()
    dummy_input = torch.zeros(1, 773, dtype=torch.float32)

    torch.onnx.export(
        model,
        dummy_input,
        OUTPUT_ONNX,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["value", "uncertainty", "policy"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "value": {0: "batch_size"},
            "uncertainty": {0: "batch_size"},
            "policy": {0: "batch_size"},
        },
        dynamo=False,
    )

    # Verify ONNX model
    onnx_m = onnx.load(OUTPUT_ONNX)
    onnx.checker.check_model(onnx_m)
    print("ONNX model validated successfully!")
    out_names = [out.name for out in onnx_m.graph.output]
    print(f"ONNX Graph Output Names: {out_names}")

    # Save pytorch checkpoint as well
    pt_path = os.path.join(PROJECT_ROOT, "models", "fixed_pv_v5.pt")
    torch.save({
        "model_state_dict": model.state_dict(),
        "test_metrics": test_metrics,
        "epochs": epochs,
        "num_moves": NUM_MOVES,
    }, pt_path)
    print(f"Saved PyTorch weights to: {pt_path}")

    return test_metrics

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_dual_head(epochs=args.epochs, batch_size=args.batch_size, seed=args.seed)
