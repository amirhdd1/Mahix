#!/usr/bin/env python3
"""
training/train_m21_v4_t2.py — Milestone 21 Option C: Recurrent Multi-Step Reasoning (T=2)
Trains expanded DLRNetwork unrolled to T=2 thought iterations:
  z0 = Encoder(x)
  z1 = ThoughtBlock(z0)
  z2 = ThoughtBlock(z1)  [weight-tied recurrent reasoning step]
  v2 = ValueHead(z2), u2 = UncertaintyHead(z2)

Supervision:
  Joint multi-step loss:
    L = 0.3 * L(t=1) + 0.7 * L(t=2)
  where L(t) = MSE(V_t, y) + 0.25 * MSE(U_t, |V_t - y|)

Warm-starts from the champion T=1 checkpoint (fixed_t1_v4_seed3.pt) and trains
for 10 epochs with Cosine Annealing.
Exports champion ONNX model: models/fixed_t2_v4.onnx.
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

from neural.recurrent.dlr_net import DLRNetwork
from engine.board.representation import board_to_feature_vector

TRAIN_PARQUET = os.path.join(PROJECT_ROOT, "data", "m21_train.parquet")
VAL_PARQUET = os.path.join(PROJECT_ROOT, "data", "m21_val.parquet")
TEST_PARQUET = os.path.join(PROJECT_ROOT, "data", "m21_test.parquet")
WARM_START_CKPT = os.path.join(PROJECT_ROOT, "models", "fixed_t1_v4_seed3.pt")
OUTPUT_ONNX = os.path.join(PROJECT_ROOT, "models", "fixed_t2_v4.onnx")

def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

class DLRFixedStepWrapper(nn.Module):
    def __init__(self, dlr_net: DLRNetwork, steps: int = 2):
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

        print(f"Pre-encoding {len(self.fens)} board feature vectors for {os.path.basename(parquet_path)}...")
        t0 = time.perf_counter()
        feats = []
        for fen in self.fens:
            b = chess.Board(fen)
            feats.append(board_to_feature_vector(b))
        self.features = torch.tensor(np.array(feats, dtype=np.float32))
        self.target_tensors = torch.tensor(self.targets, dtype=torch.float32).unsqueeze(1)
        print(f"Encoded {len(self.fens)} features in {time.perf_counter() - t0:.1f}s.")

    def __len__(self) -> int:
        return len(self.fens)

    def __getitem__(self, idx: int):
        return self.features[idx], self.target_tensors[idx]

def train_t2_candidate(
    seed: int,
    train_ds: ChessParquetDataset,
    val_ds: ChessParquetDataset,
    epochs: int = 10,
    batch_size: int = 128,
    lr: float = 3e-4,
    weight_decay: float = 1e-4,
    clip_grad: float = 1.0,
    warm_start_path: Optional[str] = WARM_START_CKPT,
    device: str = "cpu"
) -> Dict[str, Any]:
    print(f"\n{'='*55}\nTraining T=2 Recurrent Candidate Seed {seed}\n{'='*55}")
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = DLRNetwork(input_dim=773, latent_dim=256, expansion_dim=512, default_steps=2).to(device)

    if warm_start_path and os.path.exists(warm_start_path):
        print(f"Warm-starting from {os.path.basename(warm_start_path)}...")
        ckpt = torch.load(warm_start_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        print("Training from scratch (no warm-start checkpoint found).")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    loss_fn = nn.MSELoss()

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    best_val_loss = float("inf")
    best_val_mae = float("inf")
    best_epoch = -1
    checkpoint_path = os.path.join(PROJECT_ROOT, "models", f"fixed_t2_v4_seed{seed}.pt")
    history = []

    t_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        n_train_samples = 0

        for x_b, y_b in train_loader:
            x_b, y_b = x_b.to(device), y_b.to(device)
            optimizer.zero_grad()

            pred_val, pred_unc, all_vals, all_uncs = model(x_b, steps=2)

            # Step 1 loss
            v1_loss = loss_fn(all_vals[0], y_b)
            res1 = torch.abs(all_vals[0].detach() - y_b)
            u1_loss = loss_fn(all_uncs[0], res1)
            loss_t1 = v1_loss + 0.25 * u1_loss

            # Step 2 loss (primary target)
            v2_loss = loss_fn(all_vals[1], y_b)
            res2 = torch.abs(all_vals[1].detach() - y_b)
            u2_loss = loss_fn(all_uncs[1], res2)
            loss_t2 = v2_loss + 0.25 * u2_loss

            # Joint recurrent loss
            loss = 0.3 * loss_t1 + 0.7 * loss_t2
            loss.backward()

            if clip_grad > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)

            optimizer.step()

            train_loss_sum += loss.item() * len(x_b)
            n_train_samples += len(x_b)

        scheduler.step()
        train_loss = train_loss_sum / n_train_samples

        # Validation at T=2
        model.eval()
        val_loss_sum = 0.0
        val_mae_sum = 0.0
        n_val_samples = 0

        with torch.no_grad():
            for x_v, y_v in val_loader:
                x_v, y_v = x_v.to(device), y_v.to(device)
                pred_v, _, all_v, _ = model(x_v, steps=2)
                loss_v = loss_fn(all_v[1], y_v)
                val_loss_sum += loss_v.item() * len(x_v)
                val_mae_sum += torch.abs(all_v[1] - y_v).sum().item()
                n_val_samples += len(x_v)

        val_loss = val_loss_sum / n_val_samples
        val_mae = val_mae_sum / n_val_samples

        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss
            best_val_mae = val_mae
            best_epoch = epoch
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_loss": val_loss,
                "val_mae": val_mae,
                "seed": seed,
                "latent_dim": 256,
                "expansion_dim": 512,
                "steps": 2,
            }, checkpoint_path)

        flag = " *" if is_best else ""
        print(f"  Seed {seed} | Epoch {epoch:02d}/{epochs:02d} | "
              f"Train Loss: {train_loss:.5f} | Val Loss (T=2): {val_loss:.5f} | Val MAE: {val_mae:.5f}{flag}")

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_mae": val_mae
        })

    elapsed = time.perf_counter() - t_start
    print(f"Seed {seed} complete in {elapsed:.1f}s | Best Epoch: {best_epoch} | Best Val Loss: {best_val_loss:.5f}")

    return {
        "seed": seed,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_val_mae": best_val_mae,
        "checkpoint_path": checkpoint_path,
        "elapsed_seconds": elapsed,
        "history": history
    }

def export_onnx_candidate_t2(checkpoint_path: str, output_path: str):
    print(f"\nExporting champion T=2 checkpoint {os.path.basename(checkpoint_path)} to ONNX...")
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    net = DLRNetwork(input_dim=773, latent_dim=256, expansion_dim=512, default_steps=2)
    net.load_state_dict(ckpt["model_state_dict"])
    net.eval()

    wrapper = DLRFixedStepWrapper(net, steps=2)
    wrapper.eval()

    dummy_input = torch.randn(1, 773, dtype=torch.float32)

    torch.onnx.export(
        wrapper,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output_0", "output_1"],
        dynamic_axes={"input": {0: "batch_size"}, "output_0": {0: "batch_size"}, "output_1": {0: "batch_size"}},
        dynamo=False,
    )

    # Verify ONNX model
    onnx_model = onnx.load(output_path)
    onnx.checker.check_model(onnx_model)

    # ORT parity check
    session = ort.InferenceSession(output_path, providers=["CPUExecutionProvider"])
    ort_inputs = {"input": dummy_input.numpy()}
    ort_outs = session.run(None, ort_inputs)

    with torch.no_grad():
        py_val, py_unc = wrapper(dummy_input)

    max_diff_val = np.max(np.abs(ort_outs[0] - py_val.numpy()))
    max_diff_unc = np.max(np.abs(ort_outs[1] - py_unc.numpy()))
    print(f"ONNX Model exported cleanly to {output_path} ({os.path.getsize(output_path)} bytes)")
    print(f"Parity Check: max diff val = {max_diff_val:.2e}, unc = {max_diff_unc:.2e}")
    assert max_diff_val < 1e-4 and max_diff_unc < 1e-4, "ONNX verification parity failed!"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    args = parser.parse_args()

    train_ds = ChessParquetDataset(TRAIN_PARQUET)
    val_ds = ChessParquetDataset(VAL_PARQUET)

    seeds = [1, 2, 3]
    results = []

    for seed in seeds:
        res = train_t2_candidate(
            seed=seed,
            train_ds=train_ds,
            val_ds=val_ds,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            warm_start_path=WARM_START_CKPT
        )
        results.append(res)

    results.sort(key=lambda r: r["best_val_loss"])
    champion = results[0]
    print("\n" + "=" * 60)
    print("M21 T=2 CANDIDATE SELECTION SUMMARY")
    for r in results:
        flag = " [CHAMPION]" if r["seed"] == champion["seed"] else ""
        print(f"  Seed {r['seed']}: Best Val Loss = {r['best_val_loss']:.5f} | Val MAE = {r['best_val_mae']:.5f}{flag}")
    print("=" * 60)

    export_onnx_candidate_t2(champion["checkpoint_path"], OUTPUT_ONNX)

    manifest = {
        "model_id": "fixed_t2_v4",
        "steps": 2,
        "latent_dim": 256,
        "expansion_dim": 512,
        "dataset_samples": len(train_ds) + len(val_ds),
        "champion_seed": champion["seed"],
        "best_val_loss": champion["best_val_loss"],
        "best_val_mae": champion["best_val_mae"],
        "onnx_path": OUTPUT_ONNX,
        "onnx_sha256": sha256_file(OUTPUT_ONNX),
        "all_seeds": results,
    }
    manifest_path = os.path.join(PROJECT_ROOT, "models", "m21_t2_v4_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"Manifest written to {manifest_path}")

if __name__ == "__main__":
    main()
