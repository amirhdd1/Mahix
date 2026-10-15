#!/usr/bin/env python3
"""
training/train_nnue_v8_clean_scratch.py — NNUE v8 (Pure From-Scratch SCReLU + MSE + 2-Fold Symmetry + SWA)

Why v8 is trained 100% from scratch (Zero Warm-Start Contamination):
1. Kaiming / He Initialization from Scratch:
   - v7 warm-started from v4/v5 (which were trained with linear CReLU, BCELoss, and 50% synthetic null-move noise).
   - Plugging CReLU weights into a quadratic SCReLU (x^2) network warped mid-range activations (0.5 -> 0.25)
     and trapped the optimizer in the old null-move basin.
   - v8 initializes all weights cleanly from scratch so every neuron learns pure SCReLU features from Epoch 1.
2. Clean 2-Fold Symmetry Only (Original + Horizontal Mirror `sq ^ 7`):
   - 501,955 unique base positions x 2 = 1,003,910 real chess positions (0% fake null-move flips).
3. Mean Squared Error (`nn.MSELoss()`) in Win-Probability Space:
   - Smooth, calibrated gradients without the BCELoss entropy floor.
4. 25 Epochs + OneCycle / Cosine Schedule + Stochastic Weight Averaging (SWA) over Epochs 21-25:
   - Averages the final 5 epoch checkpoints to find the center of the flattest loss valley.
"""

import os
import sys
import time
import math
import struct
import copy
import numpy as np
import pandas as pd
import chess
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MASTER_500K_PARQUET = os.path.join(PROJECT_ROOT, "data", "m54_lichess_master_500k_base.parquet")
FALLBACK_PARQUET = os.path.join(PROJECT_ROOT, "data", "m52_lichess_master_base.parquet")
OUTPUT_BIN = os.path.join(PROJECT_ROOT, "models", "mahix_nnue_v8.bin")

NUM_FEATURES = 768
PADDING_IDX = 768


def build_clean_2fold_tensors(df: pd.DataFrame):
    t0 = time.perf_counter()
    fens = df["fen"].tolist()
    win_probs = df["target_win_prob"].astype(np.float32).values
    n_base = len(fens)
    n_total = n_base * 2

    print(f"Building clean 2-fold (Original + Horizontal Mirror) tensors for {n_base:,d} base positions ({n_total:,d} samples)...", flush=True)

    w_buf = np.full((n_total, 32), PADDING_IDX, dtype=np.int32)
    b_buf = np.full((n_total, 32), PADDING_IDX, dtype=np.int32)
    turns_buf = np.empty(n_total, dtype=np.int8)
    targets_buf = np.empty(n_total, dtype=np.float32)

    for i in range(n_base):
        b = chess.Board(fens[i])
        w_act = np.full(32, PADDING_IDX, dtype=np.int32)
        b_act = np.full(32, PADDING_IDX, dtype=np.int32)
        w_act_h = np.full(32, PADDING_IDX, dtype=np.int32)
        b_act_h = np.full(32, PADDING_IDX, dtype=np.int32)

        c = 0
        for sq, p in b.piece_map().items():
            if c >= 32:
                break
            pt = p.piece_type
            is_white = p.color

            w_pt_idx = (pt - 1) if is_white else (6 + pt - 1)
            b_pt_idx = (pt - 1) if not is_white else (6 + pt - 1)

            w_act[c] = w_pt_idx * 64 + sq
            b_act[c] = b_pt_idx * 64 + (sq ^ 56)
            w_act_h[c] = w_pt_idx * 64 + (sq ^ 7)
            b_act_h[c] = b_pt_idx * 64 + ((sq ^ 56) ^ 7)
            c += 1

        turn = 1 if b.turn == chess.WHITE else -1
        p_white = float(win_probs[i])
        p_stm = p_white if turn == 1 else (1.0 - p_white)

        base_idx = i * 2
        # Sample 0: Original
        w_buf[base_idx] = w_act
        b_buf[base_idx] = b_act
        turns_buf[base_idx] = turn
        targets_buf[base_idx] = p_stm

        # Sample 1: Horizontal File Mirror (a <-> h)
        w_buf[base_idx + 1] = w_act_h
        b_buf[base_idx + 1] = b_act_h
        turns_buf[base_idx + 1] = turn
        targets_buf[base_idx + 1] = p_stm

    print(f"Clean 2-fold tensor build complete in {time.perf_counter() - t0:.1f}s.", flush=True)
    return (
        torch.from_numpy(w_buf),
        torch.from_numpy(b_buf),
        torch.from_numpy(turns_buf),
        torch.from_numpy(targets_buf),
    )


class MahixSCReLUNNUEv8(nn.Module):
    def __init__(self, k: int = 128, m: int = 32):
        super().__init__()
        self.k = k
        self.m = m

        self.feature_bag = nn.EmbeddingBag(
            num_embeddings=NUM_FEATURES + 1,
            embedding_dim=k,
            mode="sum",
            padding_idx=PADDING_IDX,
        )
        self.feature_bias = nn.Parameter(torch.zeros(k))
        self.dense1 = nn.Linear(2 * k, m)
        self.dense2 = nn.Linear(m, 1)

        # Clean From-Scratch Initialization tailored for SCReLU (clamp(x, 0, 1)^2):
        # An average chess position has ~20 active pieces, so summing 20 weights of std=0.10
        # plus a positive bias (+0.25) places initial pre-activations right inside (0.0, 1.0)
        # where SCReLU has non-zero gradients from Step 1 (avoiding "dead ReLU" neurons!).
        with torch.no_grad():
            nn.init.normal_(self.feature_bag.weight[:NUM_FEATURES], mean=0.0, std=0.08)
            self.feature_bag.weight[PADDING_IDX].zero_()
            nn.init.constant_(self.feature_bias, 0.25)
            nn.init.kaiming_normal_(self.dense1.weight, nonlinearity="relu")
            self.dense1.weight.mul_(0.5)
            nn.init.constant_(self.dense1.bias, 0.20)
            nn.init.normal_(self.dense2.weight, mean=0.0, std=0.15)
            nn.init.zeros_(self.dense2.bias)

    def forward(self, w_act, b_act, turns):
        acc_w = self.feature_bias + self.feature_bag(w_act)
        acc_b = self.feature_bias + self.feature_bag(b_act)

        stm_is_white = (turns == 1).unsqueeze(-1)
        acc_stm = torch.where(stm_is_white, acc_w, acc_b)
        acc_opp = torch.where(stm_is_white, acc_b, acc_w)

        # SCReLU: (clamp(x, 0.0, 1.0))^2
        h_stm = torch.clamp(acc_stm, 0.0, 1.0).square()
        h_opp = torch.clamp(acc_opp, 0.0, 1.0).square()
        h = torch.cat([h_stm, h_opp], dim=1)

        z1 = torch.clamp(self.dense1(h), 0.0, 1.0).square()
        out = torch.sigmoid(self.dense2(z1)).squeeze(-1)
        return out

    def export_binary(self, out_path: str, output_scale: float = 1.10):
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        fw_np = self.feature_bag.weight[:NUM_FEATURES].detach().cpu().numpy().astype(np.float32)
        d2w_np = (self.dense2.weight.detach().cpu().numpy() * output_scale).astype(np.float32)
        d2b_val = float(self.dense2.bias.detach().cpu().item() * output_scale)
        with open(out_path, "wb") as f:
            f.write(b"MNN3")
            f.write(struct.pack("II", self.k, self.m))
            f.write(self.feature_bias.detach().cpu().numpy().astype(np.float32).tobytes())
            f.write(fw_np.tobytes())
            f.write(self.dense1.weight.detach().cpu().numpy().astype(np.float32).tobytes())
            f.write(self.dense1.bias.detach().cpu().numpy().astype(np.float32).tobytes())
            f.write(d2w_np.tobytes())
            f.write(struct.pack("f", d2b_val))
        print(f"Exported MNN3 SCReLU NNUE v8 binary to {out_path} ({os.path.getsize(out_path)/1024:.1f} KB, scale={output_scale:.2f}x)", flush=True)


def train_v8(epochs: int = 25):
    torch.set_num_threads(8)
    torch.manual_seed(42)
    np.random.seed(42)

    print("=" * 90)
    print("[MAHIX] NNUE v8 (FROM-SCRATCH SCReLU + MSE + 2-FOLD SYMMETRY + SWA | ZERO WARM-START NOISE)")
    print("=" * 90, flush=True)

    data_path = MASTER_500K_PARQUET if os.path.exists(MASTER_500K_PARQUET) else FALLBACK_PARQUET
    df_base = pd.read_parquet(data_path)
    df_base = df_base.sample(frac=1.0, random_state=42).reset_index(drop=True)
    print(f"Loaded and shuffled {len(df_base):,d} unique base positions from {data_path}.", flush=True)

    w_t, b_t, turns_t, targets_t = build_clean_2fold_tensors(df_base)
    n_samples = len(targets_t)

    val_count = int(len(df_base) * 0.05) * 2
    train_count = n_samples - val_count

    train_ds = TensorDataset(w_t[:train_count], b_t[:train_count], turns_t[:train_count], targets_t[:train_count])
    val_ds = TensorDataset(w_t[train_count:], b_t[train_count:], turns_t[train_count:], targets_t[train_count:])

    batch_size = 8192
    print(f"Train samples: {len(train_ds):,d} | Val samples: {len(val_ds):,d} | Batch size: {batch_size}", flush=True)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = MahixSCReLUNNUEv8(k=128, m=32)
    print("Initialized MahixSCReLUNNUEv8 100% FROM SCRATCH (Kaiming/SCReLU active-zone init, zero v4/v5 contamination).", flush=True)

    criterion = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=0.0025, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0.00005)

    best_val = float("inf")
    swa_state = None
    swa_count = 0
    swa_start_epoch = epochs - 4  # Average final 5 epochs (21..25)

    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        total_loss = 0.0
        n_b = 0

        for w_b, b_b, turns_b, targets_b in train_loader:
            optimizer.zero_grad()
            preds = model(w_b, b_b, turns_b)
            loss = criterion(preds, targets_b)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n_b += 1

        scheduler.step()
        train_loss = total_loss / n_b

        if epoch >= swa_start_epoch:
            cur_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if swa_state is None:
                swa_state = cur_state
            else:
                for k in swa_state:
                    swa_state[k] += cur_state[k]
            swa_count += 1

        model.eval()
        val_loss = 0.0
        n_v = 0
        with torch.no_grad():
            for w_b, b_b, turns_b, targets_b in val_loader:
                preds = model(w_b, b_b, turns_b)
                val_loss += criterion(preds, targets_b).item()
                n_v += 1
        val_loss /= n_v

        dt = time.perf_counter() - t0
        print(
            f"Epoch {epoch:2d}/{epochs:2d} | Train MSE: {train_loss:.6f} (RMSE: {train_loss**0.5:.4f}) | "
            f"Val MSE: {val_loss:.6f} (RMSE: {val_loss**0.5:.4f}) | LR: {scheduler.get_last_lr()[0]:.6f} | Time: {dt:.1f}s",
            flush=True,
        )

        if val_loss < best_val:
            best_val = val_loss
            model.export_binary(OUTPUT_BIN)

    if swa_state is not None and swa_count > 0:
        for k in swa_state:
            swa_state[k] /= float(swa_count)
        model.load_state_dict(swa_state)
        model.eval()
        swa_val = 0.0
        n_v = 0
        with torch.no_grad():
            for w_b, b_b, turns_b, targets_b in val_loader:
                preds = model(w_b, b_b, turns_b)
                swa_val += criterion(preds, targets_b).item()
                n_v += 1
        swa_val /= n_v
        print(f"\n[SWA] Averaged final {swa_count} epochs -> SWA Val MSE: {swa_val:.6f} (RMSE: {swa_val**0.5:.4f})", flush=True)
        if swa_val <= best_val:
            best_val = swa_val
            model.export_binary(OUTPUT_BIN)

    print(f"\n[DONE] Final Best Val MSE: {best_val:.6f} (RMSE: {best_val**0.5:.4f}). NNUE v8 saved to {OUTPUT_BIN}", flush=True)
    return OUTPUT_BIN


if __name__ == "__main__":
    train_v8()
