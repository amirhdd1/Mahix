#!/usr/bin/env python3
"""
training/train_nnue_v3_million.py — High-Throughput 1M+ Position NNUE v3 Trainer.
Loads the consolidated base dataset (m48_1m_base.parquet) and expands it via
4-fold group symmetry (horizontal flip x color negation) into >1,000,000 balanced positions.
Trains the 768 -> 128x2 -> 32 -> 1 NNUE architecture and exports models/mahix_nnue_v3.bin.
"""

import os
import sys
import time
import math
import struct
import numpy as np
import pandas as pd
import chess
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(PROJECT_ROOT, "data", "m48_1m_base.parquet")
OUTPUT_BIN = os.path.join(PROJECT_ROOT, "models", "mahix_nnue_v3.bin")

def flip_sq_horizontal(sq: int) -> int:
    return sq ^ 7

def flip_feature_horizontal(feat: int) -> int:
    if feat < 0:
        return -1
    pt_idx = feat // 64
    sq = feat % 64
    return pt_idx * 64 + (sq ^ 7)

def build_symmetric_million_tensors(df: pd.DataFrame):
    t0 = time.perf_counter()
    fens = df["fen"].tolist()
    win_probs = df["target_win_prob"].astype(np.float32).values
    n_base = len(fens)
    n_total = n_base * 4

    print(f"Building 4-fold group symmetric tensors for {n_base:,d} base positions ({n_total:,d} total samples)...")

    # Allocate compact numpy buffers
    w_buf = np.full((n_total, 32), -1, dtype=np.int16)
    b_buf = np.full((n_total, 32), -1, dtype=np.int16)
    turns_buf = np.empty(n_total, dtype=np.int8)
    targets_buf = np.empty(n_total, dtype=np.float32)

    for i in range(n_base):
        b = chess.Board(fens[i])
        w_act = np.full(32, -1, dtype=np.int16)
        b_act = np.full(32, -1, dtype=np.int16)
        w_act_h = np.full(32, -1, dtype=np.int16)
        b_act_h = np.full(32, -1, dtype=np.int16)

        c = 0
        for sq in range(64):
            p = b.piece_at(sq)
            if p is not None:
                pt = p.piece_type
                is_white = p.color

                # White perspective:
                w_pt_idx = (pt - 1) if is_white else (6 + pt - 1)
                w_feat = w_pt_idx * 64 + sq
                w_feat_h = w_pt_idx * 64 + (sq ^ 7)

                # Black perspective:
                b_pt_idx = (pt - 1) if not is_white else (6 + pt - 1)
                b_feat = b_pt_idx * 64 + (sq ^ 56)
                b_feat_h = b_pt_idx * 64 + ((sq ^ 56) ^ 7)

                w_act[c] = w_feat
                b_act[c] = b_feat
                w_act_h[c] = w_feat_h
                b_act_h[c] = b_feat_h
                c += 1

        turn = 1 if b.turn == chess.WHITE else -1
        p_white = win_probs[i]
        p_stm = p_white if turn == 1 else (1.0 - p_white)

        base_idx = i * 4

        # Sample 1: Original position
        w_buf[base_idx] = w_act
        b_buf[base_idx] = b_act
        turns_buf[base_idx] = turn
        targets_buf[base_idx] = p_stm

        # Sample 2: Horizontal Reflection (file a <-> h)
        w_buf[base_idx + 1] = w_act_h
        b_buf[base_idx + 1] = b_act_h
        turns_buf[base_idx + 1] = turn
        targets_buf[base_idx + 1] = p_stm

        # Sample 3: Color Inversion (White <-> Black, rank 1 <-> 8)
        w_buf[base_idx + 2] = b_act
        b_buf[base_idx + 2] = w_act
        turns_buf[base_idx + 2] = -turn
        targets_buf[base_idx + 2] = p_stm

        # Sample 4: Horizontal Reflection + Color Inversion
        w_buf[base_idx + 3] = b_act_h
        b_buf[base_idx + 3] = w_act_h
        turns_buf[base_idx + 3] = -turn
        targets_buf[base_idx + 3] = p_stm

        if (i + 1) % 50000 == 0 or (i + 1) == n_base:
            print(f"  Processed {i + 1:,d} / {n_base:,d} base positions ({(i + 1) * 4:,d} samples)...", flush=True)

    elapsed = time.perf_counter() - t0
    print(f"Dataset tensor construction complete in {elapsed:.1f}s!")
    print(f"Memory size: {(w_buf.nbytes * 2 + targets_buf.nbytes + turns_buf.nbytes) / (1024*1024):.1f} MB")

    return (
        torch.from_numpy(w_buf),
        torch.from_numpy(b_buf),
        torch.from_numpy(turns_buf),
        torch.from_numpy(targets_buf),
    )

class MahixNNUE(nn.Module):
    def __init__(self, k: int = 128, m: int = 32):
        super().__init__()
        self.k = k
        self.m = m

        # 1. Feature Transformer: 768 -> 128
        self.feature_weights = nn.Parameter(torch.empty(768, k))
        self.feature_bias = nn.Parameter(torch.zeros(k))

        # 2. Dense Layer 1: 256 -> 32
        self.dense1 = nn.Linear(2 * k, m)

        # 3. Output Layer: 32 -> 1
        self.dense2 = nn.Linear(m, 1)

        # Careful symmetric initialization
        nn.init.normal_(self.feature_weights, mean=0.0, std=0.03)
        nn.init.kaiming_normal_(self.dense1.weight)
        nn.init.zeros_(self.dense1.bias)
        nn.init.normal_(self.dense2.weight, std=0.03)
        nn.init.zeros_(self.dense2.bias)

    def forward(self, w_act, b_act, turns):
        w_mask = (w_act >= 0).unsqueeze(-1)
        w_safe = torch.clamp(w_act, min=0).long()
        w_emb = self.feature_weights[w_safe] * w_mask
        acc_w = self.feature_bias + w_emb.sum(dim=1)

        b_mask = (b_act >= 0).unsqueeze(-1)
        b_safe = torch.clamp(b_act, min=0).long()
        b_emb = self.feature_weights[b_safe] * b_mask
        acc_b = self.feature_bias + b_emb.sum(dim=1)

        stm_is_white = (turns == 1).unsqueeze(-1)
        acc_stm = torch.where(stm_is_white, acc_w, acc_b)
        acc_opp = torch.where(stm_is_white, acc_b, acc_w)

        # Clipped ReLU [0, 1]
        h_stm = torch.clamp(acc_stm, 0.0, 1.0)
        h_opp = torch.clamp(acc_opp, 0.0, 1.0)
        h = torch.cat([h_stm, h_opp], dim=1)

        # Dense layer 1 with Clipped ReLU
        z1 = torch.clamp(self.dense1(h), 0.0, 1.0)

        # Output layer with Sigmoid -> predicted win probability for side to move
        out = torch.sigmoid(self.dense2(z1)).squeeze(-1)
        return out

    def export_binary(self, out_path: str):
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "wb") as f:
            f.write(b"MNN1")
            f.write(struct.pack("II", self.k, self.m))

            bias_np = self.feature_bias.detach().cpu().numpy().astype(np.float32)
            f.write(bias_np.tobytes())

            w_np = self.feature_weights.detach().cpu().numpy().astype(np.float32)
            f.write(w_np.tobytes())

            d1_w_np = self.dense1.weight.detach().cpu().numpy().astype(np.float32)
            f.write(d1_w_np.tobytes())

            d1_b_np = self.dense1.bias.detach().cpu().numpy().astype(np.float32)
            f.write(d1_b_np.tobytes())

            d2_w_np = self.dense2.weight.detach().cpu().numpy().astype(np.float32)
            f.write(d2_w_np.tobytes())

            d2_b_val = float(self.dense2.bias.detach().cpu().item())
            f.write(struct.pack("f", d2_b_val))

        size_kb = os.path.getsize(out_path) / 1024
        print(f"Exported NNUE binary to {out_path} ({size_kb:.1f} KB)")

def main():
    torch.set_num_threads(8)
    print("=" * 70)
    print("[MAHIX] NNUE v3 LARGE-SCALE 1M+ POSITION TRAINING PIPELINE")
    print(f"  PyTorch Threads: {torch.get_num_threads()}")
    print("=" * 70)

    if not os.path.exists(DATA_PATH):
        print(f"Error: {DATA_PATH} not found.")
        sys.exit(1)

    df_base = pd.read_parquet(DATA_PATH)
    print(f"Loaded {len(df_base):,d} base positions from {DATA_PATH}")

    # Build symmetric tensors
    w_t, b_t, turns_t, targets_t = build_symmetric_million_tensors(df_base)
    n_samples = len(targets_t)

    # 90% train / 10% validation split (in contiguous blocks of 4 to prevent leakage)
    n_base = len(df_base)
    val_base_count = int(n_base * 0.1)
    train_base_count = n_base - val_base_count

    train_n = train_base_count * 4
    val_n = val_base_count * 4

    train_ds = TensorDataset(w_t[:train_n], b_t[:train_n], turns_t[:train_n], targets_t[:train_n])
    val_ds = TensorDataset(w_t[train_n:], b_t[train_n:], turns_t[train_n:], targets_t[train_n:])

    print(f"Train samples: {len(train_ds):,d} | Validation samples: {len(val_ds):,d}")

    batch_size = 2048
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, pin_memory=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, pin_memory=False)

    model = MahixNNUE(k=128, m=32)
    criterion = nn.BCELoss()
    optimizer = optim.AdamW(model.parameters(), lr=0.002, weight_decay=1e-5)
    epochs = 8
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0.0001)

    print("\n--- Starting Training ---", flush=True)
    best_val_loss = float("inf")

    for epoch in range(1, epochs + 1):
        t_epoch = time.perf_counter()
        model.train()
        total_loss = 0.0
        n_batches = 0

        for w_b, b_b, turns_b, targets_b in train_loader:
            optimizer.zero_grad()
            preds = model(w_b, b_b, turns_b)
            loss = criterion(preds, targets_b)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        scheduler.step()
        avg_train_loss = total_loss / n_batches

        # Validation
        model.eval()
        val_loss = 0.0
        n_val = 0
        with torch.no_grad():
            for w_b, b_b, turns_b, targets_b in val_loader:
                preds = model(w_b, b_b, turns_b)
                val_loss += criterion(preds, targets_b).item()
                n_val += 1

        avg_val_loss = val_loss / n_val
        epoch_time = time.perf_counter() - t_epoch

        print(f"Epoch {epoch:2d}/{epochs:2d} | Train Loss: {avg_train_loss:.5f} | Val Loss: {avg_val_loss:.5f} | "
              f"LR: {scheduler.get_last_lr()[0]:.6f} | Time: {epoch_time:.1f}s", flush=True)

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            model.export_binary(OUTPUT_BIN)
            print(f"  --> Checkpoint saved (New best Val Loss: {best_val_loss:.5f})", flush=True)

    print("\n" + "=" * 70)
    print(f"[TRAINING COMPLETE] Best Validation Loss: {best_val_loss:.5f}")
    print(f"Trained on {n_samples:,d} positions under 4-fold group symmetry!")
    print(f"Model written to: {OUTPUT_BIN}")
    print("=" * 70)

if __name__ == "__main__":
    main()
