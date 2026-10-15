#!/usr/bin/env python3
"""
training/train_nnue_v4_master.py — NNUE v4 Master-Tuned Training Pipeline.

Key Improvements over v3:
1. True 4-Fold Non-Redundant Symmetry Group:
   - Sample 0: Original (w_act, b_act), turn = +turn, target = p_stm
   - Sample 1: File-Mirrored (w_act_h, b_act_h), turn = +turn, target = p_stm
   - Sample 2: Perspective-Flipped (w_act, b_act), turn = -turn (swaps acc_stm <-> acc_opp),
               target = sigma((-cp_stm + 20.0) / 400.0)
   - Sample 3: Mirrored + Perspective-Flipped (w_act_h, b_act_h), turn = -turn,
               target = sigma((-cp_stm + 20.0) / 400.0)
2. Dual-Objective Master Corpus:
   Combines 192k deep-labeled positions with 50k Lichess 2400+ Grandmaster positions
   (blended 80% Stockfish 19 + 20% Grandmaster Game Outcome) -> ~968,000 total samples.
3. Warm-Start from NNUE v3 Champion (`models/mahix_nnue_v3.bin`).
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
MASTER_PARQUET = os.path.join(PROJECT_ROOT, "data", "m52_lichess_master_base.parquet")
FALLBACK_PARQUET = os.path.join(PROJECT_ROOT, "data", "m48_1m_base.parquet")
V3_BIN = os.path.join(PROJECT_ROOT, "models", "mahix_nnue_v3.bin")
OUTPUT_BIN = os.path.join(PROJECT_ROOT, "models", "mahix_nnue_v4.bin")

def prob_to_cp(p: float) -> float:
    p_clamped = max(0.0005, min(0.9995, float(p)))
    return -400.0 * math.log10(1.0 / p_clamped - 1.0)

def cp_to_prob(cp: float) -> float:
    return 1.0 / (1.0 + math.pow(10.0, -cp / 400.0))

def build_tensors(df: pd.DataFrame):
    t0 = time.perf_counter()
    fens = df["fen"].tolist()
    win_probs = df["target_win_prob"].astype(np.float32).values
    n_base = len(fens)
    n_total = n_base * 4

    print(f"Building true 4-fold non-redundant symmetric tensors for {n_base:,d} base positions ({n_total:,d} total samples)...", flush=True)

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

                w_pt_idx = (pt - 1) if is_white else (6 + pt - 1)
                w_feat = w_pt_idx * 64 + sq
                w_feat_h = w_pt_idx * 64 + (sq ^ 7)

                b_pt_idx = (pt - 1) if not is_white else (6 + pt - 1)
                b_feat = b_pt_idx * 64 + (sq ^ 56)
                b_feat_h = b_pt_idx * 64 + ((sq ^ 56) ^ 7)

                w_act[c] = w_feat
                b_act[c] = b_feat
                w_act_h[c] = w_feat_h
                b_act_h[c] = b_feat_h
                c += 1

        turn = 1 if b.turn == chess.WHITE else -1
        p_white = float(win_probs[i])
        p_stm = p_white if turn == 1 else (1.0 - p_white)

        # Compute realistic perspective-flipped target with +20cp tempo bonus for having the move
        cp_stm = prob_to_cp(p_stm)
        p_opp_with_tempo = cp_to_prob(-cp_stm + 20.0)

        base_idx = i * 4
        # 1. Original
        w_buf[base_idx] = w_act
        b_buf[base_idx] = b_act
        turns_buf[base_idx] = turn
        targets_buf[base_idx] = p_stm

        # 2. Horizontal File Mirror (a <-> h)
        w_buf[base_idx + 1] = w_act_h
        b_buf[base_idx + 1] = b_act_h
        turns_buf[base_idx + 1] = turn
        targets_buf[base_idx + 1] = p_stm

        # 3. Perspective Flip (same board, side to move flipped -> swaps acc_stm and acc_opp!)
        w_buf[base_idx + 2] = w_act
        b_buf[base_idx + 2] = b_act
        turns_buf[base_idx + 2] = -turn
        targets_buf[base_idx + 2] = p_opp_with_tempo

        # 4. Horizontal Mirror + Perspective Flip
        w_buf[base_idx + 3] = w_act_h
        b_buf[base_idx + 3] = b_act_h
        turns_buf[base_idx + 3] = -turn
        targets_buf[base_idx + 3] = p_opp_with_tempo

    print(f"Tensor build complete in {time.perf_counter() - t0:.1f}s.", flush=True)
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

        self.feature_weights = nn.Parameter(torch.empty(768, k))
        self.feature_bias = nn.Parameter(torch.zeros(k))
        self.dense1 = nn.Linear(2 * k, m)
        self.dense2 = nn.Linear(m, 1)

        nn.init.normal_(self.feature_weights, mean=0.0, std=0.05)
        nn.init.kaiming_normal_(self.dense1.weight)
        nn.init.zeros_(self.dense1.bias)
        nn.init.normal_(self.dense2.weight, std=0.05)
        nn.init.zeros_(self.dense2.bias)

    def load_binary(self, bin_path: str):
        if not os.path.exists(bin_path):
            return False
        with open(bin_path, "rb") as f:
            magic = f.read(4)
            if magic != b"MNN1":
                return False
            k, m = struct.unpack("II", f.read(8))
            if k != self.k or m != self.m:
                return False
            fb = np.frombuffer(f.read(k * 4), dtype=np.float32).copy()
            fw = np.frombuffer(f.read(768 * k * 4), dtype=np.float32).reshape(768, k).copy()
            d1w = np.frombuffer(f.read(m * 2 * k * 4), dtype=np.float32).reshape(m, 2 * k).copy()
            d1b = np.frombuffer(f.read(m * 4), dtype=np.float32).copy()
            d2w = np.frombuffer(f.read(m * 4), dtype=np.float32).reshape(1, m).copy()
            d2b = struct.unpack("f", f.read(4))[0]

        with torch.no_grad():
            self.feature_bias.copy_(torch.from_numpy(fb))
            self.feature_weights.copy_(torch.from_numpy(fw))
            self.dense1.weight.copy_(torch.from_numpy(d1w))
            self.dense1.bias.copy_(torch.from_numpy(d1b))
            self.dense2.weight.copy_(torch.from_numpy(d2w))
            self.dense2.bias.fill_(d2b)
        print(f"Warm-started NNUE weights from {bin_path}", flush=True)
        return True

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

        h_stm = torch.clamp(acc_stm, 0.0, 1.0)
        h_opp = torch.clamp(acc_opp, 0.0, 1.0)
        h = torch.cat([h_stm, h_opp], dim=1)

        z1 = torch.clamp(self.dense1(h), 0.0, 1.0)
        out = torch.sigmoid(self.dense2(z1)).squeeze(-1)
        return out

    def export_binary(self, out_path: str):
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "wb") as f:
            f.write(b"MNN1")
            f.write(struct.pack("II", self.k, self.m))
            f.write(self.feature_bias.detach().cpu().numpy().astype(np.float32).tobytes())
            f.write(self.feature_weights.detach().cpu().numpy().astype(np.float32).tobytes())
            f.write(self.dense1.weight.detach().cpu().numpy().astype(np.float32).tobytes())
            f.write(self.dense1.bias.detach().cpu().numpy().astype(np.float32).tobytes())
            f.write(self.dense2.weight.detach().cpu().numpy().astype(np.float32).tobytes())
            f.write(struct.pack("f", float(self.dense2.bias.detach().cpu().item())))
        print(f"Exported NNUE v4 binary to {out_path} ({os.path.getsize(out_path)/1024:.1f} KB)", flush=True)

def train_v4(epochs: int = 5):
    torch.set_num_threads(8)
    print("=" * 75)
    print("[MAHIX] NNUE v4 MASTER-TUNED TRAINING PIPELINE")
    print("=" * 75, flush=True)

    data_path = MASTER_PARQUET if os.path.exists(MASTER_PARQUET) else FALLBACK_PARQUET
    df_base = pd.read_parquet(data_path)
    df_base = df_base.sample(frac=1.0, random_state=42).reset_index(drop=True)
    print(f"Loaded and shuffled {len(df_base):,d} base master positions from {data_path}.", flush=True)

    w_t, b_t, turns_t, targets_t = build_tensors(df_base)
    n_samples = len(targets_t)

    val_count = int(len(df_base) * 0.05) * 4
    train_count = n_samples - val_count

    train_ds = TensorDataset(w_t[:train_count], b_t[:train_count], turns_t[:train_count], targets_t[:train_count])
    val_ds = TensorDataset(w_t[train_count:], b_t[train_count:], turns_t[train_count:], targets_t[train_count:])

    print(f"Train samples: {len(train_ds):,d} | Val samples: {len(val_ds):,d}", flush=True)

    batch_size = 1024
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = MahixNNUE(128, 32)
    model.load_binary(V3_BIN)

    criterion = nn.BCELoss()
    optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0.00005)

    best_val = float("inf")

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
        print(f"Epoch {epoch:2d}/{epochs:2d} | Train: {train_loss:.5f} | Val: {val_loss:.5f} | LR: {scheduler.get_last_lr()[0]:.6f} | Time: {dt:.1f}s", flush=True)

        if val_loss < best_val:
            best_val = val_loss
            model.export_binary(OUTPUT_BIN)

    print(f"\n[DONE] Best Val Loss: {best_val:.5f}. NNUE v4 saved to {OUTPUT_BIN}", flush=True)
    return OUTPUT_BIN

if __name__ == "__main__":
    train_v4()
