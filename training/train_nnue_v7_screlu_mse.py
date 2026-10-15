#!/usr/bin/env python3
"""
training/train_nnue_v7_screlu_mse.py — NNUE v7 (MNN3: (768 -> 128)x2 -> 32 -> 1 with SCReLU + MSE + 2-Fold Clean Symmetry)

Implements the 5-point structural fix:
1. Clean 2-Fold Symmetry Only (Original + Horizontal File Mirror `sq ^ 7`):
   - Completely strips the synthetic null-move flips (Samples 2 & 3) that poisoned 50% of the corpus.
   - Yielding 501,955 unique base positions x 2 = 1,003,910 clean Grandmaster-grounded samples.
2. Mean Squared Error (`nn.MSELoss()`) in WDL Win-Probability Space:
   - Eliminates the BCELoss entropy floor (~0.476) and scales gradients smoothly by 2*(y_hat - y)*y_hat*(1 - y_hat).
3. Squared Clipped ReLU (`SCReLU`: `clamp(x, 0, 1)^2`):
   - Provides non-linear quadratic feature interactions and smooth gradients at 0 without increasing parameter count.
   - Exports with `"MNN3"` header so C++ AVX2 executes exact 16-bit SIMD SCReLU.
4. L2-Cache-Resident Unbucketed `(768 -> 128)x2 -> 32 -> 1` Architecture:
   - Matches dataset density (502k base positions -> ~1,300+ occurrences per piece-square).
5. Large Batch Size (`batch_size = 8192`) + Native C++ `nn.EmbeddingBag`:
   - Stabilizes AdamW second-moment estimates across sparse piece-square features.
"""

import os
import sys
import time
import struct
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
V4_BIN = os.path.join(PROJECT_ROOT, "models", "mahix_nnue_v4.bin")
V5_BIN = os.path.join(PROJECT_ROOT, "models", "mahix_nnue_v5.bin")
OUTPUT_BIN = os.path.join(PROJECT_ROOT, "models", "mahix_nnue_v7.bin")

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


def _read_mnn1(bin_path: str, k: int = 128, m: int = 32):
    if not os.path.exists(bin_path):
        return None
    with open(bin_path, "rb") as f:
        magic = f.read(4)
        if magic not in (b"MNN1", b"MNN3"):
            return None
        fk, fm = struct.unpack("II", f.read(8))
        if fk != k or fm != m:
            return None
        fb = np.frombuffer(f.read(k * 4), dtype=np.float32).copy()
        fw = np.frombuffer(f.read(768 * k * 4), dtype=np.float32).reshape(768, k).copy()
        d1w = np.frombuffer(f.read(m * 2 * k * 4), dtype=np.float32).reshape(m, 2 * k).copy()
        d1b = np.frombuffer(f.read(m * 4), dtype=np.float32).copy()
        d2w = np.frombuffer(f.read(m * 4), dtype=np.float32).reshape(1, m).copy()
        d2b = struct.unpack("f", f.read(4))[0]
    return fb, fw, d1w, d1b, d2w, d2b


class MahixSCReLUNNUE(nn.Module):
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

        with torch.no_grad():
            nn.init.normal_(self.feature_bag.weight[:NUM_FEATURES], mean=0.0, std=0.05)
            self.feature_bag.weight[PADDING_IDX].zero_()

    def warm_start(self, v4_path: str, v5_path: str, alpha_v4: float = 0.65):
        w4 = _read_mnn1(v4_path, self.k, self.m)
        w5 = _read_mnn1(v5_path, self.k, self.m)
        if w4 is None and w5 is None:
            return False

        if w4 is not None and w5 is not None:
            a = alpha_v4
            b = 1.0 - alpha_v4
            fb = a * w4[0] + b * w5[0]
            fw = a * w4[1] + b * w5[1]
            d1w = a * w4[2] + b * w5[2]
            d1b = a * w4[3] + b * w5[3]
            d2w = a * w4[4] + b * w5[4]
            d2b = a * w4[5] + b * w5[5]
            print(f"Warm-started SCReLU NNUE from SWA blend ({a:.2f} * v4 + {b:.2f} * v5)!", flush=True)
        else:
            src = w4 if w4 is not None else w5
            fb, fw, d1w, d1b, d2w, d2b = src
            print("Warm-started SCReLU NNUE from single checkpoint!", flush=True)

        with torch.no_grad():
            self.feature_bias.copy_(torch.from_numpy(fb))
            self.feature_bag.weight[:NUM_FEATURES].copy_(torch.from_numpy(fw))
            self.feature_bag.weight[PADDING_IDX].zero_()
            self.dense1.weight.copy_(torch.from_numpy(d1w))
            self.dense1.bias.copy_(torch.from_numpy(d1b))
            self.dense2.weight.copy_(torch.from_numpy(d2w))
            self.dense2.bias.fill_(d2b)
        return True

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

    def export_binary(self, out_path: str):
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        fw_np = self.feature_bag.weight[:NUM_FEATURES].detach().cpu().numpy().astype(np.float32)
        with open(out_path, "wb") as f:
            f.write(b"MNN3")
            f.write(struct.pack("II", self.k, self.m))
            f.write(self.feature_bias.detach().cpu().numpy().astype(np.float32).tobytes())
            f.write(fw_np.tobytes())
            f.write(self.dense1.weight.detach().cpu().numpy().astype(np.float32).tobytes())
            f.write(self.dense1.bias.detach().cpu().numpy().astype(np.float32).tobytes())
            f.write(self.dense2.weight.detach().cpu().numpy().astype(np.float32).tobytes())
            f.write(struct.pack("f", float(self.dense2.bias.detach().cpu().item())))
        print(f"Exported MNN3 SCReLU NNUE v7 binary to {out_path} ({os.path.getsize(out_path)/1024:.1f} KB)", flush=True)


def train_v7(epochs: int = 10):
    torch.set_num_threads(8)
    print("=" * 85)
    print("[MAHIX] NNUE v7 (MNN3: (768 -> 128)x2 -> 32 -> 1 | SCReLU + MSE + 2-Fold + Batch 8192)")
    print("=" * 85, flush=True)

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

    model = MahixSCReLUNNUE(k=128, m=32)
    model.warm_start(V4_BIN, V5_BIN, alpha_v4=0.65)

    criterion = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0.00004)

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
        print(
            f"Epoch {epoch:2d}/{epochs:2d} | Train MSE: {train_loss:.6f} (RMSE: {train_loss**0.5:.4f}) | "
            f"Val MSE: {val_loss:.6f} (RMSE: {val_loss**0.5:.4f}) | LR: {scheduler.get_last_lr()[0]:.6f} | Time: {dt:.1f}s",
            flush=True,
        )

        if val_loss < best_val:
            best_val = val_loss
            model.export_binary(OUTPUT_BIN)

    print(f"\n[DONE] Best Val MSE: {best_val:.6f} (RMSE: {best_val**0.5:.4f}). NNUE v7 saved to {OUTPUT_BIN}", flush=True)
    return OUTPUT_BIN


if __name__ == "__main__":
    train_v7()
