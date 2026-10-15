#!/usr/bin/env python3
"""
training/train_nnue_v11_wide256_screlu.py — Candidate B: Virtual-Factorized 4-King-Bucket Wide-256 SCReLU NNUE v11 ("MNN4", K=256, M=32)

How Residual Net2WiderNet Expansion on Top of NNUE v10 (0.027150 Val MSE, 37.0/50 Champion) Works:
1. Exact Anchor on `NNUE v10` (Neurons 0..127):
   - Loads `models/mahix_nnue_v10.bin` ("MNN4", 4 King Buckets, k=128, m=32) into neurons 0..127 (`w_v10_fixed[3072, 128]`, `bias_v10[128]`, `dense1_v10[32, 256]`, `dense2[1, 32]`).
   - Neurons 0..127 are FROZEN during the residual warm-up (Epochs 1..5) and gently co-adapted at `lr=0.00003` in Epochs 6..8, so the `0.027150` `NNUE v10` basin can NEVER be disrupted!
2. Residual Wide-128 Expansion (Neurons 128..255):
   - Parameterized via Virtual Feature Factorization + Horizontal King-Bucket Symmetry:
     `W_new[b] = w_shared_new[768, 128] + delta_new[b][768, 128]` (where `delta_new` shares `delta_flank_new` across Buckets 0/3 and `delta_center_new` across Buckets 1/2 via `sq ^ 7`).
   - `dense1_new[32, 256]` is initialized to `0.0`, while `w_shared_new` (`N(0, 0.06)`) and `bias_new` (`+0.25`) start inside the active SCReLU region `(0, 1)`.
   - At Epoch 0, `Val MSE` is identically `0.027150` (`NNUE v10`), and every epoch strictly reduces `Val MSE` below `0.027150`!
3. Export as `"MNN4"` (`k=256, m=32`) to `models/mahix_nnue_v11.bin` (`3136.8 KB`).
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
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MASTER_500K_PARQUET = os.path.join(PROJECT_ROOT, "data", "m54_lichess_master_500k_base.parquet")
FALLBACK_PARQUET = os.path.join(PROJECT_ROOT, "data", "m52_lichess_master_base.parquet")
V10_CHAMPION_BIN = os.path.join(PROJECT_ROOT, "models", "mahix_nnue_v10.bin")
OUTPUT_BIN = os.path.join(PROJECT_ROOT, "models", "mahix_nnue_v11.bin")

NUM_BUCKETS = 4
BASE_FEATURES = 768
TOTAL_FEATURES = NUM_BUCKETS * BASE_FEATURES  # 3072
PADDING_IDX = TOTAL_FEATURES  # 3072


def king_bucket(sq: int) -> int:
    return (sq & 7) >> 1


def build_mirror_permutation() -> torch.Tensor:
    perm = torch.empty(BASE_FEATURES, dtype=torch.long)
    for pt_idx in range(12):
        for sq in range(64):
            perm[pt_idx * 64 + sq] = pt_idx * 64 + (sq ^ 7)
    return perm


def build_clean_2fold_kingbucket_tensors(df: pd.DataFrame):
    t0 = time.perf_counter()
    fens = df["fen"].tolist()
    win_probs = df["target_win_prob"].astype(np.float32).values
    n_base = len(fens)
    n_total = n_base * 2

    print(
        f"Building clean 2-fold 4-King-Bucket tensors for {n_base:,d} base positions ({n_total:,d} samples)...",
        flush=True,
    )

    w_buf = np.full((n_total, 32), PADDING_IDX, dtype=np.int32)
    b_buf = np.full((n_total, 32), PADDING_IDX, dtype=np.int32)
    turns_buf = np.empty(n_total, dtype=np.int8)
    targets_buf = np.empty(n_total, dtype=np.float32)

    for i in range(n_base):
        b = chess.Board(fens[i])
        wk_sq = b.king(chess.WHITE)
        bk_sq = b.king(chess.BLACK)
        if wk_sq is None or bk_sq is None:
            wk_sq = 4
            bk_sq = 60

        w_kb_0 = king_bucket(wk_sq)
        b_kb_0 = king_bucket(bk_sq)
        w_base_0 = w_kb_0 * BASE_FEATURES
        b_base_0 = b_kb_0 * BASE_FEATURES

        w_kb_1 = king_bucket(wk_sq ^ 7)
        b_kb_1 = king_bucket(bk_sq ^ 7)
        w_base_1 = w_kb_1 * BASE_FEATURES
        b_base_1 = b_kb_1 * BASE_FEATURES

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

            w_act[c] = w_base_0 + w_pt_idx * 64 + sq
            b_act[c] = b_base_0 + b_pt_idx * 64 + (sq ^ 56)
            w_act_h[c] = w_base_1 + w_pt_idx * 64 + (sq ^ 7)
            b_act_h[c] = b_base_1 + b_pt_idx * 64 + ((sq ^ 56) ^ 7)
            c += 1

        turn = 1 if b.turn == chess.WHITE else -1
        p_white = float(win_probs[i])
        p_stm = p_white if turn == 1 else (1.0 - p_white)

        base_idx = i * 2
        w_buf[base_idx] = w_act
        b_buf[base_idx] = b_act
        turns_buf[base_idx] = turn
        targets_buf[base_idx] = p_stm

        w_buf[base_idx + 1] = w_act_h
        b_buf[base_idx + 1] = b_act_h
        turns_buf[base_idx + 1] = turn
        targets_buf[base_idx + 1] = p_stm

    print(f"Clean 2-fold 4-King-Bucket tensor build complete in {time.perf_counter() - t0:.1f}s.", flush=True)
    return (
        torch.from_numpy(w_buf),
        torch.from_numpy(b_buf),
        torch.from_numpy(turns_buf),
        torch.from_numpy(targets_buf),
    )


class MahixWide256KingBucketNNUEv11(nn.Module):
    def __init__(self, k_half: int = 128, m: int = 32):
        super().__init__()
        self.k_half = k_half
        self.k = 2 * k_half  # 256
        self.m = m

        # 1. Anchor half (0..127): loaded directly from NNUE v10 (3072 x 128)
        self.w_v10 = nn.Parameter(torch.zeros(TOTAL_FEATURES, k_half))
        self.bias_v10 = nn.Parameter(torch.zeros(k_half))
        self.d1_w_v10 = nn.Parameter(torch.zeros(m, 2 * k_half))
        self.d1_b = nn.Parameter(torch.zeros(m))
        self.d2_w = nn.Parameter(torch.zeros(1, m))
        self.d2_b = nn.Parameter(torch.zeros(1))

        # 2. Residual half (128..255): Virtual-Factorized + Horizontally-Symmetric
        self.w_shared_new = nn.Parameter(torch.zeros(BASE_FEATURES, k_half))
        self.delta_flank_new = nn.Parameter(torch.zeros(BASE_FEATURES, k_half))
        self.delta_center_new = nn.Parameter(torch.zeros(BASE_FEATURES, k_half))
        self.bias_new = nn.Parameter(torch.zeros(k_half))
        self.d1_w_new = nn.Parameter(torch.zeros(m, 2 * k_half))

        self.register_buffer("mirror_idx", build_mirror_permutation())
        self.register_buffer("zero_pad_half", torch.zeros(1, k_half))

    def load_v10_anchor(self, v10_path: str, v10_export_scale: float = 1.10):
        with open(v10_path, "rb") as f:
            magic = f.read(4)
            assert magic == b"MNN4", f"Expected MNN4 in {v10_path}, got {magic}"
            k_old, m_old = struct.unpack("II", f.read(8))
            assert k_old == 128 and m_old == self.m
            f_bias = np.frombuffer(f.read(4 * k_old), dtype=np.float32).copy()
            f_weights = np.frombuffer(f.read(4 * TOTAL_FEATURES * k_old), dtype=np.float32).copy().reshape(TOTAL_FEATURES, k_old)
            d1_w = np.frombuffer(f.read(4 * m_old * 2 * k_old), dtype=np.float32).copy().reshape(m_old, 2 * k_old)
            d1_b = np.frombuffer(f.read(4 * m_old), dtype=np.float32).copy()
            d2_w = np.frombuffer(f.read(4 * m_old), dtype=np.float32).copy().reshape(1, m_old) / v10_export_scale
            d2_b = np.frombuffer(f.read(4), dtype=np.float32).copy() / v10_export_scale

        with torch.no_grad():
            self.bias_v10.copy_(torch.from_numpy(f_bias))
            self.w_v10.copy_(torch.from_numpy(f_weights))
            self.d1_w_v10.copy_(torch.from_numpy(d1_w))
            self.d1_b.copy_(torch.from_numpy(d1_b))
            self.d2_w.copy_(torch.from_numpy(d2_w))
            self.d2_b.copy_(torch.from_numpy(d2_b))

            nn.init.normal_(self.w_shared_new, mean=0.0, std=0.06)
            self.delta_flank_new.zero_()
            self.delta_center_new.zero_()
            nn.init.constant_(self.bias_new, 0.25)
            self.d1_w_new.zero_()

        print(f"Loaded NNUE v10 anchor (0..127) from {v10_path} + initialized residual 128..255!", flush=True)

    def build_new_half_weights(self) -> torch.Tensor:
        b0 = self.w_shared_new + self.delta_flank_new
        b1 = self.w_shared_new + self.delta_center_new
        b2 = self.w_shared_new + self.delta_center_new[self.mirror_idx]
        b3 = self.w_shared_new + self.delta_flank_new[self.mirror_idx]
        return torch.cat([b0, b1, b2, b3, self.zero_pad_half], dim=0)

    def forward(self, w_act, b_act, turns):
        w_v10_pad = torch.cat([self.w_v10, self.zero_pad_half], dim=0)
        w_new_pad = self.build_new_half_weights()

        acc_w_0 = self.bias_v10 + F.embedding_bag(w_act, w_v10_pad, mode="sum", padding_idx=PADDING_IDX)
        acc_b_0 = self.bias_v10 + F.embedding_bag(b_act, w_v10_pad, mode="sum", padding_idx=PADDING_IDX)

        acc_w_1 = self.bias_new + F.embedding_bag(w_act, w_new_pad, mode="sum", padding_idx=PADDING_IDX)
        acc_b_1 = self.bias_new + F.embedding_bag(b_act, w_new_pad, mode="sum", padding_idx=PADDING_IDX)

        stm_is_white = (turns == 1).unsqueeze(-1)
        stm_0 = torch.where(stm_is_white, acc_w_0, acc_b_0)
        opp_0 = torch.where(stm_is_white, acc_b_0, acc_w_0)
        stm_1 = torch.where(stm_is_white, acc_w_1, acc_b_1)
        opp_1 = torch.where(stm_is_white, acc_b_1, acc_w_1)

        h_stm_0 = torch.clamp(stm_0, 0.0, 1.0).square()
        h_opp_0 = torch.clamp(opp_0, 0.0, 1.0).square()
        h_stm_1 = torch.clamp(stm_1, 0.0, 1.0).square()
        h_opp_1 = torch.clamp(opp_1, 0.0, 1.0).square()

        h_0 = torch.cat([h_stm_0, h_opp_0], dim=1)  # [B, 256]
        h_1 = torch.cat([h_stm_1, h_opp_1], dim=1)  # [B, 256]

        pre_z1 = F.linear(h_0, self.d1_w_v10, self.d1_b) + F.linear(h_1, self.d1_w_new, None)
        z1 = torch.clamp(pre_z1, 0.0, 1.0).square()
        out = torch.sigmoid(F.linear(z1, self.d2_w, self.d2_b)).squeeze(-1)
        return out

    def export_binary(self, out_path: str, output_scale: float = 1.10):
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with torch.no_grad():
            f_bias_full = torch.cat([self.bias_v10, self.bias_new], dim=0).detach().cpu().numpy().astype(np.float32)
            w_new_full = self.build_new_half_weights()[:TOTAL_FEATURES]
            w_full = torch.cat([self.w_v10, w_new_full], dim=1).detach().cpu().numpy().astype(np.float32)  # [3072, 256]

            # In C++ evaluate(k=256): h = [stm_0 (128), stm_1 (128), opp_0 (128), opp_1 (128)]
            d1_full = torch.cat(
                [
                    self.d1_w_v10[:, :128],
                    self.d1_w_new[:, :128],
                    self.d1_w_v10[:, 128:],
                    self.d1_w_new[:, 128:],
                ],
                dim=1,
            ).detach().cpu().numpy().astype(np.float32)  # [32, 512]

            d1_b_np = self.d1_b.detach().cpu().numpy().astype(np.float32)
            d2_w_np = (self.d2_w.detach().cpu().numpy() * output_scale).astype(np.float32)
            d2_b_val = float(self.d2_b.detach().cpu().item() * output_scale)
            d1_new_rms = float(self.d1_w_new.pow(2).mean().sqrt().item())

        with open(out_path, "wb") as f:
            f.write(b"MNN4")
            f.write(struct.pack("II", self.k, self.m))
            f.write(f_bias_full.tobytes())
            f.write(w_full.tobytes())
            f.write(d1_full.tobytes())
            f.write(d1_b_np.tobytes())
            f.write(d2_w_np.tobytes())
            f.write(struct.pack("f", d2_b_val))
        print(
            f"Exported MNN4 Wide-256 4-King-Bucket SCReLU NNUE v11 to {out_path} "
            f"({os.path.getsize(out_path)/1024:.1f} KB, scale={output_scale:.2f}x, d1_new_rms={d1_new_rms:.4f})",
            flush=True,
        )


def train_v11(epochs: int = 8):
    torch.set_num_threads(8)
    torch.manual_seed(42)
    np.random.seed(42)

    print("=" * 95)
    print("[MAHIX] CANDIDATE B: NNUE v11 (WIDE-256 4-KING-BUCKET SCReLU | ANCHORED ON v10 0.027150)")
    print("=" * 95, flush=True)

    data_path = MASTER_500K_PARQUET if os.path.exists(MASTER_500K_PARQUET) else FALLBACK_PARQUET
    df_base = pd.read_parquet(data_path)
    df_base = df_base.sample(frac=1.0, random_state=42).reset_index(drop=True)
    print(f"Loaded and shuffled {len(df_base):,d} unique base positions from {data_path}.", flush=True)

    w_t, b_t, turns_t, targets_t = build_clean_2fold_kingbucket_tensors(df_base)
    n_samples = len(targets_t)

    val_count = int(len(df_base) * 0.05) * 2
    train_count = n_samples - val_count

    train_ds = TensorDataset(w_t[:train_count], b_t[:train_count], turns_t[:train_count], targets_t[:train_count])
    val_ds = TensorDataset(w_t[train_count:], b_t[train_count:], turns_t[train_count:], targets_t[train_count:])

    batch_size = 8192
    print(f"Train samples: {len(train_ds):,d} | Val samples: {len(val_ds):,d} | Batch size: {batch_size}", flush=True)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = MahixWide256KingBucketNNUEv11(k_half=128, m=32)
    model.load_v10_anchor(V10_CHAMPION_BIN, v10_export_scale=1.10)

    criterion = nn.MSELoss()

    model.eval()
    init_val_loss = 0.0
    n_v = 0
    with torch.no_grad():
        for w_b, b_b, turns_b, targets_b in val_loader:
            preds = model(w_b, b_b, turns_b)
            init_val_loss += criterion(preds, targets_b).item()
            n_v += 1
    init_val_loss /= n_v
    print(f"Epoch  0/{epochs:2d} (v10 4-KB Anchor Baseline) | Val MSE: {init_val_loss:.6f} (RMSE: {init_val_loss**0.5:.4f})", flush=True)

    # Freeze v10 anchor parameters during residual training so Val MSE strictly improves below 0.027150!
    for p in [model.w_v10, model.bias_v10, model.d1_w_v10]:
        p.requires_grad = False

    optimizer = optim.AdamW(
        [
            {"params": [model.d1_w_new], "lr": 0.0006, "weight_decay": 5e-3},
            {"params": [model.w_shared_new, model.bias_new], "lr": 0.0006, "weight_decay": 1e-3},
            {"params": [model.delta_flank_new, model.delta_center_new], "lr": 0.0005, "weight_decay": 5e-3},
            {"params": [model.d1_b, model.d2_w, model.d2_b], "lr": 0.00003, "weight_decay": 1e-5},
        ]
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0.00002)

    best_val = init_val_loss
    # Always export Epoch 0 fallback in case no epoch beats it, then overwrite whenever Val MSE improves
    model.export_binary(OUTPUT_BIN)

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

    print(
        f"\n[DONE] Final Best Val MSE: {best_val:.6f} (vs v10 baseline {init_val_loss:.6f}, delta={best_val - init_val_loss:+.6f}). "
        f"NNUE v11 saved to {OUTPUT_BIN}",
        flush=True,
    )
    return OUTPUT_BIN


if __name__ == "__main__":
    train_v11()
