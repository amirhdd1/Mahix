#!/usr/bin/env python3
# Copyright (C) 2026 Amirhossein Haddadi
# SPDX-License-Identifier: GPL-3.0-only
"""
training/train_nnue_v12_distilled_qat_128.py — Option 1: Teacher-Student Knowledge Distillation + QAT NNUE v12 (k=128)

Combines:
1. Teacher-Student Knowledge Distillation:
   - Teacher: `NNUE v11` Wide-256 (`(4x768 -> 256)x2 -> 32 -> 1`, Val MSE = 0.027056, +27.9 Elo winner at 1.0s/move).
   - Student: `NNUE v12` Fast-128 (`(4x768 -> 128)x2 -> 32 -> 1`), anchored on `NNUE v10` (Val MSE = 0.027150, 37.0/50 250ms champion).
   - Distillation Target: `0.65 * Ground_Truth + 0.35 * Teacher_v11_Pred`.
2. Quantization-Aware Training (QAT) via Straight-Through Estimator (STE):
   - Simulates exact C++ AVX2 fixed-point quantization (`S1 = 508.0` int16 accumulator, `S2 = 64.0` int8 Dense 1) in the forward pass so the student adapts its weights to zero out C++ int8 rounding error.
"""

import os
import sys
import time
import math
import struct
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from training.train_nnue_v10_factorized_kingbucket import (
    MASTER_500K_PARQUET,
    FALLBACK_PARQUET,
    NUM_BUCKETS,
    BASE_FEATURES,
    TOTAL_FEATURES,
    PADDING_IDX,
    build_mirror_permutation,
    build_clean_2fold_kingbucket_tensors,
)

V10_STUDENT_ANCHOR_BIN = os.path.join(PROJECT_ROOT, "models", "mahix_nnue_v10.bin")
V11_TEACHER_BIN = os.path.join(PROJECT_ROOT, "models", "mahix_nnue_v11.bin")
OUTPUT_V12_BIN = os.path.join(PROJECT_ROOT, "models", "mahix_nnue_v12.bin")


class TeacherNNUEv11(nn.Module):
    """Exact frozen Teacher model loaded from models/mahix_nnue_v11.bin (k=256, m=32)."""
    def __init__(self, v11_path: str, export_scale: float = 1.10):
        super().__init__()
        with open(v11_path, "rb") as f:
            magic = f.read(4)
            assert magic == b"MNN4", f"Expected MNN4 in {v11_path}, got {magic}"
            k, m = struct.unpack("II", f.read(8))
            self.k = k
            self.m = m
            f_bias = np.frombuffer(f.read(4 * k), dtype=np.float32).copy()
            f_weights = np.frombuffer(f.read(4 * TOTAL_FEATURES * k), dtype=np.float32).copy().reshape(TOTAL_FEATURES, k)
            d1_w = np.frombuffer(f.read(4 * m * 2 * k), dtype=np.float32).copy().reshape(m, 2 * k)
            d1_b = np.frombuffer(f.read(4 * m), dtype=np.float32).copy()
            d2_w = np.frombuffer(f.read(4 * m), dtype=np.float32).copy().reshape(1, m) / export_scale
            d2_b = np.frombuffer(f.read(4), dtype=np.float32).copy() / export_scale

        w_pad = np.vstack([f_weights, np.zeros((1, k), dtype=np.float32)])
        self.register_buffer("w_eff", torch.from_numpy(w_pad))
        self.register_buffer("feature_bias", torch.from_numpy(f_bias))
        self.register_buffer("d1_w", torch.from_numpy(d1_w))
        self.register_buffer("d1_b", torch.from_numpy(d1_b))
        self.register_buffer("d2_w", torch.from_numpy(d2_w))
        self.register_buffer("d2_b", torch.from_numpy(d2_b))

    @torch.no_grad()
    def forward(self, w_act, b_act, turns):
        acc_w = self.feature_bias + F.embedding_bag(w_act, self.w_eff, mode="sum", padding_idx=PADDING_IDX)
        acc_b = self.feature_bias + F.embedding_bag(b_act, self.w_eff, mode="sum", padding_idx=PADDING_IDX)

        stm_is_white = (turns == 1).unsqueeze(-1)
        acc_stm = torch.where(stm_is_white, acc_w, acc_b)
        acc_opp = torch.where(stm_is_white, acc_b, acc_w)

        h_stm = torch.clamp(acc_stm, 0.0, 1.0).square()
        h_opp = torch.clamp(acc_opp, 0.0, 1.0).square()
        h = torch.cat([h_stm, h_opp], dim=1)

        z1 = torch.clamp(F.linear(h, self.d1_w, self.d1_b), 0.0, 1.0).square()
        out = torch.sigmoid(F.linear(z1, self.d2_w, self.d2_b)).squeeze(-1)
        return out


class DistilledQATStudentNNUEv12(nn.Module):
    """
    k=128 Student anchored on NNUE v10 (0.027150) with:
      - Factorized + horizontally-symmetric residual tables (`w_shared_res`, `delta_flank_res`, `delta_center_res`)
      - Straight-Through Estimator (STE) Fake-Quantization matching C++ AVX2 (S1=508.0, S2=64.0)
    """
    def __init__(self, v10_path: str, k: int = 128, m: int = 32, export_scale: float = 1.10):
        super().__init__()
        self.k = k
        self.m = m

        with open(v10_path, "rb") as f:
            magic = f.read(4)
            assert magic == b"MNN4", f"Expected MNN4 in {v10_path}, got {magic}"
            fk, fm = struct.unpack("II", f.read(8))
            assert fk == k and fm == m
            f_bias = np.frombuffer(f.read(4 * k), dtype=np.float32).copy()
            f_weights = np.frombuffer(f.read(4 * TOTAL_FEATURES * k), dtype=np.float32).copy().reshape(NUM_BUCKETS, BASE_FEATURES, k)
            d1_w = np.frombuffer(f.read(4 * m * 2 * k), dtype=np.float32).copy().reshape(m, 2 * k)
            d1_b = np.frombuffer(f.read(4 * m), dtype=np.float32).copy()
            d2_w = np.frombuffer(f.read(4 * m), dtype=np.float32).copy().reshape(1, m) / export_scale
            d2_b = np.frombuffer(f.read(4), dtype=np.float32).copy() / export_scale

        # Frozen v10 bucket anchor [4, 768, 128]
        self.register_buffer("v10_w_anchor", torch.from_numpy(f_weights))
        self.register_buffer("mirror_idx", build_mirror_permutation())
        self.register_buffer("zero_pad", torch.zeros(1, k))

        # Trainable factorized + horizontally-symmetric residual tables (initialized to 0.0)
        self.w_shared_res = nn.Parameter(torch.zeros(BASE_FEATURES, k))
        self.delta_flank_res = nn.Parameter(torch.zeros(BASE_FEATURES, k))
        self.delta_center_res = nn.Parameter(torch.zeros(BASE_FEATURES, k))

        self.feature_bias = nn.Parameter(torch.from_numpy(f_bias))
        self.dense1 = nn.Linear(2 * k, m)
        self.dense2 = nn.Linear(m, 1)

        with torch.no_grad():
            self.dense1.weight.copy_(torch.from_numpy(d1_w))
            self.dense1.bias.copy_(torch.from_numpy(d1_b))
            self.dense2.weight.copy_(torch.from_numpy(d2_w))
            self.dense2.bias.copy_(torch.from_numpy(d2_b))

    def build_effective_weights(self, use_qat: bool = True) -> torch.Tensor:
        b0 = self.v10_w_anchor[0] + self.w_shared_res + self.delta_flank_res
        b1 = self.v10_w_anchor[1] + self.w_shared_res + self.delta_center_res
        b2 = self.v10_w_anchor[2] + self.w_shared_res + self.delta_center_res[self.mirror_idx]
        b3 = self.v10_w_anchor[3] + self.w_shared_res + self.delta_flank_res[self.mirror_idx]
        w_full = torch.cat([b0, b1, b2, b3], dim=0)
        if use_qat:
            w_q = torch.round(w_full * 508.0) / 508.0
            w_full = w_full + (w_q - w_full).detach()
        return torch.cat([w_full, self.zero_pad], dim=0)

    def forward(self, w_act, b_act, turns, use_qat: bool = True):
        w_eff = self.build_effective_weights(use_qat=use_qat)
        fb = self.feature_bias
        if use_qat:
            fb_q = torch.round(fb * 508.0) / 508.0
            fb = fb + (fb_q - fb).detach()

        acc_w = fb + F.embedding_bag(w_act, w_eff, mode="sum", padding_idx=PADDING_IDX)
        acc_b = fb + F.embedding_bag(b_act, w_eff, mode="sum", padding_idx=PADDING_IDX)

        stm_is_white = (turns == 1).unsqueeze(-1)
        acc_stm = torch.where(stm_is_white, acc_w, acc_b)
        acc_opp = torch.where(stm_is_white, acc_b, acc_w)

        h_stm = torch.clamp(acc_stm, 0.0, 1.0).square()
        h_opp = torch.clamp(acc_opp, 0.0, 1.0).square()
        h = torch.cat([h_stm, h_opp], dim=1)
        if use_qat:
            acc_cat = torch.cat([acc_stm, acc_opp], dim=1)
            v_int = torch.clamp(torch.floor(torch.round(acc_cat * 508.0) / 4.0), 0.0, 127.0)
            h_q = torch.floor((v_int * v_int + v_int) / 128.0) / 127.0
            h = h + (h_q - h).detach()

        d1_w = self.dense1.weight
        d1_b = self.dense1.bias
        if use_qat:
            d1_w_q = torch.clamp(torch.round(d1_w * 64.0), -128.0, 127.0) / 64.0
            d1_w = d1_w + (d1_w_q - d1_w).detach()
            d1_b_q = torch.round(d1_b * 8128.0) / 8128.0
            d1_b = d1_b + (d1_b_q - d1_b).detach()

        z1 = torch.clamp(F.linear(h, d1_w, d1_b), 0.0, 1.0).square()
        out = torch.sigmoid(self.dense2(z1)).squeeze(-1)
        return out

    def export_binary(self, out_path: str, output_scale: float = 1.10):
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with torch.no_grad():
            w_eff = self.build_effective_weights(use_qat=False)[:TOTAL_FEATURES].detach().cpu().numpy().astype(np.float32)
            d2w_np = (self.dense2.weight.detach().cpu().numpy() * output_scale).astype(np.float32)
            d2b_val = float(self.dense2.bias.detach().cpu().item() * output_scale)
            res_rms = float(self.w_shared_res.pow(2).mean().sqrt().item())

        with open(out_path, "wb") as f:
            f.write(b"MNN4")
            f.write(struct.pack("II", self.k, self.m))
            f.write(self.feature_bias.detach().cpu().numpy().astype(np.float32).tobytes())
            f.write(w_eff.tobytes())
            f.write(self.dense1.weight.detach().cpu().numpy().astype(np.float32).tobytes())
            f.write(self.dense1.bias.detach().cpu().numpy().astype(np.float32).tobytes())
            f.write(d2w_np.tobytes())
            f.write(struct.pack("f", d2b_val))
        print(
            f"Exported Distilled+QAT MNN4 NNUE v12 (k=128) to {out_path} "
            f"({os.path.getsize(out_path)/1024:.1f} KB, scale={output_scale:.2f}x, res_rms={res_rms:.5f})",
            flush=True,
        )


def train_v12(epochs: int = 8):
    torch.set_num_threads(8)
    torch.manual_seed(42)
    np.random.seed(42)

    print("=" * 95)
    print("[MAHIX] OPTION 1: NNUE v12 (TEACHER-DISTILLED v11 [k=256] -> STUDENT v12 [k=128] + QAT)")
    print("=" * 95, flush=True)

    data_path = MASTER_500K_PARQUET if os.path.exists(MASTER_500K_PARQUET) else FALLBACK_PARQUET
    df_base = pd.read_parquet(data_path)
    df_base = df_base.sample(frac=1.0, random_state=42).reset_index(drop=True)
    print(f"Loaded and shuffled {len(df_base):,d} unique base positions from {data_path}.", flush=True)

    w_t, b_t, turns_t, targets_t = build_clean_2fold_kingbucket_tensors(df_base)
    n_samples = len(targets_t)

    val_count = int(len(df_base) * 0.05) * 2
    train_count = n_samples - val_count

    # Precompute Teacher (NNUE v11, k=256) predictions across all 1,003,910 samples
    t_teach0 = time.perf_counter()
    teacher = TeacherNNUEv11(V11_TEACHER_BIN)
    teacher.eval()
    teacher_preds = torch.empty(n_samples, dtype=torch.float32)
    chunk_sz = 16384
    with torch.no_grad():
        for s in range(0, n_samples, chunk_sz):
            e = min(n_samples, s + chunk_sz)
            teacher_preds[s:e] = teacher(w_t[s:e], b_t[s:e], turns_t[s:e])
    print(f"Computed Teacher NNUE v11 (k=256) predictions for {n_samples:,d} samples in {time.perf_counter() - t_teach0:.1f}s.", flush=True)

    # Blended distillation target for training: 65% Ground Truth + 35% Teacher v11
    distill_alpha = 0.35
    train_distilled_targets = (1.0 - distill_alpha) * targets_t[:train_count] + distill_alpha * teacher_preds[:train_count]

    batch_size = 8192
    train_ds = TensorDataset(
        w_t[:train_count],
        b_t[:train_count],
        turns_t[:train_count],
        train_distilled_targets,
        targets_t[:train_count],
        teacher_preds[:train_count],
    )
    val_ds = TensorDataset(
        w_t[train_count:],
        b_t[train_count:],
        turns_t[train_count:],
        targets_t[train_count:],
        teacher_preds[train_count:],
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    student = DistilledQATStudentNNUEv12(V10_STUDENT_ANCHOR_BIN, k=128, m=32)
    criterion = nn.MSELoss()

    def evaluate_student():
        student.eval()
        val_qat_gt_mse = 0.0
        val_flt_gt_mse = 0.0
        val_teacher_mse = 0.0
        n_v = 0
        with torch.no_grad():
            for w_b, b_b, turns_b, gt_b, t_b in val_loader:
                preds_qat = student(w_b, b_b, turns_b, use_qat=True)
                preds_flt = student(w_b, b_b, turns_b, use_qat=False)
                val_qat_gt_mse += criterion(preds_qat, gt_b).item()
                val_flt_gt_mse += criterion(preds_flt, gt_b).item()
                val_teacher_mse += criterion(preds_qat, t_b).item()
                n_v += 1
        return val_qat_gt_mse / n_v, val_flt_gt_mse / n_v, val_teacher_mse / n_v

    init_qat_mse, init_flt_mse, init_t_mse = evaluate_student()
    print(
        f"Epoch  0/{epochs:2d} (v10 Anchor) | "
        f"Val QAT MSE: {init_qat_mse:.6f} | Val Float MSE: {init_flt_mse:.6f} | "
        f"Dist-to-Teacher v11 MSE: {init_t_mse:.6f}",
        flush=True,
    )

    # Gentle learning rate so we refine v10 towards Teacher v11 + QAT without perturbing the basin
    optimizer = optim.AdamW(
        [
            {"params": [student.w_shared_res, student.delta_flank_res, student.delta_center_res], "lr": 0.00018, "weight_decay": 2e-3},
            {"params": [student.feature_bias, student.dense1.weight, student.dense1.bias, student.dense2.weight, student.dense2.bias], "lr": 0.00012, "weight_decay": 1e-5},
        ]
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0.00001)

    best_combined_metric = init_qat_mse + 0.35 * init_t_mse
    student.export_binary(OUTPUT_V12_BIN)

    swa_state = None
    swa_count = 0
    swa_start = max(1, epochs - 3)

    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        student.train()
        total_loss = 0.0
        n_b = 0

        for w_b, b_b, turns_b, dist_b, _, _ in train_loader:
            optimizer.zero_grad()
            preds = student(w_b, b_b, turns_b, use_qat=True)
            loss = criterion(preds, dist_b)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n_b += 1

        scheduler.step()
        train_loss = total_loss / n_b

        if epoch >= swa_start:
            cur_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
            if swa_state is None:
                swa_state = cur_state
            else:
                for k in swa_state:
                    if swa_state[k].is_floating_point():
                        swa_state[k] += cur_state[k]
            swa_count += 1

        val_qat_mse, val_flt_mse, val_t_mse = evaluate_student()
        comb = val_qat_mse + 0.35 * val_t_mse
        dt = time.perf_counter() - t0
        print(
            f"Epoch {epoch:2d}/{epochs:2d} | Train Distill MSE: {train_loss:.6f} | "
            f"Val QAT MSE: {val_qat_mse:.6f} | Val Float MSE: {val_flt_mse:.6f} | "
            f"Dist-to-Teacher v11 MSE: {val_t_mse:.6f} | LR: {scheduler.get_last_lr()[0]:.6f} | Time: {dt:.1f}s",
            flush=True,
        )

        if comb < best_combined_metric:
            best_combined_metric = comb
            student.export_binary(OUTPUT_V12_BIN)

    if swa_state is not None and swa_count > 0:
        for k in swa_state:
            if swa_state[k].is_floating_point():
                swa_state[k] /= float(swa_count)
        student.load_state_dict(swa_state)
        swa_qat_mse, swa_flt_mse, swa_t_mse = evaluate_student()
        swa_comb = swa_qat_mse + 0.35 * swa_t_mse
        print(
            f"\n[SWA] Averaged final {swa_count} epochs -> "
            f"SWA Val QAT MSE: {swa_qat_mse:.6f} | SWA Val Float MSE: {swa_flt_mse:.6f} | "
            f"Dist-to-Teacher v11 MSE: {swa_t_mse:.6f}",
            flush=True,
        )
        if swa_comb <= best_combined_metric:
            student.export_binary(OUTPUT_V12_BIN)

    print(f"\n[DONE] Teacher-Distilled + QAT NNUE v12 (k=128) saved to {OUTPUT_V12_BIN}", flush=True)
    return OUTPUT_V12_BIN


if __name__ == "__main__":
    train_v12()
