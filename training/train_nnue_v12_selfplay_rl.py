#!/usr/bin/env python3
# Copyright (C) 2026 Amirhossein Haddadi
# SPDX-License-Identifier: GPL-3.0-only
"""
training/train_nnue_v12_selfplay_rl.py — Continual Self-Play RL + STE Quantization-Aware Training for MNN6 8-Phase NNUE (k=128)

Architecture & Continual Learning Pipeline (Step 4 — MNN6):
1. 4 King Buckets x 768 -> 2x128 (int16 S1=508.0 SCReLU) -> 32 (int8 S2=64.0 SCReLU) -> [8 Phase Buckets x (32 -> 32 -> 1)].
   - Phase bucket `pb = clamp((piece_count - 2) // 4, 0, 7)` specializes both the skip-connection readout `dense2[pb]` (32 -> 1)
     and the second hidden layer `hidden2[pb]` (32 -> 32 SCReLU) + `dense3[pb]` (32 -> 1) across 8 game phases from opening (30-32 pieces)
     to pure endgame (2-5 pieces) with zero extra C++ inference cost.
2. Uses Per-Bucket 65x65 Exact Ridge Gauss-Newton Readout Optimization + Stage A Cached-z1 Training + Stage B End-to-End STE QAT.
"""

import os
import sys
import time
import shutil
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

import chess

MASTER_500K_PARQUET = os.path.join(PROJECT_ROOT, "data", "m54_lichess_master_500k_base.parquet")
FALLBACK_PARQUET = os.path.join(PROJECT_ROOT, "data", "m52_lichess_master_base.parquet")
NUM_BUCKETS = 4
BASE_FEATURES = 768
TOTAL_FEATURES = NUM_BUCKETS * BASE_FEATURES  # 3072
PADDING_IDX = TOTAL_FEATURES  # 3072
NUM_PHASE_BUCKETS = 8


def king_bucket(sq: int) -> int:
    return (sq & 7) >> 1


def build_mirror_permutation() -> torch.Tensor:
    """Maps feature index `pt_idx * 64 + sq` -> `pt_idx * 64 + (sq ^ 7)`."""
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

V10_ANCHOR_BIN = os.path.join(PROJECT_ROOT, "models", "mahix_nnue_v10.bin")
V12_CURRENT_BIN = os.path.join(PROJECT_ROOT, "models", "mahix_nnue_v12.bin")
V12_MNN4_BACKUP_BIN = os.path.join(PROJECT_ROOT, "models", "mahix_nnue_v12_mnn4_gen4.bin")
V13_MNN5_BACKUP_BIN = os.path.join(PROJECT_ROOT, "models", "mahix_nnue_v13_mnn5_step3.bin")
V14_MNN6_STEP4_BIN = os.path.join(PROJECT_ROOT, "models", "mahix_nnue_v14_mnn6_step4.bin")
V15_MNN6_GEN9_CHAMPION_BIN = os.path.join(PROJECT_ROOT, "models", "mahix_nnue_v15_mnn6_gen9_clean.bin")
V13_OUT_BIN = os.path.join(PROJECT_ROOT, "models", "mahix_nnue_v13.bin")
V12_PRE_SP_BIN = os.path.join(PROJECT_ROOT, "models", "mahix_nnue_v12_pre_sp.bin")
V12_SP_OUT_BIN = os.path.join(PROJECT_ROOT, "models", "mahix_nnue_v12_sp.bin")
SELFPLAY_PARQUET = os.path.join(PROJECT_ROOT, "data", "selfplay_v15_mnn6_gen9_clean_sf_teacher.parquet")


def compute_phase_buckets_from_w_act(w_act: torch.Tensor) -> torch.Tensor:
    piece_counts = (w_act != PADDING_IDX).sum(dim=1)
    return torch.clamp((piece_counts - 2) >> 2, 0, NUM_PHASE_BUCKETS - 1).long()


def load_mnn_weights(path: str, k: int = 128, m: int = 32, export_scale: float = 1.10):
    with open(path, "rb") as f:
        magic = f.read(4)
        assert magic in (b"MNN4", b"MNN5", b"MNN6", b"MNN7"), f"Expected MNN4..MNN7 in {path}, got {magic}"
        fk, fm = struct.unpack("II", f.read(8))
        assert fk == k and fm == m, f"Dimension mismatch in {path}: ({fk}, {fm}) != ({k}, {m})"
        f_bias = np.frombuffer(f.read(4 * k), dtype=np.float32).copy()
        f_weights = (
            np.frombuffer(f.read(4 * TOTAL_FEATURES * k), dtype=np.float32)
            .copy()
            .reshape(NUM_BUCKETS, BASE_FEATURES, k)
        )
        d1_w = np.frombuffer(f.read(4 * m * 2 * k), dtype=np.float32).copy().reshape(m, 2 * k)
        d1_b = np.frombuffer(f.read(4 * m), dtype=np.float32).copy()
        psqt_skip_w = np.zeros((NUM_PHASE_BUCKETS, 2 * k), dtype=np.float32)
        if magic in (b"MNN6", b"MNN7"):
            d2_w = (
                np.frombuffer(f.read(4 * NUM_PHASE_BUCKETS * m), dtype=np.float32)
                .copy()
                .reshape(NUM_PHASE_BUCKETS, m)
                / export_scale
            )
            d2_b = np.frombuffer(f.read(4 * NUM_PHASE_BUCKETS), dtype=np.float32).copy() / export_scale
            h2_w = (
                np.frombuffer(f.read(4 * NUM_PHASE_BUCKETS * m * m), dtype=np.float32)
                .copy()
                .reshape(NUM_PHASE_BUCKETS, m, m)
            )
            h2_b = (
                np.frombuffer(f.read(4 * NUM_PHASE_BUCKETS * m), dtype=np.float32)
                .copy()
                .reshape(NUM_PHASE_BUCKETS, m)
            )
            d3_w = (
                np.frombuffer(f.read(4 * NUM_PHASE_BUCKETS * m), dtype=np.float32)
                .copy()
                .reshape(NUM_PHASE_BUCKETS, m)
                / export_scale
            )
            if magic == b"MNN7":
                psqt_skip_w = (
                    np.frombuffer(f.read(4 * NUM_PHASE_BUCKETS * 2 * k), dtype=np.float32)
                    .copy()
                    .reshape(NUM_PHASE_BUCKETS, 2 * k)
                    / export_scale
                )
        else:
            d2_w_1 = np.frombuffer(f.read(4 * m), dtype=np.float32).copy().reshape(1, m) / export_scale
            d2_b_1 = np.frombuffer(f.read(4), dtype=np.float32).copy() / export_scale
            d2_w = np.repeat(d2_w_1, NUM_PHASE_BUCKETS, axis=0)
            d2_b = np.repeat(d2_b_1, NUM_PHASE_BUCKETS, axis=0)
            if magic == b"MNN5":
                h2_w_1 = np.frombuffer(f.read(4 * m * m), dtype=np.float32).copy().reshape(1, m, m)
                h2_b_1 = np.frombuffer(f.read(4 * m), dtype=np.float32).copy().reshape(1, m)
                d3_w_1 = np.frombuffer(f.read(4 * m), dtype=np.float32).copy().reshape(1, m) / export_scale
                h2_w = np.repeat(h2_w_1, NUM_PHASE_BUCKETS, axis=0)
                h2_b = np.repeat(h2_b_1, NUM_PHASE_BUCKETS, axis=0)
                d3_w = np.repeat(d3_w_1, NUM_PHASE_BUCKETS, axis=0)
            else:
                h2_w, h2_b, d3_w = None, None, None
    return f_bias, f_weights, d1_w, d1_b, d2_w, d2_b, h2_w, h2_b, d3_w, psqt_skip_w


class SelfPlayQATNNUEv12(nn.Module):
    """
    MNN7 4-KingBucket x 8-PhaseBucket 2-Hidden-Layer + Direct 256->1 Skip-PSQT NNUE:
      - Architecture: 4x768 -> 2x128 (h) -> 32 (z1) -> [8 x (32 -> 32 -> 1)] + [8 x (256 -> 1 Direct Skip-PSQT)]
      - Starts at Epoch 0 Step 0 100% bit-for-bit identical to the input MNN6/MNN4 checkpoint across all 8 phase buckets.
      - Each game-phase bucket `pb = clamp((piece_count - 2) // 4, 0, 7)` has:
          * Direct accumulator skip-PSQT readout `psqt_skip_weight[pb]` (256)
          * First hidden skip readout `d2_weight[pb]` (32) + `d2_bias[pb]` (1)
          * Second hidden layer `h2_weight[pb]` (32x32) + `h2_bias[pb]` (32) + `d3_weight[pb]` (32).
    """

    def __init__(
        self,
        v12_init_path: str,
        v10_anchor_path: str,
        k: int = 128,
        m: int = 32,
        export_scale: float = 1.10,
    ):
        super().__init__()
        self.k = k
        self.m = m

        v10_fb, v10_fw, v10_d1w, v10_d1b, v10_d2w, v10_d2b, _, _, _, _ = load_mnn_weights(
            v10_anchor_path, k=k, m=m, export_scale=export_scale
        )
        v12_fb, v12_fw, v12_d1w, v12_d1b, v12_d2w, v12_d2b, v12_h2w, v12_h2b, v12_d3w, v12_psqt_w = load_mnn_weights(
            v12_init_path, k=k, m=m, export_scale=export_scale
        )

        # Frozen v10 anchor and frozen initial (v12 - v10) delta
        self.register_buffer("v10_w_anchor", torch.from_numpy(v10_fw))
        self.register_buffer("v12_init_delta", torch.from_numpy(v12_fw - v10_fw))
        self.register_buffer("v10_d1w_anchor", torch.from_numpy(v10_d1w))
        self.register_buffer("v10_d1b_anchor", torch.from_numpy(v10_d1b))
        # Preserve exact initial Gen-9 Champion readout weights as anchors so Stage A never shrinks them toward zero
        self.register_buffer("d2_w_anchor", torch.from_numpy(v12_d2w.copy()))
        self.register_buffer("d2_b_anchor", torch.from_numpy(v12_d2b.copy()))
        self.register_buffer("d3_w_anchor", torch.from_numpy(v12_d3w.copy()))
        self.register_buffer("mirror_idx", build_mirror_permutation())
        self.register_buffer("zero_pad", torch.zeros(1, k))

        # Per-feature-channel gate on initial v12 delta (initialized to 1.0 so Epoch 0 == exact init checkpoint)
        self.v12_gate = nn.Parameter(torch.ones(1, 1, k))

        # Trainable horizontally-symmetric self-play residual tables (initialized to 0.0)
        self.w_shared_res = nn.Parameter(torch.zeros(BASE_FEATURES, k))
        self.delta_flank_res = nn.Parameter(torch.zeros(BASE_FEATURES, k))
        self.delta_center_res = nn.Parameter(torch.zeros(BASE_FEATURES, k))

        self.feature_bias = nn.Parameter(torch.from_numpy(v12_fb))
        self.dense1 = nn.Linear(2 * k, m)

        # 8 Phase-Bucket Output Heads: (d2_weight[8, 32], d2_bias[8], h2_weight[8, 32, 32], h2_bias[8, 32], d3_weight[8, 32], psqt_skip_weight[8, 256])
        self.d2_weight = nn.Parameter(torch.from_numpy(v12_d2w.copy()))
        self.d2_bias = nn.Parameter(torch.from_numpy(v12_d2b.copy()))
        self.h2_weight = nn.Parameter(torch.zeros(NUM_PHASE_BUCKETS, m, m))
        self.h2_bias = nn.Parameter(torch.full((NUM_PHASE_BUCKETS, m), 0.25))
        self.d3_weight = nn.Parameter(torch.zeros(NUM_PHASE_BUCKETS, m))
        self.psqt_skip_weight = nn.Parameter(torch.from_numpy(v12_psqt_w.copy()))

        with torch.no_grad():
            self.dense1.weight.copy_(torch.from_numpy(v12_d1w))
            self.dense1.bias.copy_(torch.from_numpy(v12_d1b))
            if v12_h2w is not None and float(np.sqrt(np.mean(v12_d3w ** 2))) > 0.002:
                self.h2_weight.copy_(torch.from_numpy(v12_h2w))
                self.h2_bias.copy_(torch.from_numpy(v12_h2b))
                self.d3_weight.copy_(torch.from_numpy(v12_d3w))
            else:
                base_orth = torch.empty(m, m)
                nn.init.orthogonal_(base_orth, gain=0.80)
                for pb in range(NUM_PHASE_BUCKETS):
                    self.h2_weight[pb].copy_(base_orth)
                nn.init.constant_(self.h2_bias, 0.25)
                nn.init.zeros_(self.d3_weight)

    def build_effective_weights(self, use_qat: bool = True) -> torch.Tensor:
        w_base = self.v10_w_anchor + self.v12_gate * self.v12_init_delta
        b0 = w_base[0] + self.w_shared_res + self.delta_flank_res
        b1 = w_base[1] + self.w_shared_res + self.delta_center_res
        b2 = w_base[2] + self.w_shared_res + self.delta_center_res[self.mirror_idx]
        b3 = w_base[3] + self.w_shared_res + self.delta_flank_res[self.mirror_idx]
        w_full = torch.cat([b0, b1, b2, b3], dim=0)
        if use_qat:
            w_q = torch.round(w_full * 508.0) / 508.0
            w_full = w_full + (w_q - w_full).detach()
        return torch.cat([w_full, self.zero_pad], dim=0)

    def forward_from_z1(
        self,
        z1: torch.Tensor,
        pb: torch.Tensor,
        h: torch.Tensor = None,
        use_qat: bool = True,
    ) -> torch.Tensor:
        out_logits = (z1 * self.d2_weight[pb]).sum(dim=1) + self.d2_bias[pb]
        if h is not None:
            pw = self.psqt_skip_weight
            if use_qat:
                pw_q = torch.clamp(torch.round(pw * (1.10 * 65536.0)), -32767.0, 32767.0) / (1.10 * 65536.0)
                pw = pw + (pw_q - pw).detach()
            out_logits = out_logits + (h * pw[pb]).sum(dim=1)
        for b in range(NUM_PHASE_BUCKETS):
            mask = pb == b
            if mask.any():
                z1_sub = z1[mask]
                z2_sub = torch.clamp(F.linear(z1_sub, self.h2_weight[b], self.h2_bias[b]), 0.0, 1.0).square()
                out_logits[mask] = out_logits[mask] + F.linear(z2_sub, self.d3_weight[b].unsqueeze(0)).squeeze(-1)
        return torch.sigmoid(out_logits)

    def forward(self, w_act, b_act, turns, pb: torch.Tensor = None, use_qat: bool = True):
        if pb is None:
            pb = compute_phase_buckets_from_w_act(w_act)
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
        return self.forward_from_z1(z1, pb, h=h, use_qat=use_qat)

    def anchor_regularization_loss(self) -> torch.Tensor:
        w_eff = self.build_effective_weights(use_qat=False)[:TOTAL_FEATURES].view(NUM_BUCKETS, BASE_FEATURES, self.k)
        ft_diff = (w_eff - self.v10_w_anchor).pow(2).mean()
        d1_diff = (self.dense1.weight - self.v10_d1w_anchor).pow(2).mean()
        d2_diff = (self.d2_weight - self.d2_w_anchor).pow(2).mean()
        h2_reg = 0.002 * (self.h2_weight.pow(2).mean() + self.d3_weight.pow(2).mean()) + 0.015 * self.psqt_skip_weight.pow(2).mean()
        return ft_diff + 0.25 * d1_diff + 0.05 * d2_diff + h2_reg

    def export_binary(self, out_path: str, output_scale: float = 1.10):
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with torch.no_grad():
            w_eff = (
                self.build_effective_weights(use_qat=False)[:TOTAL_FEATURES]
                .detach()
                .cpu()
                .numpy()
                .astype(np.float32)
            )
            d2w_np = (self.d2_weight.detach().cpu().numpy() * output_scale).astype(np.float32)
            d2b_np = (self.d2_bias.detach().cpu().numpy() * output_scale).astype(np.float32)
            h2w_np = self.h2_weight.detach().cpu().numpy().astype(np.float32)
            h2b_np = self.h2_bias.detach().cpu().numpy().astype(np.float32)
            d3w_np = (self.d3_weight.detach().cpu().numpy() * output_scale).astype(np.float32)
            psqt_np = (self.psqt_skip_weight.detach().cpu().numpy() * output_scale).astype(np.float32)
            sp_rms = float(self.w_shared_res.pow(2).mean().sqrt().item())
            d2_delta_rms = float((self.d2_weight - self.d2_w_anchor).pow(2).mean().sqrt().item())
            d3_rms = float(self.d3_weight.pow(2).mean().sqrt().item())
            psqt_rms = float(self.psqt_skip_weight.pow(2).mean().sqrt().item())
            gate_mean = float(self.v12_gate.mean().item())

        with open(out_path, "wb") as f:
            f.write(b"MNN7")
            f.write(struct.pack("II", self.k, self.m))
            f.write(self.feature_bias.detach().cpu().numpy().astype(np.float32).tobytes())
            f.write(w_eff.tobytes())
            f.write(self.dense1.weight.detach().cpu().numpy().astype(np.float32).tobytes())
            f.write(self.dense1.bias.detach().cpu().numpy().astype(np.float32).tobytes())
            f.write(d2w_np.tobytes())
            f.write(d2b_np.tobytes())
            f.write(h2w_np.tobytes())
            f.write(h2b_np.tobytes())
            f.write(d3w_np.tobytes())
            f.write(psqt_np.tobytes())
        print(
            f"Exported MNN7 8-Phase 2-Layer + 256->1 Skip-PSQT NNUE (k=128) to {out_path} "
            f"({os.path.getsize(out_path)/1024:.1f} KB, scale={output_scale:.2f}x, "
            f"v12_gate={gate_mean:.3f}, sp_res_rms={sp_rms:.5f}, d2_phase_rms={d2_delta_rms:.4f}, d3_rms={d3_rms:.4f}, psqt_rms={psqt_rms:.4f})",
            flush=True,
        )


def build_selfplay_replay_tensors(sp_parquet_path: str):
    df_sp = pd.read_parquet(sp_parquet_path)
    raw_len = len(df_sp)
    if "td_surprise" not in df_sp.columns:
        df_sp["td_surprise"] = 0.05
    if "sf_teacher" not in df_sp.columns:
        df_sp["sf_teacher"] = False
    if "has_adv_pawn" not in df_sp.columns:
        df_sp["has_adv_pawn"] = False

    df_sp = (
        df_sp.groupby("fen", as_index=False)
        .agg(
            {
                "target_win_prob": "mean",
                "td_surprise": "max",
                "search_cp_white": "mean",
                "static_cp_white": "mean",
                "sf_teacher": "max",
                "has_adv_pawn": "max",
            }
        )
        .sample(frac=1.0, random_state=42)
        .reset_index(drop=True)
    )
    uniq_len = len(df_sp)

    val_sp_count = max(500, int(uniq_len * 0.10))
    df_sp_val = df_sp.iloc[:val_sp_count].reset_index(drop=True)
    df_sp_train_base = df_sp.iloc[val_sp_count:].reset_index(drop=True)

    teacher_blind_mask = (df_sp_train_base["sf_teacher"] == True) & (
        (df_sp_train_base["td_surprise"] >= 0.045) | (df_sp_train_base["has_adv_pawn"] == True)
    )
    high_surprise_mask = (~teacher_blind_mask) & (df_sp_train_base["td_surprise"] >= 0.055)
    normal_mask = (~teacher_blind_mask) & (~high_surprise_mask) & (df_sp_train_base["td_surprise"] >= 0.004)

    df_teacher_blind = df_sp_train_base[teacher_blind_mask]
    df_high = df_sp_train_base[high_surprise_mask]
    df_normal = df_sp_train_base[normal_mask]

    parts = [df_normal, df_normal]
    if len(df_high) > 0:
        parts.extend([df_high, df_high, df_high])
    if len(df_teacher_blind) > 0:
        parts.extend([df_teacher_blind] * 5)
    if sum(len(p) for p in parts) == 0:
        parts = [df_sp_train_base]

    df_sp_train = pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=42).reset_index(drop=True)
    print(
        f"[SELF-PLAY + SF-TEACHER BUFFER] Loaded {raw_len:,d} raw -> {uniq_len:,d} unique FENs "
        f"(Val: {len(df_sp_val):,d} | Normal: {len(df_normal):,d} [2x] | TD-High: {len(df_high):,d} [3x] | "
        f"SF-Teacher Blind/AdvPawn: {len(df_teacher_blind):,d} [5x] -> Effective Train: {len(df_sp_train):,d} base / {len(df_sp_train)*2:,d} 2-fold)",
        flush=True,
    )

    w_sp_tr, b_sp_tr, turns_sp_tr, targets_sp_tr = build_clean_2fold_kingbucket_tensors(df_sp_train)
    w_sp_val, b_sp_val, turns_sp_val, targets_sp_val = build_clean_2fold_kingbucket_tensors(df_sp_val)
    return (w_sp_tr, b_sp_tr, turns_sp_tr, targets_sp_tr), (w_sp_val, b_sp_val, turns_sp_val, targets_sp_val)


def train_v12_selfplay(
    sp_parquet_path: str = SELFPLAY_PARQUET,
    epochs: int = 0,
    freeze_backbone: bool = True,
) -> str:
    torch.set_num_threads(8)
    torch.manual_seed(42)
    np.random.seed(42)

    print("=" * 95)
    print("[MAHIX] STEP 4: MNN6 8-PHASE OUTPUT-BUCKET + 2-HIDDEN-LAYER NNUE TRAINING (k=128)")
    print("=" * 95, flush=True)

    if not os.path.exists(V12_PRE_SP_BIN) and os.path.exists(V12_CURRENT_BIN):
        shutil.copy2(V12_CURRENT_BIN, V12_PRE_SP_BIN)

    if os.path.exists(V12_CURRENT_BIN) and not os.path.exists(V13_MNN5_BACKUP_BIN):
        with open(V12_CURRENT_BIN, "rb") as f_chk:
            if f_chk.read(4) == b"MNN5":
                shutil.copy2(V12_CURRENT_BIN, V13_MNN5_BACKUP_BIN)
                print(f"Backed up Step 3 MNN5 checkpoint to {V13_MNN5_BACKUP_BIN}", flush=True)

    if os.path.exists(V15_MNN6_GEN9_CHAMPION_BIN):
        init_v12_path = V15_MNN6_GEN9_CHAMPION_BIN
    elif os.path.exists(V14_MNN6_STEP4_BIN):
        init_v12_path = V14_MNN6_STEP4_BIN
    elif os.path.exists(V12_MNN4_BACKUP_BIN):
        init_v12_path = V12_MNN4_BACKUP_BIN
    else:
        init_v12_path = V12_CURRENT_BIN
    print(f"[BASIS-ALIGNED INIT] Initializing MNN7 from {init_v12_path}", flush=True)

    # 1. Load 500k Master Ground-Truth Anchor Dataset
    data_path = MASTER_500K_PARQUET if os.path.exists(MASTER_500K_PARQUET) else FALLBACK_PARQUET
    df_base = pd.read_parquet(data_path)
    df_base = df_base.sample(frac=1.0, random_state=42).reset_index(drop=True)
    print(f"Loaded and shuffled {len(df_base):,d} unique anchor positions from {data_path}.", flush=True)

    w_t, b_t, turns_t, targets_t = build_clean_2fold_kingbucket_tensors(df_base)
    pb_t = compute_phase_buckets_from_w_act(w_t)

    n_samples = len(targets_t)
    val_count = int(len(df_base) * 0.05) * 2
    train_count = n_samples - val_count

    w_anc_tr = w_t[:train_count]
    b_anc_tr = b_t[:train_count]
    turns_anc_tr = turns_t[:train_count]
    pb_anc_tr = pb_t[:train_count]
    targets_anc_tr = targets_t[:train_count]

    val_anc_ds = TensorDataset(
        w_t[train_count:],
        b_t[train_count:],
        turns_t[train_count:],
        pb_t[train_count:],
        targets_t[train_count:],
    )
    val_anc_loader = DataLoader(val_anc_ds, batch_size=8192, shuffle=False)

    # 2. Load Self-Play Replay Buffer Dataset
    sp_train_tensors, sp_val_tensors = build_selfplay_replay_tensors(sp_parquet_path)
    w_sp_tr, b_sp_tr, turns_sp_tr, targets_sp_tr = sp_train_tensors
    w_sp_val, b_sp_val, turns_sp_val, targets_sp_val = sp_val_tensors
    pb_sp_tr = compute_phase_buckets_from_w_act(w_sp_tr)
    pb_sp_val = compute_phase_buckets_from_w_act(w_sp_val)

    val_sp_ds = TensorDataset(w_sp_val, b_sp_val, turns_sp_val, pb_sp_val, targets_sp_val)
    val_sp_loader = DataLoader(val_sp_ds, batch_size=4096, shuffle=False)

    # Combine Anchor + Balanced Self-Play Replay Buffer
    n_sp_bal = min(len(targets_sp_tr), int(len(targets_anc_tr) * 0.16))
    w_comb = torch.cat([w_anc_tr, w_sp_tr[:n_sp_bal]], dim=0)
    b_comb = torch.cat([b_anc_tr, b_sp_tr[:n_sp_bal]], dim=0)
    turns_comb = torch.cat([turns_anc_tr, turns_sp_tr[:n_sp_bal]], dim=0)
    pb_comb = torch.cat([pb_anc_tr, pb_sp_tr[:n_sp_bal]], dim=0)
    targets_comb = torch.cat([targets_anc_tr, targets_sp_tr[:n_sp_bal]], dim=0)

    phase_counts = [(pb_comb == b).sum().item() for b in range(NUM_PHASE_BUCKETS)]
    print(
        f"Combined Continual Replay Dataset: {len(targets_anc_tr):,d} Anchor + {n_sp_bal:,d} Self-Play "
        f"= {len(targets_comb):,d} samples.\n"
        f"  8-Phase Bucket Sample Counts (b=0..7): {phase_counts}",
        flush=True,
    )

    # 3. Initialize MNN6 8-Phase 2-Hidden-Layer Model
    model = SelfPlayQATNNUEv12(init_v12_path, V10_ANCHOR_BIN, k=128, m=32)
    criterion = nn.MSELoss()

    def compute_h_and_z1_batch(w_b, b_b, turns_b, use_qat: bool = True):
        w_eff = model.build_effective_weights(use_qat=use_qat)
        fb = model.feature_bias
        if use_qat:
            fb = torch.round(fb * 508.0) / 508.0
        acc_w = fb + F.embedding_bag(w_b, w_eff, mode="sum", padding_idx=PADDING_IDX)
        acc_b = fb + F.embedding_bag(b_b, w_eff, mode="sum", padding_idx=PADDING_IDX)
        stm_is_white = (turns_b == 1).unsqueeze(-1)
        acc_stm = torch.where(stm_is_white, acc_w, acc_b)
        acc_opp = torch.where(stm_is_white, acc_b, acc_w)
        if use_qat:
            acc_cat = torch.cat([acc_stm, acc_opp], dim=1)
            v_int = torch.clamp(torch.floor(torch.round(acc_cat * 508.0) / 4.0), 0.0, 127.0)
            h = torch.floor((v_int * v_int + v_int) / 128.0) / 127.0
            d1_w = torch.clamp(torch.round(model.dense1.weight * 64.0), -128.0, 127.0) / 64.0
            d1_b = torch.round(model.dense1.bias * 8128.0) / 8128.0
        else:
            h = torch.cat([torch.clamp(acc_stm, 0.0, 1.0).square(), torch.clamp(acc_opp, 0.0, 1.0).square()], dim=1)
            d1_w = model.dense1.weight
            d1_b = model.dense1.bias
        z1 = torch.clamp(F.linear(h, d1_w, d1_b), 0.0, 1.0).square()
        return h, z1

    def evaluate_all():
        model.eval()
        anc_qat_mse = 0.0
        anc_flt_mse = 0.0
        n_anc = 0
        with torch.no_grad():
            for w_b, b_b, turns_b, pb_b, gt_b in val_anc_loader:
                p_qat = model(w_b, b_b, turns_b, pb=pb_b, use_qat=True)
                p_flt = model(w_b, b_b, turns_b, pb=pb_b, use_qat=False)
                anc_qat_mse += criterion(p_qat, gt_b).item()
                anc_flt_mse += criterion(p_flt, gt_b).item()
                n_anc += 1

        sp_qat_mse = 0.0
        sp_flt_mse = 0.0
        n_sp = 0
        with torch.no_grad():
            for w_b, b_b, turns_b, pb_b, gt_b in val_sp_loader:
                p_qat = model(w_b, b_b, turns_b, pb=pb_b, use_qat=True)
                p_flt = model(w_b, b_b, turns_b, pb=pb_b, use_qat=False)
                sp_qat_mse += criterion(p_qat, gt_b).item()
                sp_flt_mse += criterion(p_flt, gt_b).item()
                n_sp += 1

        return (
            anc_qat_mse / max(1, n_anc),
            anc_flt_mse / max(1, n_anc),
            sp_qat_mse / max(1, n_sp),
            sp_flt_mse / max(1, n_sp),
        )

    init_anc_qat, init_anc_flt, init_sp_qat, init_sp_flt = evaluate_all()
    print(
        f"Epoch  0/{epochs:2d} (MNN7 Init)  | "
        f"Anchor QAT MSE: {init_anc_qat:.6f} (Float: {init_anc_flt:.6f}) | "
        f"SelfPlay Held-Out QAT MSE: {init_sp_qat:.6f} (Float: {init_sp_flt:.6f})",
        flush=True,
    )

    best_anc_qat = init_anc_qat
    best_score = init_anc_qat + 2.0 * init_sp_qat
    model.export_binary(V12_SP_OUT_BIN)
    model.export_binary(V12_CURRENT_BIN)
    model.export_binary(V13_OUT_BIN)

    # =========================================================================
    # STAGE A: Exact-Quantized Cached-(h, z1) 8-Phase MNN7 Head Training (8 x [32->32->1 + 256->1 Skip-PSQT])
    # =========================================================================
    print("\n--- STAGE A: Training MNN7 8-Phase Output + 256->1 Skip-PSQT Heads on Exact C++ QAT (h, z1) ---", flush=True)
    t_cache = time.perf_counter()
    with torch.no_grad():
        h_chunks = []
        z1_chunks = []
        for i in range(0, len(targets_comb), 32768):
            hb, zb = compute_h_and_z1_batch(
                w_comb[i : i + 32768], b_comb[i : i + 32768], turns_comb[i : i + 32768], use_qat=True
            )
            h_chunks.append(hb)
            z1_chunks.append(zb)
        h_stage_a = torch.cat(h_chunks, dim=0)
        z1_stage_a = torch.cat(z1_chunks, dim=0)
        del h_chunks, z1_chunks
        pb_stage_a = pb_comb
        gt_stage_a = targets_comb

        # Sample-weighted per-row weights so 321x321 Gauss-Newton directly optimizes (Anchor_MSE + 2.0 * SelfPlay_MSE)
        w_row_stage_a = torch.ones(len(targets_comb), dtype=torch.float32)
        w_row_stage_a[len(targets_anc_tr) :] = 2.5

        # Pre-index sample indices per phase bucket for ultra-fast per-bucket 321x321 Gauss-Newton & SGD
        bucket_indices = [torch.nonzero(pb_stage_a == b, as_tuple=False).squeeze(-1) for b in range(NUM_PHASE_BUCKETS)]

        val_anc_hz = [compute_h_and_z1_batch(wb, bb, tb, use_qat=True) for wb, bb, tb, _, _ in val_anc_loader]
        h_val_anc_list = [x[0] for x in val_anc_hz]
        z1_val_anc_list = [x[1] for x in val_anc_hz]
        pb_val_anc_list = [pbb for _, _, _, pbb, _ in val_anc_loader]
        gt_val_anc_list = [gtb for _, _, _, _, gtb in val_anc_loader]

        val_sp_hz = [compute_h_and_z1_batch(wb, bb, tb, use_qat=True) for wb, bb, tb, _, _ in val_sp_loader]
        h_val_sp_list = [x[0] for x in val_sp_hz]
        z1_val_sp_list = [x[1] for x in val_sp_hz]
        pb_val_sp_list = [pbb for _, _, _, pbb, _ in val_sp_loader]
        gt_val_sp_list = [gtb for _, _, _, _, gtb in val_sp_loader]

    def eval_head_batches():
        model.eval()
        a_mse = 0.0
        s_mse = 0.0
        with torch.no_grad():
            for hb, zb, pbb, gtb in zip(h_val_anc_list, z1_val_anc_list, pb_val_anc_list, gt_val_anc_list):
                pb_pred = model.forward_from_z1(zb, pbb, h=hb, use_qat=True)
                a_mse += criterion(pb_pred, gtb).item()
            for hb, zb, pbb, gtb in zip(h_val_sp_list, z1_val_sp_list, pb_val_sp_list, gt_val_sp_list):
                pb_pred = model.forward_from_z1(zb, pbb, h=hb, use_qat=True)
                s_mse += criterion(pb_pred, gtb).item()
        return a_mse / len(z1_val_anc_list), s_mse / len(z1_val_sp_list)

    def fit_per_phase_gauss_newton_readout(
        l2_d2: float = 0.008, l2_d3: float = 0.015, l2_psqt: float = 0.035, gn_iters: int = 2
    ):
        """
        Solves an exact 321x321 Ridge Gauss-Newton system independently for each of the 8 phase buckets b=0..7:
        optimizing [d2_weight[b] (32), d3_weight[b] (32), psqt_skip_weight[b] (256), d2_bias[b] (1)]
        anchored to d2_w_anchor[b].
        """
        with torch.no_grad():
            idx_32 = torch.arange(32)
            idx_32_64 = torch.arange(32, 64)
            idx_64_320 = torch.arange(64, 320)
            for b in range(NUM_PHASE_BUCKETS):
                b_idx = bucket_indices[b]
                n_b = len(b_idx)
                if n_b < 200:
                    continue
                h_b = h_stage_a[b_idx]
                z1_b = z1_stage_a[b_idx]
                gt_b = gt_stage_a[b_idx]
                sw_b = w_row_stage_a[b_idx].to(torch.float64)
                sw_sum = float(sw_b.sum().item())
                z2_b = torch.clamp(F.linear(z1_b, model.h2_weight[b], model.h2_bias[b]), 0.0, 1.0).square()
                ones_b = torch.ones((n_b, 1), dtype=torch.float32)
                raw_feats = torch.cat([z1_b, z2_b, h_b, ones_b], dim=1)  # [n_b, 321]

                for _ in range(gn_iters):
                    logits = (
                        (z1_b * model.d2_weight[b]).sum(dim=1)
                        + (z2_b * model.d3_weight[b]).sum(dim=1)
                        + (h_b * model.psqt_skip_weight[b]).sum(dim=1)
                        + model.d2_bias[b]
                    )
                    preds = torch.sigmoid(logits)
                    slope = (preds * (1.0 - preds)).unsqueeze(-1)
                    res = (gt_b - preds).to(torch.float64) * sw_b
                    feats = (raw_feats * slope).to(torch.float64)
                    w_feats = feats * sw_b.unsqueeze(-1)

                    xtx = (w_feats.T @ feats) / sw_sum
                    xtr = (feats.T @ res) / sw_sum

                    d2_dev = (model.d2_weight[b] - model.d2_w_anchor[b]).to(torch.float64)
                    d3_dev = (model.d3_weight[b] - model.d3_w_anchor[b]).to(torch.float64)
                    psqt_cur = model.psqt_skip_weight[b].to(torch.float64)
                    b_dev = (model.d2_bias[b] - model.d2_b_anchor[b]).to(torch.float64)

                    xtx[idx_32, idx_32] += l2_d2
                    xtr[:32] -= l2_d2 * d2_dev

                    xtx[idx_32_64, idx_32_64] += l2_d3
                    xtr[32:64] -= l2_d3 * d3_dev

                    xtx[idx_64_320, idx_64_320] += l2_psqt
                    xtr[64:320] -= l2_psqt * psqt_cur

                    xtx[320, 320] += 1e-4
                    xtr[320] -= 1e-4 * b_dev

                    delta = torch.linalg.solve(xtx, xtr).to(torch.float32)
                    model.d2_weight.data[b] += delta[:32]
                    model.d3_weight.data[b] += delta[32:64]
                    model.psqt_skip_weight.data[b] += delta[64:320]
                    model.d2_bias.data[b] += delta[320]

    h0_anc, h0_sp = eval_head_batches()
    print(
        f"Cached exact C++ int16/int8 (h, z1) activations ({len(gt_stage_a):,d} samples) in {time.perf_counter() - t_cache:.1f}s "
        f"[Verify Stage A Epoch 0 == Anchor QAT: {h0_anc:.6f}, SelfPlay QAT: {h0_sp:.6f}].",
        flush=True,
    )

    # Initial Epoch 0 Per-Phase 321x321 Gauss-Newton Readout Fit before any SGD steps (anchored to exact Gen-9 d2_w, d2_b, d3_w)
    fit_per_phase_gauss_newton_readout(l2_d2=0.025, l2_d3=0.025, l2_psqt=0.035, gn_iters=2)
    gn0_anc, gn0_sp = eval_head_batches()
    gn0_score = gn0_anc + 2.0 * gn0_sp
    print(
        f"  [Stage A Epoch 0 8-Phase 321x321 Gauss-Newton Fit] "
        f"Anchor QAT MSE: {gn0_anc:.6f} (was {init_anc_qat:.6f}) | "
        f"SelfPlay QAT MSE: {gn0_sp:.6f} (was {init_sp_qat:.6f}) | "
        f"d2_phase_rms: {(model.d2_weight - model.d2_w_anchor).pow(2).mean().sqrt().item():.4f} | "
        f"d3_rms: {model.d3_weight.pow(2).mean().sqrt().item():.4f} | "
        f"psqt_rms: {model.psqt_skip_weight.pow(2).mean().sqrt().item():.4f}",
        flush=True,
    )
    if gn0_score < best_score:
        best_score = gn0_score
        best_anc_qat = min(best_anc_qat, gn0_anc)
        model.export_binary(V12_SP_OUT_BIN)
        model.export_binary(V12_CURRENT_BIN)
        model.export_binary(V13_OUT_BIN)

    head_epochs = 8
    head_opt = optim.AdamW(
        [
            {"params": [model.h2_weight, model.h2_bias], "lr": 0.0003, "weight_decay": 1e-3},
        ]
    )
    head_sched = optim.lr_scheduler.CosineAnnealingLR(head_opt, T_max=head_epochs, eta_min=0.00002)
    head_swa_state = None
    head_swa_cnt = 0

    for he in range(1, head_epochs + 1):
        t0 = time.perf_counter()
        model.train()
        perm = torch.randperm(len(gt_stage_a))
        for b_start in range(0, len(gt_stage_a), 16384):
            idx = perm[b_start : b_start + 16384]
            h_b = h_stage_a[idx]
            z1_b = z1_stage_a[idx]
            pb_b = pb_stage_a[idx]
            gt_b = gt_stage_a[idx]
            sw_b = w_row_stage_a[idx]
            head_opt.zero_grad()
            p_b = model.forward_from_z1(z1_b, pb_b, h=h_b, use_qat=True)
            loss = ((p_b - gt_b).square() * sw_b).mean()
            loss.backward()
            head_opt.step()
        head_sched.step()

        # Project all 8 phase readouts onto exact 321x321 Gauss-Newton optimum at the end of each epoch
        fit_per_phase_gauss_newton_readout(l2_d2=0.025, l2_d3=0.025, l2_psqt=0.030, gn_iters=1)

        if he >= head_epochs - 2:
            cur_h = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if head_swa_state is None:
                head_swa_state = cur_h
            else:
                for k in head_swa_state:
                    if head_swa_state[k].is_floating_point():
                        head_swa_state[k] += cur_h[k]
            head_swa_cnt += 1

        h_anc_qat, h_sp_qat = eval_head_batches()
        h_score = h_anc_qat + 2.0 * h_sp_qat
        dt = time.perf_counter() - t0
        print(
            f"  [Stage A 8-Phase Head Epoch {he:2d}/{head_epochs:2d} + GN] "
            f"Anchor QAT MSE: {h_anc_qat:.6f} | SelfPlay QAT MSE: {h_sp_qat:.6f} | "
            f"d2_phase_rms: {(model.d2_weight - model.d2_w_anchor).pow(2).mean().sqrt().item():.4f} | "
            f"d3_rms: {model.d3_weight.pow(2).mean().sqrt().item():.4f} | "
            f"psqt_rms: {model.psqt_skip_weight.pow(2).mean().sqrt().item():.4f} ({dt:.2f}s)",
            flush=True,
        )
        if h_score < best_score and h_anc_qat <= max(init_anc_qat + 0.000080, 0.027250):
            best_score = h_score
            best_anc_qat = min(best_anc_qat, h_anc_qat)
            model.export_binary(V12_SP_OUT_BIN)
            model.export_binary(V12_CURRENT_BIN)
            model.export_binary(V13_OUT_BIN)

    if head_swa_state is not None and head_swa_cnt > 0:
        for k in head_swa_state:
            if head_swa_state[k].is_floating_point():
                head_swa_state[k] /= float(head_swa_cnt)
        model.load_state_dict(head_swa_state)
        fit_per_phase_gauss_newton_readout(l2_d2=0.025, l2_d3=0.025, l2_psqt=0.030, gn_iters=2)
        h_anc_qat, h_sp_qat = eval_head_batches()
        h_score = h_anc_qat + 2.0 * h_sp_qat
        print(
            f"  [Stage A 8-Phase Head SWA ({head_swa_cnt} ep) + GN] "
            f"Anchor QAT MSE: {h_anc_qat:.6f} | SelfPlay QAT MSE: {h_sp_qat:.6f}",
            flush=True,
        )
        if h_score < best_score and h_anc_qat <= max(init_anc_qat + 0.000080, 0.027250):
            best_score = h_score
            best_anc_qat = min(best_anc_qat, h_anc_qat)
            model.export_binary(V12_SP_OUT_BIN)
            model.export_binary(V12_CURRENT_BIN)
            model.export_binary(V13_OUT_BIN)

    del h_stage_a, z1_stage_a, bucket_indices

    if freeze_backbone or epochs <= 0:
        import shutil
        mnn7_frozen_bin = os.path.join(os.path.dirname(V12_CURRENT_BIN), "mahix_nnue_v18_mnn7_gen12_clean_sf_only.bin")
        shutil.copy2(V12_CURRENT_BIN, mnn7_frozen_bin)
        print(
            f"\n[DONE] Zero-Drift Frozen-Backbone MNN7 Gen-12 Clean SF-Only (321x321 Gauss-Newton + 8-Phase Readout) saved to {V12_CURRENT_BIN}, {V13_OUT_BIN}, and {mnn7_frozen_bin}",
            flush=True,
        )
        return V12_CURRENT_BIN

    # Reload best Stage A MNN7 weights before Stage B end-to-end joint STE QAT
    model = SelfPlayQATNNUEv12(V12_CURRENT_BIN, V10_ANCHOR_BIN, k=128, m=32)

    # =========================================================================
    # STAGE B: Full End-to-End Continual STE QAT Fine-Tuning
    # =========================================================================
    print("\n--- STAGE B: Full End-to-End Continual STE QAT Fine-Tuning (MNN7: 4x768 -> 2x128 -> 8x[32->32->1 + 256->1 Skip-PSQT]) ---", flush=True)
    optimizer = optim.AdamW(
        [
            {"params": [model.v12_gate], "lr": 0.004, "weight_decay": 0.0},
            {
                "params": [model.w_shared_res, model.delta_flank_res, model.delta_center_res],
                "lr": 0.00008,
                "weight_decay": 2e-3,
            },
            {
                "params": [
                    model.feature_bias,
                    model.dense1.weight,
                    model.dense1.bias,
                ],
                "lr": 0.00006,
                "weight_decay": 1e-5,
            },
            {
                "params": [
                    model.d2_weight,
                    model.d2_bias,
                    model.h2_weight,
                    model.h2_bias,
                    model.d3_weight,
                ],
                "lr": 0.00025,
                "weight_decay": 1e-4,
            },
            {
                "params": [model.psqt_skip_weight],
                "lr": 0.00015,
                "weight_decay": 2e-3,
            },
        ]
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0.00001)

    swa_state = None
    swa_count = 0
    swa_start = max(1, epochs - 2)
    ewc_lambda = 0.05

    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        total_loss = 0.0
        n_b = 0

        perm_b = torch.randperm(len(targets_comb))
        for b_start in range(0, len(targets_comb), 16384):
            idx = perm_b[b_start : b_start + 16384]
            w_b = w_comb[idx]
            b_b = b_comb[idx]
            turns_b = turns_comb[idx]
            pb_b = pb_comb[idx]
            gt_b = targets_comb[idx]
            optimizer.zero_grad()
            preds = model(w_b, b_b, turns_b, pb=pb_b, use_qat=True)
            mse_loss = criterion(preds, gt_b)
            reg_loss = model.anchor_regularization_loss()
            loss = mse_loss + ewc_lambda * reg_loss
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                model.v12_gate.clamp_(0.0, 1.0)
            total_loss += mse_loss.item()
            n_b += 1

        scheduler.step()
        train_mse = total_loss / max(1, n_b)

        if epoch >= swa_start:
            cur_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if swa_state is None:
                swa_state = cur_state
            else:
                for k in swa_state:
                    if swa_state[k].is_floating_point():
                        swa_state[k] += cur_state[k]
            swa_count += 1

        anc_qat, anc_flt, sp_qat, sp_flt = evaluate_all()
        score = anc_qat + 0.025 * sp_qat
        dt = time.perf_counter() - t0
        d3_rms = model.d3_weight.pow(2).mean().sqrt().item()
        psqt_rms = model.psqt_skip_weight.pow(2).mean().sqrt().item()
        print(
            f"Epoch {epoch:2d}/{epochs:2d} | Train MSE: {train_mse:.6f} | "
            f"Anchor QAT MSE: {anc_qat:.6f} (Float: {anc_flt:.6f}) | "
            f"SelfPlay QAT MSE: {sp_qat:.6f} (Float: {sp_flt:.6f}) | "
            f"d3_rms: {d3_rms:.4f} | psqt_rms: {psqt_rms:.4f} | Gate: {model.v12_gate.mean().item():.3f} | Time: {dt:.1f}s",
            flush=True,
        )

        if score < best_score and anc_qat <= max(init_anc_qat + 0.000080, 0.027250):
            best_score = score
            best_anc_qat = min(best_anc_qat, anc_qat)
            model.export_binary(V12_SP_OUT_BIN)
            model.export_binary(V12_CURRENT_BIN)
            model.export_binary(V13_OUT_BIN)

    if swa_state is not None and swa_count > 0:
        for k in swa_state:
            if swa_state[k].is_floating_point():
                swa_state[k] /= float(swa_count)
        model.load_state_dict(swa_state)

        cal_opt = optim.Adam(
            [
                model.dense1.bias,
                model.d2_weight,
                model.d2_bias,
                model.h2_weight,
                model.h2_bias,
                model.d3_weight,
                model.psqt_skip_weight,
            ],
            lr=0.00005,
        )
        model.train()
        perm_c = torch.randperm(len(targets_comb))
        for cal_steps, b_start in enumerate(range(0, len(targets_comb), 16384)):
            if cal_steps >= 40:
                break
            idx = perm_c[b_start : b_start + 16384]
            cal_opt.zero_grad()
            preds = model(w_comb[idx], b_comb[idx], turns_comb[idx], pb=pb_comb[idx], use_qat=True)
            loss = criterion(preds, targets_comb[idx])
            loss.backward()
            cal_opt.step()

        swa_anc_qat, swa_anc_flt, swa_sp_qat, swa_sp_flt = evaluate_all()
        swa_score = swa_anc_qat + 0.025 * swa_sp_qat
        print(
            f"\n[SWA + QAT-CAL] Averaged final {swa_count} epochs + 8-Phase Head + Skip-PSQT QAT Calibration -> "
            f"Anchor QAT MSE: {swa_anc_qat:.6f} (Float: {swa_anc_flt:.6f}) | "
            f"SelfPlay QAT MSE: {swa_sp_qat:.6f} (Float: {swa_sp_flt:.6f})",
            flush=True,
        )
        if swa_score <= best_score and swa_anc_qat <= max(init_anc_qat + 0.000080, 0.027250):
            model.export_binary(V12_SP_OUT_BIN)
            model.export_binary(V12_CURRENT_BIN)
            model.export_binary(V13_OUT_BIN)

    import shutil
    mnn7_backup_bin = os.path.join(os.path.dirname(V12_CURRENT_BIN), "mahix_nnue_v18_mnn7_skip_psqt.bin")
    shutil.copy2(V12_CURRENT_BIN, mnn7_backup_bin)
    print(
        f"\n[DONE] MNN7 8-Phase 2-Hidden-Layer + Direct 256->1 Skip-PSQT NNUE saved to {V12_CURRENT_BIN}, {V13_OUT_BIN}, and {mnn7_backup_bin}",
        flush=True,
    )
    return V12_CURRENT_BIN


if __name__ == "__main__":
    train_v12_selfplay()
