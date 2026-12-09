#!/usr/bin/env python3
# Copyright (C) 2026 Amirhossein Haddadi
# SPDX-License-Identifier: GPL-3.0-only
"""Diagnose MNN8 Gen-4 vs MNN7 Gen-3 bucket sample distribution, phase transitions, and eval behavior."""
import os
import struct
import sys
import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from training.train_nnue_selfplay_scratch import PADDING_IDX, compute_phase_buckets_from_w_act


def main():
    cache_path = os.path.join(PROJECT_ROOT, "data", "selfplay", ".mnn8_gen4_split_cache.pt")
    cache = torch.load(cache_path, map_location="cpu", weights_only=True)
    w_tr = cache["w_tr"]
    b_tr = cache["b_tr"]

    # 1. Check phase bucket distribution in the 9.04M training set
    pb_tr = compute_phase_buckets_from_w_act(w_tr.long())
    print("=== Phase Bucket Distribution (9,036,139 train pos) ===")
    for pb in range(8):
        cnt = int((pb_tr == pb).sum().item())
        print(f"  Phase Bucket {pb} (pieces {pb*4+2:2d}..{pb*4+5:2d}): {cnt:9,d} ({100.0 * cnt / len(pb_tr):5.2f}%)")

    # 2. Check MNN8 King Quadrant Bucket distribution (0=own_flank, 1=own_center, 2=adv_flank, 3=adv_center)
    # Every active feature in w_tr has kb = feat // 768
    w_kb = (w_tr[:, 0].long() // 768)
    b_kb = (b_tr[:, 0].long() // 768)
    print("\n=== MNN8 King Quadrant Bucket Distribution (White + Black perspectives) ===")
    names = ["Bucket 0 (Ranks 1-4 Flank a-b/g-h)", "Bucket 1 (Ranks 1-4 Center c-d/e-f)",
             "Bucket 2 (Ranks 5-8 Flank a-b/g-h)", "Bucket 3 (Ranks 5-8 Center c-d/e-f)"]
    tot_persp = 2 * len(w_kb)
    for kb in range(4):
        cnt = int((w_kb == kb).sum().item() + (b_kb == kb).sum().item())
        print(f"  {names[kb]}: {cnt:10,d} ({100.0 * cnt / tot_persp:5.2f}%)")

    # Also check how often Buckets 2 & 3 occur in Middlegame/Opening (pb >= 3)
    for kb in [2, 3]:
        mg_cnt = int((((w_kb == kb) | (b_kb == kb)) & (pb_tr >= 3)).sum().item())
        print(f"  Positions with pb >= 3 (14+ pieces) and King in Bucket {kb}: {mg_cnt:8,d} ({100.0 * mg_cnt / len(pb_tr):5.3f}%)")

    # 3. Inspect weight norms across phase buckets and king buckets in mahix_nnue_scratch_gen4.bin
    gen4_path = os.path.join(PROJECT_ROOT, "models", "mahix_nnue_scratch_gen4.bin")
    with open(gen4_path, "rb") as f:
        magic = f.read(4)
        k, m = struct.unpack("II", f.read(8))
        f_bias = np.frombuffer(f.read(4 * k), dtype=np.float32)
        f_weights = np.frombuffer(f.read(4 * 4 * 768 * k), dtype=np.float32).reshape(4, 768, k)
        d1_w = np.frombuffer(f.read(4 * 8 * m * 2 * k), dtype=np.float32).reshape(8, m, 2 * k)
        d1_b = np.frombuffer(f.read(4 * 8 * m), dtype=np.float32).reshape(8, m)
        d2_w = np.frombuffer(f.read(4 * 8 * m), dtype=np.float32).reshape(8, m)
        d2_b = np.frombuffer(f.read(4 * 8), dtype=np.float32)
        h2_w = np.frombuffer(f.read(4 * 8 * m * m), dtype=np.float32).reshape(8, m, m)
        h2_b = np.frombuffer(f.read(4 * 8 * m), dtype=np.float32).reshape(8, m)
        d3_w = np.frombuffer(f.read(4 * 8 * m), dtype=np.float32).reshape(8, m)
        psqt_w = np.frombuffer(f.read(4 * 8 * 2 * k), dtype=np.float32).reshape(8, 2 * k)

    print("\n=== Gen-4 MNN8 Feature Weight RMS & Cosine Similarity vs Bucket 0 ===")
    for kb in range(4):
        rms = float(np.sqrt(np.mean(f_weights[kb] ** 2)))
        diff_rms = float(np.sqrt(np.mean((f_weights[kb] - f_weights[0]) ** 2)))
        print(f"  King Bucket {kb}: RMS={rms:.5f} | RMS(Bucket {kb} - Bucket 0)={diff_rms:.5f}")

    print("\n=== Gen-4 MNN8 Per-Phase Dense1 Cosine Similarity Across Adjacent Phase Buckets ===")
    for pb in range(7):
        v1 = d1_w[pb].ravel()
        v2 = d1_w[pb + 1].ravel()
        cos = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-12))
        diff_rms = float(np.sqrt(np.mean((v1 - v2) ** 2)))
        print(f"  d1_w[{pb}] vs d1_w[{pb+1}]: cosine={cos:.4f} | diff_rms={diff_rms:.5f}")


if __name__ == "__main__":
    main()
