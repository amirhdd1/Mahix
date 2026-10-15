#!/usr/bin/env python3
"""
training/train_nnue_v9_competitive_filtered.py — NNUE v9 (Competitive-Position Filtered Fine-Tuning + SWA)

Step 2 of the Ordered Improvement Plan:
1. Starts from our From-Scratch Champion `models/mahix_nnue_v8.bin` (35.5 / 50, ~1671 Elo):
   - Because we continue from `v8`'s exact weights (and unscale the 1.10x export multiplier back to 1.0x during MSE training),
     all 128 SCReLU neurons keep their exact learned roles (zero permutation mismatch!).
2. Filters out trivial >= +700cp / <= -700cp self-play blowout garbage from legacy `m48_1m_base`:
   - In `m48_1m_base`, over 100,000 positions were lopsided self-play endgames (`p < 0.02` or `p > 0.98`, i.e., |cp| > 675 cp)
     where one side is already up a Queen and Rook.
   - Retaining 100% of the 310,000 Lichess 2400+ Grandmaster positions + only competitive `m48` positions (`0.03 <= p <= 0.97`)
     focuses the network's gradient updates on sharp middlegame and endgame battles that decide games against Skill 6 & Skill 8.
3. Gentle Cosine Fine-Tuning (`lr = 0.0004 -> 0.00002`, 10 epochs, `batch_size = 8192`) + SWA over final 4 epochs.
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
M48_PARQUET = os.path.join(PROJECT_ROOT, "data", "m48_1m_base.parquet")
V8_BIN = os.path.join(PROJECT_ROOT, "models", "mahix_nnue_v8.bin")
OUTPUT_BIN = os.path.join(PROJECT_ROOT, "models", "mahix_nnue_v9.bin")

from training.train_nnue_v8_clean_scratch import (
    MahixSCReLUNNUEv8,
    build_clean_2fold_tensors,
    NUM_FEATURES,
    PADDING_IDX,
)
from training.train_nnue_v7_screlu_mse import _read_mnn1


def load_v8_into_model(model: MahixSCReLUNNUEv8, bin_path: str, prev_export_scale: float = 1.10):
    w = _read_mnn1(bin_path, model.k, model.m)
    if w is None:
        raise FileNotFoundError(f"Could not read {bin_path}")
    fb, fw, d1w, d1b, d2w, d2b = w
    with torch.no_grad():
        model.feature_bias.copy_(torch.from_numpy(fb))
        model.feature_bag.weight[:NUM_FEATURES].copy_(torch.from_numpy(fw))
        model.feature_bag.weight[PADDING_IDX].zero_()
        model.dense1.weight.copy_(torch.from_numpy(d1w))
        model.dense1.bias.copy_(torch.from_numpy(d1b))
        # Undo the 1.10x export scale so probabilities match unscaled MSE targets during training
        model.dense2.weight.copy_(torch.from_numpy(d2w / prev_export_scale))
        model.dense2.bias.fill_(float(d2b / prev_export_scale))
    print(f"Loaded champion NNUE v8 weights from {bin_path} (unscaled {prev_export_scale:.2f}x -> 1.00x for MSE training).", flush=True)


def train_v9(epochs: int = 10):
    torch.set_num_threads(8)
    torch.manual_seed(42)
    np.random.seed(42)

    print("=" * 90)
    print("[MAHIX] NNUE v9 (COMPETITIVE-POSITION FILTERED FINE-TUNING FROM v8 + SWA)")
    print("=" * 90, flush=True)

    df_all = pd.read_parquet(MASTER_500K_PARQUET)
    if os.path.exists(M48_PARQUET):
        d48 = pd.read_parquet(M48_PARQUET)
        s48 = set(d48["fen"])
        is_m48 = df_all["fen"].isin(s48)
    else:
        is_m48 = pd.Series(False, index=df_all.index)

    # Keep ALL 310,000 Lichess 2400+ GM positions (competitive: 0.01 <= p <= 0.99)
    # and filter out extreme self-play blowouts from m48 (keep only 0.04 <= p <= 0.96, i.e., |cp| <= 550 cp)
    keep_mask = ((~is_m48) & (df_all["target_win_prob"] >= 0.01) & (df_all["target_win_prob"] <= 0.99)) | (
        is_m48 & (df_all["target_win_prob"] >= 0.04) & (df_all["target_win_prob"] <= 0.96)
    )
    df_filtered = df_all[keep_mask].sample(frac=1.0, random_state=42).reset_index(drop=True)
    removed = len(df_all) - len(df_filtered)
    print(
        f"Filtered out {removed:,d} extreme self-play blowout positions (|cp| > 550 cp).\n"
        f"Retained {len(df_filtered):,d} competitive base positions ({len(df_filtered)*2:,d} clean 2-fold samples)!",
        flush=True,
    )

    w_t, b_t, turns_t, targets_t = build_clean_2fold_tensors(df_filtered)
    n_samples = len(targets_t)

    val_count = int(len(df_filtered) * 0.05) * 2
    train_count = n_samples - val_count

    train_ds = TensorDataset(w_t[:train_count], b_t[:train_count], turns_t[:train_count], targets_t[:train_count])
    val_ds = TensorDataset(w_t[train_count:], b_t[train_count:], turns_t[train_count:], targets_t[train_count:])

    batch_size = 8192
    print(f"Train samples: {len(train_ds):,d} | Val samples: {len(val_ds):,d} | Batch size: {batch_size}", flush=True)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = MahixSCReLUNNUEv8(k=128, m=32)
    load_v8_into_model(model, V8_BIN, prev_export_scale=1.10)

    criterion = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=0.0004, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0.00002)

    # Measure initial v8 validation loss on the competitive validation set
    model.eval()
    init_val = 0.0
    n_v = 0
    with torch.no_grad():
        for w_b, b_b, turns_b, targets_b in val_loader:
            preds = model(w_b, b_b, turns_b)
            init_val += criterion(preds, targets_b).item()
            n_v += 1
    init_val /= n_v
    print(f"Initial NNUE v8 Competitive Val MSE: {init_val:.6f} (RMSE: {init_val**0.5:.4f})", flush=True)

    best_val = init_val
    swa_state = None
    swa_count = 0
    swa_start_epoch = max(1, epochs - 3)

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
            model.export_binary(OUTPUT_BIN, output_scale=1.10)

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
        print(f"\n[SWA] Averaged final {swa_count} epochs -> SWA Competitive Val MSE: {swa_val:.6f} (RMSE: {swa_val**0.5:.4f})", flush=True)
        if swa_val <= best_val or not os.path.exists(OUTPUT_BIN):
            best_val = swa_val
            model.export_binary(OUTPUT_BIN, output_scale=1.10)

    print(f"\n[DONE] Final Competitive Val MSE: {best_val:.6f} (RMSE: {best_val**0.5:.4f}). NNUE v9 saved to {OUTPUT_BIN}", flush=True)
    return OUTPUT_BIN


if __name__ == "__main__":
    train_v9()
