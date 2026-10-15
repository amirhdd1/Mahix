#!/usr/bin/env python3
"""
training/train_nnue.py — Fast NNUE (768 -> 128x2 -> 32 -> 1) Trainer for Mahix.
Trains perspective accumulator NNUE model directly on m21_train.parquet (79,650 positions).
Exports binary weights file models/mahix_nnue_v1.bin for direct C++ SIMD inference.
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
from torch.utils.data import Dataset, DataLoader

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_PARQUET = os.path.join(PROJECT_ROOT, "data", "m21_train.parquet")
VAL_PARQUET = os.path.join(PROJECT_ROOT, "data", "m21_val.parquet")
OUTPUT_BIN = os.path.join(PROJECT_ROOT, "models", "mahix_nnue_v1.bin")

class NNUEDataset(Dataset):
    def __init__(self, parquet_path: str, max_samples: int = None):
        t0 = time.perf_counter()
        df = pd.read_parquet(parquet_path)
        if max_samples:
            df = df.iloc[:max_samples]
            
        fens = df["fen"].tolist()
        win_probs = df["target_win_prob"].astype(np.float32).values
        turns = df["turn"].astype(np.int32).values # 1 for White, -1 for Black
        
        # Target for side-to-move:
        # If White to move (turn=1): target is win_prob
        # If Black to move (turn=-1): target is 1.0 - win_prob
        stm_targets = np.where(turns == 1, win_probs, 1.0 - win_probs).astype(np.float32)
        
        n = len(fens)
        print(f"Pre-encoding {n} positions from {os.path.basename(parquet_path)}...")
        
        # Pre-allocate sparse indices: each position has at most 32 pieces
        # We store active indices in dense tensor [N, 32] with -1 padding
        w_active = np.full((n, 32), -1, dtype=np.int64)
        b_active = np.full((n, 32), -1, dtype=np.int64)
        counts = np.zeros(n, dtype=np.int32)
        
        for i, fen in enumerate(fens):
            b = chess.Board(fen)
            c = 0
            for sq in range(64):
                p = b.piece_at(sq)
                if p is not None:
                    pt = p.piece_type # 1..6
                    is_white = p.color # True=White, False=Black
                    
                    # White perspective
                    w_pt_idx = (pt - 1) if is_white else (6 + pt - 1)
                    w_active[i, c] = w_pt_idx * 64 + sq
                    
                    # Black perspective (vertically flipped sq ^ 56)
                    flipped_sq = sq ^ 56
                    b_pt_idx = (pt - 1) if not is_white else (6 + pt - 1)
                    b_active[i, c] = b_pt_idx * 64 + flipped_sq
                    
                    c += 1
            counts[i] = c
            
        self.turns = torch.tensor(turns, dtype=torch.int32)
        self.w_active = torch.tensor(w_active, dtype=torch.int64)
        self.b_active = torch.tensor(b_active, dtype=torch.int64)
        self.counts = torch.tensor(counts, dtype=torch.int32)
        self.targets = torch.tensor(stm_targets, dtype=torch.float32).unsqueeze(1)
        
        print(f"Pre-encoded {n} positions in {time.perf_counter() - t0:.2f}s.")

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        return (
            self.w_active[idx],
            self.b_active[idx],
            self.counts[idx],
            self.turns[idx],
            self.targets[idx],
        )

class MahixNNUE(nn.Module):
    def __init__(self, k: int = 128, m: int = 32):
        super().__init__()
        self.k = k
        self.m = m
        
        # 1. Feature Transformer: 768 -> 128
        # Using EmbeddingBag for ultra-fast sparse accumulation
        self.feature_weights = nn.Parameter(torch.empty(768, k))
        self.feature_bias = nn.Parameter(torch.zeros(k))
        
        # 2. Dense Layer 1: (128 x 2) = 256 -> 32
        self.dense1 = nn.Linear(2 * k, m)
        
        # 3. Output Layer: 32 -> 1
        self.dense2 = nn.Linear(m, 1)
        
        # Initialization
        nn.init.normal_(self.feature_weights, mean=0.0, std=0.05)
        nn.init.kaiming_normal_(self.dense1.weight)
        nn.init.zeros_(self.dense1.bias)
        nn.init.normal_(self.dense2.weight, std=0.05)
        nn.init.zeros_(self.dense2.bias)

    def forward(self, w_act, b_act, counts, turns):
        batch_size = w_act.shape[0]
        
        # Accumulate active piece embeddings: bias + sum(weights[idx])
        # Mask out padding (-1)
        w_mask = (w_act >= 0).unsqueeze(-1)
        w_safe = torch.clamp(w_act, min=0)
        w_emb = self.feature_weights[w_safe] * w_mask
        acc_w = self.feature_bias + w_emb.sum(dim=1)
        
        b_mask = (b_act >= 0).unsqueeze(-1)
        b_safe = torch.clamp(b_act, min=0)
        b_emb = self.feature_weights[b_safe] * b_mask
        acc_b = self.feature_bias + b_emb.sum(dim=1)
        
        # Perspective ordering: side-to-move first
        # turns == 1 means White to move: [acc_w, acc_b]
        # turns == -1 means Black to move: [acc_b, acc_w]
        stm_is_white = (turns == 1).unsqueeze(-1)
        acc_stm = torch.where(stm_is_white, acc_w, acc_b)
        acc_opp = torch.where(stm_is_white, acc_b, acc_w)
        
        # Clipped ReLU [0, 1]
        h_stm = torch.clamp(acc_stm, 0.0, 1.0)
        h_opp = torch.clamp(acc_opp, 0.0, 1.0)
        h = torch.cat([h_stm, h_opp], dim=1) # [batch_size, 2 * k] = 256
        
        # Dense layer 1 with Clipped ReLU
        z1 = torch.clamp(self.dense1(h), 0.0, 1.0)
        
        # Output layer with Sigmoid -> predicted win probability for side to move
        out = torch.sigmoid(self.dense2(z1))
        return out

    def export_binary(self, out_path: str):
        """
        Exports model weights to a flat binary file for direct C++ reading:
        Header:
          magic: "MNN1" (4 bytes)
          k: uint32 (128)
          m: uint32 (32)
        Data:
          feature_bias: [128] float32
          feature_weights: [768 * 128] float32 (row-major: feature index, then accumulator dim)
          dense1_weight: [32 * 256] float32 (row-major: out_dim, in_dim)
          dense1_bias: [32] float32
          dense2_weight: [1 * 32] float32
          dense2_bias: [1] float32
        """
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "wb") as f:
            f.write(b"MNN1")
            f.write(struct.pack("<II", self.k, self.m))
            
            fb = self.feature_bias.detach().cpu().numpy().astype(np.float32)
            fw = self.feature_weights.detach().cpu().numpy().astype(np.float32)
            d1_w = self.dense1.weight.detach().cpu().numpy().astype(np.float32)
            d1_b = self.dense1.bias.detach().cpu().numpy().astype(np.float32)
            d2_w = self.dense2.weight.detach().cpu().numpy().astype(np.float32)
            d2_b = self.dense2.bias.detach().cpu().numpy().astype(np.float32)
            
            f.write(fb.tobytes())
            f.write(fw.tobytes())
            f.write(d1_w.tobytes())
            f.write(d1_b.tobytes())
            f.write(d2_w.tobytes())
            f.write(d2_b.tobytes())
            
        size = os.path.getsize(out_path)
        print(f"Exported NNUE binary to {out_path} ({size} bytes, {size/1024:.1f} KB).")

def main():
    print("=" * 80)
    print("MAHIX NATIVE NNUE TRAINING PIPELINE")
    print("=" * 80)
    
    train_ds = NNUEDataset(TRAIN_PARQUET)
    val_ds = NNUEDataset(VAL_PARQUET)
    
    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=512, shuffle=False)
    
    model = MahixNNUE(k=128, m=32)
    criterion = nn.BCELoss()
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=8)
    
    epochs = 8
    print(f"\nTraining for {epochs} epochs on {len(train_ds)} positions...")
    
    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        total_loss = 0.0
        batches = 0
        
        for w_act, b_act, cnts, turns, targets in train_loader:
            optimizer.zero_grad()
            preds = model(w_act, b_act, cnts, turns)
            loss = criterion(preds, targets)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            batches += 1
            
        scheduler.step()
        train_loss = total_loss / batches
        
        # Validation
        model.eval()
        val_loss = 0.0
        val_batches = 0
        with torch.no_grad():
            for w_act, b_act, cnts, turns, targets in val_loader:
                preds = model(w_act, b_act, cnts, turns)
                loss = criterion(preds, targets)
                val_loss += loss.item()
                val_batches += 1
        val_loss /= val_batches
        
        elapsed = time.perf_counter() - t0
        print(f"Epoch {epoch:02d}/{epochs:02d} | Train BCE: {train_loss:.5f} | Val BCE: {val_loss:.5f} | Time: {elapsed:.2f}s")
        
    model.export_binary(OUTPUT_BIN)
    print("\nNNUE Training and Export Complete!")

if __name__ == "__main__":
    main()
