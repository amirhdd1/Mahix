#!/usr/bin/env python3
"""
training/train_nnue_v2.py — Scaled & Symmetrized NNUE (768 -> 128x2 -> 32 -> 1) Trainer for Mahix.
Combines all available datasets (M21 + M19 + M11), applies exact color-inversion mirror augmentation,
and trains with tempo-bounded regularization to eliminate asymmetry distortion.
Exports models/mahix_nnue_v2.bin for C++ SIMD inference.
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
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
OUTPUT_BIN = os.path.join(PROJECT_ROOT, "models", "mahix_nnue_v2.bin")

def load_combined_training_data() -> pd.DataFrame:
    sources = [
        os.path.join(DATA_DIR, "m21_train.parquet"),
        os.path.join(DATA_DIR, "m19_train.parquet"),
        os.path.join(DATA_DIR, "m11_train.parquet"),
    ]
    dfs = []
    for s in sources:
        if os.path.exists(s):
            df = pd.read_parquet(s)
            print(f"Loaded {len(df):,d} positions from {os.path.basename(s)}")
            dfs.append(df[["fen", "target_win_prob"]])
    
    combined = pd.concat(dfs, ignore_index=True)
    combined = combined.drop_duplicates(subset=["fen"]).reset_index(drop=True)
    print(f"Total unique base training positions: {len(combined):,d}")
    return combined

def load_validation_data() -> pd.DataFrame:
    val_path = os.path.join(DATA_DIR, "m21_val.parquet")
    df = pd.read_parquet(val_path)[["fen", "target_win_prob"]]
    return df.drop_duplicates(subset=["fen"]).reset_index(drop=True)

class SymmetricNNUEDataset(Dataset):
    def __init__(self, df: pd.DataFrame, augment_symmetry: bool = True):
        t0 = time.perf_counter()
        fens = df["fen"].tolist()
        win_probs = df["target_win_prob"].astype(np.float32).values
        # Derive turn directly from FEN: 1 for White ('w'), -1 for Black ('b')
        turns = np.array([1 if fen.split()[1] == 'w' else -1 for fen in fens], dtype=np.int32)
        
        # Win prob for side-to-move:
        stm_targets = np.where(turns == 1, win_probs, 1.0 - win_probs).astype(np.float32)
        n = len(fens)
        print(f"Encoding {n:,d} positions (augment_symmetry={augment_symmetry})...")
        
        w_active_list = []
        b_active_list = []
        counts_list = []
        turns_list = []
        targets_list = []
        
        for i, fen in enumerate(fens):
            b = chess.Board(fen)
            w_act = np.full(32, -1, dtype=np.int64)
            b_act = np.full(32, -1, dtype=np.int64)
            c = 0
            
            for sq in range(64):
                p = b.piece_at(sq)
                if p is not None:
                    pt = p.piece_type # 1..6
                    is_white = p.color
                    
                    # White perspective:
                    w_pt_idx = (pt - 1) if is_white else (6 + pt - 1)
                    w_act[c] = w_pt_idx * 64 + sq
                    
                    # Black perspective (vertically flipped sq ^ 56, inverted color):
                    flipped_sq = sq ^ 56
                    b_pt_idx = (pt - 1) if not is_white else (6 + pt - 1)
                    b_act[c] = b_pt_idx * 64 + flipped_sq
                    
                    c += 1
            
            # Original sample
            w_active_list.append(w_act)
            b_active_list.append(b_act)
            counts_list.append(c)
            turns_list.append(turns[i])
            targets_list.append(stm_targets[i])
            
            # Mirror color-inversion augmented sample (exact physical twin)
            if augment_symmetry:
                w_active_list.append(b_act)
                b_active_list.append(w_act)
                counts_list.append(c)
                turns_list.append(-turns[i])
                targets_list.append(stm_targets[i])
                
        total_samples = len(targets_list)
        print(f"Built {total_samples:,d} symmetric training samples in {time.perf_counter() - t0:.2f}s.")
        
        self.w_active = torch.tensor(np.array(w_active_list), dtype=torch.int64)
        self.b_active = torch.tensor(np.array(b_active_list), dtype=torch.int64)
        self.counts = torch.tensor(np.array(counts_list), dtype=torch.int32)
        self.turns = torch.tensor(np.array(turns_list), dtype=torch.int32)
        self.targets = torch.tensor(np.array(targets_list), dtype=torch.float32).unsqueeze(1)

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

    def forward(self, w_act, b_act, counts, turns):
        w_mask = (w_act >= 0).unsqueeze(-1)
        w_safe = torch.clamp(w_act, min=0)
        w_emb = self.feature_weights[w_safe] * w_mask
        acc_w = self.feature_bias + w_emb.sum(dim=1)
        
        b_mask = (b_act >= 0).unsqueeze(-1)
        b_safe = torch.clamp(b_act, min=0)
        b_emb = self.feature_weights[b_safe] * b_mask
        acc_b = self.feature_bias + b_emb.sum(dim=1)
        
        # Perspective ordering: side-to-move first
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
        out = torch.sigmoid(self.dense2(z1))
        return out

    def export_binary(self, out_path: str):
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
    print("MAHIX NATIVE NNUE V2 TRAINING PIPELINE (SCALED + SYMMETRIZED)")
    print("=" * 80)
    
    train_df = load_combined_training_data()
    val_df = load_validation_data()
    
    train_ds = SymmetricNNUEDataset(train_df, augment_symmetry=True)
    val_ds = SymmetricNNUEDataset(val_df, augment_symmetry=False)
    
    train_loader = DataLoader(train_ds, batch_size=512, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=1024, shuffle=False)
    
    model = MahixNNUE(k=128, m=32)
    criterion = nn.BCELoss()
    optimizer = optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)
    
    epochs = 10
    print(f"\nTraining for {epochs} epochs on {len(train_ds):,d} augmented positions...")
    
    best_val_loss = float("inf")
    
    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        total_loss = 0.0
        total_bce = 0.0
        total_tempo = 0.0
        batches = 0
        
        for w_act, b_act, cnts, turns, targets in train_loader:
            optimizer.zero_grad()
            
            # Forward pass: side-to-move
            preds = model(w_act, b_act, cnts, turns)
            loss_bce = criterion(preds, targets)
            
            # Forward pass: passed turn on same board position
            preds_pass = model(w_act, b_act, cnts, -turns)
            
            # Tempo regularization:
            # When side to move is flipped on the exact same board, the win prob swing
            # |preds - (1.0 - preds_pass)| corresponds to the tempo bonus.
            # 0.020 in win probability space corresponds to ~16 cp.
            # Penalize any tempo discrepancy exceeding 0.020 (16 cp):
            tempo_discrepancy = torch.abs(preds - (1.0 - preds_pass))
            loss_tempo = torch.relu(tempo_discrepancy - 0.020).pow(2).mean()
            
            loss = loss_bce + 3.0 * loss_tempo
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            total_bce += loss_bce.item()
            total_tempo += loss_tempo.item()
            batches += 1
            
        scheduler.step()
        train_loss = total_loss / batches
        avg_bce = total_bce / batches
        avg_tempo = total_tempo / batches
        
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
        print(f"Epoch {epoch:02d}/{epochs:02d} | Train Loss: {train_loss:.5f} (BCE: {avg_bce:.5f}, Tempo: {avg_tempo:.6f}) | Val BCE: {val_loss:.5f} | Time: {elapsed:.2f}s")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            model.export_binary(OUTPUT_BIN)
            
    print(f"\nNNUE v2 Training Complete! Best Val BCE: {best_val_loss:.5f}")
    print(f"Exported model saved to: {OUTPUT_BIN}")

if __name__ == "__main__":
    main()
