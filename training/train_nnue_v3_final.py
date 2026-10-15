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

def build_tensors(df: pd.DataFrame):
    t0 = time.perf_counter()
    fens = df["fen"].tolist()
    win_probs = df["target_win_prob"].astype(np.float32).values
    n_base = len(fens)
    n_total = n_base * 4

    print(f"Building 4-fold group symmetric tensors for {n_base:,d} base positions ({n_total:,d} total samples)...")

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
        p_white = win_probs[i]
        p_stm = p_white if turn == 1 else (1.0 - p_white)

        base_idx = i * 4
        w_buf[base_idx] = w_act
        b_buf[base_idx] = b_act
        turns_buf[base_idx] = turn
        targets_buf[base_idx] = p_stm

        w_buf[base_idx + 1] = w_act_h
        b_buf[base_idx + 1] = b_act_h
        turns_buf[base_idx + 1] = turn
        targets_buf[base_idx + 1] = p_stm

        w_buf[base_idx + 2] = b_act
        b_buf[base_idx + 2] = w_act
        turns_buf[base_idx + 2] = -turn
        targets_buf[base_idx + 2] = p_stm

        w_buf[base_idx + 3] = b_act_h
        b_buf[base_idx + 3] = w_act_h
        turns_buf[base_idx + 3] = -turn
        targets_buf[base_idx + 3] = p_stm

    print(f"Tensor build complete in {time.perf_counter() - t0:.1f}s.")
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
        print(f"Exported NNUE binary to {out_path} ({os.path.getsize(out_path)/1024:.1f} KB)", flush=True)

def main():
    torch.set_num_threads(8)
    print("=" * 70)
    print("[MAHIX] NNUE v3 FINAL RETRAIN PIPELINE")
    print("=" * 70)

    df_base = pd.read_parquet(DATA_PATH)
    # Shuffle base positions with fixed seed for true i.i.d. train/val distribution
    df_base = df_base.sample(frac=1.0, random_state=42).reset_index(drop=True)
    print(f"Shuffled {len(df_base):,d} base positions.")

    w_t, b_t, turns_t, targets_t = build_tensors(df_base)
    n_samples = len(targets_t)

    val_count = int(len(df_base) * 0.05) * 4 # 5% heldout
    train_count = n_samples - val_count

    train_ds = TensorDataset(w_t[:train_count], b_t[:train_count], turns_t[:train_count], targets_t[:train_count])
    val_ds = TensorDataset(w_t[train_count:], b_t[train_count:], turns_t[train_count:], targets_t[train_count:])

    print(f"Train samples: {len(train_ds):,d} | Val samples: {len(val_ds):,d}")

    batch_size = 1024
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = MahixNNUE(128, 32)
    criterion = nn.BCELoss()
    optimizer = optim.AdamW(model.parameters(), lr=0.002, weight_decay=1e-5)
    epochs = 6
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0.0001)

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

    # Always ensure final converged model is exported if best_val updated
    print(f"\n[DONE] Best Val Loss: {best_val:.5f}. Model saved to {OUTPUT_BIN}")

if __name__ == "__main__":
    main()
