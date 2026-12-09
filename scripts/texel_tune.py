# Copyright (C) 2026 Amirhossein Haddadi
# SPDX-License-Identifier: GPL-3.0-only
import os
import sys
import time
import ctypes
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DLL_PATH = os.path.join(PROJECT_ROOT, "native", "mahix_m18_core.dll")

dll = ctypes.CDLL(DLL_PATH)
dll.mahix_extract_classical_features.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_float)]
dll.mahix_extract_classical_features.restype = ctypes.c_int
dll.mahix_evaluate_classical.argtypes = [ctypes.c_char_p]
dll.mahix_evaluate_classical.restype = ctypes.c_int

def extract_features_dataset(fens):
    n = len(fens)
    print(f"Extracting 24 classical evaluation features for {n} positions in native C++...")
    t0 = time.perf_counter()
    matrix = np.zeros((n, 24), dtype=np.float32)
    buf = (ctypes.c_float * 24)()
    
    for i, fen in enumerate(fens):
        b_fen = fen.encode('utf-8')
        dll.mahix_extract_classical_features(b_fen, buf)
        matrix[i] = np.frombuffer(buf, dtype=np.float32)
        
    elapsed = time.perf_counter() - t0
    nps = int(n / max(1e-4, elapsed))
    print(f"Extraction complete in {elapsed:.2f}s ({nps:,} positions/sec)")
    return matrix

class TexelEvalModel(nn.Module):
    def __init__(self, init_mg, init_eg):
        super().__init__()
        # Initial weights
        self.w_mg = nn.Parameter(torch.tensor(init_mg, dtype=torch.float32))
        self.w_eg = nn.Parameter(torch.tensor(init_eg, dtype=torch.float32))
        self.scale = nn.Parameter(torch.tensor([400.0], dtype=torch.float32))

    def compute_eval(self, X):
        """
        X columns:
        0: phase_mg
        1: phase_eg
        2: pst_mg_diff
        3: pst_eg_diff
        4..8: piece diffs (P, N, B, R, Q)
        9: bishop pair
        10: rook open
        11: rook semi
        12..16: passed pawn ranks 2..6
        17: isolated
        18: doubled
        19..21: mobility (N, B, R)
        22: king danger
        23: king shield
        """
        phase_mg = X[:, 0:1]
        phase_eg = X[:, 1:2]
        pst_mg = X[:, 2:3]
        pst_eg = X[:, 3:4]
        
        # Features 4..23: 20 features for MG
        # Features 4..21: 18 features for EG
        feats_mg = X[:, 4:24]
        feats_eg = X[:, 4:22]
        
        mg_eval = pst_mg + torch.matmul(feats_mg, self.w_mg.unsqueeze(1))
        eg_eval = pst_eg + torch.matmul(feats_eg, self.w_eg.unsqueeze(1))
        
        eval_cp = phase_mg * mg_eval + phase_eg * eg_eval
        return eval_cp

    def forward(self, X):
        eval_cp = self.compute_eval(X)
        win_prob = torch.sigmoid(eval_cp / (self.scale / 4.0)) # sigmoid scaling ~ 400cp
        return win_prob.squeeze(1), eval_cp.squeeze(1)

def run_texel_tuning():
    train_path = os.path.join(PROJECT_ROOT, "data", "m21_train.parquet")
    val_path = os.path.join(PROJECT_ROOT, "data", "m21_val.parquet")
    
    print(f"Loading datasets: {train_path}, {val_path}...")
    df_train = pd.read_parquet(train_path)
    df_val = pd.read_parquet(val_path)
    
    # We want positions evaluated from White perspective
    # Note: target_win_prob in m21 is from white's perspective or side-to-move?
    # Let's inspect turn and target_win_prob correlation
    print(f"Train size: {len(df_train)}, Val size: {len(df_val)}")
    
    # In m21_train: turn: 1 for white, -1 for black. teacher_best_cp is from side to move or white?
    # Let's check:
    sample_w = df_train[df_train['turn'] == 1].iloc[0]
    sample_b = df_train[df_train['turn'] == -1].iloc[0]
    print(f"Sample White: turn={sample_w['turn']}, cp={sample_w['teacher_best_cp']}, win_prob={sample_w['target_win_prob']}")
    print(f"Sample Black: turn={sample_b['turn']}, cp={sample_b['teacher_best_cp']}, win_prob={sample_b['target_win_prob']}")
    
    # Win prob from white's perspective:
    # If target_win_prob is from side to move, white win prob = win_prob if turn == 1 else (1 - win_prob)
    # Let's verify by correlating teacher_best_cp and target_win_prob:
    corr_side = np.corrcoef(df_train['teacher_best_cp'], df_train['target_win_prob'])[0, 1]
    print(f"Correlation (cp, win_prob): {corr_side:.4f}")
    # If positive correlation, win_prob is from side to move!
    
    if corr_side > 0.5:
        # target_win_prob is from side to move, so White win prob is:
        y_train_white = np.where(df_train['turn'] == 1, df_train['target_win_prob'], 1.0 - df_train['target_win_prob'])
        y_val_white = np.where(df_val['turn'] == 1, df_val['target_win_prob'], 1.0 - df_val['target_win_prob'])
        cp_train_white = np.where(df_train['turn'] == 1, df_train['teacher_best_cp'], -df_train['teacher_best_cp'])
        cp_val_white = np.where(df_val['turn'] == 1, df_val['teacher_best_cp'], -df_val['teacher_best_cp'])
    else:
        y_train_white = df_train['target_win_prob'].values
        y_val_white = df_val['target_win_prob'].values
        cp_train_white = df_train['teacher_best_cp'].values
        cp_val_white = df_val['teacher_best_cp'].values
        
    X_train = extract_features_dataset(df_train['fen'].tolist())
    X_val = extract_features_dataset(df_val['fen'].tolist())
    
    # Baseline weights
    init_mg = [
        82.0, 337.0, 365.0, 477.0, 1025.0, # P, N, B, R, Q
        30.0,                               # Bishop pair
        25.0, 15.0,                         # Rook open, semi
        10.0, 20.0, 35.0, 60.0, 100.0,      # Passed pawn r2..r6
        -15.0, -15.0,                       # Isolated, doubled
        4.0, 4.0, 2.0,                      # Mobility (N, B, R)
        1.0, 1.0,                           # King danger, king shield
    ]
    
    init_eg = [
        94.0, 281.0, 297.0, 512.0, 936.0,  # P, N, B, R, Q
        50.0,                               # Bishop pair
        15.0, 10.0,                         # Rook open, semi
        20.0, 45.0, 80.0, 150.0, 250.0,     # Passed pawn r2..r6
        -25.0, -20.0,                       # Isolated, doubled
        4.0, 5.0, 3.0,                      # Mobility (N, B, R)
    ]
    
    t_X_train = torch.tensor(X_train, dtype=torch.float32)
    t_y_train = torch.tensor(y_train_white, dtype=torch.float32)
    t_cp_train = torch.tensor(cp_train_white, dtype=torch.float32)
    
    t_X_val = torch.tensor(X_val, dtype=torch.float32)
    t_y_val = torch.tensor(y_val_white, dtype=torch.float32)
    t_cp_val = torch.tensor(cp_val_white, dtype=torch.float32)
    
    model = TexelEvalModel(init_mg, init_eg)
    
    # Baseline Evaluation
    with torch.no_grad():
        pred_prob_train, pred_cp_train = model(t_X_train)
        pred_prob_val, pred_cp_val = model(t_X_val)
        
        base_loss_train = nn.MSELoss()(pred_prob_train, t_y_train).item()
        base_loss_val = nn.MSELoss()(pred_prob_val, t_y_val).item()
        base_mae_val = torch.mean(torch.abs(pred_cp_val - t_cp_val)).item()
        
    print(f"\n--- BASELINE METRICS (Hand-Crafted Weights) ---")
    print(f"Train MSE: {base_loss_train:.5f}")
    print(f"Val MSE:   {base_loss_val:.5f}")
    print(f"Val MAE:   {base_mae_val:.1f} cp")
    
    # Texel Tuning Optimization
    optimizer = optim.Adam(model.parameters(), lr=0.1)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=200, eta_min=0.001)
    
    print("\nStarting Texel Tuning Optimization (200 epochs)...")
    best_val_loss = base_loss_val
    best_mg = None
    best_eg = None
    
    for epoch in range(1, 201):
        model.train()
        optimizer.zero_grad()
        
        pred_prob, pred_cp = model(t_X_train)
        loss = nn.MSELoss()(pred_prob, t_y_train)
        loss.backward()
        
        # Keep pawn value pinned close to 82/94 for scale stability
        with torch.no_grad():
            model.w_mg[0].clamp_(75.0, 95.0)
            model.w_eg[0].clamp_(85.0, 105.0)
            
        optimizer.step()
        scheduler.step()
        
        if epoch % 20 == 0 or epoch == 200:
            model.eval()
            with torch.no_grad():
                val_prob, val_cp = model(t_X_val)
                val_loss = nn.MSELoss()(val_prob, t_y_val).item()
                val_mae = torch.mean(torch.abs(val_cp - t_cp_val)).item()
            print(f"Epoch {epoch:3d} | Train MSE: {loss.item():.5f} | Val MSE: {val_loss:.5f} | Val MAE: {val_mae:.1f} cp")
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_mg = model.w_mg.detach().cpu().numpy().copy()
                best_eg = model.w_eg.detach().cpu().numpy().copy()

    if best_mg is None:
        best_mg = model.w_mg.detach().cpu().numpy().copy()
        best_eg = model.w_eg.detach().cpu().numpy().copy()
        
    print(f"\n--- OPTIMIZATION COMPLETE ---")
    print(f"Baseline Val MSE: {base_loss_val:.5f} -> Tuned Val MSE: {best_val_loss:.5f}")
    improvement = (base_loss_val - best_val_loss) / base_loss_val * 100
    print(f"Relative MSE Error Reduction: {improvement:.2f}%")
    
    names_mg = [
        "Pawn MG", "Knight MG", "Bishop MG", "Rook MG", "Queen MG",
        "Bishop Pair MG", "Rook Open File MG", "Rook Semi-Open MG",
        "Passed Pawn R2 MG", "Passed Pawn R3 MG", "Passed Pawn R4 MG", "Passed Pawn R5 MG", "Passed Pawn R6 MG",
        "Isolated Pawn MG", "Doubled Pawn MG",
        "Knight Mobility MG", "Bishop Mobility MG", "Rook Mobility MG",
        "King Danger Mult MG", "King Shield Mult MG"
    ]
    
    names_eg = [
        "Pawn EG", "Knight EG", "Bishop EG", "Rook EG", "Queen EG",
        "Bishop Pair EG", "Rook Open File EG", "Rook Semi-Open EG",
        "Passed Pawn R2 EG", "Passed Pawn R3 EG", "Passed Pawn R4 EG", "Passed Pawn R5 EG", "Passed Pawn R6 EG",
        "Isolated Pawn EG", "Doubled Pawn EG",
        "Knight Mobility EG", "Bishop Mobility EG", "Rook Mobility EG"
    ]
    
    print("\n--- TUNED MIDGAME WEIGHTS ---")
    for name, init, tuned in zip(names_mg, init_mg, best_mg):
        print(f"  {name:22s}: {init:6.1f} -> {tuned:6.1f} ({tuned - init:+5.1f})")
        
    print("\n--- TUNED ENDGAME WEIGHTS ---")
    for name, init, tuned in zip(names_eg, init_eg, best_eg):
        print(f"  {name:22s}: {init:6.1f} -> {tuned:6.1f} ({tuned - init:+5.1f})")

    # Generate C++ snippet for classical_eval.cpp
    print("\n--- GENERATED C++ CODE FOR classical_eval.cpp ---")
    print("// Midgame and Endgame piece values (Texel-tuned)")
    print(f"constexpr int MG_VALUE[7] = {{0, {int(round(best_mg[0]))}, {int(round(best_mg[1]))}, {int(round(best_mg[2]))}, {int(round(best_mg[3]))}, {int(round(best_mg[4]))}, 0}};")
    print(f"constexpr int EG_VALUE[7] = {{0, {int(round(best_eg[0]))}, {int(round(best_eg[1]))}, {int(round(best_eg[2]))}, {int(round(best_eg[3]))}, {int(round(best_eg[4]))}, 0}};")
    print(f"\n// Bishop pair: MG = {int(round(best_mg[5]))}, EG = {int(round(best_eg[5]))}")
    print(f"// Rook files: Open MG = {int(round(best_mg[6]))}, Semi MG = {int(round(best_mg[7]))}")
    print(f"// Passed pawns: MG = [0, 5, {int(round(best_mg[8]))}, {int(round(best_mg[9]))}, {int(round(best_mg[10]))}, {int(round(best_mg[11]))}, {int(round(best_mg[12]))}, 0]")
    print(f"// Passed pawns: EG = [0, 10, {int(round(best_eg[8]))}, {int(round(best_eg[9]))}, {int(round(best_eg[10]))}, {int(round(best_eg[11]))}, {int(round(best_eg[12]))}, 0]")
    print(f"// Isolated pawn: MG = {int(round(best_mg[13]))}, EG = {int(round(best_eg[13]))}")
    print(f"// Doubled pawn:  MG = {int(round(best_mg[14]))}, EG = {int(round(best_eg[14]))}")
    print(f"// Knight mobility: MG = {int(round(best_mg[15]))}, EG = {int(round(best_eg[15]))}")
    print(f"// Bishop mobility: MG = {int(round(best_mg[16]))}, EG = {int(round(best_eg[16]))}")
    print(f"// Rook mobility:   MG = {int(round(best_mg[17]))}, EG = {int(round(best_eg[17]))}")
    
    # Save tuned dictionary to file
    tuned_dict = {
        "best_mg": [float(x) for x in best_mg],
        "best_eg": [float(x) for x in best_eg],
        "base_loss_val": float(base_loss_val),
        "best_val_loss": float(best_val_loss),
        "improvement_pct": float(improvement)
    }
    import json
    with open(os.path.join(PROJECT_ROOT, "models", "texel_tuned_weights.json"), "w") as f:
        json.dump(tuned_dict, f, indent=2)
    print("\nTuned weights saved to models/texel_tuned_weights.json")

if __name__ == "__main__":
    run_texel_tuning()
