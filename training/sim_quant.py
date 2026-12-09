# Copyright (C) 2026 Amirhossein Haddadi
# SPDX-License-Identifier: GPL-3.0-only
import struct
import numpy as np
import chess

with open('models/mahix_nnue_v2.bin', 'rb') as f:
    magic = f.read(4)
    k, m = struct.unpack('II', f.read(8))
    bias = np.frombuffer(f.read(k*4), dtype=np.float32)
    weights = np.frombuffer(f.read(768*k*4), dtype=np.float32).reshape(768, k)
    d1_w = np.frombuffer(f.read(m*2*k*4), dtype=np.float32).reshape(m, 2*k)
    d1_b = np.frombuffer(f.read(m*4), dtype=np.float32)
    d2_w = np.frombuffer(f.read(m*4), dtype=np.float32)
    d2_b = struct.unpack('f', f.read(4))[0]

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def win_prob_to_cp(p):
    p = np.clip(p, 1e-5, 1.0 - 1e-5)
    return -400.0 * np.log10((1.0 - p) / p)

def eval_float(board):
    acc_w = bias.copy()
    acc_b = bias.copy()
    for sq in chess.SQUARES:
        p = board.piece_at(sq)
        if not p: continue
        pt_idx = p.piece_type - 1
        sq_b = sq ^ 56
        if p.color == chess.WHITE:
            w_feat = pt_idx * 64 + sq
            b_feat = (6 + pt_idx) * 64 + sq_b
        else:
            w_feat = (6 + pt_idx) * 64 + sq
            b_feat = pt_idx * 64 + sq_b
        acc_w += weights[w_feat]
        acc_b += weights[b_feat]
    
    stm_acc = acc_w if board.turn == chess.WHITE else acc_b
    opp_acc = acc_b if board.turn == chess.WHITE else acc_w
    h = np.concatenate([np.clip(stm_acc, 0, 1), np.clip(opp_acc, 0, 1)])
    z1 = np.clip(d1_w @ h + d1_b, 0, 1)
    out = d2_w @ z1 + d2_b
    return int(round(win_prob_to_cp(sigmoid(out))))

# Fixed point SIMD scheme:
# Accumulator scale: S1 = 512
# Clipped ReLU: h_u8 = clamp(acc >> 2, 0, 127)  (0 to 127 corresponds to 0.0 to 1.0, so factor 127)
# Dense 1 weights: scaled by S2 = 64 (fits in int8 since max|d1_w| ~ 0.53, 0.53 * 64 = 34 in [-128, 127])
# Then sum = sum(h_u8 * w_i8) + bias_i32
# Since h is scaled by 127 and w is scaled by 64, sum is scaled by 127 * 64 = 8128
# ReLU on sum: clamp(sum, 0, 8128)
# If we right shift sum >> 6 (or divide by 64): z1_u8 = clamp(sum / 64, 0, 127) in uint8!
# Dense 2: dot product with float d2_w / 127.0 + d2_b -> exactly reproduces float output!
# Even better: Dense 2 is only 32 weights, so evaluating Dense 2 in AVX float or int takes ~3 nanoseconds!

S1 = 508.0  # 508 / 4 = 127 exactly!
S2 = 64.0
quant_bias = np.round(bias * S1).astype(np.int16)
quant_weights = np.round(weights * S1).astype(np.int16)
quant_d1_w = np.round(d1_w * S2).astype(np.int8)
quant_d1_b = np.round(d1_b * (127.0 * S2)).astype(np.int32)

def eval_quant(board):
    acc_w = quant_bias.copy().astype(np.int32)
    acc_b = quant_bias.copy().astype(np.int32)
    for sq in chess.SQUARES:
        p = board.piece_at(sq)
        if not p: continue
        pt_idx = p.piece_type - 1
        sq_b = sq ^ 56
        if p.color == chess.WHITE:
            w_feat = pt_idx * 64 + sq
            b_feat = (6 + pt_idx) * 64 + sq_b
        else:
            w_feat = (6 + pt_idx) * 64 + sq
            b_feat = pt_idx * 64 + sq_b
        acc_w += quant_weights[w_feat]
        acc_b += quant_weights[b_feat]
    
    stm_acc = acc_w if board.turn == chess.WHITE else acc_b
    opp_acc = acc_b if board.turn == chess.WHITE else acc_w
    
    # Clipped ReLU: acc >> 2, clamp [0, 127]
    h_stm = np.clip(stm_acc >> 2, 0, 127).astype(np.uint8)
    h_opp = np.clip(opp_acc >> 2, 0, 127).astype(np.uint8)
    h = np.concatenate([h_stm, h_opp]).astype(np.int32)
    
    # Dense 1:
    sum_d1 = (quant_d1_w.astype(np.int32) @ h) + quant_d1_b
    # Clipped ReLU: clamp between 0 and 127 * 64 = 8128
    # Then map back to float z1 in [0, 1]
    z1 = np.clip(sum_d1, 0, 8128).astype(np.float32) / 8128.0
    out = d2_w @ z1 + d2_b
    return int(round(win_prob_to_cp(sigmoid(out))))

# Test on 50 positions from standard opening tree
boards = [chess.Board()]
import random
random.seed(42)
for _ in range(50):
    b = chess.Board()
    for _ in range(random.randint(10, 40)):
        moves = list(b.legal_moves)
        if not moves: break
        b.push(random.choice(moves))
    boards.append(b)

diffs = []
for i, b in enumerate(boards):
    ef = eval_float(b)
    eq = eval_quant(b)
    diffs.append(abs(ef - eq))
    if i < 5:
        print(f"Pos {i}: Float = {ef:+4d}, Quant = {eq:+4d}, Diff = {abs(ef - eq)} cp")

print(f"Max Diff: {max(diffs)} cp, Avg Diff: {np.mean(diffs):.2f} cp")
