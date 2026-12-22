#!/usr/bin/env python3
# Copyright (C) 2026 Amirhossein Haddadi
# SPDX-License-Identifier: GPL-3.0-only
"""
scripts/optimize_nnue_weights.py — Post-Hoc Evaluation, Bit-Exact SIMD/Cache Optimization,
and Elo-Maximizing Weight-Space Calibration for Mahix MN11 NNUE Weights (Zero Retraining).

All operations preserve the exact MN11 binary architecture (`k=512, m=32`, 6,411,436 bytes)
without any neural retraining or gradient-based weight fitting.

Subcommands:
  diagnose  — Deep diagnostic audit of an MN11 .bin file (tensor stats, quantization error,
              illegal feature residue, SIMD chunk sparsity, phase boundaries, Stockfish audit)
  pillar1   — Bit-exact cleanup + co-occurrence SIMD sparsity & L1D cache-locality permutation
  eval-ab   — Run A/B bench 11 & C++ parity comparison between two MN11 .bin files
  spsa      — OpenBench-style SPSA weight-space optimization of smooth head parameters
  rewrite   — Apply Pillar 1 cleanup/permutation and/or head transform to an MN11 .bin
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import random
import re
import struct
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CPP_LOGIT_TO_CP = 400.0 / math.log(10.0)  # 173.7177927613007
NUM_KING_BUCKETS = 4
BASE_FEATURES = 768
NUM_PHASE_BUCKETS = 8
K_PACK_CHUNK_PERM = [0, 1, 4, 5, 2, 3, 6, 7]

_PIECE_CHAR_MAP = {
    "P": (0, 6),
    "N": (1, 7),
    "B": (2, 8),
    "R": (3, 9),
    "Q": (4, 10),
    "K": (5, 11),
    "p": (6, 0),
    "n": (7, 1),
    "b": (8, 2),
    "r": (9, 3),
    "q": (10, 4),
    "k": (11, 5),
}

_LUT16 = np.array([bin(x).count("1") for x in range(65536)], dtype=np.int32)


def cpp_round(x: Any) -> Any:
    """C++ std::round (half away from zero), matching nnue.cpp rather than NumPy banker's rounding."""
    return np.copysign(np.floor(np.abs(x) + 0.5), x)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def _is_mn10(w: Dict[str, Any]) -> bool:
    return w.get("arch") == "MN10" or int(w.get("m", 32)) == 0


def load_mn11(path: str) -> Dict[str, Any]:
    """Load an MN11 or MN10 NNUE binary file into float32 numpy arrays."""
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic not in (b"MN11", b"MN10"):
            raise ValueError(f"Expected MN11 or MN10 magic in {path}, got {magic!r}")
        k, m = struct.unpack("<II", f.read(8))
        if magic == b"MN10":
            if k not in (256, 512, 768, 1024) or m != 0:
                raise ValueError(f"Unsupported MN10 dims k={k}, m={m}")
            fb = np.frombuffer(f.read(4 * k), dtype="<f4").copy()
            fw = np.frombuffer(f.read(4 * NUM_KING_BUCKETS * BASE_FEATURES * k), dtype="<f4").copy().reshape(
                NUM_KING_BUCKETS, BASE_FEATURES, k
            )
            psqt = np.frombuffer(f.read(4 * NUM_PHASE_BUCKETS * (2 * k)), dtype="<f4").copy().reshape(
                NUM_PHASE_BUCKETS, 2 * k
            )
            d2b = np.frombuffer(f.read(4 * NUM_PHASE_BUCKETS), dtype="<f4").copy()
            rem = f.read()
            if rem:
                raise ValueError(f"Unexpected trailing {len(rem)} bytes in {path}")
            return {
                "arch": "MN10",
                "k": int(k),
                "m": 0,
                "fb": fb,
                "fw": fw,
                "psqt": psqt,
                "d2b": d2b,
            }
        if k not in (256, 384, 512) or m != 32:
            raise ValueError(f"Unsupported MN11 dims k={k}, m={m}")
        fb = np.frombuffer(f.read(4 * k), dtype="<f4").copy()
        fw = np.frombuffer(f.read(4 * NUM_KING_BUCKETS * BASE_FEATURES * k), dtype="<f4").copy().reshape(
            NUM_KING_BUCKETS, BASE_FEATURES, k
        )
        d1w = np.frombuffer(f.read(4 * m * k), dtype="<f4").copy().reshape(m, k)
        d1b = np.frombuffer(f.read(4 * m), dtype="<f4").copy()
        d2w = np.frombuffer(f.read(4 * NUM_PHASE_BUCKETS * m), dtype="<f4").copy().reshape(NUM_PHASE_BUCKETS, m)
        d2b = np.frombuffer(f.read(4 * NUM_PHASE_BUCKETS), dtype="<f4").copy()
        h2w = np.frombuffer(f.read(4 * NUM_PHASE_BUCKETS * m * m), dtype="<f4").copy().reshape(
            NUM_PHASE_BUCKETS, m, m
        )
        h2b = np.frombuffer(f.read(4 * NUM_PHASE_BUCKETS * m), dtype="<f4").copy().reshape(NUM_PHASE_BUCKETS, m)
        d3w = np.frombuffer(f.read(4 * NUM_PHASE_BUCKETS * m), dtype="<f4").copy().reshape(NUM_PHASE_BUCKETS, m)
        psqt = np.frombuffer(f.read(4 * NUM_PHASE_BUCKETS * k), dtype="<f4").copy().reshape(NUM_PHASE_BUCKETS, k)
        rem = f.read()
        if rem:
            raise ValueError(f"Unexpected trailing {len(rem)} bytes in {path}")
    return {
        "arch": "MN11",
        "k": int(k),
        "m": int(m),
        "fb": fb,
        "fw": fw,
        "d1w": d1w,
        "d1b": d1b,
        "d2w": d2w,
        "d2b": d2b,
        "h2w": h2w,
        "h2b": h2b,
        "d3w": d3w,
        "psqt": psqt,
    }


def clone_mn11(w: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"arch": "MN10" if _is_mn10(w) else "MN11", "k": w["k"], "m": w["m"]}
    for key, val in w.items():
        if isinstance(val, np.ndarray):
            out[key] = val.copy()
    return out


def save_mn11(w: Dict[str, Any], path: str) -> None:
    """Write MN11 or MN10 weights atomically to disk with strict NaN/Inf and shape validation."""
    k, m = int(w["k"]), int(w["m"])
    if _is_mn10(w):
        expected_shapes = {
            "fb": (k,),
            "fw": (NUM_KING_BUCKETS, BASE_FEATURES, k),
            "psqt": (NUM_PHASE_BUCKETS, 2 * k),
            "d2b": (NUM_PHASE_BUCKETS,),
        }
        magic = b"MN10"
        order = ("fb", "fw", "psqt", "d2b")
        m_hdr = 0
    else:
        expected_shapes = {
            "fb": (k,),
            "fw": (NUM_KING_BUCKETS, BASE_FEATURES, k),
            "d1w": (m, k),
            "d1b": (m,),
            "d2w": (NUM_PHASE_BUCKETS, m),
            "d2b": (NUM_PHASE_BUCKETS,),
            "h2w": (NUM_PHASE_BUCKETS, m, m),
            "h2b": (NUM_PHASE_BUCKETS, m),
            "d3w": (NUM_PHASE_BUCKETS, m),
            "psqt": (NUM_PHASE_BUCKETS, k),
        }
        magic = b"MN11"
        order = ("fb", "fw", "d1w", "d1b", "d2w", "d2b", "h2w", "h2b", "d3w", "psqt")
        m_hdr = m

    for name, shp in expected_shapes.items():
        arr = w[name]
        if arr.shape != shp:
            raise ValueError(f"Tensor {name} has shape {arr.shape}, expected {shp}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Tensor {name} contains NaN or Inf")

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp_path = path + ".tmp"
    with open(tmp_path, "wb") as f:
        f.write(magic)
        f.write(struct.pack("<II", k, m_hdr))
        for name in order:
            f.write(np.ascontiguousarray(w[name], dtype="<f4").tobytes())
    os.replace(tmp_path, path)


def encode_fens_mn11(fens: Sequence[str]) -> Tuple[List[List[int]], List[List[int]], np.ndarray, np.ndarray, np.ndarray]:
    """Encode FEN strings into MN11 4-HM Home/Active feature indices, turns, phase buckets, and piece counts."""
    n = len(fens)
    w_feats: List[List[int]] = []
    b_feats: List[List[int]] = []
    turns = np.empty(n, dtype=np.int8)
    pbs = np.empty(n, dtype=np.int32)
    pcnt = np.empty(n, dtype=np.int32)

    for i, fen in enumerate(fens):
        parts = fen.split()
        placement = parts[0]
        turn_ch = parts[1]
        rank, file = 7, 0
        pcs: List[Tuple[int, int, int]] = []
        wk, bk = 4, 60
        for ch in placement:
            if ch == "/":
                rank -= 1
                file = 0
            elif "1" <= ch <= "8":
                file += ord(ch) - 48
            else:
                sq = (rank << 3) | file
                file += 1
                if ch == "K":
                    wk = sq
                elif ch == "k":
                    bk = sq
                wp, bp = _PIECE_CHAR_MAP[ch]
                pcs.append((wp, bp, sq))

        wo = 7 if (wk & 7) >= 4 else 0
        bo = 56 ^ (7 if (bk & 7) >= 4 else 0)
        wkc, bkc = wk ^ wo, bk ^ bo
        wkb = ((1 if (wkc >> 3) >= 2 else 0) << 1) | ((wkc & 7) >> 1)
        bkb = ((1 if (bkc >> 3) >= 2 else 0) << 1) | ((bkc & 7) >> 1)
        w_base = wkb * BASE_FEATURES
        b_base = bkb * BASE_FEATURES
        w_feats.append([w_base + (wp << 6) + (sq ^ wo) for wp, bp, sq in pcs])
        b_feats.append([b_base + (bp << 6) + (sq ^ bo) for wp, bp, sq in pcs])
        turns[i] = 1 if turn_ch == "w" else -1
        pcnt[i] = len(pcs)
        pbs[i] = min(7, max(0, (len(pcs) - 2) >> 2))

    return w_feats, b_feats, turns, pbs, pcnt


def compute_accumulators_quant(
    w: Dict[str, Any],
    w_feats: Sequence[Sequence[int]],
    b_feats: Sequence[Sequence[int]],
    turns: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact C++ quantized int32 accumulators, pairwise products ab_cat, and uint8 h_cat."""
    k = int(w["k"])
    kh = k // 2
    n = len(turns)
    fw_q = cpp_round(w["fw"].reshape(NUM_KING_BUCKETS * BASE_FEATURES, k) * 508.0).astype(np.int32)
    fb_q = cpp_round(w["fb"] * 508.0).astype(np.int32)

    acc_stm = np.empty((n, k), dtype=np.int32)
    acc_opp = np.empty((n, k), dtype=np.int32)
    for i in range(n):
        aw = fb_q + fw_q[w_feats[i]].sum(axis=0)
        ab = fb_q + fw_q[b_feats[i]].sum(axis=0)
        if turns[i] == 1:
            acc_stm[i] = aw
            acc_opp[i] = ab
        else:
            acc_stm[i] = ab
            acc_opp[i] = aw

    a_s = np.clip(acc_stm[:, :kh] >> 2, 0, 127)
    b_s = np.clip(acc_stm[:, kh:] >> 2, 0, 127)
    a_o = np.clip(acc_opp[:, :kh] >> 2, 0, 127)
    b_o = np.clip(acc_opp[:, kh:] >> 2, 0, 127)
    ab_cat = np.concatenate([a_s * b_s, a_o * b_o], axis=1)
    h_cat = ab_cat >> 7
    return acc_stm, acc_opp, ab_cat, h_cat


def eval_mn11_quant(
    w: Dict[str, Any],
    w_feats: Sequence[Sequence[int]],
    b_feats: Sequence[Sequence[int]],
    turns: np.ndarray,
    pbs: np.ndarray,
    return_details: bool = False,
) -> Tuple[np.ndarray, np.ndarray] | Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Exact C++ fixed-point MN11 or MN10 forward pass returning (cp_int, logits[, details])."""
    n = len(turns)
    if _is_mn10(w):
        k = int(w["k"])
        fw_q = cpp_round(w["fw"].reshape(NUM_KING_BUCKETS * BASE_FEATURES, k) * 508.0).astype(np.int32)
        fb_q = cpp_round(w["fb"] * 508.0).astype(np.int32)
        acc_stm = np.empty((n, k), dtype=np.int32)
        acc_opp = np.empty((n, k), dtype=np.int32)
        for i in range(n):
            aw = fb_q + fw_q[w_feats[i]].sum(axis=0)
            ab = fb_q + fw_q[b_feats[i]].sum(axis=0)
            if turns[i] == 1:
                acc_stm[i] = aw
                acc_opp[i] = ab
            else:
                acc_stm[i] = ab
                acc_opp[i] = aw
        v_s = np.clip(acc_stm >> 2, 0, 127)
        v_o = np.clip(acc_opp >> 2, 0, 127)
        sq_cat = np.concatenate([v_s * v_s, v_o * v_o], axis=1)
        psqt_q = np.clip(cpp_round(w["psqt"] * 1024.0), -2047, 2047).astype(np.int32)

        out = np.empty(n, dtype=np.float32)
        s_psqt = np.empty(n, dtype=np.float32)
        for pb in range(NUM_PHASE_BUCKETS):
            mask = pbs == pb
            if not mask.any():
                continue
            s_psqt[mask] = (sq_cat[mask].astype(np.int64) @ psqt_q[pb].astype(np.int64)) / (127.0 * 127.0 * 1024.0)
            out[mask] = s_psqt[mask] + w["d2b"][pb]

        cp = np.clip(out * CPP_LOGIT_TO_CP, -2000.0, 2000.0)
        cp_int = cpp_round(cp).astype(np.int32)
        if return_details:
            return cp_int, out, {
                "acc_stm": acc_stm,
                "acc_opp": acc_opp,
                "sq_cat": sq_cat,
                "s_psqt": s_psqt,
            }
        return cp_int, out

    acc_stm, acc_opp, ab_cat, h_cat = compute_accumulators_quant(w, w_feats, b_feats, turns)
    d1w_q = np.clip(cpp_round(w["d1w"] * 64.0), -128, 127).astype(np.int32)
    d1b_q = cpp_round(w["d1b"] * 8128.0).astype(np.int32)
    psqt_q = np.clip(cpp_round(w["psqt"] * 8192.0), -32767, 32767).astype(np.int32)

    d1_raw = h_cat @ d1w_q.T + d1b_q
    z1 = (np.clip(d1_raw, 0, 8128).astype(np.float32) / 8128.0) ** 2

    out = np.empty(n, dtype=np.float32)
    s_psqt = np.empty(n, dtype=np.float32)
    s_d2 = np.empty(n, dtype=np.float32)
    s_d3 = np.empty(n, dtype=np.float32)
    h2_raw_all = np.empty((n, int(w["m"])), dtype=np.float32)

    for pb in range(NUM_PHASE_BUCKETS):
        m = pbs == pb
        if not m.any():
            continue
        h2_raw = z1[m] @ w["h2w"][pb].T + w["h2b"][pb]
        h2_raw_all[m] = h2_raw
        z2 = np.clip(h2_raw, 0.0, 1.0) ** 2
        s_psqt[m] = (ab_cat[m].astype(np.int64) @ psqt_q[pb].astype(np.int64)) / (127.0 * 127.0 * 8192.0)
        s_d2[m] = z1[m] @ w["d2w"][pb]
        s_d3[m] = z2 @ w["d3w"][pb]
        out[m] = s_psqt[m] + s_d2[m] + s_d3[m] + w["d2b"][pb]

    cp = np.clip(out * CPP_LOGIT_TO_CP, -2000.0, 2000.0)
    cp_int = cpp_round(cp).astype(np.int32)

    if return_details:
        details = {
            "acc_stm": acc_stm,
            "acc_opp": acc_opp,
            "ab_cat": ab_cat,
            "h_cat": h_cat,
            "d1_raw": d1_raw,
            "z1": z1,
            "h2_raw": h2_raw_all,
            "s_psqt": s_psqt,
            "s_d2": s_d2,
            "s_d3": s_d3,
        }
        return cp_int, out, details
    return cp_int, out


def check_psqt_overflow_safety(w: Dict[str, Any], limit: int = 1_800_000_000) -> Tuple[bool, int]:
    """
    Verify worst-case int32 sum across every AVX2 PSQT lane cannot overflow INT32_MAX (2.147e9).
    """
    k = int(w["k"])
    if _is_mn10(w):
        # In evaluate_wide_screlu_impl<K>, four independent accumulators (acc0/acc1 for STM,
        # acc2/acc3 for OPP) are converted to float32 before summing.
        psqt_q = np.clip(cpp_round(w["psqt"] * 1024.0), -2047, 2047).astype(np.int64)
        worst_abs = 0
        for pb in range(NUM_PHASE_BUCKETS):
            row = psqt_q[pb]
            for base in (0, k):
                for l in range(8):
                    idx0: List[int] = []
                    idx1: List[int] = []
                    for i in range(0, k, 32):
                        idx0.extend([base + i + 2 * l, base + i + 2 * l + 1])
                        idx1.extend([base + i + 16 + 2 * l, base + i + 16 + 2 * l + 1])
                    for idx_set in (idx0, idx1):
                        vals = row[idx_set]
                        pos_bound = int(16129 * vals[vals > 0].sum())
                        neg_bound = int(16129 * (-vals[vals < 0]).sum())
                        worst_abs = max(worst_abs, pos_bound, neg_bound)
        return worst_abs < limit, worst_abs

    kh = k // 2
    psqt_q = np.clip(cpp_round(w["psqt"] * 8192.0), -32767, 32767).astype(np.int64)
    worst_abs = 0
    for pb in range(NUM_PHASE_BUCKETS):
        row = psqt_q[pb]
        for l in range(8):
            idx0 = []
            idx1 = []
            for base in (0, kh):
                for i in range(0, kh, 32):
                    idx0.extend([base + i + 2 * l, base + i + 2 * l + 1])
                    idx1.extend([base + i + 16 + 2 * l, base + i + 16 + 2 * l + 1])
            for idx_set in (idx0, idx1, idx0 + idx1):
                vals = row[idx_set]
                pos_bound = int(16129 * vals[vals > 0].sum())
                neg_bound = int(16129 * (-vals[vals < 0]).sum())
                worst_abs = max(worst_abs, pos_bound, neg_bound)
    return worst_abs < limit, worst_abs


def clean_weights_exact(w: Dict[str, Any]) -> Dict[str, Any]:
    """
    Bit-exact latent weight hygiene:
      1. Zero impossible pawn features (Rank 1 & 8: sq 0..7, 56..63 for pt=0 and pt=6) in all 4 king buckets.
      2. Zero impossible own-king canonical squares (pt=5) per king bucket kb in 0..3.
      3. MN11: Clamp d1w float values to [-2.0, 127.0/64.0].
         MN10: Clamp psqt float values to [-2047.0/1024.0, 2047.0/1024.0].
    """
    out = clone_mn11(w)
    illegal_pawn = (
        list(range(0, 8))
        + list(range(56, 64))
        + list(range(6 * 64 + 0, 6 * 64 + 8))
        + list(range(6 * 64 + 56, 6 * 64 + 64))
    )
    out["fw"][:, illegal_pawn, :] = 0.0

    for kb in range(NUM_KING_BUCKETS):
        invalid_king_feats: List[int] = []
        for sq in range(64):
            r, fl = sq >> 3, sq & 7
            valid = fl < 4 and ((((1 if r >= 2 else 0) << 1) | (fl >> 1)) == kb)
            if not valid:
                invalid_king_feats.append(5 * 64 + sq)
        out["fw"][kb, invalid_king_feats, :] = 0.0

    if _is_mn10(out):
        max_psqt_f = 2047.0 / 1024.0
        out["psqt"] = np.clip(out["psqt"], -max_psqt_f, max_psqt_f).astype(np.float32)
    else:
        out["d1w"] = np.clip(out["d1w"], -2.0, 127.0 / 64.0).astype(np.float32)
    return out


def _popcnt_u64_rows(u64_mat: np.ndarray) -> np.ndarray:
    return _LUT16[u64_mat.view(np.uint16)].sum(axis=-1)


def compute_chunk_nnz_stats(w: Dict[str, Any], h_cat: np.ndarray) -> Dict[str, float]:
    n = h_cat.shape[0]
    k = int(w["k"])
    n_chunks = k // 4
    active_chunks = (h_cat.reshape(n, n_chunks, 4) > 0).any(axis=2)
    per_pos = active_chunks.sum(axis=1)
    return {
        "nnz_mean": float(per_pos.mean()),
        "nnz_p50": float(np.median(per_pos)),
        "nnz_p90": float(np.percentile(per_pos, 90)),
        "nnz_frac": float(per_pos.mean() / n_chunks),
        "n_chunks": int(n_chunks),
    }


def optimize_permutation_exact(
    w: Dict[str, Any],
    fens: Sequence[str],
    n_restarts: int = 4,
    sa_steps: int = 25000,
    seed: int = 42,
    verbose: bool = True,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Bit-exact Pillar-1 SIMD sparsity & cache-locality permutation optimizer:
      1. Packs the kh pairwise units into 4-neuron groups minimizing E[active_4byte_chunks]
         via multi-start greedy co-occurrence clustering + 2-opt refinement + simulated annealing.
      2. Orders the 4-neuron groups from hottest to coldest and maps rank `r` to logical chunk
         `c = (r & ~7) | K_PACK_CHUNK_PERM[r & 7]` so `s_dense1_sparse` physical cache lines are
         ordered hottest-to-coldest after AVX2 packus permutation.
      3. Sorts dense1 (32 neurons) by descending P(d1 > 0) and h2[pb] (32 neurons) by descending P(h2 > 0).
      4. Asserts exact 0 cp eval invariance against `w` across 2,000 FENs.
    """
    t0 = time.perf_counter()
    if not fens:
        raise ValueError("optimize_permutation_exact requires at least 1 FEN")
    k = int(w["k"])
    kh = k // 2
    m = int(w["m"])
    n_groups = kh // 4

    w_feats, b_feats, turns, pbs, _ = encode_fens_mn11(fens)
    _, _, _, h_cat = compute_accumulators_quant(w, w_feats, b_feats, turns)
    orig_stats = compute_chunk_nnz_stats(w, h_cat)

    # Stack stm and opp pairwise activations: shape (2*N, kh)
    H = np.vstack([h_cat[:, :kh] > 0, h_cat[:, kh:] > 0])
    freqs = H.mean(axis=0)
    pad = (-H.shape[0]) % 64
    if pad:
        H = np.vstack([H, np.zeros((pad, kh), dtype=H.dtype)])
    m_bits = H.shape[0]
    H_pack = np.ascontiguousarray(np.packbits(H.T, axis=1, bitorder="little")).view(np.uint64)

    def _group_cost(grp: Sequence[int]) -> int:
        u = H_pack[grp[0]] | H_pack[grp[1]] | H_pack[grp[2]] | H_pack[grp[3]]
        return int(_popcnt_u64_rows(u))

    rng = random.Random(seed)
    best_groups: Optional[List[List[int]]] = None
    best_total_bits = 1 << 60

    for restart in range(max(1, n_restarts)):
        rem = set(range(kh))
        groups: List[List[int]] = []
        # Restart 0: deterministic least-freq seed; subsequent restarts add jitter for diverse basins
        while rem:
            if restart == 0:
                seed_i = min(rem, key=lambda idx: freqs[idx])
            else:
                sorted_rem = sorted(rem, key=lambda idx: freqs[idx])
                pick_pool = sorted_rem[: min(6, len(sorted_rem))]
                seed_i = rng.choice(pick_pool)
            rem.remove(seed_i)
            grp = [seed_i]
            cur_or = H_pack[seed_i].copy()
            for _ in range(3):
                rem_list = list(rem)
                cand_or = np.bitwise_or(cur_or[None, :], H_pack[rem_list])
                costs = _popcnt_u64_rows(cand_or)
                if restart == 0:
                    best_idx = int(np.argmin(costs))
                else:
                    min_c = int(costs.min())
                    near = np.flatnonzero(costs <= min_c + max(1, int(0.002 * m_bits)))
                    best_idx = int(rng.choice(near.tolist()))
                chosen = rem_list[best_idx]
                grp.append(chosen)
                cur_or = cand_or[best_idx]
                rem.remove(chosen)
            groups.append(grp)

        # Exhaustive 2-opt pairwise swap refinement
        grp_costs = [_group_cost(g) for g in groups]
        for _ in range(8):
            swaps = 0
            for g1 in range(n_groups):
                for p1 in range(4):
                    a = groups[g1][p1]
                    o1 = np.zeros_like(H_pack[0])
                    for u in range(4):
                        if u != p1:
                            o1 |= H_pack[groups[g1][u]]
                    for g2 in range(g1 + 1, n_groups):
                        for p2 in range(4):
                            b = groups[g2][p2]
                            o2 = np.zeros_like(H_pack[0])
                            for u in range(4):
                                if u != p2:
                                    o2 |= H_pack[groups[g2][u]]
                            nc1 = int(_popcnt_u64_rows(o1 | H_pack[b]))
                            nc2 = int(_popcnt_u64_rows(o2 | H_pack[a]))
                            if nc1 + nc2 < grp_costs[g1] + grp_costs[g2]:
                                groups[g1][p1], groups[g2][p2] = b, a
                                grp_costs[g1], grp_costs[g2] = nc1, nc2
                                a = b
                                swaps += 1
            if swaps == 0:
                break

        tot = sum(grp_costs)
        if tot < best_total_bits:
            best_total_bits = tot
            best_groups = [list(g) for g in groups]

    assert best_groups is not None
    groups = [list(g) for g in best_groups]
    grp_costs = [_group_cost(g) for g in groups]

    # Simulated annealing with 2-swaps and 3-cycles to escape 2-opt local minima
    cur_tot = sum(grp_costs)
    best_tot = cur_tot
    best_groups = [list(g) for g in groups]
    temp0 = max(1.0, 0.002 * m_bits)
    for step in range(sa_steps):
        frac = step / max(1, sa_steps - 1)
        temp = temp0 * ((0.01) ** frac)
        if rng.random() < 0.75:
            # 2-swap
            g1, g2 = rng.sample(range(n_groups), 2)
            p1, p2 = rng.randrange(4), rng.randrange(4)
            a, b = groups[g1][p1], groups[g2][p2]
            o1 = np.zeros_like(H_pack[0])
            o2 = np.zeros_like(H_pack[0])
            for u in range(4):
                if u != p1:
                    o1 |= H_pack[groups[g1][u]]
                if u != p2:
                    o2 |= H_pack[groups[g2][u]]
            nc1 = int(_popcnt_u64_rows(o1 | H_pack[b]))
            nc2 = int(_popcnt_u64_rows(o2 | H_pack[a]))
            delta = (nc1 + nc2) - (grp_costs[g1] + grp_costs[g2])
            if delta <= 0 or rng.random() < math.exp(-delta / max(1e-6, temp)):
                groups[g1][p1], groups[g2][p2] = b, a
                grp_costs[g1], grp_costs[g2] = nc1, nc2
                cur_tot += delta
                if cur_tot < best_tot:
                    best_tot = cur_tot
                    best_groups = [list(g) for g in groups]
        else:
            # 3-cycle across 3 distinct groups
            g1, g2, g3 = rng.sample(range(n_groups), 3)
            p1, p2, p3 = rng.randrange(4), rng.randrange(4), rng.randrange(4)
            a, b, c_n = groups[g1][p1], groups[g2][p2], groups[g3][p3]
            o1 = np.zeros_like(H_pack[0])
            o2 = np.zeros_like(H_pack[0])
            o3 = np.zeros_like(H_pack[0])
            for u in range(4):
                if u != p1:
                    o1 |= H_pack[groups[g1][u]]
                if u != p2:
                    o2 |= H_pack[groups[g2][u]]
                if u != p3:
                    o3 |= H_pack[groups[g3][u]]
            nc1 = int(_popcnt_u64_rows(o1 | H_pack[c_n]))
            nc2 = int(_popcnt_u64_rows(o2 | H_pack[a]))
            nc3 = int(_popcnt_u64_rows(o3 | H_pack[b]))
            delta = (nc1 + nc2 + nc3) - (grp_costs[g1] + grp_costs[g2] + grp_costs[g3])
            if delta <= 0 or rng.random() < math.exp(-delta / max(1e-6, temp)):
                groups[g1][p1], groups[g2][p2], groups[g3][p3] = c_n, a, b
                grp_costs[g1], grp_costs[g2], grp_costs[g3] = nc1, nc2, nc3
                cur_tot += delta
                if cur_tot < best_tot:
                    best_tot = cur_tot
                    best_groups = [list(g) for g in groups]

    # Sort groups by descending chunk activation count and assign via K_PACK_CHUNK_PERM
    group_with_costs = sorted(
        [( _group_cost(g), sorted(g, key=lambda idx: -freqs[idx]) ) for g in best_groups],
        key=lambda x: -x[0],
    )
    logical_chunks: List[Optional[List[int]]] = [None] * n_groups
    for rank, (_, grp) in enumerate(group_with_costs):
        c_slot = (rank & ~7) | K_PACK_CHUNK_PERM[rank & 7]
        logical_chunks[c_slot] = grp

    perm_kh = np.array([idx for grp in logical_chunks for idx in grp], dtype=np.int64)
    assert len(perm_kh) == kh and len(set(perm_kh.tolist())) == kh

    # Build full k-length permutation for [a (0..kh-1), b (kh..k-1)] and [stm (0..kh-1), opp (kh..k-1)]
    perm_k_ft = np.concatenate([perm_kh, perm_kh + kh])
    perm_k_pair = np.concatenate([perm_kh, perm_kh + kh])

    out = clone_mn11(w)
    out["fb"] = w["fb"][perm_k_ft]
    out["fw"] = w["fw"][:, :, perm_k_ft]
    out["d1w"] = w["d1w"][:, perm_k_pair]
    out["psqt"] = w["psqt"][:, perm_k_pair]

    # Verify PSQT int32 lane overflow safety after permutation!
    safe_psqt, worst_psqt = check_psqt_overflow_safety(out)
    if not safe_psqt:
        raise RuntimeError(f"PSQT lane overflow risk after permutation: worst_abs={worst_psqt}")

    # Sort dense1 32 neurons by descending P(d1_raw > 0) for sequential branch/cache locality
    d1w_q = np.clip(cpp_round(out["d1w"] * 64.0), -128, 127).astype(np.int32)
    d1b_q = cpp_round(out["d1b"] * 8128.0).astype(np.int32)
    h_perm = np.concatenate([h_cat[:, perm_kh], h_cat[:, kh + perm_kh]], axis=1)
    d1_raw = h_perm @ d1w_q.T + d1b_q
    d1_act_rate = (d1_raw > 0).mean(axis=0)
    perm_d1 = np.argsort(-d1_act_rate)

    out["d1w"] = out["d1w"][perm_d1, :]
    out["d1b"] = out["d1b"][perm_d1]
    out["d2w"] = out["d2w"][:, perm_d1]
    out["h2w"] = out["h2w"][:, :, perm_d1]

    # Sort h2 32 neurons per phase bucket by descending P(h2_raw > 0)
    z1 = (np.clip(d1_raw[:, perm_d1], 0, 8128).astype(np.float32) / 8128.0) ** 2
    for pb in range(NUM_PHASE_BUCKETS):
        pmask = pbs == pb
        if pmask.sum() >= 32:
            h2_raw = z1[pmask] @ out["h2w"][pb].T + out["h2b"][pb]
            h2_rate = (h2_raw > 0).mean(axis=0)
            perm_h2 = np.argsort(-h2_rate)
            out["h2w"][pb] = out["h2w"][pb][perm_h2, :]
            out["h2b"][pb] = out["h2b"][pb][perm_h2]
            out["d3w"][pb] = out["d3w"][pb][perm_h2]

    # Hard check: 0 cp invariance across 2,000 positions
    check_n = min(2000, len(fens))
    cp_old, _ = eval_mn11_quant(w, w_feats[:check_n], b_feats[:check_n], turns[:check_n], pbs[:check_n])
    cp_new, _, det_new = eval_mn11_quant(
        out, w_feats[:check_n], b_feats[:check_n], turns[:check_n], pbs[:check_n], return_details=True
    )
    max_diff = int(np.abs(cp_old - cp_new).max())
    if max_diff != 0:
        raise AssertionError(f"Pillar 1 permutation broke 0 cp invariance! max_diff={max_diff} cp")

    # Full corpus nnz check
    _, _, _, h_cat_new = compute_accumulators_quant(out, w_feats, b_feats, turns)
    new_stats = compute_chunk_nnz_stats(out, h_cat_new)
    elapsed = time.perf_counter() - t0
    info = {
        "orig_nnz": orig_stats["nnz_mean"],
        "new_nnz": new_stats["nnz_mean"],
        "nnz_reduction_pct": (1.0 - new_stats["nnz_mean"] / orig_stats["nnz_mean"]) * 100.0,
        "max_cp_diff": max_diff,
        "worst_psqt_lane_bound": worst_psqt,
        "elapsed_s": elapsed,
    }
    if verbose:
        print(
            f"[Pillar 1] nnz: {orig_stats['nnz_mean']:.3f} -> {new_stats['nnz_mean']:.3f} / {new_stats['n_chunks']} "
            f"(-{info['nnz_reduction_pct']:.2f}%) | max_cp_diff={max_diff} | psqt_bound={worst_psqt:,} ({elapsed:.1f}s)",
            flush=True,
        )
    return out, info


def apply_head_transform(w: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
    """
    Apply smooth, low-dimensional post-hoc output-head calibration to (psqt, d2w, d3w, d2b)
    without touching the feature transformer or dense1/h2 representations.

    Supported keys in `params`:
      - phase_scales: list of 8 floats (overrides s_base/s_lin/s_quad)
      - s_base: float (default 1.0)
      - s_lin: float (default 0.0; S[pb] *= exp(s_lin * (pb - 3.5)/3.5))
      - s_quad: float (default 0.0; S[pb] *= exp(s_quad * (((pb - 3.5)/3.5)^2 - 0.5)))
      - psqt_mult: float or list of 8 floats (default 1.0)
      - psqt_mult_eg, psqt_mult_op: floats interpolated across pb=0..7
      - d2_mult: float or list of 8 floats (default 1.0)
      - d3_mult: float or list of 8 floats (default 1.0)
      - d2_vs_d3_eg, d2_vs_d3_op: floats (d2 *= exp(+v), d3 *= exp(-v))
      - tempo_cp: float or list of 8 floats (additive tempo in cp; or tempo_base_cp + tempo_lin_cp)
      - smooth_d2b: float in [0, 1] (blend d2b toward linear regression across pb=0..7)
      - smooth_psqt_adj: float in [0, 0.25] (neighbor blending on psqt across pb=1..7; pb=0 untouched)
      - stm_opp_tilt: float or list of 8 floats (psqt_stm *= (1 + t), psqt_opp *= (1 - t))
      - stm_opp_eg, stm_opp_op: floats interpolated across pb=0..7
      - fb_shift_int: int (adds fb_shift_int / 508.0 to fb — shifts accumulator bias)
    """
    out = clone_mn11(w)
    is_mn10 = _is_mn10(out)
    split = int(out["k"]) if is_mn10 else (int(out["k"]) // 2)

    if "fb_shift_int" in params and int(params["fb_shift_int"]) != 0:
        out["fb"] = (out["fb"] + float(params["fb_shift_int"]) / 508.0).astype(np.float32)

    if params.get("smooth_d2b", 0.0) > 0.0:
        alpha = float(params["smooth_d2b"])
        xs = np.arange(NUM_PHASE_BUCKETS, dtype=np.float64)
        coef = np.polyfit(xs, out["d2b"].astype(np.float64), 1)
        trend = np.polyval(coef, xs)
        out["d2b"] = ((1.0 - alpha) * out["d2b"] + alpha * trend).astype(np.float32)

    if params.get("smooth_psqt_adj", 0.0) > 0.0:
        b = float(params["smooth_psqt_adj"])
        p_orig = out["psqt"].copy()
        for pb in range(1, NUM_PHASE_BUCKETS):
            if pb == 1:
                out["psqt"][pb] = (1.0 - b) * p_orig[pb] + b * p_orig[pb + 1]
            elif pb == NUM_PHASE_BUCKETS - 1:
                out["psqt"][pb] = (1.0 - b) * p_orig[pb] + b * p_orig[pb - 1]
            else:
                out["psqt"][pb] = (1.0 - 2.0 * b) * p_orig[pb] + b * (p_orig[pb - 1] + p_orig[pb + 1])

    # Phase scales
    if "phase_scales" in params:
        scales = np.asarray(params["phase_scales"], dtype=np.float64)
    else:
        s_base = float(params.get("s_base", 1.0))
        s_lin = float(params.get("s_lin", 0.0))
        s_quad = float(params.get("s_quad", 0.0))
        u = np.array([(pb - 3.5) / 3.5 for pb in range(NUM_PHASE_BUCKETS)], dtype=np.float64)
        scales = s_base * np.exp(s_lin * u + s_quad * (u ** 2 - 0.5))

    # Sub-head multipliers
    def _resolve_per_phase(key: str, default: float = 1.0) -> np.ndarray:
        val = params.get(key, default)
        if isinstance(val, (list, tuple, np.ndarray)):
            return np.asarray(val, dtype=np.float64)
        return np.full(NUM_PHASE_BUCKETS, float(val), dtype=np.float64)

    psqt_m = _resolve_per_phase("psqt_mult", 1.0)
    d2_m = _resolve_per_phase("d2_mult", 1.0)
    d3_m = _resolve_per_phase("d3_mult", 1.0)

    if "psqt_mult_eg" in params or "psqt_mult_op" in params:
        eg = float(params.get("psqt_mult_eg", 1.0))
        op = float(params.get("psqt_mult_op", 1.0))
        t = np.linspace(0.0, 1.0, NUM_PHASE_BUCKETS)
        psqt_m = psqt_m * ((1.0 - t) * eg + t * op)

    if "d2_vs_d3_eg" in params or "d2_vs_d3_op" in params:
        eg = float(params.get("d2_vs_d3_eg", 0.0))
        op = float(params.get("d2_vs_d3_op", 0.0))
        t = np.linspace(0.0, 1.0, NUM_PHASE_BUCKETS)
        v = (1.0 - t) * eg + t * op
        d2_m = d2_m * np.exp(v)
        d3_m = d3_m * np.exp(-v)

    # STM/OPP PSQT tilt
    if "stm_opp_tilt" in params:
        tilt = _resolve_per_phase("stm_opp_tilt", 0.0)
    elif "stm_opp_eg" in params or "stm_opp_op" in params:
        eg = float(params.get("stm_opp_eg", 0.0))
        op = float(params.get("stm_opp_op", 0.0))
        t = np.linspace(0.0, 1.0, NUM_PHASE_BUCKETS)
        tilt = (1.0 - t) * eg + t * op
    else:
        tilt = np.zeros(NUM_PHASE_BUCKETS, dtype=np.float64)

    # Tempo shift in cp
    if "tempo_cp" in params:
        tempo_cp = _resolve_per_phase("tempo_cp", 0.0)
    else:
        t_base = float(params.get("tempo_base_cp", 0.0))
        t_lin = float(params.get("tempo_lin_cp", 0.0))
        u = np.array([(pb - 3.5) / 3.5 for pb in range(NUM_PHASE_BUCKETS)], dtype=np.float64)
        tempo_cp = t_base + t_lin * u

    for pb in range(NUM_PHASE_BUCKETS):
        sc = float(scales[pb])
        out["psqt"][pb, :split] *= sc * float(psqt_m[pb]) * (1.0 + float(tilt[pb]))
        out["psqt"][pb, split:] *= sc * float(psqt_m[pb]) * (1.0 - float(tilt[pb]))
        if not is_mn10:
            out["d2w"][pb] *= sc * float(d2_m[pb])
            out["d3w"][pb] *= sc * float(d3_m[pb])
        if params.get("scale_d2b_with_phase", False):
            out["d2b"][pb] *= sc
        out["d2b"][pb] += float(tempo_cp[pb]) / CPP_LOGIT_TO_CP

    # Clamp psqt to valid int16 range after scaling and verify no lane overflow
    max_psqt_f = (2047.0 / 1024.0) if is_mn10 else (32767.0 / 8192.0)
    out["psqt"] = np.clip(out["psqt"], -max_psqt_f, max_psqt_f).astype(np.float32)
    safe, worst = check_psqt_overflow_safety(out)
    if not safe:
        raise ValueError(f"apply_head_transform exceeded int32 PSQT lane safety bound: {worst}")
    return out


def compensate_d1_quantization(w: Dict[str, Any], fens: Sequence[str], max_step_int: int = 1) -> Dict[str, Any]:
    """
    Label-free post-training quantization compensation (GPTQ-style coordinate rounding + bias absorption)
    on (d1w, d1b), minimizing active-region quantization error vs clamped float32 d1 output.
    """
    out = clone_mn11(w)
    k = int(w["k"])
    kh = k // 2
    m = int(w["m"])
    w_feats, b_feats, turns, _, _ = encode_fens_mn11(fens)

    fw_flat = w["fw"].reshape(NUM_KING_BUCKETS * BASE_FEATURES, k)
    fw_q = cpp_round(fw_flat * 508.0).astype(np.int32)
    fb_q = cpp_round(w["fb"] * 508.0).astype(np.int32)
    d1w_c = np.clip(w["d1w"], -2.0, 127.0 / 64.0)
    d1w_q = np.clip(cpp_round(w["d1w"] * 64.0), -128, 127).astype(np.int32)
    d1b_q = cpp_round(w["d1b"] * 8128.0).astype(np.int32)

    n = len(fens)
    h_f = np.empty((n, k), dtype=np.float32)
    h_q = np.empty((n, k), dtype=np.float32)
    for i in range(n):
        aw_f = w["fb"] + fw_flat[w_feats[i]].sum(axis=0)
        ab_f = w["fb"] + fw_flat[b_feats[i]].sum(axis=0)
        aw_q = fb_q + fw_q[w_feats[i]].sum(axis=0)
        ab_q = fb_q + fw_q[b_feats[i]].sum(axis=0)
        sf, of = (aw_f, ab_f) if turns[i] == 1 else (ab_f, aw_f)
        sq, oq = (aw_q, ab_q) if turns[i] == 1 else (ab_q, aw_q)
        h_f[i, :kh] = np.clip(sf[:kh], 0.0, 1.0) * np.clip(sf[kh:], 0.0, 1.0)
        h_f[i, kh:] = np.clip(of[:kh], 0.0, 1.0) * np.clip(of[kh:], 0.0, 1.0)
        ab_s = np.clip(sq[:kh] >> 2, 0, 127) * np.clip(sq[kh:] >> 2, 0, 127)
        ab_o = np.clip(oq[:kh] >> 2, 0, 127) * np.clip(oq[kh:] >> 2, 0, 127)
        h_q[i, :kh] = (ab_s >> 7) / 127.0
        h_q[i, kh:] = (ab_o >> 7) / 127.0

    d1_target = h_f @ d1w_c.T + w["d1b"]
    d1w_opt = d1w_q.astype(np.float64) / 64.0
    d1b_opt = d1b_q.astype(np.float64) / 8128.0
    step = 1.0 / 64.0

    for j in range(m):
        y_cal = d1_target[:, j]
        act = (y_cal > -0.05) & (y_cal < 1.05)
        if act.sum() < 32:
            continue
        x = h_q[act].astype(np.float64)
        y = y_cal[act].astype(np.float64)
        r = y - (x @ d1w_opt[j] + d1b_opt[j])
        db = float(r.mean())
        d1b_opt[j] += db
        r -= db
        x_norm2 = (x ** 2).sum(axis=0) + 1e-12
        orig_int = d1w_q[j]
        for _ in range(2):
            for col in range(k):
                cur_int = int(round(d1w_opt[j, col] * 64.0))
                g = float(x[:, col] @ r)
                best_d = 0
                best_gain = 0.0
                for d_int in (-1, 1):
                    nxt = cur_int + d_int
                    if nxt < -128 or nxt > 127 or abs(nxt - orig_int[col]) > max_step_int:
                        continue
                    delta = d_int * step
                    gain = 2.0 * delta * g - (delta ** 2) * x_norm2[col]
                    if gain > best_gain:
                        best_gain = gain
                        best_d = d_int
                if best_d != 0:
                    delta = best_d * step
                    d1w_opt[j, col] += delta
                    r -= delta * x[:, col]
            db2 = float(r.mean())
            d1b_opt[j] += db2
            r -= db2

    out["d1w"] = np.clip(cpp_round(d1w_opt * 64.0) / 64.0, -2.0, 127.0 / 64.0).astype(np.float32)
    out["d1b"] = (cpp_round(d1b_opt * 8128.0) / 8128.0).astype(np.float32)
    return out


def load_unlabeled_corpus(
    jsonl_paths: Sequence[str],
    uho_path: Optional[str] = None,
    max_jsonl: int = 45000,
    max_uho: int = 5000,
) -> List[str]:
    """Collect a diverse unlabeled FEN corpus from gen12 JSONLs and UHO.epd."""
    fens: List[str] = []
    per_file = max(1, max_jsonl // max(1, len(jsonl_paths)))
    for jp in jsonl_paths:
        if not os.path.exists(jp):
            continue
        cnt = 0
        with open(jp, "r", encoding="utf-8", errors="replace") as f:
            for i, line in enumerate(f):
                if i % 19 != 0:
                    continue
                try:
                    rec = json.loads(line)
                    fen = rec.get("fen")
                    if fen:
                        fens.append(fen)
                        cnt += 1
                        if cnt >= per_file:
                            break
                except json.JSONDecodeError:
                    continue

    if uho_path and os.path.exists(uho_path) and max_uho > 0:
        cnt = 0
        with open(uho_path, "r", encoding="utf-8", errors="replace") as f:
            for i, line in enumerate(f):
                if i % 73 != 0:
                    continue
                s = line.strip()
                if not s:
                    continue
                toks = s.split()
                if len(toks) >= 4:
                    fen = " ".join(toks[:4]) + " 0 1"
                    fens.append(fen)
                    cnt += 1
                    if cnt >= max_uho:
                        break
    return fens


def verify_cpp_dll_parity(bin_path: str, dll_path: str, fens: Sequence[str], w: Dict[str, Any]) -> Tuple[int, int]:
    """Verify exact C++ DLL evaluation matches Python eval_mn11_quant to 0 cp."""
    lib = ctypes.CDLL(dll_path)
    lib.mahix_create_engine.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.mahix_create_engine.restype = ctypes.c_void_p
    lib.mahix_destroy_engine.argtypes = [ctypes.c_void_p]
    lib.mahix_load_nnue.argtypes = [ctypes.c_char_p]
    lib.mahix_load_nnue.restype = ctypes.c_int
    lib.mahix_evaluate_nnue.argtypes = [ctypes.c_char_p]
    lib.mahix_evaluate_nnue.restype = ctypes.c_int

    eng = lib.mahix_create_engine(None, 16)
    try:
        loaded = lib.mahix_load_nnue(os.path.abspath(bin_path).encode("utf-8"))
        if loaded != 1:
            raise RuntimeError(f"DLL failed to load NNUE: {bin_path}")
        wf, bf, t, pbs, _ = encode_fens_mn11(fens)
        py_cps, _ = eval_mn11_quant(w, wf, bf, t, pbs)
        max_diff = 0
        mismatches = 0
        for i, fen in enumerate(fens):
            c_cp = int(lib.mahix_evaluate_nnue(fen.encode("utf-8")))
            d = abs(c_cp - int(py_cps[i]))
            if d > 0:
                mismatches += 1
                max_diff = max(max_diff, d)
        return max_diff, mismatches
    finally:
        lib.mahix_destroy_engine(eng)


def run_bench(exe_path: str, eval_path: str, depth: int = 11) -> Dict[str, int]:
    script = f"setoption name EvalFile value {os.path.abspath(eval_path)}\nbench {depth}\nquit\n"
    res = subprocess.run([exe_path], input=script, capture_output=True, text=True, check=True)
    nodes = 0
    time_ms = 0
    nps = 0
    for line in res.stdout.splitlines():
        if line.startswith("Total time (ms)"):
            time_ms = int(line.split(":")[-1].strip())
        elif line.startswith("Nodes searched"):
            nodes = int(line.split(":")[-1].strip())
        elif line.startswith("Nodes/second"):
            nps = int(line.split(":")[-1].strip())
    return {"nodes": nodes, "time_ms": time_ms, "nps": nps}


def diagnose_weights(
    w: Dict[str, Any],
    fens: Sequence[str],
    sf_exe: Optional[str] = None,
    sf_fens: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    wf, bf, turns, pbs, pcnt = encode_fens_mn11(fens)
    cp_int, logits, det = eval_mn11_quant(w, wf, bf, turns, pbs, return_details=True)
    safe_psqt, worst_psqt = check_psqt_overflow_safety(w)

    probe_fens = [
        ("Startpos", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"),
        ("STM missing WQ", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNB1KBNR w KQkq - 0 1"),
        ("Opp missing WQ", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNB1KBNR b KQkq - 0 1"),
        ("Missing Nb1", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/R1BQKBNR w KQkq - 0 1"),
        ("Missing Rh1", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBN1 w Qkq - 0 1"),
        ("KRK", "4k3/8/8/8/8/8/8/4K2R w - - 0 1"),
    ]
    pwf, pbf, pt, ppbs, _ = encode_fens_mn11([f for _, f in probe_fens])
    p_cps, _ = eval_mn11_quant(w, pwf, pbf, pt, ppbs)

    if _is_mn10(w):
        psqt_q_raw = cpp_round(w["psqt"] * 1024.0)
        psqt_clipped = int(((psqt_q_raw < -2047.0) | (psqt_q_raw > 2047.0)).sum())
        return {
            "arch": "MN10",
            "k": int(w["k"]),
            "m": 0,
            "psqt_clipped_count": psqt_clipped,
            "psqt_max_abs": float(np.abs(w["psqt"]).max()),
            "psqt_lane_safe": safe_psqt,
            "psqt_lane_worst": worst_psqt,
            "d2b_cp": [round(float(x * CPP_LOGIT_TO_CP), 2) for x in w["d2b"]],
            "eval_std_cp": float(cp_int.std()),
            "eval_mean_cp": float(cp_int.mean()),
            "psqt_std_cp": float(det["s_psqt"].std() * CPP_LOGIT_TO_CP),
            "probe": {lbl: int(c) for (lbl, _), c in zip(probe_fens, p_cps)},
        }

    nnz_stats = compute_chunk_nnz_stats(w, det["h_cat"])
    d1w_q_raw = cpp_round(w["d1w"] * 64.0)
    d1w_clipped_real = int(((d1w_q_raw < -128.0) | (d1w_q_raw > 127.0)).sum())

    report: Dict[str, Any] = {
        "arch": "MN11",
        "k": int(w["k"]),
        "m": int(w["m"]),
        "nnz": nnz_stats,
        "d1w_clipped_count": d1w_clipped_real,
        "psqt_lane_safe": safe_psqt,
        "psqt_lane_worst": worst_psqt,
        "d2b_cp": [round(float(x * CPP_LOGIT_TO_CP), 2) for x in w["d2b"]],
        "eval_std_cp": float(cp_int.std()),
        "eval_mean_cp": float(cp_int.mean()),
        "psqt_std_cp": float(det["s_psqt"].std() * CPP_LOGIT_TO_CP),
        "d2_std_cp": float(det["s_d2"].std() * CPP_LOGIT_TO_CP),
        "d3_std_cp": float(det["s_d3"].std() * CPP_LOGIT_TO_CP),
        "d1_active_mean": float((det["d1_raw"] > 0).mean(axis=0).sum()),
        "probe": {lbl: int(c) for (lbl, _), c in zip(probe_fens, p_cps)},
    }
    return report


def run_fastchess_match(
    fastchess_exe: str,
    engine_exe: str,
    dev_eval: str,
    base_eval: str,
    book_epd: str,
    rounds: int,
    concurrency: int = 4,
    tc: Optional[str] = "2+0.02",
    nodes: Optional[int] = None,
    hash_mb: int = 16,
    move_overhead: int = 30,
    srand: int = 2025,
    sprt: Optional[Tuple[float, float, float, float]] = None,
    pgn_out: Optional[str] = None,
) -> Dict[str, Any]:
    """Run paired fastchess match between dev_eval and base_eval on identical engine_exe."""
    each_tc = ["tc=inf", f"nodes={nodes}"] if (nodes is not None and nodes > 0) else [f"tc={tc}"]
    cmd = [
        fastchess_exe,
        "-srand",
        str(srand),
        "-engine",
        f"cmd={os.path.abspath(engine_exe)}",
        "name=Dev",
        f"option.EvalFile={os.path.abspath(dev_eval)}",
        "-engine",
        f"cmd={os.path.abspath(engine_exe)}",
        "name=Base",
        f"option.EvalFile={os.path.abspath(base_eval)}",
        "-each",
        *each_tc,
        f"option.Hash={hash_mb}",
        "option.Threads=1",
        f"option.MoveOverhead={move_overhead}",
        "-openings",
        f"file={os.path.abspath(book_epd)}",
        "format=epd",
        "order=random",
        "-games",
        "2",
        "-rounds",
        str(rounds),
        "-repeat",
        "-recover",
        "-concurrency",
        str(concurrency),
        "-resign",
        "movecount=5",
        "score=900",
        "-draw",
        "movenumber=40",
        "movecount=8",
        "score=15",
    ]
    if pgn_out:
        os.makedirs(os.path.dirname(os.path.abspath(pgn_out)), exist_ok=True)
        cmd.extend(["-pgnout", f"file={os.path.abspath(pgn_out)}"])
    if sprt is not None:
        elo0, elo1, alpha, beta = sprt
        cmd.extend(["-sprt", f"elo0={elo0}", f"elo1={elo1}", f"alpha={alpha}", f"beta={beta}"])

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    dt = time.perf_counter() - t0
    out = proc.stdout or ""
    if proc.returncode != 0:
        raise RuntimeError(f"fastchess failed (rc={proc.returncode}):\n{out[-1200:]}\n{(proc.stderr or '')[-800:]}")

    games = wins = losses = draws = 0
    ptnml = [0, 0, 0, 0, 0]
    llr = 0.0
    for m in re.finditer(r"Games:\s*(\d+),\s*Wins:\s*(\d+),\s*Losses:\s*(\d+),\s*Draws:\s*(\d+)", out):
        games, wins, losses, draws = int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))
    for m in re.finditer(r"Ptnml\(0-2\):\s*\[(\d+),\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\]", out):
        ptnml = [int(m.group(i)) for i in range(1, 6)]
    for m in re.finditer(r"LLR:\s*([+-]?\d+(?:\.\d+)?)", out):
        llr = float(m.group(1))

    n_pairs = sum(ptnml)
    if n_pairs > 0:
        w_vals = [0.0, 0.25, 0.5, 0.75, 1.0]
        mu = sum(c * wt for c, wt in zip(ptnml, w_vals)) / n_pairs
        var = sum(c * ((wt - mu) ** 2) for c, wt in zip(ptnml, w_vals)) / n_pairs
        se = math.sqrt(max(1e-12, var / n_pairs))
        cmu = max(1e-4, min(1.0 - 1e-4, mu))
        elo = -400.0 * math.log10(1.0 / cmu - 1.0)
        deriv = 400.0 / (math.log(10.0) * cmu * (1.0 - cmu))
        elo_ci = 1.95996 * se * deriv
        z = (mu - 0.5) / se
        los = 50.0 * (1.0 + math.erf(z / math.sqrt(2.0)))
    else:
        mu = 0.5
        elo = 0.0
        elo_ci = 0.0
        los = 50.0

    net_score = float(wins - losses) / max(1, games)
    return {
        "games": games,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "ptnml": ptnml,
        "llr": llr,
        "score_pct": mu * 100.0,
        "net_score": net_score,
        "elo": elo,
        "elo_ci": elo_ci,
        "los": los,
        "elapsed_s": dt,
    }


def _discover_default_jsonls(main_root: str) -> List[str]:
    sp_dir = os.path.join(main_root, "data", "selfplay")
    if not os.path.isdir(sp_dir):
        return []
    for prefix in ("gen13", "gen12"):
        matches = sorted(
            os.path.join(sp_dir, name)
            for name in os.listdir(sp_dir)
            if name.startswith(prefix) and name.endswith(".jsonl")
        )
        if matches:
            return matches
    return []


def _default_paths() -> Dict[str, Any]:
    main_root = os.environ.get("MAHIX_MAIN_ROOT") or PROJECT_ROOT
    is_win = sys.platform == "win32"
    return {
        "base_bin": os.path.join(PROJECT_ROOT, "models", "mahix_nnue_scratch_gen11_mnn11_k512_base.bin"),
        "engine": os.path.join(main_root, "mahix_uci.exe" if is_win else "mahix_uci"),
        "dll": os.path.join(main_root, "native", "mahix_m18_core.dll" if is_win else "mahix_m18_core.so"),
        "fastchess": os.path.join(main_root, "tools", "fastchess", "fastchess.exe" if is_win else "fastchess"),
        "book": os.path.join(main_root, "data", "openings", "UHO.epd"),
        "stockfish": os.path.join(main_root, "tools", "stockfish", "stockfish-windows-x86-64-universal.exe" if is_win else "stockfish"),
        "jsonls": _discover_default_jsonls(main_root),
    }


def cmd_diagnose(args: argparse.Namespace) -> None:
    d = _default_paths()
    w = load_mn11(args.model)
    fens = load_unlabeled_corpus(d["jsonls"], d["book"], max_jsonl=args.corpus_size, max_uho=1000)
    rep = diagnose_weights(w, fens)
    print(json.dumps(rep, indent=2))
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=2)


def cmd_pillar1(args: argparse.Namespace) -> None:
    d = _default_paths()
    w = load_mn11(args.src)
    w_clean = clean_weights_exact(w)
    fens = load_unlabeled_corpus(d["jsonls"], d["book"], max_jsonl=args.corpus_size, max_uho=5000)
    if _is_mn10(w_clean):
        print(
            "MN10 detected: applied illegal-feature cleanup + psqt quantization clip "
            "(skipping SIMD chunk permutation — MN10 uses a dense AVX2 loop).",
            flush=True,
        )
        w_out = w_clean
    else:
        print(f"Loaded {len(fens):,d} unlabeled FENs for Pillar 1 co-occurrence & cache optimization.", flush=True)
        w_out, _ = optimize_permutation_exact(
            w_clean, fens, n_restarts=args.restarts, sa_steps=args.sa_steps, seed=args.seed, verbose=True
        )
    save_mn11(w_out, args.out)
    print(f"Saved Pillar 1 optimized weights to {args.out} ({os.path.getsize(args.out):,d} bytes)", flush=True)
    if os.path.exists(d["dll"]) and fens:
        max_d, mm = verify_cpp_dll_parity(args.out, d["dll"], fens[:1000], w_out)
        max_d_base, mm_base = verify_cpp_dll_parity(args.src, d["dll"], fens[:1000], w)
        print(f"C++ DLL parity check ({min(1000, len(fens))} FENs): base max_diff={max_d_base} (mm={mm_base}), out max_diff={max_d} (mm={mm})", flush=True)


def cmd_eval_ab(args: argparse.Namespace) -> None:
    d = _default_paths()
    exe = d["engine"]
    nodes_a: List[int] = []
    nps_a: List[int] = []
    ms_a: List[int] = []
    nodes_b: List[int] = []
    nps_b: List[int] = []
    ms_b: List[int] = []
    for t in range(args.trials):
        ra = run_bench(exe, args.base, depth=args.depth)
        rb = run_bench(exe, args.dev, depth=args.depth)
        nodes_a.append(ra["nodes"]); nps_a.append(ra["nps"]); ms_a.append(ra["time_ms"])
        nodes_b.append(rb["nodes"]); nps_b.append(rb["nps"]); ms_b.append(rb["time_ms"])
        speedup_pct = ((rb["nps"] / ra["nps"] - 1.0) * 100.0) if ra["nps"] > 0 else 0.0
        print(
            f"  Trial {t+1}/{args.trials}: Base={ra['nps']:,} NPS ({ra['time_ms']}ms, {ra['nodes']}n) | "
            f"Dev={rb['nps']:,} NPS ({rb['time_ms']}ms, {rb['nodes']}n) | "
            f"Speedup={speedup_pct:+.2f}%",
            flush=True,
        )
    mean_nps_a = float(np.mean(nps_a)) if nps_a else 0.0
    mean_nps_b = float(np.mean(nps_b)) if nps_b else 0.0
    med_nps_a = float(np.median(nps_a)) if nps_a else 0.0
    med_nps_b = float(np.median(nps_b)) if nps_b else 0.0
    mean_speedup = ((mean_nps_b / mean_nps_a - 1.0) * 100.0) if mean_nps_a > 0 else 0.0
    med_speedup = ((med_nps_b / med_nps_a - 1.0) * 100.0) if med_nps_a > 0 else 0.0
    print(
        f"\nSummary (depth {args.depth}): Mean NPS {mean_nps_a:,.0f} -> {mean_nps_b:,.0f} ({mean_speedup:+.2f}%) | "
        f"Median NPS {med_nps_a:,.0f} -> {med_nps_b:,.0f} ({med_speedup:+.2f}%)"
    )


def cmd_spsa(args: argparse.Namespace) -> None:
    d = _default_paths()
    w_base = load_mn11(args.src)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_bin)), exist_ok=True)

    # Compact head-parameter space: (name, init_val, min_val, max_val, c_end)
    if _is_mn10(w_base):
        # MN10 has no Dense1/H2 head, so psqt_mult is collinear with s_base.
        param_spec = [
            ("s_base", args.init_s_base, 0.78, 1.20, 0.025),
            ("s_lin", args.init_s_lin, -0.20, 0.35, 0.030),
            ("s_quad", args.init_s_quad, -0.20, 0.20, 0.030),
            ("tempo_base_cp", args.init_tempo_base, -9.0, 9.0, 1.0),
            ("tempo_lin_cp", args.init_tempo_lin, -8.0, 8.0, 1.2),
            ("stm_opp_tilt", args.init_stm_opp, -0.08, 0.08, 0.015),
        ]
    else:
        param_spec = [
            ("s_base", args.init_s_base, 0.78, 1.15, 0.025),
            ("s_lin", args.init_s_lin, -0.15, 0.35, 0.030),
            ("s_quad", args.init_s_quad, -0.20, 0.20, 0.030),
            ("psqt_mult", args.init_psqt_mult, 0.88, 1.22, 0.025),
            ("tempo_base_cp", args.init_tempo_base, -9.0, 6.0, 1.0),
            ("tempo_lin_cp", args.init_tempo_lin, -8.0, 8.0, 1.2),
            ("stm_opp_tilt", args.init_stm_opp, -0.08, 0.08, 0.015),
        ]

    theta: Dict[str, float] = {n: v for n, v, _, _, _ in param_spec}
    history: List[Dict[str, Any]] = []
    start_iter = 1
    if args.resume and os.path.exists(args.out_json):
        with open(args.out_json, "r", encoding="utf-8") as f:
            ckpt = json.load(f)
        start_iter = int(ckpt.get("iterations_completed", 0)) + 1
        for n, _, lo, hi, _ in param_spec:
            if n in ckpt.get("theta", {}):
                theta[n] = max(lo, min(hi, float(ckpt["theta"][n])))
        history = ckpt.get("history", [])
        print(f"[SPSA Resume] Resuming at iter {start_iter}/{args.iterations}", flush=True)

    alpha_spsa = 0.602
    gamma_spsa = 0.101
    big_a = max(1.0, 0.10 * args.iterations)
    rounds = max(1, args.games_per_iter // 2)
    plus_bin = os.path.join(PROJECT_ROOT, "scratch", "_spsa_plus.bin")
    minus_bin = os.path.join(PROJECT_ROOT, "scratch", "_spsa_minus.bin")

    book_epd = args.book if args.book else (
        os.path.join(PROJECT_ROOT, "scratch", "uho_10k.epd")
        if os.path.exists(os.path.join(PROJECT_ROOT, "scratch", "uho_10k.epd"))
        else d["book"]
    )
    print(
        f"=== SPSA Weight-Space Tuner ({args.iterations} iters x {rounds*2} games, "
        f"{'nodes=' + str(args.nodes) if args.nodes else 'tc=' + str(args.tc)}, conc={args.concurrency}, book={os.path.basename(book_epd)}) ===",
        flush=True,
    )
    t0 = time.perf_counter()
    for k in range(start_iter, args.iterations + 1):
        rng = random.Random(args.seed + k * 7919)
        deltas: Dict[str, int] = {}
        ck_map: Dict[str, float] = {}
        ak_map: Dict[str, float] = {}
        p_plus: Dict[str, float] = {"smooth_d2b": args.smooth_d2b}
        p_minus: Dict[str, float] = {"smooth_d2b": args.smooth_d2b}

        for name, _, lo, hi, c_end in param_spec:
            c0 = c_end * (args.iterations ** gamma_spsa)
            ck = c0 / (k ** gamma_spsa)
            a_end = args.r_end * (c_end ** 2)
            a0 = a_end * ((big_a + args.iterations) ** alpha_spsa)
            ak = a0 / ((big_a + k) ** alpha_spsa)
            delta = 1 if rng.random() < 0.5 else -1
            deltas[name] = delta
            ck_map[name] = ck
            ak_map[name] = ak
            p_plus[name] = max(lo, min(hi, theta[name] + ck * delta))
            p_minus[name] = max(lo, min(hi, theta[name] - ck * delta))

        save_mn11(apply_head_transform(w_base, p_plus), plus_bin)
        save_mn11(apply_head_transform(w_base, p_minus), minus_bin)

        res = run_fastchess_match(
            d["fastchess"],
            d["engine"],
            plus_bin,
            minus_bin,
            book_epd,
            rounds=rounds,
            concurrency=args.concurrency,
            tc=None if args.nodes else args.tc,
            nodes=args.nodes,
            move_overhead=30,
            srand=args.seed + k * 997,
        )

        net = res["net_score"]
        for name, _, lo, hi, _ in param_spec:
            grad_est = (net * float(rounds * 2)) / (2.0 * ck_map[name] * deltas[name])
            theta[name] = max(lo, min(hi, theta[name] + ak_map[name] * grad_est))

        history.append(
            {
                "iter": k,
                "wins": res["wins"],
                "losses": res["losses"],
                "draws": res["draws"],
                "net_score": net,
                "theta": dict(theta),
                "elapsed_s": res["elapsed_s"],
            }
        )
        # Compute tail-25% Polyak average
        tail_n = max(1, len(history) // 4)
        theta_avg = {
            n: float(np.mean([h["theta"][n] for h in history[-tail_n:]])) for n, _, _, _, _ in param_spec
        }
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "iterations_completed": k,
                    "total_iterations": args.iterations,
                    "smooth_d2b": args.smooth_d2b,
                    "theta": theta,
                    "theta_avg": theta_avg,
                    "history": history,
                },
                f,
                indent=2,
            )

        print(
            f"[SPSA {k:03d}/{args.iterations:03d}] +{res['wins']} ={res['draws']} -{res['losses']} net={net:+.3f} ({res['elapsed_s']:.1f}s) | "
            f"s=({theta['s_base']:.3f},{theta['s_lin']:+.3f},{theta['s_quad']:+.3f}) "
            f"psqt={theta.get('psqt_mult', 1.0):.3f} tmp=({theta['tempo_base_cp']:+.1f},{theta['tempo_lin_cp']:+.1f}) "
            f"tilt={theta['stm_opp_tilt']:+.3f}",
            flush=True,
        )

    final_params = dict(theta)
    final_params["smooth_d2b"] = args.smooth_d2b
    save_mn11(apply_head_transform(w_base, final_params), args.out_bin)

    if history:
        tail_n = max(1, len(history) // 4)
        avg_params = {n: float(np.mean([h["theta"][n] for h in history[-tail_n:]])) for n, _, _, _, _ in param_spec}
    else:
        avg_params = dict(theta)
    avg_params["smooth_d2b"] = args.smooth_d2b
    avg_bin = os.path.splitext(args.out_bin)[0] + "_avg.bin"
    save_mn11(apply_head_transform(w_base, avg_params), avg_bin)
    print(f"\n=== SPSA finished in {(time.perf_counter()-t0)/60.0:.1f} min -> saved {args.out_bin} & {avg_bin} ===", flush=True)


def cmd_rewrite(args: argparse.Namespace) -> None:
    d = _default_paths()
    w = load_mn11(args.src)
    if not args.no_pillar1:
        w = clean_weights_exact(w)
        if _is_mn10(w):
            print("MN10 detected: applied exact cleanup (skipping SIMD permutation).", flush=True)
        else:
            fens = load_unlabeled_corpus(d["jsonls"], d["book"], max_jsonl=args.corpus_size, max_uho=5000)
            w, _ = optimize_permutation_exact(
                w, fens, n_restarts=args.restarts, sa_steps=args.sa_steps, seed=args.seed, verbose=True
            )
    if args.params_json:
        with open(args.params_json, "r", encoding="utf-8") as f:
            obj = json.load(f)
        if "theta_avg" in obj and args.use_avg:
            params = dict(obj["theta_avg"])
        elif "theta" in obj:
            params = dict(obj["theta"])
        else:
            params = dict(obj)
        if "smooth_d2b" in obj and "smooth_d2b" not in params:
            params["smooth_d2b"] = obj["smooth_d2b"]
        w = apply_head_transform(w, params)
        print(f"Applied head transform from {args.params_json}: {params}", flush=True)
    save_mn11(w, args.out)
    arch_lbl = "MN10" if _is_mn10(w) else "MN11"
    print(f"Rewrote {arch_lbl} weights -> {args.out} ({os.path.getsize(args.out):,d} bytes, sha256={sha256_file(args.out)[:16]})", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Mahix MN11 NNUE post-hoc weight analyzer & optimizer")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_diag = sub.add_parser("diagnose")
    p_diag.add_argument("--model", required=True)
    p_diag.add_argument("--corpus-size", type=int, default=8000)
    p_diag.add_argument("--out-json", default="")

    p_p1 = sub.add_parser("pillar1")
    p_p1.add_argument("--src", required=True)
    p_p1.add_argument("--out", required=True)
    p_p1.add_argument("--corpus-size", type=int, default=45000)
    p_p1.add_argument("--restarts", type=int, default=4)
    p_p1.add_argument("--sa-steps", type=int, default=25000)
    p_p1.add_argument("--seed", type=int, default=42)

    p_ab = sub.add_parser("eval-ab")
    p_ab.add_argument("--base", required=True)
    p_ab.add_argument("--dev", required=True)
    p_ab.add_argument("--depth", type=int, default=11)
    p_ab.add_argument("--trials", type=int, default=5)

    p_sp = sub.add_parser("spsa")
    p_sp.add_argument("--src", required=True)
    p_sp.add_argument("--out-bin", required=True)
    p_sp.add_argument("--out-json", required=True)
    p_sp.add_argument("--iterations", type=int, default=80)
    p_sp.add_argument("--games-per-iter", type=int, default=20)
    p_sp.add_argument("--nodes", type=int, default=25000)
    p_sp.add_argument("--tc", default="2+0.02")
    p_sp.add_argument("--concurrency", type=int, default=4)
    p_sp.add_argument("--r-end", type=float, default=0.05)
    p_sp.add_argument("--init-s-base", type=float, default=1.0)
    p_sp.add_argument("--init-s-lin", type=float, default=0.0)
    p_sp.add_argument("--init-s-quad", type=float, default=0.0)
    p_sp.add_argument("--init-psqt-mult", type=float, default=1.0)
    p_sp.add_argument("--init-tempo-base", type=float, default=0.0)
    p_sp.add_argument("--init-tempo-lin", type=float, default=0.0)
    p_sp.add_argument("--init-stm-opp", type=float, default=0.0)
    p_sp.add_argument("--smooth-d2b", type=float, default=0.0)
    p_sp.add_argument("--book", default="")
    p_sp.add_argument("--resume", action="store_true")
    p_sp.add_argument("--seed", type=int, default=42)

    p_rw = sub.add_parser("rewrite")
    p_rw.add_argument("--src", required=True)
    p_rw.add_argument("--out", required=True)
    p_rw.add_argument("--params-json", default="")
    p_rw.add_argument("--use-avg", action="store_true")
    p_rw.add_argument("--no-pillar1", action="store_true")
    p_rw.add_argument("--corpus-size", type=int, default=45000)
    p_rw.add_argument("--restarts", type=int, default=4)
    p_rw.add_argument("--sa-steps", type=int, default=25000)
    p_rw.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    if args.cmd == "diagnose":
        cmd_diagnose(args)
    elif args.cmd == "pillar1":
        cmd_pillar1(args)
    elif args.cmd == "eval-ab":
        cmd_eval_ab(args)
    elif args.cmd == "spsa":
        cmd_spsa(args)
    elif args.cmd == "rewrite":
        cmd_rewrite(args)


if __name__ == "__main__":
    main()
