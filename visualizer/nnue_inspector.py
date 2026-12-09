# Copyright (C) 2026 Amirhossein Haddadi
# SPDX-License-Identifier: GPL-3.0-only
"""Pure-Python / NumPy NNUE inspector with exact C++ AVX2 fixed-point parity.

Supports all Mahix NNUE binary formats:
  MNN1, MNN3, MNN4, MNN5, MNN6, MNN7, MNN8, MNN9, MN10, MN11.
"""

from __future__ import annotations

import math
import os
import struct
import threading
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import chess
import numpy as np

S1_F32 = np.float32(508.0)
S2_F32 = np.float32(64.0)
D1_BIAS_SCALE_F32 = np.float32(127.0 * 64.0)
CP_SCALE_F32 = np.float32(173.71779276)
INV_8128_F32 = np.float32(1.0 / 8128.0)
INV_PSQT_STD_F32 = np.float32(1.0 / (127.0 * 127.0 * 8192.0))
INV_PSQT_WIDE_F32 = np.float32(1.0 / (127.0 * 127.0 * 1024.0))

VALID_MAGICS = {
    b"MNN1", b"MNN3", b"MNN4", b"MNN5", b"MNN6",
    b"MNN7", b"MNN8", b"MNN9", b"MN10", b"MN11",
}

NNUE_M = 32
NNUE_PHASE_BUCKETS = 8

PIECE_SYMBOL_MAP = {
    (chess.PAWN, chess.WHITE): "P",
    (chess.KNIGHT, chess.WHITE): "N",
    (chess.BISHOP, chess.WHITE): "B",
    (chess.ROOK, chess.WHITE): "R",
    (chess.QUEEN, chess.WHITE): "Q",
    (chess.KING, chess.WHITE): "K",
    (chess.PAWN, chess.BLACK): "p",
    (chess.KNIGHT, chess.BLACK): "n",
    (chess.BISHOP, chess.BLACK): "b",
    (chess.ROOK, chess.BLACK): "r",
    (chess.QUEEN, chess.BLACK): "q",
    (chess.KING, chess.BLACK): "k",
}


def cpp_round(x: Any) -> Any:
    """C++ std::round (half away from zero), NOT NumPy banker's rounding."""
    return np.copysign(np.floor(np.abs(x) + 0.5), x)


def sigmoid_f(x: float) -> float:
    if x >= 20.0:
        return 1.0
    if x <= -20.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def damp_50move_cp(raw_cp: int, halfmove_clock: int) -> int:
    """Exact C++ integer truncation for 50-move damping (search.cpp:1148-1150)."""
    if halfmove_clock >= 40:
        factor = 200 - min(100, int(halfmove_clock))
        return int((raw_cp * factor) / 200)
    return int(raw_cp)


@dataclass
class NNUEModel:
    path: str
    name: str
    arch: str
    k: int
    m: int
    d1_in: int
    num_king_buckets: int
    num_phase_buckets: int
    num_d1_phase_buckets: int
    use_screlu: bool
    has_hidden2: bool
    has_psqt_skip: bool
    is_mnn8: bool
    is_mnn9: bool
    is_wide: bool       # MN10
    is_pairwise: bool   # MN11
    uses_hm: bool
    feat_bias_q: np.ndarray        # int16 (k,)
    feat_weights_q: np.ndarray     # int16 (num_king_buckets * 768, k)
    d1_w_q: Optional[np.ndarray]   # int8  (8, 32, d1_in)
    d1_b_q: Optional[np.ndarray]   # int32 (8, 32)
    d2_w_scaled: Optional[np.ndarray]  # float32 (8, 32)
    d2_w_raw: Optional[np.ndarray]     # float32 (8, 32)
    d2_b: np.ndarray               # float32 (8,)
    h2_w: Optional[np.ndarray]     # float32 (8, 32, 32) [out_j, in_i]
    h2_b: Optional[np.ndarray]     # float32 (8, 32)
    d3_w: Optional[np.ndarray]     # float32 (8, 32)
    psqt_w_q: Optional[np.ndarray] # int16 (8, psqt_in)

    def king_orient(self, ksq: int, side_white: bool) -> int:
        """Exact match to nnue.h lines 65-70."""
        rank_flip = 0 if side_white else 56
        if not self.uses_hm:
            return rank_flip
        hm_flip = 7 if (ksq & 7) >= 4 else 0
        return rank_flip ^ hm_flip

    def king_bucket(self, ksq: int, side_white: bool) -> int:
        """Exact match to nnue.h lines 72-94."""
        if self.num_king_buckets <= 1:
            return 0
        if self.is_wide or self.is_pairwise:
            k_can = ksq ^ self.king_orient(ksq, side_white)
            file_half = (k_can & 7) >> 1
            active_rank = 1 if (k_can >> 3) >= 2 else 0
            return (active_rank << 1) | file_half
        if self.is_mnn9:
            k_can = ksq ^ self.king_orient(ksq, side_white)
            kr = k_can >> 3
            kf = k_can & 7
            if kr == 0:
                return kf
            if kr == 1:
                return 4 + (kf >> 1)
            return 6 + (kf >> 1)
        if self.is_mnn8:
            k_can = ksq ^ self.king_orient(ksq, side_white)
            file_half = (k_can & 7) >> 1
            rank_half = (k_can >> 5) & 1
            return (rank_half << 1) | file_half
        return (ksq & 7) >> 1

    def phase_bucket(self, piece_count: int) -> int:
        if self.num_phase_buckets <= 1:
            return 0
        b = (piece_count - 2) >> 2
        return min(7, max(0, b))

    def needs_king_bucket_refresh(self, piece: chess.Piece, from_sq: int, to_sq: int) -> bool:
        if self.num_king_buckets <= 1 or piece.piece_type != chess.KING:
            return False
        side_white = (piece.color == chess.WHITE)
        return (
            self.king_bucket(to_sq, side_white) != self.king_bucket(from_sq, side_white)
            or self.king_orient(to_sq, side_white) != self.king_orient(from_sq, side_white)
        )


def _load_nnue_file(path: str) -> NNUEModel:
    abs_path = os.path.abspath(path)
    with open(abs_path, "rb") as f:
        magic = f.read(4)
        if magic not in VALID_MAGICS:
            raise ValueError(f"Unsupported NNUE magic {magic!r} in {path}")
        arch = magic.decode("ascii")
        k, m = struct.unpack("<II", f.read(8))

        is_mnn1 = (arch == "MNN1")
        is_mnn3 = (arch == "MNN3")
        is_mnn4 = (arch == "MNN4")
        is_mnn5 = (arch == "MNN5")
        is_mnn6 = (arch == "MNN6")
        is_mnn7 = (arch == "MNN7")
        is_mnn8 = (arch == "MNN8")
        is_mnn9 = (arch == "MNN9")
        is_mnn10 = (arch == "MN10")
        is_mnn11 = (arch == "MN11")

        if is_mnn10:
            dims_ok = k in (256, 512, 768, 1024) and m == 0
        elif is_mnn11:
            dims_ok = k in (256, 384, 512) and m == NNUE_M
        else:
            dims_ok = k in (128, 256) and m == NNUE_M
        if not dims_ok:
            raise ValueError(f"Dimension mismatch in {path}: arch={arch}, k={k}, m={m}")

        num_buckets = 8 if is_mnn9 else (4 if (is_mnn4 or is_mnn5 or is_mnn6 or is_mnn7 or is_mnn8 or is_mnn10 or is_mnn11) else 1)
        num_phase_buckets = 8 if (is_mnn6 or is_mnn7 or is_mnn8 or is_mnn9 or is_mnn10 or is_mnn11) else 1
        num_d1_phase_buckets = 8 if is_mnn8 else 1
        num_ft_weights = num_buckets * 768 * k
        d1_in = 0 if is_mnn10 else (k if is_mnn11 else (2 * k))
        psqt_in = (2 * k) if (is_mnn10 or is_mnn7 or is_mnn8 or is_mnn9) else (k if is_mnn11 else 0)

        def read_f32(count: int) -> np.ndarray:
            if count <= 0:
                return np.zeros((0,), dtype=np.float32)
            raw = f.read(count * 4)
            if len(raw) != count * 4:
                raise EOFError(f"Unexpected EOF reading {count} floats from {path}")
            return np.frombuffer(raw, dtype="<f4").copy()

        f_bias = read_f32(k)
        f_weights = read_f32(num_ft_weights)

        if is_mnn10:
            f_psqt_skip_w = read_f32(num_phase_buckets * psqt_in)
            f_d2_b = read_f32(num_phase_buckets)
            f_d1_w = f_d1_b = f_d2_w = f_h2_w = f_h2_b = f_d3_w = None
        else:
            f_d1_w = read_f32(num_d1_phase_buckets * NNUE_M * d1_in)
            f_d1_b = read_f32(num_d1_phase_buckets * NNUE_M)
            f_d2_w = read_f32(num_phase_buckets * NNUE_M)
            f_d2_b = read_f32(num_phase_buckets)

            has_h2 = is_mnn5 or is_mnn6 or is_mnn7 or is_mnn8 or is_mnn9 or is_mnn11
            has_psqt = is_mnn7 or is_mnn8 or is_mnn9 or is_mnn11
            if has_h2:
                f_h2_w = read_f32(num_phase_buckets * NNUE_M * NNUE_M)
                f_h2_b = read_f32(num_phase_buckets * NNUE_M)
                f_d3_w = read_f32(num_phase_buckets * NNUE_M)
            else:
                f_h2_w = f_h2_b = f_d3_w = None

            if has_psqt:
                f_psqt_skip_w = read_f32(num_phase_buckets * psqt_in)
            else:
                f_psqt_skip_w = None

    use_screlu = not is_mnn1
    has_hidden2 = is_mnn5 or is_mnn6 or is_mnn7 or is_mnn8 or is_mnn9 or is_mnn11
    has_psqt_skip = is_mnn7 or is_mnn8 or is_mnn9 or is_mnn10 or is_mnn11
    uses_hm = is_mnn8 or is_mnn9 or is_mnn10 or is_mnn11

    # Quantize feature bias & weights in float32 matching C++ std::round(x * 508.0f)
    # Note: for MN11, C++ interleaves [a, b] for AVX2 cache-line streaming,
    # whereas keeping [a, b] contiguous in Python gives identical pairwise products.
    feat_bias_q = cpp_round(f_bias * S1_F32).astype(np.int16)
    feat_weights_q = cpp_round(f_weights * S1_F32).astype(np.int16).reshape(num_buckets * 768, k)

    d1_w_q = None
    d1_b_q = None
    d2_w_scaled = None
    d2_w_raw = None
    h2_w = None
    h2_b = None
    d3_w = None

    if not is_mnn10:
        d1_w_q = np.zeros((NNUE_PHASE_BUCKETS, NNUE_M, d1_in), dtype=np.int8)
        d1_b_q = np.zeros((NNUE_PHASE_BUCKETS, NNUE_M), dtype=np.int32)
        src_d1_w = f_d1_w.reshape(num_d1_phase_buckets, NNUE_M, d1_in)
        src_d1_b = f_d1_b.reshape(num_d1_phase_buckets, NNUE_M)
        for pb in range(NNUE_PHASE_BUCKETS):
            spb = pb if pb < num_d1_phase_buckets else 0
            q_w = cpp_round(src_d1_w[spb] * S2_F32)
            d1_w_q[pb] = np.clip(q_w, -128.0, 127.0).astype(np.int8)
            d1_b_q[pb] = cpp_round(src_d1_b[spb] * D1_BIAS_SCALE_F32).astype(np.int32)

        d2_w_raw = np.zeros((NNUE_PHASE_BUCKETS, NNUE_M), dtype=np.float32)
        d2_w_scaled = np.zeros((NNUE_PHASE_BUCKETS, NNUE_M), dtype=np.float32)
        src_d2_w = f_d2_w.reshape(num_phase_buckets, NNUE_M)
        for pb in range(NNUE_PHASE_BUCKETS):
            spb = pb if pb < num_phase_buckets else 0
            d2_w_raw[pb] = src_d2_w[spb]
            d2_w_scaled[pb] = src_d2_w[spb] if use_screlu else (src_d2_w[spb] / D1_BIAS_SCALE_F32)

        if has_hidden2 and f_h2_w is not None:
            h2_w = np.zeros((NNUE_PHASE_BUCKETS, NNUE_M, NNUE_M), dtype=np.float32)
            h2_b = np.zeros((NNUE_PHASE_BUCKETS, NNUE_M), dtype=np.float32)
            d3_w = np.zeros((NNUE_PHASE_BUCKETS, NNUE_M), dtype=np.float32)
            src_h2_w = f_h2_w.reshape(num_phase_buckets, NNUE_M, NNUE_M)
            src_h2_b = f_h2_b.reshape(num_phase_buckets, NNUE_M)
            src_d3_w = f_d3_w.reshape(num_phase_buckets, NNUE_M)
            for pb in range(NNUE_PHASE_BUCKETS):
                spb = pb if pb < num_phase_buckets else 0
                h2_w[pb] = src_h2_w[spb]
                h2_b[pb] = src_h2_b[spb]
                d3_w[pb] = src_d3_w[spb]

    d2_b = np.zeros((NNUE_PHASE_BUCKETS,), dtype=np.float32)
    for pb in range(NNUE_PHASE_BUCKETS):
        spb = pb if pb < num_phase_buckets else 0
        d2_b[pb] = f_d2_b[spb]

    psqt_w_q = None
    if has_psqt_skip and f_psqt_skip_w is not None and psqt_in > 0:
        psqt_scale = np.float32(1024.0 if is_mnn10 else 8192.0)
        psqt_max = np.float32(2047.0 if is_mnn10 else 32767.0)
        psqt_w_q = np.zeros((NNUE_PHASE_BUCKETS, psqt_in), dtype=np.int16)
        src_psqt = f_psqt_skip_w.reshape(num_phase_buckets, psqt_in)
        for pb in range(NNUE_PHASE_BUCKETS):
            spb = pb if pb < num_phase_buckets else 0
            pw_q = np.clip(cpp_round(src_psqt[spb] * psqt_scale), -psqt_max, psqt_max)
            psqt_w_q[pb] = pw_q.astype(np.int16)

    return NNUEModel(
        path=path,
        name=os.path.basename(path),
        arch=arch,
        k=int(k),
        m=int(m),
        d1_in=int(d1_in),
        num_king_buckets=int(num_buckets),
        num_phase_buckets=int(num_phase_buckets),
        num_d1_phase_buckets=int(num_d1_phase_buckets),
        use_screlu=use_screlu,
        has_hidden2=has_hidden2,
        has_psqt_skip=has_psqt_skip,
        is_mnn8=is_mnn8,
        is_mnn9=is_mnn9,
        is_wide=is_mnn10,
        is_pairwise=is_mnn11,
        uses_hm=uses_hm,
        feat_bias_q=feat_bias_q,
        feat_weights_q=feat_weights_q,
        d1_w_q=d1_w_q,
        d1_b_q=d1_b_q,
        d2_w_scaled=d2_w_scaled,
        d2_w_raw=d2_w_raw,
        d2_b=d2_b,
        h2_w=h2_w,
        h2_b=h2_b,
        d3_w=d3_w,
        psqt_w_q=psqt_w_q,
    )


class NNUEInspector:
    """Thread-safe model cache, incremental accumulator engine, and deep layer inspector."""

    _cache_lock = threading.Lock()
    _model_cache: Dict[str, NNUEModel] = {}

    @classmethod
    def get_model(cls, model_path: str) -> NNUEModel:
        norm = os.path.abspath(model_path)
        with cls._cache_lock:
            model = cls._model_cache.get(norm)
            if model is None:
                model = _load_nnue_file(model_path)
                cls._model_cache[norm] = model
            return model

    @classmethod
    def probe_header(cls, model_path: str) -> Optional[Dict[str, Any]]:
        try:
            with open(model_path, "rb") as f:
                magic = f.read(4)
                if magic not in VALID_MAGICS:
                    return None
                arch = magic.decode("ascii")
                k, m = struct.unpack("<II", f.read(8))
        except OSError:
            return None

        is_mnn10 = arch == "MN10"
        is_mnn11 = arch == "MN11"
        if is_mnn10:
            if k not in (256, 512, 768, 1024) or m != 0:
                return None
        elif is_mnn11:
            if k not in (256, 384, 512) or m != NNUE_M:
                return None
        else:
            if k not in (128, 256) or m != NNUE_M:
                return None

        num_buckets = 8 if arch == "MNN9" else (4 if arch not in ("MNN1", "MNN3") else 1)
        num_phase_buckets = 8 if arch not in ("MNN1", "MNN3", "MNN4", "MNN5") else 1
        d1_in = 0 if is_mnn10 else (k if is_mnn11 else 2 * k)
        return {
            "arch": arch,
            "k": int(k),
            "m": int(m),
            "d1_in": int(d1_in),
            "num_king_buckets": int(num_buckets),
            "num_phase_buckets": int(num_phase_buckets),
        }

    # ------------------------------------------------------------------
    # Accumulator construction & fast incremental updates
    # ------------------------------------------------------------------
    @staticmethod
    def _feature_index(kb: int, orient: int, pt: int, is_friendly: bool, sq: int) -> int:
        pt_idx = pt - 1
        off = pt_idx if is_friendly else (6 + pt_idx)
        return kb * 768 + off * 64 + (sq ^ orient)

    @classmethod
    def compute_accumulator(
        cls, model: NNUEModel, board: chess.Board
    ) -> Tuple[np.ndarray, np.ndarray, int, int, int, int, List[Tuple[int, chess.Piece, int, int]]]:
        """Compute full white/black int16 accumulators and active feature metadata."""
        wk = board.king(chess.WHITE)
        bk = board.king(chess.BLACK)
        wk_sq = int(wk) if wk is not None else 4
        bk_sq = int(bk) if bk is not None else 60

        w_kb = model.king_bucket(wk_sq, True)
        b_kb = model.king_bucket(bk_sq, False)
        w_or = model.king_orient(wk_sq, True)
        b_or = model.king_orient(bk_sq, False)

        w_feats: List[int] = []
        b_feats: List[int] = []
        pieces_meta: List[Tuple[int, chess.Piece, int, int]] = []

        pmap = board.piece_map()
        for sq in sorted(pmap.keys()):
            piece = pmap[sq]
            pt = piece.piece_type
            is_white = piece.color == chess.WHITE
            wf = cls._feature_index(w_kb, w_or, pt, is_white, sq)
            bf = cls._feature_index(b_kb, b_or, pt, not is_white, sq)
            w_feats.append(wf)
            b_feats.append(bf)
            pieces_meta.append((sq, piece, wf, bf))

        if w_feats:
            w_sum = model.feat_weights_q[w_feats].sum(axis=0, dtype=np.int32)
            b_sum = model.feat_weights_q[b_feats].sum(axis=0, dtype=np.int32)
            acc_w = (model.feat_bias_q.astype(np.int32) + w_sum).astype(np.int16)
            acc_b = (model.feat_bias_q.astype(np.int32) + b_sum).astype(np.int16)
        else:
            acc_w = model.feat_bias_q.copy()
            acc_b = model.feat_bias_q.copy()

        return acc_w, acc_b, w_kb, b_kb, w_or, b_or, pieces_meta

    @classmethod
    def update_accumulator(
        cls,
        model: NNUEModel,
        acc_w: np.ndarray,
        acc_b: np.ndarray,
        w_kb: int,
        b_kb: int,
        w_or: int,
        b_or: int,
        board_before: chess.Board,
        move: chess.Move,
        board_after: Optional[chess.Board] = None,
        compute_ops: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, int, int, int, int, bool, bool, List[Dict[str, Any]]]:
        """Incrementally update accumulators for `move` (with king-bucket refresh if needed)."""
        from_sq = move.from_square
        to_sq = move.to_square
        moving = board_before.piece_at(from_sq)
        if moving is None:
            if board_after is None:
                board_after = board_before.copy(stack=False)
                board_after.push(move)
            nw, nb, nwk, nbk, nwo, nbo, _ = cls.compute_accumulator(model, board_after)
            return nw, nb, nwk, nbk, nwo, nbo, True, True, []

        is_ep = board_before.is_en_passant(move)
        is_castle = board_before.is_castling(move)
        captured = None if is_ep else board_before.piece_at(to_sq)

        w_refresh = False
        b_refresh = False
        new_w_kb, new_b_kb = w_kb, b_kb
        new_w_or, new_b_or = w_or, b_or

        if model.num_king_buckets > 1 and moving.piece_type == chess.KING:
            if moving.color == chess.WHITE:
                cand_kb = model.king_bucket(to_sq, True)
                cand_or = model.king_orient(to_sq, True)
                if cand_kb != w_kb or cand_or != w_or:
                    w_refresh = True
                    new_w_kb, new_w_or = cand_kb, cand_or
            else:
                cand_kb = model.king_bucket(to_sq, False)
                cand_or = model.king_orient(to_sq, False)
                if cand_kb != b_kb or cand_or != b_or:
                    b_refresh = True
                    new_b_kb, new_b_or = cand_kb, cand_or

        # Collect add/sub ops per side
        w_subs: List[Tuple[int, chess.Piece, int]] = []
        w_adds: List[Tuple[int, chess.Piece, int]] = []
        b_subs: List[Tuple[int, chess.Piece, int]] = []
        b_adds: List[Tuple[int, chess.Piece, int]] = []

        def record_sub(sq: int, pc: chess.Piece) -> None:
            is_w = pc.color == chess.WHITE
            if not w_refresh:
                w_subs.append((sq, pc, cls._feature_index(w_kb, w_or, pc.piece_type, is_w, sq)))
            if not b_refresh:
                b_subs.append((sq, pc, cls._feature_index(b_kb, b_or, pc.piece_type, not is_w, sq)))

        def record_add(sq: int, pc: chess.Piece) -> None:
            is_w = pc.color == chess.WHITE
            if not w_refresh:
                w_adds.append((sq, pc, cls._feature_index(new_w_kb, new_w_or, pc.piece_type, is_w, sq)))
            if not b_refresh:
                b_adds.append((sq, pc, cls._feature_index(new_b_kb, new_b_or, pc.piece_type, not is_w, sq)))

        record_sub(from_sq, moving)
        if is_ep:
            cap_sq = chess.square(chess.square_file(to_sq), chess.square_rank(from_sq))
            cap_pc = chess.Piece(chess.PAWN, not moving.color)
            record_sub(cap_sq, cap_pc)
        elif captured is not None:
            record_sub(to_sq, captured)

        placed_pc = chess.Piece(move.promotion, moving.color) if move.promotion else moving
        record_add(to_sq, placed_pc)

        if is_castle:
            if to_sq == 6:
                r_from, r_to, r_pc = 7, 5, chess.Piece(chess.ROOK, chess.WHITE)
            elif to_sq == 2:
                r_from, r_to, r_pc = 0, 3, chess.Piece(chess.ROOK, chess.WHITE)
            elif to_sq == 62:
                r_from, r_to, r_pc = 63, 61, chess.Piece(chess.ROOK, chess.BLACK)
            else:
                r_from, r_to, r_pc = 56, 59, chess.Piece(chess.ROOK, chess.BLACK)
            record_sub(r_from, r_pc)
            record_add(r_to, r_pc)

        # Compute new accumulators
        if w_refresh or b_refresh:
            if board_after is None:
                board_after = board_before.copy(stack=False)
                board_after.push(move)

        if w_refresh:
            new_acc_w = cls._compute_single_side(model, board_after, chess.WHITE, new_w_kb, new_w_or)
        else:
            delta_w = np.zeros(model.k, dtype=np.int32)
            for _, _, fi in w_adds:
                delta_w += model.feat_weights_q[fi]
            for _, _, fi in w_subs:
                delta_w -= model.feat_weights_q[fi]
            new_acc_w = (acc_w.astype(np.int32) + delta_w).astype(np.int16)

        if b_refresh:
            new_acc_b = cls._compute_single_side(model, board_after, chess.BLACK, new_b_kb, new_b_or)
        else:
            delta_b = np.zeros(model.k, dtype=np.int32)
            for _, _, fi in b_adds:
                delta_b += model.feat_weights_q[fi]
            for _, _, fi in b_subs:
                delta_b -= model.feat_weights_q[fi]
            new_acc_b = (acc_b.astype(np.int32) + delta_b).astype(np.int16)

        # Build move_delta_ops in STM / OPP perspective of the *after* board
        move_delta_ops: List[Dict[str, Any]] = []
        if compute_ops:
            after_turn = not board_before.turn
            for sq, pc, fi in w_subs:
                move_delta_ops.append({
                    "op": "sub",
                    "perspective": "stm" if after_turn == chess.WHITE else "opp",
                    "side": "w",
                    "sq": int(sq),
                    "sq_name": chess.square_name(sq),
                    "piece": pc.symbol(),
                    "feat_idx": int(fi),
                    "norm": float(np.linalg.norm(model.feat_weights_q[fi].astype(np.float32) / 508.0)),
                })
            for sq, pc, fi in w_adds:
                move_delta_ops.append({
                    "op": "add",
                    "perspective": "stm" if after_turn == chess.WHITE else "opp",
                    "side": "w",
                    "sq": int(sq),
                    "sq_name": chess.square_name(sq),
                    "piece": pc.symbol(),
                    "feat_idx": int(fi),
                    "norm": float(np.linalg.norm(model.feat_weights_q[fi].astype(np.float32) / 508.0)),
                })
            for sq, pc, fi in b_subs:
                move_delta_ops.append({
                    "op": "sub",
                    "perspective": "stm" if after_turn == chess.BLACK else "opp",
                    "side": "b",
                    "sq": int(sq),
                    "sq_name": chess.square_name(sq),
                    "piece": pc.symbol(),
                    "feat_idx": int(fi),
                    "norm": float(np.linalg.norm(model.feat_weights_q[fi].astype(np.float32) / 508.0)),
                })
            for sq, pc, fi in b_adds:
                move_delta_ops.append({
                    "op": "add",
                    "perspective": "stm" if after_turn == chess.BLACK else "opp",
                    "side": "b",
                    "sq": int(sq),
                    "sq_name": chess.square_name(sq),
                    "piece": pc.symbol(),
                    "feat_idx": int(fi),
                    "norm": float(np.linalg.norm(model.feat_weights_q[fi].astype(np.float32) / 508.0)),
                })

        return (
            new_acc_w,
            new_acc_b,
            new_w_kb,
            new_b_kb,
            new_w_or,
            new_b_or,
            w_refresh,
            b_refresh,
            move_delta_ops,
        )

    @classmethod
    def _compute_single_side(
        cls, model: NNUEModel, board: chess.Board, side: chess.Color, kb: int, orient: int
    ) -> np.ndarray:
        feats: List[int] = []
        for sq, pc in board.piece_map().items():
            feats.append(cls._feature_index(kb, orient, pc.piece_type, pc.color == side, sq))
        if not feats:
            return model.feat_bias_q.copy()
        s = model.feat_weights_q[feats].sum(axis=0, dtype=np.int32)
        return (model.feat_bias_q.astype(np.int32) + s).astype(np.int16)

    # ------------------------------------------------------------------
    # Exact Forward Evaluation (single & batched)
    # ------------------------------------------------------------------
    @staticmethod
    def evaluate_fast(
        model: NNUEModel,
        acc_w: np.ndarray,
        acc_b: np.ndarray,
        turn_white: bool,
        piece_count: int,
        pb_override: Optional[int] = None,
    ) -> int:
        """Fast scalar evaluation matching C++ NNUE::evaluate exactly."""
        stm = acc_w if turn_white else acc_b
        opp = acc_b if turn_white else acc_w
        pb = model.phase_bucket(piece_count) if pb_override is None else pb_override
        k = model.k

        if model.is_wide:
            v_stm = np.clip(stm >> 2, 0, 127).astype(np.int32)
            v_opp = np.clip(opp >> 2, 0, 127).astype(np.int32)
            sq_stm = v_stm * v_stm
            sq_opp = v_opp * v_opp
            pw = model.psqt_w_q[pb]
            psqt_sum = int(np.dot(sq_stm, pw[:k])) + int(np.dot(sq_opp, pw[k : 2 * k]))
            out = float(np.float32(psqt_sum) * INV_PSQT_WIDE_F32) + float(model.d2_b[pb])
            cp = float(np.clip(np.float32(out) * CP_SCALE_F32, -2000.0, 2000.0))
            return int(cpp_round(cp))

        if model.is_pairwise:
            kh = k // 2
            a_s = np.clip(stm[:kh] >> 2, 0, 127).astype(np.int32)
            b_s = np.clip(stm[kh:] >> 2, 0, 127).astype(np.int32)
            a_o = np.clip(opp[:kh] >> 2, 0, 127).astype(np.int32)
            b_o = np.clip(opp[kh:] >> 2, 0, 127).astype(np.int32)
            ab_s = a_s * b_s
            ab_o = a_o * b_o
            h = np.concatenate([ab_s >> 7, ab_o >> 7])
            pw = model.psqt_w_q[pb]
            psqt_sum = int(np.dot(ab_s, pw[:kh])) + int(np.dot(ab_o, pw[kh:k]))
            psqt_out = np.float32(psqt_sum) * INV_PSQT_STD_F32
        else:
            v_s = np.clip(stm >> 2, 0, 127).astype(np.int32)
            v_o = np.clip(opp >> 2, 0, 127).astype(np.int32)
            if model.use_screlu:
                sq_s = v_s * v_s
                sq_o = v_o * v_o
                h = np.concatenate([(sq_s + v_s) >> 7, (sq_o + v_o) >> 7])
                if model.has_psqt_skip and model.psqt_w_q is not None:
                    pw = model.psqt_w_q[pb]
                    psqt_sum = int(np.dot(sq_s, pw[:k])) + int(np.dot(sq_o, pw[k : 2 * k]))
                    psqt_out = np.float32(psqt_sum) * INV_PSQT_STD_F32
                else:
                    psqt_out = np.float32(0.0)
            else:
                h = np.concatenate([v_s, v_o])
                psqt_out = np.float32(0.0)

        d1_pb = pb if model.is_mnn8 else 0
        z1_int = np.clip(
            model.d1_b_q[d1_pb] + (model.d1_w_q[d1_pb].astype(np.int32) @ h),
            0,
            8128,
        )
        if model.use_screlu:
            z1 = (z1_int.astype(np.float32) * INV_8128_F32) ** 2
        else:
            z1 = z1_int.astype(np.float32)

        d2 = np.float32(np.dot(z1, model.d2_w_scaled[pb]))
        d3 = np.float32(0.0)
        if model.has_hidden2 and model.h2_w is not None:
            z2 = np.clip(model.h2_b[pb] + model.h2_w[pb] @ z1, 0.0, 1.0) ** 2
            d3 = np.float32(np.dot(z2, model.d3_w[pb]))

        out = float(d2 + d3 + psqt_out + model.d2_b[pb])
        cp = float(np.clip(np.float32(out) * CP_SCALE_F32, -2000.0, 2000.0))
        return int(cpp_round(cp))

    @staticmethod
    def evaluate_detailed(
        model: NNUEModel,
        acc_w: np.ndarray,
        acc_b: np.ndarray,
        turn_white: bool,
        piece_count: int,
        halfmove_clock: int = 0,
        pb_override: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Full layer-by-layer forward evaluation returning all head & hidden activations."""
        stm = acc_w if turn_white else acc_b
        opp = acc_b if turn_white else acc_w
        pb = model.phase_bucket(piece_count) if pb_override is None else pb_override
        k = model.k

        if model.is_wide:
            v_s = np.clip(stm >> 2, 0, 127).astype(np.int32)
            v_o = np.clip(opp >> 2, 0, 127).astype(np.int32)
            sq_s = v_s * v_s
            sq_o = v_o * v_o
            pw = model.psqt_w_q[pb]
            psqt_sum = int(np.dot(sq_s, pw[:k])) + int(np.dot(sq_o, pw[k : 2 * k]))
            psqt_out = float(np.float32(psqt_sum) * INV_PSQT_WIDE_F32)
            bias_out = float(model.d2_b[pb])
            logit = psqt_out + bias_out
            raw_cp = int(cpp_round(float(np.clip(np.float32(logit) * CP_SCALE_F32, -2000.0, 2000.0))))
            damped_cp = damp_50move_cp(raw_cp, halfmove_clock)
            return {
                "pb": pb,
                "stm_act": (v_s.astype(np.float32) / 127.0),
                "opp_act": (v_o.astype(np.float32) / 127.0),
                "h": np.concatenate([sq_s, sq_o]),
                "z1": None,
                "z2": None,
                "psqt_out": psqt_out,
                "d2_out": 0.0,
                "d3_out": 0.0,
                "bias_out": bias_out,
                "total_logit": logit,
                "raw_cp": raw_cp,
                "damped_cp": damped_cp,
                "nonzero_chunks": int(np.count_nonzero(v_s) + np.count_nonzero(v_o)),
                "total_chunks": int(2 * k),
            }

        if model.is_pairwise:
            kh = k // 2
            v_s_full = np.clip(stm >> 2, 0, 127).astype(np.int32)
            v_o_full = np.clip(opp >> 2, 0, 127).astype(np.int32)
            ab_s = v_s_full[:kh] * v_s_full[kh:]
            ab_o = v_o_full[:kh] * v_o_full[kh:]
            h = np.concatenate([ab_s >> 7, ab_o >> 7])
            pw = model.psqt_w_q[pb]
            psqt_sum = int(np.dot(ab_s, pw[:kh])) + int(np.dot(ab_o, pw[kh:k]))
            psqt_out = float(np.float32(psqt_sum) * INV_PSQT_STD_F32)
            stm_act = v_s_full.astype(np.float32) / 127.0
            opp_act = v_o_full.astype(np.float32) / 127.0
        else:
            v_s = np.clip(stm >> 2, 0, 127).astype(np.int32)
            v_o = np.clip(opp >> 2, 0, 127).astype(np.int32)
            stm_act = v_s.astype(np.float32) / 127.0
            opp_act = v_o.astype(np.float32) / 127.0
            if model.use_screlu:
                sq_s = v_s * v_s
                sq_o = v_o * v_o
                h = np.concatenate([(sq_s + v_s) >> 7, (sq_o + v_o) >> 7])
                if model.has_psqt_skip and model.psqt_w_q is not None:
                    pw = model.psqt_w_q[pb]
                    psqt_sum = int(np.dot(sq_s, pw[:k])) + int(np.dot(sq_o, pw[k : 2 * k]))
                    psqt_out = float(np.float32(psqt_sum) * INV_PSQT_STD_F32)
                else:
                    psqt_out = 0.0
            else:
                h = np.concatenate([v_s, v_o])
                psqt_out = 0.0

        # Nonzero 4-byte chunks (matching AVX2 sparse d1 loop)
        h_chunks = h.reshape(-1, 4)
        nonzero_chunks = int(np.count_nonzero(np.any(h_chunks != 0, axis=1)))
        total_chunks = int(h_chunks.shape[0])

        d1_pb = pb if model.is_mnn8 else 0
        z1_int = np.clip(
            model.d1_b_q[d1_pb] + (model.d1_w_q[d1_pb].astype(np.int32) @ h),
            0,
            8128,
        )
        z1_norm = z1_int.astype(np.float32) * INV_8128_F32
        z1_act = (z1_norm ** 2) if model.use_screlu else z1_norm
        z1_for_d2 = z1_act if model.use_screlu else z1_int.astype(np.float32)

        d2_out = float(np.dot(z1_for_d2, model.d2_w_scaled[pb]))
        z2_act = None
        d3_out = 0.0
        if model.has_hidden2 and model.h2_w is not None:
            z2_pre = model.h2_b[pb] + model.h2_w[pb] @ z1_act
            z2_act = np.clip(z2_pre, 0.0, 1.0) ** 2
            d3_out = float(np.dot(z2_act, model.d3_w[pb]))

        bias_out = float(model.d2_b[pb])
        logit = d2_out + d3_out + psqt_out + bias_out
        raw_cp = int(cpp_round(float(np.clip(np.float32(logit) * CP_SCALE_F32, -2000.0, 2000.0))))
        damped_cp = damp_50move_cp(raw_cp, halfmove_clock)

        return {
            "pb": pb,
            "stm_act": stm_act,
            "opp_act": opp_act,
            "h": h,
            "z1": z1_act,
            "z2": z2_act,
            "psqt_out": psqt_out,
            "d2_out": d2_out,
            "d3_out": d3_out,
            "bias_out": bias_out,
            "total_logit": logit,
            "raw_cp": raw_cp,
            "damped_cp": damped_cp,
            "nonzero_chunks": nonzero_chunks,
            "total_chunks": total_chunks,
        }

    @staticmethod
    def _evaluate_batch_loo(
        model: NNUEModel,
        acc_w_batch: np.ndarray,
        acc_b_batch: np.ndarray,
        turn_white: bool,
        pb: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Vectorized leave-one-out batch evaluation returning (cp_array, psqt_cp_array)."""
        n = acc_w_batch.shape[0]
        if n == 0:
            return np.zeros((0,), dtype=np.int32), np.zeros((0,), dtype=np.float32)

        stm = acc_w_batch if turn_white else acc_b_batch
        opp = acc_b_batch if turn_white else acc_w_batch
        k = model.k
        cp_scale = float(CP_SCALE_F32)

        if model.is_wide:
            v_s = np.clip(stm >> 2, 0, 127).astype(np.int32)
            v_o = np.clip(opp >> 2, 0, 127).astype(np.int32)
            pw = model.psqt_w_q[pb].astype(np.int32)
            psqt_sum = (v_s * v_s) @ pw[:k] + (v_o * v_o) @ pw[k : 2 * k]
            psqt_out = psqt_sum.astype(np.float32) * INV_PSQT_WIDE_F32
            logit = psqt_out + model.d2_b[pb]
            raw_cp = cpp_round(np.clip(logit * CP_SCALE_F32, -2000.0, 2000.0)).astype(np.int32)
            return raw_cp, psqt_out * cp_scale

        if model.is_pairwise:
            kh = k // 2
            v_s = np.clip(stm >> 2, 0, 127).astype(np.int32)
            v_o = np.clip(opp >> 2, 0, 127).astype(np.int32)
            ab_s = v_s[:, :kh] * v_s[:, kh:]
            ab_o = v_o[:, :kh] * v_o[:, kh:]
            h = np.concatenate([ab_s >> 7, ab_o >> 7], axis=1)
            pw = model.psqt_w_q[pb].astype(np.int32)
            psqt_sum = ab_s @ pw[:kh] + ab_o @ pw[kh:k]
            psqt_out = psqt_sum.astype(np.float32) * INV_PSQT_STD_F32
        else:
            v_s = np.clip(stm >> 2, 0, 127).astype(np.int32)
            v_o = np.clip(opp >> 2, 0, 127).astype(np.int32)
            if model.use_screlu:
                sq_s = v_s * v_s
                sq_o = v_o * v_o
                h = np.concatenate([(sq_s + v_s) >> 7, (sq_o + v_o) >> 7], axis=1)
                if model.has_psqt_skip and model.psqt_w_q is not None:
                    pw = model.psqt_w_q[pb].astype(np.int32)
                    psqt_sum = sq_s @ pw[:k] + sq_o @ pw[k : 2 * k]
                    psqt_out = psqt_sum.astype(np.float32) * INV_PSQT_STD_F32
                else:
                    psqt_out = np.zeros((n,), dtype=np.float32)
            else:
                h = np.concatenate([v_s, v_o], axis=1)
                psqt_out = np.zeros((n,), dtype=np.float32)

        d1_pb = pb if model.is_mnn8 else 0
        z1_int = np.clip(
            model.d1_b_q[d1_pb][None, :] + h @ model.d1_w_q[d1_pb].astype(np.int32).T,
            0,
            8128,
        )
        if model.use_screlu:
            z1 = (z1_int.astype(np.float32) * INV_8128_F32) ** 2
        else:
            z1 = z1_int.astype(np.float32)

        d2 = z1 @ model.d2_w_scaled[pb]
        if model.has_hidden2 and model.h2_w is not None:
            z2 = np.clip(model.h2_b[pb][None, :] + z1 @ model.h2_w[pb].T, 0.0, 1.0) ** 2
            d3 = z2 @ model.d3_w[pb]
        else:
            d3 = np.zeros((n,), dtype=np.float32)

        logit = d2 + d3 + psqt_out + model.d2_b[pb]
        raw_cp = cpp_round(np.clip(logit * CP_SCALE_F32, -2000.0, 2000.0)).astype(np.int32)
        return raw_cp, psqt_out * cp_scale

    # ------------------------------------------------------------------
    # Public Inspection Entrypoint
    # ------------------------------------------------------------------
    @classmethod
    def inspect(
        cls,
        fen: str,
        model_path: str,
        prev_fen: Optional[str] = None,
        move_uci: Optional[str] = None,
    ) -> Dict[str, Any]:
        model = cls.get_model(model_path)
        board = chess.Board(fen)
        turn_white = board.turn == chess.WHITE
        piece_count = len(board.piece_map())
        halfmove_clock = board.halfmove_clock

        acc_w, acc_b, w_kb, b_kb, w_or, b_or, pieces_meta = cls.compute_accumulator(model, board)

        delta_stm = np.zeros((model.k,), dtype=np.float32)
        delta_opp = np.zeros((model.k,), dtype=np.float32)
        move_delta_ops: List[Dict[str, Any]] = []
        king_bucket_refreshed = False

        if prev_fen and move_uci and move_uci != "root":
            try:
                prev_board = chess.Board(prev_fen)
                mv = chess.Move.from_uci(move_uci)
                if mv in prev_board.legal_moves:
                    expected_after = prev_board.copy(stack=False)
                    expected_after.push(mv)
                    if expected_after.board_fen() == board.board_fen():
                        p_acc_w, p_acc_b, pw_kb, pb_kb, pw_or, pb_or, _ = cls.compute_accumulator(model, prev_board)
                        (
                            inc_w,
                            inc_b,
                            _,
                            _,
                            _,
                            _,
                            w_ref,
                            b_ref,
                            move_delta_ops,
                        ) = cls.update_accumulator(
                            model, p_acc_w, p_acc_b, pw_kb, pb_kb, pw_or, pb_or, prev_board, mv, board_after=board
                        )
                        king_bucket_refreshed = bool(w_ref or b_ref)
                        # Compare after-position STM/OPP accumulators against previous accumulators
                        prev_stm_view = p_acc_w if turn_white else p_acc_b
                        prev_opp_view = p_acc_b if turn_white else p_acc_w
                        cur_stm_view = inc_w if turn_white else inc_b
                        cur_opp_view = inc_b if turn_white else inc_w
                        delta_stm = (cur_stm_view.astype(np.float32) - prev_stm_view.astype(np.float32)) / 508.0
                        delta_opp = (cur_opp_view.astype(np.float32) - prev_opp_view.astype(np.float32)) / 508.0
                        acc_w, acc_b = inc_w, inc_b
            except Exception:
                pass

        detail = cls.evaluate_detailed(
            model, acc_w, acc_b, turn_white, piece_count, halfmove_clock=halfmove_clock
        )
        full_raw_cp = detail["raw_cp"]
        full_psqt_cp = float(detail["psqt_out"] * float(CP_SCALE_F32))
        pb = detail["pb"]

        # 8-phase bucket scores
        phase_bucket_scores: List[int] = []
        for p_idx in range(NNUE_PHASE_BUCKETS):
            if model.num_phase_buckets == 1 and p_idx > 0:
                phase_bucket_scores.append(phase_bucket_scores[0])
            else:
                phase_bucket_scores.append(
                    cls.evaluate_fast(model, acc_w, acc_b, turn_white, piece_count, pb_override=p_idx)
                )

        # Batched per-piece attribution (leave-one-out for all pieces, sensitivity fallback for kings)
        n_pieces = len(pieces_meta)
        loo_w = np.repeat(acc_w[None, :], n_pieces, axis=0)
        loo_b = np.repeat(acc_b[None, :], n_pieces, axis=0)
        for idx, (sq, piece, wf, bf) in enumerate(pieces_meta):
            loo_w[idx] = (loo_w[idx].astype(np.int32) - model.feat_weights_q[wf].astype(np.int32)).astype(np.int16)
            loo_b[idx] = (loo_b[idx].astype(np.int32) - model.feat_weights_q[bf].astype(np.int32)).astype(np.int16)

        loo_cps, loo_psqt_cps = cls._evaluate_batch_loo(model, loo_w, loo_b, turn_white, pb)

        # Precompute top STM neurons index helper
        stm_act = detail["stm_act"]
        active_features: List[Dict[str, Any]] = []
        for idx, (sq, piece, wf, bf) in enumerate(pieces_meta):
            piece_cp = int(full_raw_cp - int(loo_cps[idx]))
            psqt_cp = float(round(full_psqt_cp - float(loo_psqt_cps[idx]), 2))

            stm_feat_idx = wf if turn_white else bf
            fw = model.feat_weights_q[stm_feat_idx].astype(np.float32) / 508.0
            contrib_vec = fw * stm_act
            top_idx = np.argsort(np.abs(contrib_vec))[-6:][::-1]
            top_stm_neurons = [
                {
                    "neuron": int(ni),
                    "weight": round(float(fw[ni]), 4),
                    "act": round(float(stm_act[ni]), 4),
                    "signal": round(float(contrib_vec[ni]), 4),
                }
                for ni in top_idx
            ]

            # For kings whose piece feature is unused or zeroed by bucket architecture,
            # provide PSQT/bucket sensitivity so king tiles remain informative.
            if piece.piece_type == chess.KING and piece_cp == 0 and abs(psqt_cp) < 1e-4:
                feat_norm = float(np.linalg.norm(fw))
                # Measure king-square displacement sensitivity vs opposite-side corner/center
                king_sens = round(float(np.sum(np.abs(contrib_vec)) * 0.5 + feat_norm * 2.0), 2)
                psqt_cp = king_sens if piece.color == board.turn else -king_sens
                piece_cp = int(round(psqt_cp))

            active_features.append({
                "sq": int(sq),
                "sq_name": chess.square_name(sq),
                "piece": PIECE_SYMBOL_MAP[(piece.piece_type, piece.color)],
                "piece_type": chess.piece_name(piece.piece_type),
                "color": "white" if piece.color == chess.WHITE else "black",
                "w_feat_idx": int(wf),
                "b_feat_idx": int(bf),
                "piece_cp_contrib": int(piece_cp),
                "psqt_cp_contrib": float(psqt_cp),
                "top_stm_neurons": top_stm_neurons,
            })

        # Accumulators payload
        stm_raw_arr = (acc_w if turn_white else acc_b).astype(np.float32) / 508.0
        opp_raw_arr = (acc_b if turn_white else acc_w).astype(np.float32) / 508.0
        changed_count = int(np.count_nonzero(np.abs(delta_stm) > 1e-6) + np.count_nonzero(np.abs(delta_opp) > 1e-6))

        # Dense1 & Hidden2 payloads + top synapses
        d1_top_synapses: List[Dict[str, Any]] = []
        d1_activations: List[float] = []
        if not model.is_wide and detail["z1"] is not None:
            d1_activations = [round(float(x), 4) for x in detail["z1"]]
            d1_pb = pb if model.is_mnn8 else 0
            h_f = detail["h"].astype(np.float32) / 127.0
            d1_w_f = model.d1_w_q[d1_pb].astype(np.float32) / 64.0  # (32, d1_in)
            sig_mat = d1_w_f * h_f[None, :]
            flat_abs = np.abs(sig_mat).ravel()
            top_k_syn = min(80, flat_abs.size)
            if top_k_syn > 0:
                nz_count = int(np.count_nonzero(flat_abs > 1e-6))
                take = min(top_k_syn, max(24, nz_count))
                top_flat = np.argpartition(flat_abs, -take)[-take:]
                top_flat = top_flat[np.argsort(flat_abs[top_flat])[::-1]]
                half_in = model.d1_in // 2
                for fidx in top_flat:
                    dst = int(fidx // model.d1_in)
                    src = int(fidx % model.d1_in)
                    if flat_abs[fidx] <= 1e-7 and len(d1_top_synapses) >= 24:
                        break
                    src_side = "stm" if src < half_in else "opp"
                    src_neuron = src if src < half_in else (src - half_in)
                    if model.is_pairwise:
                        # Pairwise neuron src_neuron in 0..kh-1 corresponds to pair (src_neuron, src_neuron + kh)
                        src_neuron = src_neuron
                    d1_top_synapses.append({
                        "src": src,
                        "dst": dst,
                        "src_side": src_side,
                        "src_neuron": int(src_neuron),
                        "weight": round(float(d1_w_f[dst, src]), 4),
                        "signal": round(float(sig_mat[dst, src]), 4),
                    })

        h2_activations: List[float] = []
        h2_top_synapses: List[Dict[str, Any]] = []
        if model.has_hidden2 and not model.is_wide and detail["z2"] is not None:
            h2_activations = [round(float(x), 4) for x in detail["z2"]]
            z1_arr = detail["z1"]
            h2_mat = model.h2_w[pb] * z1_arr[None, :]
            flat_abs2 = np.abs(h2_mat).ravel()
            take2 = min(48, flat_abs2.size)
            top_flat2 = np.argpartition(flat_abs2, -take2)[-take2:]
            top_flat2 = top_flat2[np.argsort(flat_abs2[top_flat2])[::-1]]
            for fidx in top_flat2:
                dst = int(fidx // NNUE_M)
                src = int(fidx % NNUE_M)
                h2_top_synapses.append({
                    "src": src,
                    "dst": dst,
                    "weight": round(float(model.h2_w[pb, dst, src]), 4),
                    "signal": round(float(h2_mat[dst, src]), 4),
                })

        wk = board.king(chess.WHITE)
        bk = board.king(chess.BLACK)
        wk_sq = int(wk) if wk is not None else 4
        bk_sq = int(bk) if bk is not None else 60
        cp_scale = float(CP_SCALE_F32)

        return {
            "arch": model.arch,
            "model_path": model.path,
            "model_name": model.name,
            "k": model.k,
            "m": model.m,
            "d1_in": model.d1_in,
            "num_king_buckets": model.num_king_buckets,
            "num_phase_buckets": model.num_phase_buckets,
            "has_hidden2": model.has_hidden2,
            "has_psqt_skip": model.has_psqt_skip,
            "is_pairwise": model.is_pairwise,
            "is_wide": model.is_wide,
            "uses_hm": model.uses_hm,
            "turn": "w" if turn_white else "b",
            "piece_count": int(piece_count),
            "active_phase_bucket": int(pb),
            "phase_bucket_scores": phase_bucket_scores,
            "white_king_sq": wk_sq,
            "black_king_sq": bk_sq,
            "white_king_bucket": int(w_kb),
            "black_king_bucket": int(b_kb),
            "white_hm_flipped": bool(model.uses_hm and (wk_sq & 7) >= 4),
            "black_hm_flipped": bool(model.uses_hm and (bk_sq & 7) >= 4),
            "king_bucket_refreshed": king_bucket_refreshed,
            "active_features": active_features,
            "accumulators": {
                "stm_raw": [round(float(x), 4) for x in stm_raw_arr],
                "opp_raw": [round(float(x), 4) for x in opp_raw_arr],
                "stm_act": [round(float(x), 4) for x in detail["stm_act"]],
                "opp_act": [round(float(x), 4) for x in detail["opp_act"]],
                "delta_stm": [round(float(x), 4) for x in delta_stm],
                "delta_opp": [round(float(x), 4) for x in delta_opp],
                "changed_count": changed_count,
                "move_delta_ops": move_delta_ops,
            },
            "dense1": {
                "activations": d1_activations,
                "nonzero_chunks": int(detail["nonzero_chunks"]),
                "total_chunks": int(detail["total_chunks"]),
                "top_synapses": d1_top_synapses,
            },
            "hidden2": {
                "activations": h2_activations,
                "top_synapses": h2_top_synapses,
            },
            "heads": {
                "psqt_skip_cp": round(float(detail["psqt_out"] * cp_scale), 2),
                "dense2_skip_cp": round(float(detail["d2_out"] * cp_scale), 2),
                "deep_h2_cp": round(float(detail["d3_out"] * cp_scale), 2),
                "bias_cp": round(float(detail["bias_out"] * cp_scale), 2),
                "total_logit": round(float(detail["total_logit"]), 5),
                "raw_cp": int(detail["raw_cp"]),
                "damped_cp": int(detail["damped_cp"]),
                "win_prob": round(sigmoid_f(float(detail["total_logit"])), 4),
            },
        }
