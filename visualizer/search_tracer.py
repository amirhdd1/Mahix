# Copyright (C) 2026 Amirhossein Haddadi
# SPDX-License-Identifier: GPL-3.0-only
"""Traced Alpha-Beta PVS search mirroring C++ `search.cpp` + native DLL verdict.

Includes:
- Exact SearchTuningParams, s_lmr_fp[64][64], VICTIM_SCORES, SEE_PIECE_VALUES, see_ge()
- 4-component CorrHist (pawn, white non-pawn, black non-pawn, 2-ply continuation)
- Killers, Countermoves, History (with pawn threat indexing), 1/2/4/6-ply Continuation History, Capture History
- Transposition Table (EXACT/LOWER/UPPER, tt_move, tt_pv, static_eval)
- Staged Move Ordering (PICK_TT, PICK_GOOD_CAPS, PICK_REFUTATIONS, PICK_QUIETS, PICK_BAD_CAPS, EVASIONS)
- Iterative Deepening (1..depth), Aspiration Windows (delta=14), Check Extension, IIR,
  Razoring, RFP, NMP, ProbCut, LMP, History Pruning, FP, SEE Pruning, LMR + Re-Search,
  and QSearch (stand-pat, Delta pruning, SEE>=0 captures, qply-0 quiet checks, QSearch futility)
- Incremental NNUE accumulators per ply for fast execution (< 500ms at depth=3, max_nodes=280)
- Native C++ DLL verification under a module-level threading.Lock()
"""

from __future__ import annotations

import ctypes
import math
import os
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import chess
import numpy as np

from .nnue_inspector import CP_SCALE_F32, NNUEInspector, NNUEModel, damp_50move_cp

INF = 32000
VALUE_NONE = 32001
MATE_SCORE = 30000
MAX_PLY = 128
MATE_IN_MAX_PLY = MATE_SCORE - 200
TB_WIN_SCORE = 20000
TB_WIN_IN_MAX_PLY = TB_WIN_SCORE - MAX_PLY

FLAG_EXACT = 0
FLAG_LOWERBOUND = 1
FLAG_UPPERBOUND = 2

# Index by chess.PieceType (1..6)
VICTIM_SCORES = (0, 100, 300, 320, 500, 900, 10000)
SEE_PIECE_VALUES = (0, 100, 300, 300, 500, 900, 10000)


@dataclass(frozen=True)
class SearchTuningParams:
    rfp_improving: int = 57
    rfp_non_improving: int = 80
    razor_margin: int = 256
    nmp_divisor: int = 161
    lmp_base: int = 2
    hist_pruning_margin: int = 6175
    futility_base: int = 72
    futility_slope: int = 76
    futility_improving_slope: int = 93
    see_quiet_margin: int = 72
    see_capture_margin: int = 33
    singular_margin: int = 1
    lmr_divisor: int = 226
    aspiration_delta: int = 14


DEFAULT_TUNE = SearchTuningParams()


def _build_lmr_table(lmr_divisor: int = DEFAULT_TUNE.lmr_divisor) -> List[List[int]]:
    div = max(0.50, float(lmr_divisor) / 100.0)
    tbl = [[0] * 64 for _ in range(64)]
    for d in range(1, 64):
        ld = math.log(d)
        for m in range(1, 64):
            tbl[d][m] = int(1024.0 * (0.75 + ld * math.log(m) / div))
    return tbl


S_LMR_FP = _build_lmr_table()

# File masks for fast pawn threat bitboard calculation
BB_NOT_FILE_A = ~chess.BB_FILE_A & chess.BB_ALL
BB_NOT_FILE_H = ~chess.BB_FILE_H & chess.BB_ALL
BB_RANK_2 = chess.BB_RANK_2
BB_RANK_7 = chess.BB_RANK_7


def _lsb(bb: int) -> int:
    return (bb & -bb).bit_length() - 1


def _popcount(bb: int) -> int:
    return bb.bit_count()


def _enemy_pawn_attacks_bb(board: chess.Board, us: chess.Color) -> int:
    ep = board.pawns & board.occupied_co[not us]
    if us == chess.WHITE:
        return ((ep & BB_NOT_FILE_A) >> 9) | ((ep & BB_NOT_FILE_H) >> 7)
    return ((ep & BB_NOT_FILE_A) << 7) | ((ep & BB_NOT_FILE_H) << 9)


def _piece_code(piece: Optional[chess.Piece]) -> int:
    if piece is None:
        return 0
    return piece.piece_type if piece.color == chess.WHITE else (piece.piece_type + 6)


def _pawn_hist_idx(board: chess.Board) -> int:
    return hash((board.pawns & board.occupied_co[chess.WHITE], board.pawns & board.occupied_co[chess.BLACK])) & 511


def _pawn_corr_idx(board: chess.Board) -> int:
    return hash((board.pawns & board.occupied_co[chess.WHITE], board.pawns & board.occupied_co[chess.BLACK])) & 16383


def _nonpawn_corr_idx(board: chess.Board, color: chess.Color) -> int:
    c_bb = board.occupied_co[color]
    return hash((
        board.knights & c_bb,
        board.bishops & c_bb,
        board.rooks & c_bb,
        board.queens & c_bb,
        board.kings & c_bb,
    )) & 16383


def _minor_corr_idx(board: chess.Board) -> int:
    w = board.occupied_co[chess.WHITE]
    b = board.occupied_co[chess.BLACK]
    return hash((
        board.knights & w, board.knights & b,
        board.bishops & w, board.bishops & b,
        board.kings & w, board.kings & b,
    )) & 16383


def _major_corr_idx(board: chess.Board) -> int:
    w = board.occupied_co[chess.WHITE]
    b = board.occupied_co[chess.BLACK]
    return hash((
        board.rooks & w, board.rooks & b,
        board.queens & w, board.queens & b,
        board.kings & w, board.kings & b,
    )) & 16383


def _apply_history_gravity(entry: int, delta: int) -> int:
    max_h = 16384
    clamped = max(-max_h, min(max_h, delta))
    return int(entry + clamped - int(entry * abs(clamped) / max_h))


def _apply_corrhist_gravity(entry: int, bonus: int) -> int:
    max_c = 16384
    clamped = max(-4096, min(4096, bonus))
    nxt = int(entry + clamped - int(entry * abs(clamped) / max_c))
    return max(-max_c, min(max_c, nxt))


def see_ge(board: chess.Board, move: chess.Move, threshold: int = 0) -> bool:
    """Exact Static Exchange Evaluation matching search.cpp lines 478-588."""
    if board.is_castling(move):
        return 0 >= threshold

    from_sq = move.from_square
    to_sq = move.to_square
    us = board.turn
    mover = board.piece_at(from_sq)
    if mover is None:
        return 0 >= threshold
    target = board.piece_at(to_sq)
    is_ep = board.is_en_passant(move)

    captured_type = chess.PAWN if is_ep else (target.piece_type if target is not None else 0)
    is_promo = move.promotion is not None
    promo_pt = move.promotion if is_promo else 0

    p0 = SEE_PIECE_VALUES[captured_type] + (
        (SEE_PIECE_VALUES[promo_pt] - SEE_PIECE_VALUES[chess.PAWN]) if is_promo else 0
    )
    swap = p0 - threshold
    if swap < 0:
        return False

    cur_target_val = SEE_PIECE_VALUES[promo_pt] if is_promo else SEE_PIECE_VALUES[mover.piece_type]
    if swap - cur_target_val >= 0:
        return True

    occ = board.occupied ^ (1 << from_sq)
    if is_ep:
        ep_sq = chess.square(chess.square_file(to_sq), chess.square_rank(from_sq))
        occ ^= (1 << ep_sq)

    diag_sliders = board.bishops | board.queens
    ortho_sliders = board.rooks | board.queens

    attackers = (
        (chess.BB_PAWN_ATTACKS[chess.BLACK][to_sq] & board.pawns & board.occupied_co[chess.WHITE])
        | (chess.BB_PAWN_ATTACKS[chess.WHITE][to_sq] & board.pawns & board.occupied_co[chess.BLACK])
        | (chess.BB_KNIGHT_ATTACKS[to_sq] & board.knights)
        | (chess.BB_DIAG_ATTACKS[to_sq][chess.BB_DIAG_MASKS[to_sq] & occ] & diag_sliders)
        | ((chess.BB_RANK_ATTACKS[to_sq][chess.BB_RANK_MASKS[to_sq] & occ]
            | chess.BB_FILE_ATTACKS[to_sq][chess.BB_FILE_MASKS[to_sq] & occ]) & ortho_sliders)
        | (chess.BB_KING_ATTACKS[to_sq] & board.kings)
    ) & occ

    res = True
    side = not us
    to_rank = chess.square_rank(to_sq)
    is_promo_rank = (to_rank == 0 or to_rank == 7)

    pawns = board.pawns
    knights = board.knights
    bishops = board.bishops
    rooks = board.rooks
    queens = board.queens

    while True:
        side_occ = board.occupied_co[side] & occ
        my_att = attackers & side_occ
        if not my_att:
            break

        bb = my_att & pawns
        if bb:
            next_from = _lsb(bb)
            lva = chess.PAWN
        elif (bb := my_att & knights):
            next_from = _lsb(bb)
            lva = chess.KNIGHT
        elif (bb := my_att & bishops):
            next_from = _lsb(bb)
            lva = chess.BISHOP
        elif (bb := my_att & rooks):
            next_from = _lsb(bb)
            lva = chess.ROOK
        elif (bb := my_att & queens):
            next_from = _lsb(bb)
            lva = chess.QUEEN
        else:
            opp_occ = board.occupied_co[not side] & occ
            if (attackers & opp_occ) != 0:
                break
            next_from = _lsb(my_att)
            lva = chess.KING

        sub_promo = (lva == chess.PAWN and is_promo_rank)
        pk = cur_target_val + ((SEE_PIECE_VALUES[chess.QUEEN] - SEE_PIECE_VALUES[chess.PAWN]) if sub_promo else 0)
        swap = pk - swap - 1
        if swap < 0:
            break
        res = not res
        cur_target_val = SEE_PIECE_VALUES[chess.QUEEN] if sub_promo else SEE_PIECE_VALUES[lva]

        occ ^= (1 << next_from)
        if lva in (chess.PAWN, chess.BISHOP, chess.QUEEN, chess.KING):
            attackers |= chess.BB_DIAG_ATTACKS[to_sq][chess.BB_DIAG_MASKS[to_sq] & occ] & diag_sliders
        if lva in (chess.ROOK, chess.QUEEN, chess.KING):
            attackers |= (
                chess.BB_RANK_ATTACKS[to_sq][chess.BB_RANK_MASKS[to_sq] & occ]
                | chess.BB_FILE_ATTACKS[to_sq][chess.BB_FILE_MASKS[to_sq] & occ]
            ) & ortho_sliders
        attackers &= occ
        side = not side

    return res


def _evaluate_mopup_or_nnue(
    board: chess.Board,
    model: NNUEModel,
    acc_w: np.ndarray,
    acc_b: np.ndarray,
    need_summary: bool = True,
) -> Tuple[int, Dict[str, Any]]:
    """Mirror SearchEngine::evaluate_nnue_node (search.cpp:661-707) + return nnue_summary."""
    piece_count = _popcount(board.occupied)
    pb = model.phase_bucket(piece_count)
    turn_white = board.turn == chess.WHITE
    if need_summary:
        detail = NNUEInspector.evaluate_detailed(
            model, acc_w, acc_b, turn_white, piece_count, halfmove_clock=0, pb_override=pb
        )
        cp_scale = float(CP_SCALE_F32)
        raw_nnue = int(detail["raw_cp"])
        summary = {
            "raw_cp": raw_nnue,
            "psqt_cp": round(float(detail["psqt_out"] * cp_scale), 2),
            "dense2_cp": round(float(detail["d2_out"] * cp_scale), 2),
            "deep_cp": round(float(detail["d3_out"] * cp_scale), 2),
            "phase_bucket": int(pb),
        }
    else:
        raw_nnue = NNUEInspector.evaluate_fast(
            model, acc_w, acc_b, turn_white, piece_count, pb_override=pb
        )
        summary = {"raw_cp": raw_nnue, "psqt_cp": 0.0, "dense2_cp": 0.0, "deep_cp": 0.0, "phase_bucket": int(pb)}

    w_all = board.occupied_co[chess.WHITE]
    b_all = board.occupied_co[chess.BLACK]
    if (b_all & (b_all - 1)) == 0 and (w_all & (w_all - 1)) != 0:
        w_q = _popcount(board.queens & w_all)
        w_r = _popcount(board.rooks & w_all)
        w_b = _popcount(board.bishops & w_all)
        w_n = _popcount(board.knights & w_all)
        if w_q or w_r or w_b >= 2 or (w_b and w_n):
            w_p = _popcount(board.pawns & w_all)
            w_mat = 100 * w_p + 320 * w_n + 340 * w_b + 500 * w_r + 950 * w_q
            bk = board.king(chess.BLACK) or 0
            wk = board.king(chess.WHITE) or 0
            bk_f, bk_r = bk & 7, bk >> 3
            wk_f, wk_r = wk & 7, wk >> 3
            center_dist = max(abs(2 * bk_f - 7), abs(2 * bk_r - 7))
            king_dist = max(abs(wk_f - bk_f), abs(wk_r - bk_r))
            sc = 1500 + w_mat + center_dist * 45 + (7 - king_dist) * 35
            return (sc if turn_white else -sc), summary
    elif (w_all & (w_all - 1)) == 0 and (b_all & (b_all - 1)) != 0:
        b_q = _popcount(board.queens & b_all)
        b_r = _popcount(board.rooks & b_all)
        b_b = _popcount(board.bishops & b_all)
        b_n = _popcount(board.knights & b_all)
        if b_q or b_r or b_b >= 2 or (b_b and b_n):
            b_p = _popcount(board.pawns & b_all)
            b_mat = 100 * b_p + 320 * b_n + 340 * b_b + 500 * b_r + 950 * b_q
            wk = board.king(chess.WHITE) or 0
            bk = board.king(chess.BLACK) or 0
            wk_f, wk_r = wk & 7, wk >> 3
            bk_f, bk_r = bk & 7, bk >> 3
            center_dist = max(abs(2 * wk_f - 7), abs(2 * wk_r - 7))
            king_dist = max(abs(wk_f - bk_f), abs(wk_r - bk_r))
            sc = 1500 + b_mat + center_dist * 45 + (7 - king_dist) * 35
            return (sc if not turn_white else -sc), summary

    return raw_nnue, summary


@dataclass
class _TTEntry:
    depth: int
    flag: int
    score: int
    best_move: Optional[chess.Move]
    tt_pv: bool
    static_eval: int
    gen: int = 0


class _AccFrame:
    __slots__ = ("acc_w", "acc_b", "w_kb", "b_kb", "w_or", "b_or", "refreshed")

    def __init__(self, acc_w: np.ndarray, acc_b: np.ndarray, w_kb: int, b_kb: int, w_or: int, b_or: int, refreshed: bool = False):
        self.acc_w = acc_w
        self.acc_b = acc_b
        self.w_kb = w_kb
        self.b_kb = b_kb
        self.w_or = w_or
        self.b_or = b_or
        self.refreshed = refreshed


class SearchTracer:
    """Traces Mahix Alpha-Beta PVS search with incremental NNUE + full C++ parity heuristics."""

    def __init__(self, model: NNUEModel, max_nodes: int = 280):
        self.model = model
        self.max_nodes = max(32, int(max_nodes))
        self.tune = DEFAULT_TUNE

        self.tt: Dict[Any, _TTEntry] = {}
        self.tt_gen: int = 0
        self.killers: List[List[Optional[chess.Move]]] = [[None, None] for _ in range(MAX_PLY)]
        self.countermoves: Dict[Tuple[int, int], chess.Move] = {}
        self.history: Dict[Tuple[int, int, int, int, int], int] = {}
        self.pawn_history: Dict[Tuple[int, int, int], int] = {}
        self.cont_history: Dict[Tuple[int, int, int, int], int] = {}
        self.cap_history: Dict[Tuple[int, int, int], int] = {}
        self.pawn_corrhist: List[Dict[int, int]] = [{}, {}]
        self.nonpawn_corrhist: List[List[Dict[int, int]]] = [[{}, {}], [{}, {}]]
        self.minor_corrhist: List[Dict[int, int]] = [{}, {}]
        self.major_corrhist: List[Dict[int, int]] = [{}, {}]
        self.cont_corrhist: Dict[Tuple[int, int, int, int], int] = {}

        self.move_stack: List[Optional[chess.Move]] = [None] * MAX_PLY
        self.piece_stack: List[int] = [0] * MAX_PLY
        self.static_eval_stack: List[int] = [VALUE_NONE] * MAX_PLY
        self.double_ext_stack: List[int] = [0] * MAX_PLY
        self.quiet_hist_key_stack: List[Optional[Tuple[int, int, int, int, int]]] = [None] * MAX_PLY
        self.nmp_verif_ply: int = -1

        self.nodes_searched = 0
        self.qnodes_searched = 0
        self.tracing_active = False
        self.traced_real_nodes = 0
        self.nodes_list: List[Dict[str, Any]] = []
        self.events: List[Dict[str, Any]] = []
        self.telemetry: Dict[str, int] = {
            "tt_hits": 0,
            "tt_cutoffs": 0,
            "mdp": 0,
            "razor": 0,
            "rfp": 0,
            "nmp": 0,
            "probcut": 0,
            "lmp": 0,
            "hist": 0,
            "fp": 0,
            "see": 0,
            "delta": 0,
            "beta_cut": 0,
            "lmr": 0,
            "lmr_researches": 0,
            "check_ext": 0,
            "qsearch_nodes": 0,
            "iir": 0,
        }
        self._iter_depth = 1
        self._root_move_stats: Dict[str, Dict[str, Any]] = {}

    # ------------------------------------------------------------------
    # TT & Heuristic helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _tt_score_to_search(score: int, ply: int) -> int:
        if score >= MATE_IN_MAX_PLY:
            return score - ply
        if score <= -MATE_IN_MAX_PLY:
            return score + ply
        return score

    @staticmethod
    def _search_score_to_tt(score: int, ply: int) -> int:
        if score >= MATE_IN_MAX_PLY:
            return score + ply
        if score <= -MATE_IN_MAX_PLY:
            return score - ply
        return score

    def _tt_probe(self, board: chess.Board, ply: int) -> Optional[Tuple[_TTEntry, int]]:
        entry = self.tt.get(board._transposition_key())
        if entry is None:
            return None
        return entry, self._tt_score_to_search(entry.score, ply)

    def _tt_store(
        self,
        board: chess.Board,
        depth: int,
        flag: int,
        score: int,
        best_move: Optional[chess.Move],
        ply: int,
        tt_pv: bool,
        static_eval: int = VALUE_NONE,
    ) -> None:
        key = board._transposition_key()
        existing = self.tt.get(key)
        if existing is not None:
            if best_move is None:
                best_move = existing.best_move
            if static_eval == VALUE_NONE:
                static_eval = existing.static_eval
            rel_age = (self.tt_gen - existing.gen) & 63
            if (existing.depth - 8 * rel_age) > depth and flag != FLAG_EXACT:
                return
        self.tt[key] = _TTEntry(
            depth=depth,
            flag=flag,
            score=self._search_score_to_tt(score, ply),
            best_move=best_move,
            tt_pv=tt_pv,
            static_eval=static_eval,
            gen=self.tt_gen,
        )

    def _update_pawn_history(self, board: chess.Board, mover_code: int, to_sq: int, bonus: int) -> None:
        if mover_code == 0:
            return
        pk = (_pawn_hist_idx(board), mover_code, to_sq)
        self.pawn_history[pk] = _apply_history_gravity(self.pawn_history.get(pk, 0), bonus)

    def _get_cont_history(self, board: chess.Board, ply: int, mover_code: int, to_sq: int) -> int:
        if mover_code == 0:
            return 0
        total = self.pawn_history.get((_pawn_hist_idx(board), mover_code, to_sq), 0)
        for offset, div in ((1, 1), (2, 1), (4, 2), (6, 4)):
            idx_p = ply - offset
            if idx_p >= 0:
                pm = self.move_stack[idx_p]
                pp = self.piece_stack[idx_p]
                if pm is not None and pp != 0:
                    val = self.cont_history.get((pp, pm.to_square, mover_code, to_sq), 0)
                    total += int(val / div) if div > 1 else val
        return total

    def _update_cont_history(self, ply: int, mover_code: int, to_sq: int, bonus: int) -> None:
        if mover_code == 0:
            return
        for offset, div in ((1, 1), (2, 1), (4, 2), (6, 4)):
            idx_p = ply - offset
            if idx_p >= 0:
                pm = self.move_stack[idx_p]
                pp = self.piece_stack[idx_p]
                if pm is not None and pp != 0:
                    k = (pp, pm.to_square, mover_code, to_sq)
                    b = int(bonus / div) if div > 1 else bonus
                    self.cont_history[k] = _apply_history_gravity(self.cont_history.get(k, 0), b)

    def _score_quiet_base(self, board: chess.Board, move: chess.Move, ply: int, threats: int) -> int:
        if ply < MAX_PLY:
            if move == self.killers[ply][0]:
                return 900000
            if move == self.killers[ply][1]:
                return 800000
        if 0 < ply < MAX_PLY:
            prev = self.move_stack[ply - 1]
            prev_pc = self.piece_stack[ply - 1]
            if prev is not None and prev_pc != 0 and move == self.countermoves.get((prev_pc, prev.to_square)):
                return 750000
        from_sq = move.from_square
        to_sq = move.to_square
        mover_code = _piece_code(board.piece_at(from_sq))
        c = 0 if board.turn == chess.WHITE else 1
        fa = 1 if (threats & (1 << from_sq)) else 0
        ta = 1 if (threats & (1 << to_sq)) else 0
        hist = self.history.get((c, from_sq, to_sq, fa, ta), 0) + self._get_cont_history(board, ply, mover_code, to_sq)
        return hist

    def _score_move(self, board: chess.Board, move: chess.Move, tt_move: Optional[chess.Move], ply: int, threats: int) -> Tuple[int, str, bool]:
        if tt_move is not None and move == tt_move:
            return 10000000, "PICK_TT", True

        target_piece = board.piece_at(move.to_square)
        if move.promotion is not None:
            v_val = VICTIM_SCORES[target_piece.piece_type] if target_piece is not None else 0
            if move.promotion == chess.QUEEN:
                sc = (9000000 + v_val) if target_piece is not None else 8000000
                return sc, "PICK_GOOD_CAPS", see_ge(board, move, 0)
            if move.promotion == chess.KNIGHT:
                return 920000 + v_val, "PICK_GOOD_CAPS", see_ge(board, move, 0)
            return -3000000 + v_val, "PICK_BAD_CAPS", False

        is_ep = board.is_en_passant(move)
        if target_piece is not None or is_ep:
            mover = board.piece_at(move.from_square)
            mover_code = _piece_code(mover)
            victim = chess.PAWN if is_ep else target_piece.piece_type
            attacker = mover.piece_type if mover is not None else chess.PAWN
            mvv_lva = VICTIM_SCORES[victim] * 10 - VICTIM_SCORES[attacker]
            raw_cap_h = self.cap_history.get((mover_code, move.to_square, victim), 0)
            cap_h = int(raw_cap_h / 16)
            thresh = 0
            if SEE_PIECE_VALUES[victim] >= SEE_PIECE_VALUES[attacker] and raw_cap_h < -1024:
                thresh = int(-raw_cap_h / 32)
            see_ok = see_ge(board, move, thresh)
            if see_ok:
                return 2000000 + mvv_lva + cap_h, "PICK_GOOD_CAPS", True
            return 2000000 + mvv_lva + cap_h - 2500000, "PICK_BAD_CAPS", False

        if board.gives_check(move):
            see_ok = see_ge(board, move, 0)
            if see_ok:
                return 950000, "PICK_GOOD_CAPS", True

        if ply < MAX_PLY:
            if move == self.killers[ply][0]:
                return 900000, "PICK_REFUTATIONS", True
            if move == self.killers[ply][1]:
                return 800000, "PICK_REFUTATIONS", True
        if 0 < ply < MAX_PLY:
            prev = self.move_stack[ply - 1]
            prev_pc = self.piece_stack[ply - 1]
            if prev is not None and prev_pc != 0 and move == self.countermoves.get((prev_pc, prev.to_square)):
                return 750000, "PICK_REFUTATIONS", True

        sc = self._score_quiet_base(board, move, ply, threats)
        return sc, "PICK_QUIETS", True

    def _order_moves_staged(
        self, board: chess.Board, legal_moves: List[chess.Move], tt_move: Optional[chess.Move], ply: int
    ) -> List[Tuple[chess.Move, int, str, bool]]:
        threats = _enemy_pawn_attacks_bb(board, board.turn)
        items = []
        for m in legal_moves:
            sc, stage, see_ok = self._score_move(board, m, tt_move, ply, threats)
            items.append((m, sc, stage, see_ok))
        items.sort(key=lambda x: x[1], reverse=True)
        return items

    # ------------------------------------------------------------------
    # Tracing helpers
    # ------------------------------------------------------------------
    def _emit_event(
        self,
        node_id: int,
        event_type: str,
        move_san: str,
        alpha: int,
        beta: int,
        score: int,
        gate: Optional[str],
        caption: str,
    ) -> None:
        if not self.tracing_active:
            return
        self.events.append({
            "seq": len(self.events),
            "node_id": node_id,
            "iter_depth": self._iter_depth,
            "event_type": event_type,
            "move_san": move_san,
            "alpha": int(alpha),
            "beta": int(beta),
            "score": int(score),
            "gate": gate,
            "caption": caption,
        })

    def _add_node(
        self,
        parent_id: Optional[int],
        depth: int,
        ply: int,
        move_uci: str,
        move_san: str,
        fen: str,
        turn: str,
        node_type: str,
        alpha: int,
        beta: int,
        score: int,
        static_eval: int,
        raw_nnue_eval: int,
        corrhist_delta: int,
        improving: bool,
        order_stage: str,
        order_score: int,
        pruning_gate: Optional[str],
        pruning_detail: str,
        lmr_r: int,
        lmr_researched: bool,
        extended: int,
        is_pv: bool,
        king_bucket_refreshed: bool,
        move_order_table: List[Dict[str, Any]],
        nnue_summary: Dict[str, Any],
        is_stub: bool = False,
    ) -> int:
        nid = len(self.nodes_list)
        node = {
            "id": nid,
            "parent_id": parent_id,
            "depth": int(depth),
            "ply": int(ply),
            "iter_depth": int(self._iter_depth),
            "move_uci": move_uci,
            "move_san": move_san,
            "fen": fen,
            "turn": turn,
            "node_type": node_type,
            "alpha": int(alpha),
            "beta": int(beta),
            "score": int(score),
            "static_eval": int(static_eval),
            "raw_nnue_eval": int(raw_nnue_eval),
            "corrhist_delta": int(corrhist_delta),
            "improving": bool(improving),
            "order_stage": order_stage,
            "order_score": int(order_score),
            "pruning_gate": pruning_gate,
            "pruning_detail": pruning_detail,
            "lmr_r": int(lmr_r),
            "lmr_researched": bool(lmr_researched),
            "extended": int(extended),
            "is_pv": bool(is_pv),
            "children_ids": [],
            "king_bucket_refreshed": bool(king_bucket_refreshed),
            "move_order_table": move_order_table,
            "nnue_summary": nnue_summary,
        }
        self.nodes_list.append(node)
        if parent_id is not None and 0 <= parent_id < len(self.nodes_list):
            self.nodes_list[parent_id]["children_ids"].append(nid)
        if not is_stub:
            self.traced_real_nodes += 1
        return nid

    def _can_trace_real_node(self) -> bool:
        return self.tracing_active and self.traced_real_nodes < self.max_nodes

    def _push_acc(self, acc_frame: _AccFrame, board_before: chess.Board, move: chess.Move, board_after: chess.Board) -> _AccFrame:
        nw, nb, nwk, nbk, nwo, nbo, wr, br, _ = NNUEInspector.update_accumulator(
            self.model,
            acc_frame.acc_w,
            acc_frame.acc_b,
            acc_frame.w_kb,
            acc_frame.b_kb,
            acc_frame.w_or,
            acc_frame.b_or,
            board_before,
            move,
            board_after=board_after,
            compute_ops=False,
        )
        return _AccFrame(nw, nb, nwk, nbk, nwo, nbo, refreshed=(wr or br))

    # ------------------------------------------------------------------
    # Static Eval + CorrHist
    # ------------------------------------------------------------------
    def _compute_static_eval(
        self,
        board: chess.Board,
        ply: int,
        acc_frame: _AccFrame,
        tt_entry: Optional[_TTEntry],
        tt_val: int,
        need_summary: bool = True,
    ) -> Tuple[int, int, int, int, Dict[str, Any]]:
        """Returns (raw_nnue_eval, static_eval, eval_refined, corr_delta, nnue_summary)."""
        us_idx = 0 if board.turn == chess.WHITE else 1
        raw_static, nnue_summary = _evaluate_mopup_or_nnue(
            board, self.model, acc_frame.acc_w, acc_frame.acc_b, need_summary=need_summary
        )
        if tt_entry is not None and tt_entry.static_eval != VALUE_NONE:
            raw_static = tt_entry.static_eval

        static_eval = damp_50move_cp(raw_static, board.halfmove_clock)
        corr_delta = 0
        if abs(raw_static) < 3000:
            p_idx = _pawn_corr_idx(board)
            w_idx = _nonpawn_corr_idx(board, chess.WHITE)
            b_idx = _nonpawn_corr_idx(board, chess.BLACK)
            minor_idx = _minor_corr_idx(board)
            major_idx = _major_corr_idx(board)
            cont_c = 0
            if 2 <= ply < MAX_PLY:
                pm1, pp1 = self.move_stack[ply - 1], self.piece_stack[ply - 1]
                pm2, pp2 = self.move_stack[ply - 2], self.piece_stack[ply - 2]
                if pm1 is not None and pp1 != 0 and pm2 is not None and pp2 != 0:
                    cont_c = self.cont_corrhist.get((pp2, pm2.to_square, pp1, pm1.to_square), 0)
            raw_corr = (
                self.pawn_corrhist[us_idx].get(p_idx, 0)
                + self.nonpawn_corrhist[us_idx][0].get(w_idx, 0)
                + self.nonpawn_corrhist[us_idx][1].get(b_idx, 0)
                + self.minor_corrhist[us_idx].get(minor_idx, 0)
                + self.major_corrhist[us_idx].get(major_idx, 0)
                + cont_c
            )
            corr_val = max(-256, min(256, int(raw_corr / 256)))
            corr_delta = corr_val
            static_eval = max(-TB_WIN_IN_MAX_PLY + 1, min(TB_WIN_IN_MAX_PLY - 1, static_eval + corr_val))

        eval_refined = static_eval
        if tt_entry is not None and abs(tt_val) < TB_WIN_IN_MAX_PLY:
            if (
                tt_entry.flag == FLAG_EXACT
                or (tt_entry.flag == FLAG_LOWERBOUND and tt_val > eval_refined)
                or (tt_entry.flag == FLAG_UPPERBOUND and tt_val < eval_refined)
            ):
                eval_refined = tt_val

        return raw_static, static_eval, eval_refined, corr_delta, nnue_summary

    def _update_corrhist(self, board: chess.Board, ply: int, depth: int, flag: int, best_score: int, static_eval: int, raw_static: int, best_move: Optional[chess.Move]) -> None:
        if abs(raw_static) >= 3000 or abs(best_score) >= TB_WIN_IN_MAX_PLY:
            return
        quiet_best = (
            best_move is None
            or (board.piece_at(best_move.to_square) is None and not board.is_en_passant(best_move) and best_move.promotion is None)
        )
        if not quiet_best:
            return
        if not (
            flag == FLAG_EXACT
            or (flag == FLAG_LOWERBOUND and best_score > static_eval)
            or (flag == FLAG_UPPERBOUND and best_score < static_eval)
        ):
            return
        us_idx = 0 if board.turn == chess.WHITE else 1
        err = max(-256, min(256, best_score - static_eval))
        c_bonus = max(-4096, min(4096, err * min(depth + 1, 16) * 2))
        p_idx = _pawn_corr_idx(board)
        w_idx = _nonpawn_corr_idx(board, chess.WHITE)
        b_idx = _nonpawn_corr_idx(board, chess.BLACK)
        minor_idx = _minor_corr_idx(board)
        major_idx = _major_corr_idx(board)
        self.pawn_corrhist[us_idx][p_idx] = _apply_corrhist_gravity(self.pawn_corrhist[us_idx].get(p_idx, 0), c_bonus)
        self.nonpawn_corrhist[us_idx][0][w_idx] = _apply_corrhist_gravity(self.nonpawn_corrhist[us_idx][0].get(w_idx, 0), c_bonus)
        self.nonpawn_corrhist[us_idx][1][b_idx] = _apply_corrhist_gravity(self.nonpawn_corrhist[us_idx][1].get(b_idx, 0), c_bonus)
        self.minor_corrhist[us_idx][minor_idx] = _apply_corrhist_gravity(self.minor_corrhist[us_idx].get(minor_idx, 0), c_bonus)
        self.major_corrhist[us_idx][major_idx] = _apply_corrhist_gravity(self.major_corrhist[us_idx].get(major_idx, 0), c_bonus)
        if 2 <= ply < MAX_PLY:
            pm1, pp1 = self.move_stack[ply - 1], self.piece_stack[ply - 1]
            pm2, pp2 = self.move_stack[ply - 2], self.piece_stack[ply - 2]
            if pm1 is not None and pp1 != 0 and pm2 is not None and pp2 != 0:
                ck = (pp2, pm2.to_square, pp1, pm1.to_square)
                self.cont_corrhist[ck] = _apply_corrhist_gravity(self.cont_corrhist.get(ck, 0), c_bonus)

    # ------------------------------------------------------------------
    # Quiescence Search
    # ------------------------------------------------------------------
    def _quiescence(
        self,
        board: chess.Board,
        alpha: int,
        beta: int,
        ply: int,
        qply: int,
        acc_frame: _AccFrame,
        parent_id: Optional[int],
        move_uci: str,
        move_san: str,
        order_stage: str,
        order_score: int,
        is_pv: bool,
    ) -> int:
        self.nodes_searched += 1
        self.qnodes_searched += 1
        if self.tracing_active:
            self.telemetry["qsearch_nodes"] += 1

        if ply > 0 and (board.is_repetition(2) or board.is_insufficient_material() or board.halfmove_clock >= 100):
            return 0

        in_check = board.is_check()
        if ply >= MAX_PLY - 1 or ply >= 64:
            sc, _ = _evaluate_mopup_or_nnue(board, self.model, acc_frame.acc_w, acc_frame.acc_b)
            return sc

        orig_alpha = alpha
        tt_res = self._tt_probe(board, ply)
        tt_entry = tt_res[0] if tt_res else None
        tt_val = tt_res[1] if tt_res else 0
        tt_move = tt_entry.best_move if tt_entry else None
        if tt_entry is not None:
            if (
                tt_entry.flag == FLAG_EXACT
                or (tt_entry.flag == FLAG_LOWERBOUND and tt_val >= beta)
                or (tt_entry.flag == FLAG_UPPERBOUND and tt_val <= alpha)
            ):
                if self.tracing_active:
                    self.telemetry["tt_hits"] += 1
                return tt_val

        # Trace node only when under budget
        nid: Optional[int] = None
        trace_children = self._can_trace_real_node() and qply <= 2
        raw_static, stand_pat, eval_refined, corr_delta, nnue_summary = self._compute_static_eval(
            board, ply, acc_frame, tt_entry, tt_val, need_summary=trace_children
        )
        if trace_children:
            nid = self._add_node(
                parent_id=parent_id,
                depth=0,
                ply=ply,
                move_uci=move_uci,
                move_san=move_san,
                fen=board.fen(),
                turn="w" if board.turn == chess.WHITE else "b",
                node_type="qsearch",
                alpha=alpha,
                beta=beta,
                score=stand_pat,
                static_eval=stand_pat,
                raw_nnue_eval=raw_static,
                corrhist_delta=corr_delta,
                improving=False,
                order_stage=order_stage,
                order_score=order_score,
                pruning_gate=None,
                pruning_detail="",
                lmr_r=0,
                lmr_researched=False,
                extended=0,
                is_pv=is_pv,
                king_bucket_refreshed=acc_frame.refreshed,
                move_order_table=[],
                nnue_summary=nnue_summary,
            )
            self._emit_event(
                nid,
                "qsearch",
                move_san,
                alpha,
                beta,
                stand_pat,
                None,
                f"QSearch {move_san or 'root'}: stand-pat {stand_pat} cp (raw {raw_static} cp)",
            )

        if in_check:
            legal = list(board.legal_moves)
            if not legal:
                if nid is not None:
                    self.nodes_list[nid]["score"] = -MATE_SCORE + ply
                return -MATE_SCORE + ply
            ordered = self._order_moves_staged(board, legal, tt_move, ply)
            best_score = -INF
            best_move = None
            for m, msc, mstage, _ in ordered:
                msan = board.san(m) if nid is not None else m.uci()
                mover_code = _piece_code(board.piece_at(m.from_square))
                self.move_stack[ply] = m
                self.piece_stack[ply] = mover_code
                b_after = board.copy(stack=False)
                b_after.push(m)
                child_acc = self._push_acc(acc_frame, board, m, b_after)
                sc = -self._quiescence(b_after, -beta, -alpha, ply + 1, qply + 1, child_acc, nid, m.uci(), msan, mstage, msc, is_pv)
                if sc > best_score:
                    best_score = sc
                    best_move = m
                    if sc > alpha:
                        alpha = sc
                        if sc >= beta:
                            self._tt_store(board, 0, FLAG_LOWERBOUND, best_score, best_move, ply, False, raw_static)
                            if nid is not None:
                                self.nodes_list[nid]["score"] = best_score
                            return best_score
            flag = FLAG_UPPERBOUND if best_score <= orig_alpha else FLAG_EXACT
            self._tt_store(board, 0, flag, best_score, best_move, ply, False, raw_static)
            if nid is not None:
                self.nodes_list[nid]["score"] = best_score
            return best_score

        best_score = eval_refined
        if best_score >= beta:
            if nid is not None:
                self.nodes_list[nid]["score"] = best_score
                self.nodes_list[nid]["pruning_gate"] = "BETA_CUT"
                self.nodes_list[nid]["pruning_detail"] = f"QSearch stand-pat {best_score} >= beta {beta}"
            return best_score
        if best_score > alpha:
            alpha = best_score

        promo_rank = BB_RANK_7 if board.turn == chess.WHITE else BB_RANK_2
        us_pawns = int(board.pawns) & int(board.occupied_co[board.turn])
        big_delta = 900 + (800 if (us_pawns & promo_rank) else 0)
        if alpha < TB_WIN_IN_MAX_PLY and stand_pat < alpha - big_delta:
            if self.tracing_active:
                self.telemetry["delta"] += 1
            if nid is not None:
                self.nodes_list[nid]["pruning_gate"] = "DELTA"
                self.nodes_list[nid]["pruning_detail"] = f"stand_pat {stand_pat} < alpha {alpha} - {big_delta}"
                self.nodes_list[nid]["score"] = alpha
                self._emit_event(nid, "prune", move_san, alpha, beta, alpha, "DELTA", f"Delta pruning at {move_san}: {stand_pat} + {big_delta} < {alpha}")
            return alpha

        # Captures + promotions (+ qply-0 quiet checks)
        q_cands: List[chess.Move] = []
        for m in board.legal_moves:
            if board.is_capture(m) or m.promotion is not None:
                q_cands.append(m)
            elif qply == 0 and board.gives_check(m):
                q_cands.append(m)

        if not q_cands:
            flag = FLAG_UPPERBOUND if best_score <= orig_alpha else FLAG_EXACT
            self._tt_store(board, 0, flag, best_score, None, ply, False, raw_static)
            if nid is not None:
                self.nodes_list[nid]["score"] = best_score
            return best_score

        ordered = self._order_moves_staged(board, q_cands, tt_move, ply)
        best_move = None
        q_searched = 0
        stubs_added = 0
        for m, msc, mstage, see_ok in ordered:
            if m != tt_move and mstage == "PICK_BAD_CAPS":
                # Remaining moves are SEE-failing captures sorted descending
                break
            if m != tt_move and not see_ok:
                continue
            if m == tt_move and not see_ge(board, m, 0):
                continue

            # QSearch per-move futility
            if qply >= 1 and q_searched > 0 and m.promotion is None and abs(orig_alpha) < TB_WIN_IN_MAX_PLY:
                is_ep = board.is_en_passant(m)
                cap_p = board.piece_at(m.to_square)
                vic = chess.PAWN if is_ep else (cap_p.piece_type if cap_p else 0)
                if vic != 0 and not board.gives_check(m):
                    if stand_pat + SEE_PIECE_VALUES[vic] + 300 <= orig_alpha:
                        if self.tracing_active:
                            self.telemetry["fp"] += 1
                        if nid is not None and stubs_added < 2:
                            msan = board.san(m)
                            self._add_node(
                                parent_id=nid, depth=0, ply=ply + 1, move_uci=m.uci(), move_san=msan,
                                fen=board.fen(), turn="b" if board.turn == chess.WHITE else "w",
                                node_type="pruned", alpha=alpha, beta=beta, score=stand_pat,
                                static_eval=stand_pat, raw_nnue_eval=raw_static, corrhist_delta=corr_delta,
                                improving=False, order_stage=mstage, order_score=msc,
                                pruning_gate="FP", pruning_detail=f"QSearch FP: {stand_pat}+{SEE_PIECE_VALUES[vic]}+300 <= {orig_alpha}",
                                lmr_r=0, lmr_researched=False, extended=0, is_pv=False,
                                king_bucket_refreshed=False, move_order_table=[], nnue_summary=nnue_summary,
                                is_stub=True,
                            )
                            stubs_added += 1
                        continue

            q_searched += 1
            msan = board.san(m) if (nid is not None and self._can_trace_real_node()) else m.uci()
            mover_code = _piece_code(board.piece_at(m.from_square))
            self.move_stack[ply] = m
            self.piece_stack[ply] = mover_code
            b_after = board.copy(stack=False)
            b_after.push(m)
            child_acc = self._push_acc(acc_frame, board, m, b_after)
            sc = -self._quiescence(b_after, -beta, -alpha, ply + 1, qply + 1, child_acc, nid, m.uci(), msan, mstage, msc, is_pv)
            if sc > best_score:
                best_score = sc
                best_move = m
                if sc > alpha:
                    alpha = sc
                    if sc >= beta:
                        self._tt_store(board, 0, FLAG_LOWERBOUND, best_score, best_move, ply, False, raw_static)
                        if nid is not None:
                            self.nodes_list[nid]["score"] = best_score
                            self.nodes_list[nid]["node_type"] = "beta_cut"
                        return best_score

        flag = FLAG_UPPERBOUND if best_score <= orig_alpha else FLAG_EXACT
        self._tt_store(board, 0, flag, best_score, best_move, ply, False, raw_static)
        if nid is not None:
            self.nodes_list[nid]["score"] = best_score
        return best_score

    # ------------------------------------------------------------------
    # Negamax PVS
    # ------------------------------------------------------------------
    def _negamax(
        self,
        board: chess.Board,
        depth: int,
        alpha: int,
        beta: int,
        ply: int,
        is_pv_node: bool,
        allow_null: bool,
        excluded_move: Optional[chess.Move],
        cut_node: bool,
        acc_frame: _AccFrame,
        parent_id: Optional[int],
        move_uci: str,
        move_san: str,
        order_stage: str,
        order_score: int,
        lmr_r_from_parent: int = 0,
        lmr_researched: bool = False,
    ) -> int:
        if ply > 0 and (board.is_repetition(2) or board.is_insufficient_material() or board.halfmove_clock >= 100):
            return 0
        if ply >= MAX_PLY - 1:
            sc, _ = _evaluate_mopup_or_nnue(board, self.model, acc_frame.acc_w, acc_frame.acc_b)
            return sc

        # Mate Distance Pruning (Phase 13)
        if ply > 0:
            alpha = max(alpha, -MATE_SCORE + ply)
            beta = min(beta, MATE_SCORE - ply - 1)
            if alpha >= beta:
                if self.tracing_active:
                    self.telemetry["mdp"] += 1
                    if parent_id is not None and self._can_trace_real_node():
                        _, mdp_nsum = _evaluate_mopup_or_nnue(board, self.model, acc_frame.acc_w, acc_frame.acc_b, need_summary=True)
                        mdp_nid = self._add_node(
                            parent_id=parent_id, depth=depth, ply=ply, move_uci=move_uci, move_san=move_san,
                            fen=board.fen(), turn="w" if board.turn == chess.WHITE else "b",
                            node_type="pruned", alpha=alpha, beta=beta, score=alpha,
                            static_eval=alpha, raw_nnue_eval=alpha, corrhist_delta=0,
                            improving=False, order_stage=order_stage, order_score=order_score,
                            pruning_gate="MDP", pruning_detail=f"Mate distance bounds cross: alpha {alpha} >= beta {beta}",
                            lmr_r=lmr_r_from_parent, lmr_researched=lmr_researched, extended=0,
                            is_pv=is_pv_node, king_bucket_refreshed=acc_frame.refreshed,
                            move_order_table=[], nnue_summary=mdp_nsum, is_stub=True,
                        )
                        self._emit_event(mdp_nid, "prune", move_san, alpha, beta, alpha, "MDP", f"Mate distance pruned {move_san}: [{alpha}, {beta}]")
                return alpha

        in_check = board.is_check()
        extended = 0
        if in_check and ply < 64:
            depth += 1
            extended = 1
            if self.tracing_active:
                self.telemetry["check_ext"] += 1

        if depth <= 0:
            return self._quiescence(
                board, alpha, beta, ply, 0, acc_frame, parent_id, move_uci, move_san, order_stage, order_score, is_pv_node
            )

        self.nodes_searched += 1

        # TT Probe
        tt_res = None if excluded_move is not None else self._tt_probe(board, ply)
        tt_entry = tt_res[0] if tt_res else None
        tt_val = tt_res[1] if tt_res else 0
        tt_move = tt_entry.best_move if tt_entry else None
        tt_hit = tt_entry is not None
        if tt_hit and self.tracing_active:
            self.telemetry["tt_hits"] += 1

        if tt_hit and not is_pv_node and tt_entry.depth >= depth:
            if (
                tt_entry.flag == FLAG_EXACT
                or (tt_entry.flag == FLAG_LOWERBOUND and tt_val >= beta)
                or (tt_entry.flag == FLAG_UPPERBOUND and tt_val <= alpha)
            ):
                if tt_val >= beta and tt_move is not None and tt_move.promotion is None and not board.is_capture(tt_move):
                    tm_code = _piece_code(board.piece_at(tt_move.from_square))
                    if tm_code != 0:
                        tt_bonus = min(1000, depth * depth * 10)
                        c_idx = 0 if board.turn == chess.WHITE else 1
                        tt_threats = _enemy_pawn_attacks_bb(board, board.turn)
                        fa = 1 if (tt_threats & (1 << tt_move.from_square)) else 0
                        ta = 1 if (tt_threats & (1 << tt_move.to_square)) else 0
                        hk = (c_idx, tt_move.from_square, tt_move.to_square, fa, ta)
                        self.history[hk] = _apply_history_gravity(self.history.get(hk, 0), tt_bonus)
                        self._update_pawn_history(board, tm_code, tt_move.to_square, tt_bonus)
                        self._update_cont_history(ply, tm_code, tt_move.to_square, tt_bonus)
                if self.tracing_active:
                    self.telemetry["tt_cutoffs"] += 1
                    if self._can_trace_real_node():
                        raw_s, stat_s, _, corr_d, nsum = self._compute_static_eval(board, ply, acc_frame, tt_entry, tt_val)
                        nid = self._add_node(
                            parent_id=parent_id, depth=depth, ply=ply, move_uci=move_uci, move_san=move_san,
                            fen=board.fen(), turn="w" if board.turn == chess.WHITE else "b",
                            node_type="tt_hit", alpha=alpha, beta=beta, score=tt_val,
                            static_eval=stat_s, raw_nnue_eval=raw_s, corrhist_delta=corr_d,
                            improving=False, order_stage=order_stage, order_score=order_score,
                            pruning_gate="TT", pruning_detail=f"TT depth {tt_entry.depth} >= {depth}, score {tt_val}",
                            lmr_r=lmr_r_from_parent, lmr_researched=lmr_researched, extended=extended,
                            is_pv=False, king_bucket_refreshed=acc_frame.refreshed,
                            move_order_table=[], nnue_summary=nsum,
                        )
                        self._emit_event(nid, "tt_hit", move_san, alpha, beta, tt_val, "TT", f"TT cutoff on {move_san}: {tt_val} cp (d={tt_entry.depth})")
                return tt_val

        tt_pv = is_pv_node or (tt_hit and tt_entry.tt_pv)

        # IIR
        if depth >= 4 and tt_move is None and not in_check and excluded_move is None:
            depth -= 1
            if self.tracing_active:
                self.telemetry["iir"] += 1

        # Static eval + CorrHist
        can_trace = self._can_trace_real_node() and excluded_move is None
        if not in_check:
            raw_static, static_eval, eval_val, corr_delta, nnue_summary = self._compute_static_eval(
                board, ply, acc_frame, tt_entry, tt_val, need_summary=can_trace
            )
            has_static_eval = True
        else:
            raw_static, nnue_summary = _evaluate_mopup_or_nnue(
                board, self.model, acc_frame.acc_w, acc_frame.acc_b, need_summary=can_trace
            )
            static_eval = VALUE_NONE
            eval_val = 0
            corr_delta = 0
            has_static_eval = False
        self.static_eval_stack[ply] = static_eval

        # Prior-move eval-delta quiet history update (Phase 13)
        if (
            has_static_eval and excluded_move is None and 0 < ply < MAX_PLY
            and self.static_eval_stack[ply - 1] != VALUE_NONE
            and self.quiet_hist_key_stack[ply - 1] is not None
        ):
            eval_gain = -(self.static_eval_stack[ply - 1] + static_eval)
            if eval_gain > 10 or eval_gain < -20:
                e_bonus = max(-256, min(400, eval_gain * 4))
                qhk_prev = self.quiet_hist_key_stack[ply - 1]
                if qhk_prev is not None:
                    self.history[qhk_prev] = _apply_history_gravity(self.history.get(qhk_prev, 0), e_bonus)

        improving = False
        if has_static_eval:
            if ply >= 2 and self.static_eval_stack[ply - 2] != VALUE_NONE:
                improving = static_eval > self.static_eval_stack[ply - 2]
            elif ply >= 4 and self.static_eval_stack[ply - 4] != VALUE_NONE:
                improving = static_eval > self.static_eval_stack[ply - 4]

        # Decide whether to record this real node in the 3D tree
        nid: Optional[int] = None
        if can_trace:
            init_type = "root" if ply == 0 else ("check_ext" if extended > 0 else ("lmr" if lmr_r_from_parent > 0 else ("pv" if is_pv_node else "normal")))
            nid = self._add_node(
                parent_id=parent_id, depth=depth, ply=ply, move_uci=move_uci, move_san=move_san,
                fen=board.fen(), turn="w" if board.turn == chess.WHITE else "b",
                node_type=init_type, alpha=alpha, beta=beta, score=eval_val,
                static_eval=static_eval if has_static_eval else raw_static,
                raw_nnue_eval=raw_static, corrhist_delta=corr_delta, improving=improving,
                order_stage=order_stage, order_score=order_score, pruning_gate=None,
                pruning_detail="", lmr_r=lmr_r_from_parent, lmr_researched=lmr_researched,
                extended=extended, is_pv=is_pv_node, king_bucket_refreshed=acc_frame.refreshed,
                move_order_table=[], nnue_summary=nnue_summary,
            )
            self._emit_event(
                nid,
                "enter",
                move_san or "root",
                alpha,
                beta,
                eval_val,
                None,
                f"{'Root' if ply == 0 else move_san} (ply {ply}, d={depth}) [{alpha}, {beta}] eval={eval_val} cp",
            )

        # Razoring
        if not is_pv_node and not in_check and excluded_move is None and depth <= 2 and has_static_eval and abs(alpha) < TB_WIN_IN_MAX_PLY:
            if eval_val + self.tune.razor_margin * depth <= alpha:
                r_score = self._quiescence(board, alpha, beta, ply, 0, acc_frame, nid, move_uci, move_san, order_stage, order_score, False)
                if r_score <= alpha:
                    if self.tracing_active:
                        self.telemetry["razor"] += 1
                    if nid is not None:
                        self.nodes_list[nid]["pruning_gate"] = "RAZOR"
                        self.nodes_list[nid]["pruning_detail"] = f"eval {eval_val} + {self.tune.razor_margin*depth} <= alpha {alpha}"
                        self.nodes_list[nid]["score"] = r_score
                        self._emit_event(nid, "prune", move_san, alpha, beta, r_score, "RAZOR", f"Razor pruned {move_san}: {eval_val}+{self.tune.razor_margin*depth} <= {alpha}")
                    return r_score

        # Reverse Futility Pruning (RFP) - allowed on NMP child nodes, skipped at NMP verification root
        if ply != self.nmp_verif_ply and not is_pv_node and not in_check and excluded_move is None and depth <= 6 and has_static_eval and abs(beta) < TB_WIN_IN_MAX_PLY:
            rfp_margin = (self.tune.rfp_improving if improving else self.tune.rfp_non_improving) * depth
            if eval_val - rfp_margin >= beta:
                if self.tracing_active:
                    self.telemetry["rfp"] += 1
                if nid is not None:
                    self.nodes_list[nid]["node_type"] = "pruned"
                    self.nodes_list[nid]["pruning_gate"] = "RFP"
                    self.nodes_list[nid]["pruning_detail"] = f"eval {eval_val} - {rfp_margin} >= beta {beta}"
                    self.nodes_list[nid]["score"] = eval_val
                    self._emit_event(nid, "prune", move_san, alpha, beta, eval_val, "RFP", f"RFP pruned {move_san}: {eval_val} - {rfp_margin} >= {beta}")
                return eval_val

        # Null-Move Pruning (NMP)
        us = board.turn
        us_non_pawn = (board.occupied_co[us] & ~(board.pawns | board.kings)) != 0
        if allow_null and not is_pv_node and not in_check and excluded_move is None and depth >= 3 and has_static_eval and eval_val >= beta and us_non_pawn:
            r_nmp = 3 + depth // 4 + min(3, (eval_val - beta) // max(1, self.tune.nmp_divisor)) + (0 if improving else 1)
            nmp_depth = max(0, depth - 1 - r_nmp)
            self.move_stack[ply] = None
            self.piece_stack[ply] = 0
            if ply < MAX_PLY:
                self.quiet_hist_key_stack[ply] = None
            if ply + 1 < MAX_PLY:
                self.double_ext_stack[ply + 1] = self.double_ext_stack[ply]
            b_null = board.copy(stack=False)
            b_null.push(chess.Move.null())
            null_score = -self._negamax(
                b_null, nmp_depth, -beta, -beta + 1, ply + 1, False, False, None, not cut_node,
                acc_frame, nid, "0000", "null", "PICK_TT", 0
            )
            if null_score >= beta:
                if null_score >= TB_WIN_IN_MAX_PLY:
                    null_score = beta
                verified = True
                if depth >= 12 and nmp_depth > 0:
                    prev_verif = self.nmp_verif_ply
                    self.nmp_verif_ply = ply
                    v_score = self._negamax(board, nmp_depth, beta - 1, beta, ply, False, False, None, False, acc_frame, nid, move_uci, move_san, order_stage, order_score)
                    self.nmp_verif_ply = prev_verif
                    self.static_eval_stack[ply] = static_eval
                    verified = (v_score >= beta)
                if verified:
                    if self.tracing_active:
                        self.telemetry["nmp"] += 1
                    if nid is not None:
                        self.nodes_list[nid]["pruning_gate"] = "NMP"
                        self.nodes_list[nid]["pruning_detail"] = f"NMP R={r_nmp}, null_score {null_score} >= beta {beta}"
                        self.nodes_list[nid]["score"] = null_score
                        self._emit_event(nid, "prune", move_san, alpha, beta, null_score, "NMP", f"Null-Move cutoff on {move_san} (R={r_nmp}): {null_score} >= {beta}")
                    return null_score

        # ProbCut
        if not is_pv_node and not in_check and excluded_move is None and depth >= 5 and has_static_eval and abs(beta) < TB_WIN_IN_MAX_PLY:
            pc_beta = min(TB_WIN_IN_MAX_PLY - 1, beta + 185 - (45 if improving else 0))
            if not (tt_hit and tt_entry.depth >= depth - 3 and tt_val != VALUE_NONE and tt_val < pc_beta and tt_entry.flag != FLAG_LOWERBOUND):
                pc_see_thresh = max(0, pc_beta - static_eval)
                pc_cands = [m for m in board.legal_moves if (board.is_capture(m) or m.promotion is not None)]
                for pm in pc_cands:
                    if not see_ge(board, pm, pc_see_thresh):
                        continue
                    pm_san = board.san(pm)
                    self.move_stack[ply] = pm
                    self.piece_stack[ply] = _piece_code(board.piece_at(pm.from_square))
                    if ply < MAX_PLY:
                        self.quiet_hist_key_stack[ply] = None
                    b_pc = board.copy(stack=False)
                    b_pc.push(pm)
                    pc_acc = self._push_acc(acc_frame, board, pm, b_pc)
                    pc_val = -self._quiescence(b_pc, -pc_beta, -pc_beta + 1, ply + 1, 0, pc_acc, nid, pm.uci(), pm_san, "PICK_GOOD_CAPS", 2000000, False)
                    if pc_val >= pc_beta:
                        pc_val = -self._negamax(b_pc, depth - 4, -pc_beta, -pc_beta + 1, ply + 1, False, True, None, not cut_node, pc_acc, nid, pm.uci(), pm_san, "PICK_GOOD_CAPS", 2000000)
                    self.static_eval_stack[ply] = static_eval
                    if pc_val >= pc_beta:
                        self._tt_store(board, depth - 3, FLAG_LOWERBOUND, pc_val, tt_move or pm, ply, tt_pv, raw_static)
                        if self.tracing_active:
                            self.telemetry["probcut"] += 1
                        if nid is not None:
                            self.nodes_list[nid]["pruning_gate"] = "PROBCUT"
                            self.nodes_list[nid]["pruning_detail"] = f"ProbCut {pm_san}: {pc_val} >= {pc_beta}"
                            self.nodes_list[nid]["score"] = pc_val
                        return pc_val

        # Move generation & staged ordering
        legal_moves = list(board.legal_moves)
        if not legal_moves:
            sc = (-MATE_SCORE + ply) if in_check else 0
            if nid is not None:
                self.nodes_list[nid]["score"] = sc
            return sc

        ordered = self._order_moves_staged(board, legal_moves, tt_move, ply)
        if nid is not None:
            limit_tbl = len(ordered) if ply == 0 else min(12, len(ordered))
            self.nodes_list[nid]["move_order_table"] = [
                {
                    "uci": m.uci(),
                    "san": board.san(m),
                    "stage": st,
                    "score": int(sc),
                    "see_ok": bool(sok),
                }
                for m, sc, st, sok in ordered[:limit_tbl]
            ]

        tt_capture = tt_move is not None and (board.is_capture(tt_move) or tt_move.promotion is not None)
        enemy_threats = _enemy_pawn_attacks_bb(board, us)
        best_score = -INF
        best_move: Optional[chess.Move] = None
        orig_alpha = alpha
        moves_searched = 0
        quiets_tried: List[Tuple[chess.Move, int]] = []
        caps_tried: List[Tuple[chess.Move, int, int]] = []
        stubs_added = 0

        def record_pruned_stub(m: chess.Move, msan: str, st: str, msc: int, gate: str, detail: str) -> None:
            nonlocal stubs_added
            if nid is None or stubs_added >= 4:
                return
            stubs_added += 1
            b_stub = board.copy(stack=False)
            b_stub.push(m)
            stub_id = self._add_node(
                parent_id=nid, depth=max(0, depth - 1), ply=ply + 1,
                move_uci=m.uci(), move_san=msan, fen=b_stub.fen(),
                turn="b" if board.turn == chess.WHITE else "w",
                node_type="pruned", alpha=alpha, beta=beta, score=eval_val,
                static_eval=static_eval if has_static_eval else raw_static,
                raw_nnue_eval=raw_static, corrhist_delta=corr_delta, improving=improving,
                order_stage=st, order_score=msc, pruning_gate=gate, pruning_detail=detail,
                lmr_r=0, lmr_researched=False, extended=0, is_pv=False,
                king_bucket_refreshed=False, move_order_table=[], nnue_summary=nnue_summary,
                is_stub=True,
            )
            self._emit_event(stub_id, "prune", msan, alpha, beta, eval_val, gate, f"{gate} pruned {msan}: {detail}")

        skip_quiets = False
        for m, cur_move_score, cur_stage, see_ok in ordered:
            if excluded_move is not None and m == excluded_move:
                continue
            if skip_quiets and cur_stage == "PICK_QUIETS":
                continue

            mover = board.piece_at(m.from_square)
            mover_code = _piece_code(mover)
            is_ep = board.is_en_passant(m)
            target_piece = board.piece_at(m.to_square)
            is_capture = (target_piece is not None or is_ep)
            is_promotion = (m.promotion is not None)

            gives_chk = False
            is_quiet = False
            is_killer = False
            is_cm = False
            combined_hist = 0
            if moves_searched > 0:
                gives_chk = board.gives_check(m)
                is_quiet = (not is_capture and not is_promotion and not gives_chk)
                is_killer = (ply < MAX_PLY) and (m == self.killers[ply][0] or m == self.killers[ply][1])
                if is_quiet:
                    fa = 1 if (enemy_threats & (1 << m.from_square)) else 0
                    ta = 1 if (enemy_threats & (1 << m.to_square)) else 0
                    c_idx = 0 if us == chess.WHITE else 1
                    combined_hist = self.history.get((c_idx, m.from_square, m.to_square, fa, ta), 0) + self._get_cont_history(board, ply, mover_code, m.to_square)
                    if not is_killer and 0 < ply < MAX_PLY:
                        pm1 = self.move_stack[ply - 1]
                        pp1 = self.piece_stack[ply - 1]
                        if pm1 is not None and pp1 != 0:
                            is_cm = (m == self.countermoves.get((pp1, pm1.to_square)))

            # Move-level pruning gates
            if moves_searched > 0 and not is_pv_node and not in_check and best_score > -TB_WIN_IN_MAX_PLY:
                lmr_depth = depth
                if is_quiet and not is_killer and moves_searched >= 2 and depth >= 3:
                    pred_r = S_LMR_FP[min(depth, 63)][min(moves_searched + 1, 63)]
                    if not improving:
                        pred_r += 1024
                    if cut_node and not tt_pv:
                        pred_r += 1024
                    if tt_pv:
                        pred_r -= 1024
                        if tt_hit and tt_val <= alpha:
                            pred_r += 512
                    if tt_capture:
                        pred_r += 1024
                    if is_cm:
                        pred_r -= 1024
                    pred_r -= max(-2048, min(2560, int((combined_hist * 1024) / 5120)))
                    lmr_depth = max(1, depth - max(0, int(pred_r / 1024)))

                if depth <= 4 and is_quiet and not is_killer:
                    lmp_thresh = (self.tune.lmp_base + 2 if improving else self.tune.lmp_base) + 2 * depth * depth
                    if moves_searched >= lmp_thresh:
                        if cur_stage == "PICK_QUIETS" and cur_move_score < 700000:
                            skip_quiets = True
                        if self.tracing_active:
                            self.telemetry["lmp"] += 1
                            record_pruned_stub(m, board.san(m), cur_stage, cur_move_score, "LMP", f"searched {moves_searched} >= {lmp_thresh}")
                        continue

                if lmr_depth <= 2 and is_quiet and not is_killer and combined_hist < -self.tune.hist_pruning_margin * lmr_depth:
                    if self.tracing_active:
                        self.telemetry["hist"] += 1
                        record_pruned_stub(m, board.san(m), cur_stage, cur_move_score, "HIST", f"hist {combined_hist} < {-self.tune.hist_pruning_margin * lmr_depth}")
                    continue

                if lmr_depth <= 4 and is_quiet and has_static_eval and not is_killer:
                    fut_margin = self.tune.futility_base + (self.tune.futility_improving_slope if improving else self.tune.futility_slope) * lmr_depth + int(combined_hist / 128)
                    if eval_val + fut_margin <= alpha:
                        if self.tracing_active:
                            self.telemetry["fp"] += 1
                            record_pruned_stub(m, board.san(m), cur_stage, cur_move_score, "FP", f"eval {eval_val}+{fut_margin} <= alpha {alpha}")
                        continue

                if (lmr_depth <= 5 if is_quiet else depth <= 4) and not is_killer:
                    cap_h = 0
                    if is_capture:
                        vic_t = chess.PAWN if is_ep else target_piece.piece_type
                        cap_h = self.cap_history.get((mover_code, m.to_square, vic_t), 0)
                    see_thresh = (-self.tune.see_quiet_margin * lmr_depth - int(combined_hist / 128)) if is_quiet else (-self.tune.see_capture_margin * depth * depth - int(cap_h / 64))
                    if not see_ge(board, m, see_thresh):
                        if self.tracing_active:
                            self.telemetry["see"] += 1
                            record_pruned_stub(m, board.san(m), cur_stage, cur_move_score, "SEE", f"SEE < {see_thresh}")
                        continue

            # Singular extension (Phase 13)
            extension = 0
            if (
                0 < ply < 64 and depth >= 6 and m == tt_move and excluded_move is None
                and tt_hit and tt_entry.depth >= depth - 3
                and tt_entry.flag in (FLAG_LOWERBOUND, FLAG_EXACT)
                and abs(tt_val) < TB_WIN_IN_MAX_PLY
            ):
                s_beta = tt_val - self.tune.singular_margin * depth
                s_depth = (depth - 1) // 2
                s_score = self._negamax(board, s_depth, s_beta - 1, s_beta, ply, False, False, m, cut_node, acc_frame, nid, move_uci, move_san, order_stage, order_score)
                self.static_eval_stack[ply] = static_eval
                if s_score < s_beta:
                    extension = 2 if (not is_pv_node and s_score < s_beta - 45 and self.double_ext_stack[ply] <= 6) else 1
                elif s_beta >= beta:
                    return s_beta
                elif tt_val >= beta:
                    extension = -2 if (not is_pv_node and depth >= 8) else -1
                elif cut_node:
                    extension = -1
                elif tt_val <= alpha:
                    extension = -1

            msan = board.san(m) if (nid is not None and self._can_trace_real_node()) else m.uci()
            self.move_stack[ply] = m
            self.piece_stack[ply] = mover_code
            if ply < MAX_PLY:
                if not is_capture and not is_promotion:
                    qfa = 1 if (enemy_threats & (1 << m.from_square)) else 0
                    qta = 1 if (enemy_threats & (1 << m.to_square)) else 0
                    qc_idx = 0 if us == chess.WHITE else 1
                    self.quiet_hist_key_stack[ply] = (qc_idx, m.from_square, m.to_square, qfa, qta)
                else:
                    self.quiet_hist_key_stack[ply] = None
            if ply + 1 < MAX_PLY:
                self.double_ext_stack[ply + 1] = self.double_ext_stack[ply] + (1 if extension == 2 else 0)

            b_after = board.copy(stack=False)
            b_after.push(m)
            child_acc = self._push_acc(acc_frame, board, m, b_after)
            moves_searched += 1

            new_depth = max(0, depth - 1 + extension)
            if moves_searched == 1:
                sc = -self._negamax(
                    b_after, new_depth, -beta, -alpha, ply + 1, is_pv_node, True, None,
                    (False if is_pv_node else (not cut_node)), child_acc, nid, m.uci(), msan, cur_stage, cur_move_score
                )
            else:
                r = 0
                child_in_check = b_after.is_check()
                if moves_searched >= 2 and depth >= 3 and not in_check and not child_in_check:
                    is_underpromo = is_promotion and m.promotion != chess.QUEEN
                    if is_quiet or is_underpromo:
                        r_fp = S_LMR_FP[min(depth, 63)][min(moves_searched, 63)]
                        if tt_pv and not is_underpromo:
                            r_fp -= 1024
                            if tt_hit and tt_val <= alpha:
                                r_fp += 512
                        if is_pv_node and not is_underpromo:
                            r_fp -= 512
                        if not improving:
                            r_fp += 1024
                        if cut_node and (not tt_pv or is_underpromo):
                            r_fp += 1024
                        if tt_capture and not is_underpromo:
                            r_fp += 1024
                        if not is_underpromo:
                            if is_killer or is_cm:
                                r_fp -= 1024
                            r_fp -= max(-2048, min(2560, int((combined_hist * 1024) / 5120)))
                        r = max(0, min(new_depth - 1, int(r_fp / 1024)))
                    elif is_capture and not is_promotion and depth >= 3 and moves_searched >= 2:
                        vic_t = chess.PAWN if is_ep else target_piece.piece_type
                        cap_h = self.cap_history.get((mover_code, m.to_square, vic_t), 0)
                        r_fp = S_LMR_FP[min(depth, 63)][min(moves_searched, 63)] // 2
                        if tt_pv:
                            r_fp -= 1024
                        if not improving:
                            r_fp += 512
                        if cut_node and not tt_pv:
                            r_fp += 512
                        if cur_move_score < 0:
                            r_fp += 1024
                        r_fp -= max(-1024, min(1536, int((cap_h * 1024) / 6144)))
                        r = max(0, min(new_depth - 1, int(r_fp / 1024)))

                pv_search_depth = new_depth
                researched = False
                if r > 0:
                    if self.tracing_active:
                        self.telemetry["lmr"] += 1
                    reduced_depth = new_depth - r
                    sc = -self._negamax(
                        b_after, reduced_depth, -alpha - 1, -alpha, ply + 1, False, True, None, True,
                        child_acc, nid, m.uci(), msan, cur_stage, cur_move_score, lmr_r_from_parent=r
                    )
                    if sc > alpha:
                        do_deeper = sc > best_score + 55 + 2 * new_depth
                        do_shallower = sc < best_score + new_depth
                        re_depth = new_depth + (1 if do_deeper else 0) - (1 if do_shallower else 0)
                        pv_search_depth = max(1, re_depth)
                        if re_depth > reduced_depth:
                            researched = True
                            if self.tracing_active:
                                self.telemetry["lmr_researches"] += 1
                            sc = -self._negamax(
                                b_after, re_depth, -alpha - 1, -alpha, ply + 1, False, True, None, not cut_node,
                                child_acc, nid, m.uci(), msan, cur_stage, cur_move_score, lmr_r_from_parent=r, lmr_researched=True
                            )
                            if is_quiet and sc <= alpha:
                                lmr_malus = min(1200, depth * depth * 12)
                                self._update_cont_history(ply, mover_code, m.to_square, -lmr_malus)
                                self._update_pawn_history(b_after, mover_code, m.to_square, -lmr_malus)
                else:
                    sc = -self._negamax(
                        b_after, new_depth, -alpha - 1, -alpha, ply + 1, False, True, None, not cut_node,
                        child_acc, nid, m.uci(), msan, cur_stage, cur_move_score
                    )

                if is_pv_node and alpha < sc < beta:
                    researched = True
                    sc = -self._negamax(
                        b_after, pv_search_depth, -beta, -alpha, ply + 1, True, True, None, False,
                        child_acc, nid, m.uci(), msan, cur_stage, cur_move_score, lmr_r_from_parent=r, lmr_researched=researched
                    )

            if sc > best_score:
                best_score = sc
                best_move = m
            if sc > alpha:
                alpha = sc
                if sc >= beta:
                    if self.tracing_active:
                        self.telemetry["beta_cut"] += 1
                    trivial_cutoff = (depth == 1 and moves_searched == 1 and has_static_eval and static_eval >= beta)
                    if not is_capture and not is_promotion and ply < MAX_PLY:
                        if self.killers[ply][0] != m:
                            self.killers[ply][1] = self.killers[ply][0]
                            self.killers[ply][0] = m
                        if ply > 0:
                            pm1 = self.move_stack[ply - 1]
                            pp1 = self.piece_stack[ply - 1]
                            if pm1 is not None and pp1 != 0:
                                self.countermoves[(pp1, pm1.to_square)] = m
                    if not trivial_cutoff:
                        bonus_depth = depth + (1 if (has_static_eval and static_eval <= orig_alpha) else 0)
                        bonus = min(2100, max(60, 180 * bonus_depth - 100))
                        c_idx = 0 if us == chess.WHITE else 1
                        if not is_capture and not is_promotion and ply < MAX_PLY:
                            fa = 1 if (enemy_threats & (1 << m.from_square)) else 0
                            ta = 1 if (enemy_threats & (1 << m.to_square)) else 0
                            hk = (c_idx, m.from_square, m.to_square, fa, ta)
                            self.history[hk] = _apply_history_gravity(self.history.get(hk, 0), bonus)
                            self._update_pawn_history(board, mover_code, m.to_square, bonus)
                            self._update_cont_history(ply, mover_code, m.to_square, bonus)
                            for qm, qpc in quiets_tried:
                                qfa = 1 if (enemy_threats & (1 << qm.from_square)) else 0
                                qta = 1 if (enemy_threats & (1 << qm.to_square)) else 0
                                qhk = (c_idx, qm.from_square, qm.to_square, qfa, qta)
                                self.history[qhk] = _apply_history_gravity(self.history.get(qhk, 0), -bonus)
                                self._update_pawn_history(board, qpc, qm.to_square, -bonus)
                                self._update_cont_history(ply, qpc, qm.to_square, -bonus)
                        elif is_capture:
                            vic_t = chess.PAWN if is_ep else target_piece.piece_type
                            ck = (mover_code, m.to_square, vic_t)
                            self.cap_history[ck] = _apply_history_gravity(self.cap_history.get(ck, 0), bonus)
                        for cm, cm_code, cvic in caps_tried:
                            ck = (cm_code, cm.to_square, cvic)
                            self.cap_history[ck] = _apply_history_gravity(self.cap_history.get(ck, 0), -bonus)

                    if nid is not None:
                        self.nodes_list[nid]["node_type"] = "beta_cut"
                        self.nodes_list[nid]["pruning_gate"] = "BETA_CUT"
                        self.nodes_list[nid]["pruning_detail"] = f"{msan} failed high: {sc} >= beta {beta}"
                        self.nodes_list[nid]["score"] = best_score
                        self._emit_event(nid, "beta_cut", msan, alpha, beta, best_score, "BETA_CUT", f"Beta cutoff by {msan}: {best_score} >= {beta}")
                    break

            if not is_capture and not is_promotion:
                if len(quiets_tried) < 64:
                    quiets_tried.append((m, mover_code))
            elif is_capture and len(caps_tried) < 64:
                vic_t = chess.PAWN if is_ep else target_piece.piece_type
                caps_tried.append((m, mover_code, vic_t))

        if moves_searched == 0:
            return (static_eval if has_static_eval else alpha) if excluded_move is None else alpha

        if excluded_move is None:
            flag = FLAG_UPPERBOUND if best_score <= orig_alpha else (FLAG_LOWERBOUND if best_score >= beta else FLAG_EXACT)
            self._tt_store(board, depth, flag, best_score, best_move, ply, tt_pv, raw_static if has_static_eval else VALUE_NONE)
            if not in_check and has_static_eval:
                self._update_corrhist(board, ply, depth, flag, best_score, static_eval, raw_static, best_move)

        if nid is not None:
            self.nodes_list[nid]["score"] = best_score
            if is_pv_node and best_move is not None and ply > 0:
                self.nodes_list[nid]["node_type"] = "pv"

        return best_score

    def _extract_pv(self, board: chess.Board, max_depth: int) -> List[chess.Move]:
        pv: List[chess.Move] = []
        visited = set()
        curr = board.copy(stack=False)
        for _ in range(max_depth + 4):
            key = curr._transposition_key()
            if key in visited:
                break
            visited.add(key)
            entry = self.tt.get(key)
            if entry is None or entry.best_move is None or entry.best_move not in curr.legal_moves:
                break
            pv.append(entry.best_move)
            curr.push(entry.best_move)
            if curr.is_repetition(2) or curr.halfmove_clock >= 100 or curr.is_insufficient_material():
                break
        return pv

    def _pv_to_san(self, board: chess.Board, pv: List[chess.Move]) -> List[str]:
        out: List[str] = []
        b = board.copy(stack=False)
        for m in pv:
            if m not in b.legal_moves:
                break
            out.append(b.san(m))
            b.push(m)
        return out

    # ------------------------------------------------------------------
    # Public Run Entrypoint
    # ------------------------------------------------------------------
    def run(self, fen: str, depth: int = 3) -> Dict[str, Any]:
        t0 = time.perf_counter()
        self.tt_gen = (self.tt_gen + 1) & 63
        self.quiet_hist_key_stack = [None] * MAX_PLY
        self.double_ext_stack = [0] * MAX_PLY
        self.nmp_verif_ply = -1

        board = chess.Board(fen)
        depth = max(1, min(5, int(depth)))
        legal_moves = list(board.legal_moves)
        if not legal_moves:
            return {
                "search": {
                    "search_version": "Phase 13",
                    "best_move_uci": None, "best_move_san": None, "score": 0, "depth": 0,
                    "nodes": 0, "qnodes": 0, "elapsed_ms": 0.0, "pv_uci": [], "pv_san": [],
                    "root_id": 0, "nodes_list": [], "events": [], "iter_history": [], "telemetry": self.telemetry,
                },
                "root_candidates": [],
            }

        acc_w, acc_b, w_kb, b_kb, w_or, b_or, _ = NNUEInspector.compute_accumulator(self.model, board)
        root_acc = _AccFrame(acc_w, acc_b, w_kb, b_kb, w_or, b_or, refreshed=False)
        if not board.is_check():
            _, init_stat0, _, _, _ = self._compute_static_eval(board, 0, root_acc, None, 0, need_summary=False)
            self.static_eval_stack[0] = init_stat0
        else:
            self.static_eval_stack[0] = VALUE_NONE

        # Precompute static NNUE child eval for every root move (used in root_candidates table)
        root_static_child: Dict[str, int] = {}
        root_child_acc: Dict[str, _AccFrame] = {}
        for m in legal_moves:
            b_c = board.copy(stack=False)
            b_c.push(m)
            c_acc = self._push_acc(root_acc, board, m, b_c)
            root_child_acc[m.uci()] = c_acc
            ev_c, _ = _evaluate_mopup_or_nnue(b_c, self.model, c_acc.acc_w, c_acc.acc_b)
            root_static_child[m.uci()] = -ev_c

        verified_best_move = legal_moves[0]
        verified_best_score = 0
        verified_pv: List[chess.Move] = [verified_best_move]
        iter_history: List[Dict[str, Any]] = []
        root_move_nodes: Dict[Tuple[int, int], int] = {}
        root_threats = _enemy_pawn_attacks_bb(board, board.turn)
        root_c_idx = 0 if board.turn == chess.WHITE else 1

        # Iterative Deepening 1..depth; trace full 3D tree on final iteration (depth)
        for cur_d in range(1, depth + 1):
            self._iter_depth = cur_d
            is_final = (cur_d == depth)
            self.tracing_active = is_final

            if is_final:
                # Create root node id=0
                raw_root, stat_root, _, corr_root, root_nsum = self._compute_static_eval(board, 0, root_acc, None, 0)
                root_ordered = self._order_moves_staged(board, legal_moves, verified_best_move, 0)
                root_tbl = [
                    {
                        "uci": m.uci(),
                        "san": board.san(m),
                        "stage": st,
                        "score": int(sc),
                        "see_ok": bool(sok),
                    }
                    for m, sc, st, sok in root_ordered
                ]
                root_id = self._add_node(
                    parent_id=None, depth=cur_d, ply=0, move_uci="root", move_san="Root",
                    fen=board.fen(), turn="w" if board.turn == chess.WHITE else "b",
                    node_type="root", alpha=-INF, beta=INF, score=stat_root,
                    static_eval=stat_root, raw_nnue_eval=raw_root, corrhist_delta=corr_root,
                    improving=False, order_stage="PICK_TT", order_score=0,
                    pruning_gate=None, pruning_detail="", lmr_r=0, lmr_researched=False,
                    extended=0, is_pv=True, king_bucket_refreshed=False,
                    move_order_table=root_tbl, nnue_summary=root_nsum,
                )
                # Emit prior ID summary events cleanly onto root node 0
                for prev_it in iter_history:
                    self.events.append({
                        "seq": len(self.events),
                        "node_id": 0,
                        "iter_depth": prev_it["depth"],
                        "event_type": "iter_complete",
                        "move_san": prev_it["best_move_san"],
                        "alpha": -INF,
                        "beta": INF,
                        "score": prev_it["score"],
                        "gate": None,
                        "caption": f"ID Depth {prev_it['depth']}: best {prev_it['best_move_san']} ({prev_it['score']:+d} cp) • PV: {' '.join(prev_it['pv_san'][:4])}",
                    })
                self._emit_event(0, "iter_start", "Root", -INF, INF, stat_root, None, f"Starting Depth {cur_d} PVS from Root (static {stat_root:+d} cp)")
            else:
                root_id = 0

            asp_delta = self.tune.aspiration_delta
            asp_alpha = -INF
            asp_beta = INF
            if cur_d >= 5 and abs(verified_best_score) < MATE_SCORE - 500:
                asp_alpha = max(-INF, verified_best_score - asp_delta)
                asp_beta = min(INF, verified_best_score + asp_delta)

            depth_best_score = -INF
            depth_best_move = verified_best_move
            has_valid_bound = False

            while True:
                tt_move = depth_best_move if has_valid_bound else verified_best_move
                ordered_root = self._order_moves_staged(board, legal_moves, tt_move, 0)
                if cur_d >= 3 and len(ordered_root) > 2:
                    start_idx = 1 if (tt_move is not None and ordered_root[0][0] == tt_move) else 0
                    tail = sorted(
                        ordered_root[start_idx:],
                        key=lambda item: root_move_nodes.get((item[0].from_square, item[0].to_square), 0),
                        reverse=True,
                    )
                    ordered_root = ordered_root[:start_idx] + tail
                pass_best_score = -INF
                pass_best_move = legal_moves[0]
                alpha = asp_alpha
                beta = asp_beta

                for i, (m, msc, mstage, see_ok) in enumerate(ordered_root):
                    msan = board.san(m)
                    uci = m.uci()
                    mover_code = _piece_code(board.piece_at(m.from_square))
                    self.move_stack[0] = m
                    self.piece_stack[0] = mover_code
                    if not board.is_capture(m) and m.promotion is None:
                        rfa = 1 if (root_threats & (1 << m.from_square)) else 0
                        rta = 1 if (root_threats & (1 << m.to_square)) else 0
                        self.quiet_hist_key_stack[0] = (root_c_idx, m.from_square, m.to_square, rfa, rta)
                    else:
                        self.quiet_hist_key_stack[0] = None
                    self.double_ext_stack[1] = 0

                    b_after = board.copy(stack=False)
                    b_after.push(m)
                    child_acc = root_child_acc[uci]
                    n_before = self.nodes_searched

                    r = 0
                    if i == 0:
                        sc = -self._negamax(
                            b_after, cur_d - 1, -beta, -alpha, 1, True, True, None, False,
                            child_acc, root_id if is_final else None, uci, msan, mstage, msc
                        )
                    else:
                        is_cap = board.is_capture(m) or (m.promotion is not None)
                        if i >= 3 and cur_d >= 4 and not is_cap and not b_after.is_check():
                            r = max(0, min(cur_d - 2, (S_LMR_FP[min(cur_d, 63)][min(i + 1, 63)] - 1024) // 1024))
                        sc = -self._negamax(
                            b_after, cur_d - 1 - r, -alpha - 1, -alpha, 1, False, True, None, True,
                            child_acc, root_id if is_final else None, uci, msan, mstage, msc, lmr_r_from_parent=r
                        )
                        researched = False
                        if sc > alpha and r > 0:
                            researched = True
                            if is_final:
                                self.telemetry["lmr_researches"] += 1
                            sc = -self._negamax(
                                b_after, cur_d - 1, -alpha - 1, -alpha, 1, False, True, None, True,
                                child_acc, root_id if is_final else None, uci, msan, mstage, msc, lmr_r_from_parent=r, lmr_researched=True
                            )
                        if alpha < sc < beta:
                            researched = True
                            sc = -self._negamax(
                                b_after, cur_d - 1, -beta, -alpha, 1, True, True, None, False,
                                child_acc, root_id if is_final else None, uci, msan, mstage, msc, lmr_r_from_parent=r, lmr_researched=researched
                            )

                    move_nodes = self.nodes_searched - n_before
                    rk = (m.from_square, m.to_square)
                    root_move_nodes[rk] = root_move_nodes.get(rk, 0) + move_nodes
                    if is_final:
                        # Extract candidate PV after move
                        cand_pv = [m] + self._extract_pv(b_after, max(1, cur_d - 1))
                        self._root_move_stats[uci] = {
                            "uci": uci,
                            "san": msan,
                            "from_sq": int(m.from_square),
                            "to_sq": int(m.to_square),
                            "stage": mstage,
                            "order_score": int(msc),
                            "static_nnue_cp": int(root_static_child[uci]),
                            "score": int(sc),
                            "depth": int(cur_d),
                            "nodes": int(move_nodes),
                            "lmr_r": int(r),
                            "lmr_researched": bool(i > 0 and r > 0 and sc > alpha),
                            "is_pv": False,
                            "is_capture": bool(board.is_capture(m)),
                            "is_check": bool(board.gives_check(m)),
                            "see_ok": bool(see_ok),
                            "pv_uci": [pm.uci() for pm in cand_pv],
                            "pv_san": self._pv_to_san(board, cand_pv),
                        }

                    if i == 0 or sc > pass_best_score:
                        pass_best_score = sc
                        pass_best_move = m
                    if sc > alpha:
                        alpha = sc
                        depth_best_score = sc
                        depth_best_move = m
                        has_valid_bound = True
                        if is_final:
                            self._emit_event(0, "pv_update", msan, alpha, beta, sc, None, f"New Root PV: {msan} ({sc:+d} cp)")
                        if sc >= beta:
                            break

                if pass_best_score <= asp_alpha:
                    asp_beta = (asp_alpha + asp_beta) // 2
                    asp_alpha = max(-INF, pass_best_score - asp_delta)
                    asp_delta *= 2
                    if asp_delta > 500:
                        asp_alpha = -INF
                elif pass_best_score >= asp_beta:
                    asp_beta = min(INF, pass_best_score + asp_delta)
                    asp_delta *= 2
                    if asp_delta > 500:
                        asp_beta = INF
                else:
                    depth_best_score = pass_best_score
                    depth_best_move = pass_best_move
                    has_valid_bound = True
                    break

            verified_best_move = depth_best_move
            verified_best_score = depth_best_score
            self._tt_store(board, cur_d, FLAG_EXACT, verified_best_score, verified_best_move, 0, True)
            verified_pv = self._extract_pv(board, cur_d)
            if not verified_pv or verified_pv[0] != verified_best_move:
                verified_pv = [verified_best_move]

            pv_san = self._pv_to_san(board, verified_pv)
            iter_history.append({
                "depth": int(cur_d),
                "score": int(verified_best_score),
                "best_move_uci": verified_best_move.uci(),
                "best_move_san": board.san(verified_best_move),
                "nodes": int(self.nodes_searched),
                "pv_san": pv_san,
            })

            if is_final:
                self.nodes_list[0]["score"] = verified_best_score
                self._emit_event(
                    0, "complete", board.san(verified_best_move), -INF, INF, verified_best_score, None,
                    f"Search complete (D{cur_d}): {board.san(verified_best_move)} ({verified_best_score:+d} cp) • PV: {' '.join(pv_san[:5])}",
                )

        # Mark PV path on traced tree nodes
        if self.nodes_list:
            cur_id = 0
            for pm in verified_pv:
                pm_uci = pm.uci()
                found_child = None
                for cid in self.nodes_list[cur_id]["children_ids"]:
                    if self.nodes_list[cid]["move_uci"] == pm_uci and self.nodes_list[cid]["node_type"] != "pruned":
                        found_child = cid
                        break
                if found_child is None:
                    break
                self.nodes_list[found_child]["is_pv"] = True
                if self.nodes_list[found_child]["node_type"] == "normal":
                    self.nodes_list[found_child]["node_type"] = "pv"
                cur_id = found_child

        best_uci = verified_best_move.uci()
        if best_uci in self._root_move_stats:
            self._root_move_stats[best_uci]["is_pv"] = True

        root_candidates = sorted(
            self._root_move_stats.values(),
            key=lambda x: (1 if x["uci"] == best_uci else 0, x["score"], x["order_score"]),
            reverse=True,
        )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        pv_san_final = self._pv_to_san(board, verified_pv)

        return {
            "search": {
                "search_version": "Phase 13",
                "best_move_uci": best_uci,
                "best_move_san": board.san(verified_best_move),
                "score": int(verified_best_score),
                "depth": int(depth),
                "nodes": int(self.nodes_searched),
                "qnodes": int(self.qnodes_searched),
                "elapsed_ms": round(elapsed_ms, 2),
                "pv_uci": [m.uci() for m in verified_pv],
                "pv_san": pv_san_final,
                "root_id": 0,
                "nodes_list": self.nodes_list,
                "events": self.events,
                "iter_history": iter_history,
                "telemetry": self.telemetry,
            },
            "root_candidates": root_candidates,
        }


# ----------------------------------------------------------------------
# Native C++ DLL Verdict (Singleton Engine guarded by threading.Lock)
# ----------------------------------------------------------------------
class NativeVerdictBridge:
    _lock = threading.Lock()
    _dll: Optional[ctypes.CDLL] = None
    _engine_handle: Optional[int] = None
    _loaded_model: Optional[str] = None
    _init_attempted: bool = False

    @classmethod
    def _ensure_init(cls) -> bool:
        if cls._dll is not None and cls._engine_handle is not None:
            return True
        if cls._init_attempted:
            return False
        cls._init_attempted = True

        lib_name = "mahix_m18_core.dll" if os.name == "nt" else "mahix_m18_core.so"
        dll_path = os.path.abspath(os.path.join(os.path.dirname(os.path.dirname(__file__)), "native", lib_name))
        if not os.path.exists(dll_path):
            return False
        try:
            dll = ctypes.CDLL(dll_path)
            dll.mahix_create_engine.argtypes = [ctypes.c_char_p, ctypes.c_int]
            dll.mahix_create_engine.restype = ctypes.c_void_p
            dll.mahix_clear_engine.argtypes = [ctypes.c_void_p]
            dll.mahix_clear_engine.restype = None
            dll.mahix_set_use_nnue.argtypes = [ctypes.c_void_p, ctypes.c_int]
            dll.mahix_set_use_nnue.restype = None
            dll.mahix_load_nnue.argtypes = [ctypes.c_char_p]
            dll.mahix_load_nnue.restype = ctypes.c_int
            dll.mahix_evaluate_nnue.argtypes = [ctypes.c_char_p]
            dll.mahix_evaluate_nnue.restype = ctypes.c_int
            dll.mahix_search.argtypes = [
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.c_int,
                ctypes.c_uint64,
                ctypes.c_int,
                ctypes.c_char_p,
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_uint64),
            ]
            dll.mahix_search.restype = ctypes.c_int
            dll.mahix_get_last_pv.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
            dll.mahix_get_last_pv.restype = None

            handle = dll.mahix_create_engine(b"", 32)
            if not handle:
                return False
            dll.mahix_set_use_nnue(handle, 1)
            cls._dll = dll
            cls._engine_handle = handle
            return True
        except Exception:
            cls._dll = None
            cls._engine_handle = None
            return False

    @classmethod
    def evaluate_and_search(
        cls,
        fen: str,
        model_path: str,
        nnue_py_cp: int,
        max_depth: int = 10,
        time_limit_ms: int = 120,
    ) -> Dict[str, Any]:
        with cls._lock:
            if not cls._ensure_init():
                return {
                    "available": False,
                    "best_move_uci": None,
                    "best_move_san": None,
                    "score": 0,
                    "depth": 0,
                    "nodes": 0,
                    "pv_san": [],
                    "nnue_cpp_cp": 0,
                    "nnue_py_cp": int(nnue_py_cp),
                    "parity_diff_cp": 0,
                }

            abs_model = os.path.abspath(model_path)
            if cls._loaded_model != abs_model:
                ok_load = cls._dll.mahix_load_nnue(abs_model.encode("utf-8"))
                if ok_load != 1:
                    return {
                        "available": False,
                        "best_move_uci": None,
                        "best_move_san": None,
                        "score": 0,
                        "depth": 0,
                        "nodes": 0,
                        "pv_san": [],
                        "nnue_cpp_cp": 0,
                        "nnue_py_cp": int(nnue_py_cp),
                        "parity_diff_cp": 0,
                    }
                cls._loaded_model = abs_model
                cls._dll.mahix_clear_engine(cls._engine_handle)

            fen_b = fen.encode("utf-8")
            nnue_cpp_cp = int(cls._dll.mahix_evaluate_nnue(fen_b))

            best_move_buf = ctypes.create_string_buffer(16)
            score_c = ctypes.c_int(0)
            depth_c = ctypes.c_int(0)
            nodes_c = ctypes.c_uint64(0)
            cls._dll.mahix_search(
                cls._engine_handle,
                fen_b,
                int(max_depth),
                0,
                int(time_limit_ms),
                best_move_buf,
                ctypes.byref(score_c),
                ctypes.byref(depth_c),
                ctypes.byref(nodes_c),
            )
            pv_buf = ctypes.create_string_buffer(512)
            cls._dll.mahix_get_last_pv(cls._engine_handle, pv_buf, 512)

            best_uci = best_move_buf.value.decode("utf-8", errors="ignore").strip()
            pv_raw = pv_buf.value.decode("utf-8", errors="ignore").strip()
            pv_tokens = [tok for tok in pv_raw.split() if tok and tok != "0000"]

            board = chess.Board(fen)
            best_san = best_uci
            if best_uci and best_uci != "0000":
                try:
                    mv = chess.Move.from_uci(best_uci)
                    if mv in board.legal_moves:
                        best_san = board.san(mv)
                except Exception:
                    pass
            else:
                best_uci = None
                best_san = None

            pv_san: List[str] = []
            b_pv = board.copy(stack=False)
            for tok in pv_tokens:
                try:
                    mv = chess.Move.from_uci(tok)
                    if mv in b_pv.legal_moves:
                        pv_san.append(b_pv.san(mv))
                        b_pv.push(mv)
                    else:
                        break
                except Exception:
                    break

            return {
                "available": True,
                "best_move_uci": best_uci,
                "best_move_san": best_san,
                "score": int(score_c.value),
                "depth": int(depth_c.value),
                "nodes": int(nodes_c.value),
                "pv_san": pv_san,
                "nnue_cpp_cp": nnue_cpp_cp,
                "nnue_py_cp": int(nnue_py_cp),
                "parity_diff_cp": abs(nnue_cpp_cp - int(nnue_py_cp)),
            }
