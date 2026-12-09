# Copyright (C) 2026 Amirhossein Haddadi
# SPDX-License-Identifier: GPL-3.0-only
"""
Legal chess board representation and board utilities for EvilTwin (Mahix).
Builds on top of python-chess for 100% rule correctness.
"""

from typing import Dict, List, Optional, Tuple
import chess
import numpy as np

# Material values in centipawns
PIECE_VALUES = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 20000,
}

# Phase weights (standard tapered evaluation)
PHASE_WEIGHTS = {
    chess.PAWN: 0,
    chess.KNIGHT: 1,
    chess.BISHOP: 1,
    chess.ROOK: 2,
    chess.QUEEN: 4,
}
TOTAL_PHASE = 4 * 1 + 4 * 1 + 4 * 2 + 2 * 4  # 4 knights + 4 bishops + 4 rooks + 2 queens = 24


def calculate_phase(board: chess.Board) -> float:
    """
    Returns game phase as a float in [0.0, 1.0].
    1.0 = full opening/middlegame (all major/minor pieces on board).
    0.0 = pure endgame (only kings and pawns remaining).
    """
    phase_sum = 0
    for piece_type, weight in PHASE_WEIGHTS.items():
        phase_sum += len(board.pieces(piece_type, chess.WHITE)) * weight
        phase_sum += len(board.pieces(piece_type, chess.BLACK)) * weight
    return min(1.0, max(0.0, phase_sum / TOTAL_PHASE))


def get_phase_name(phase: float) -> str:
    if phase > 0.65:
        return "opening"
    elif phase > 0.30:
        return "middlegame"
    else:
        return "endgame"


def calculate_material_balance(board: chess.Board) -> int:
    """
    Calculates material balance from White's perspective in centipawns.
    """
    balance = 0
    for piece_type, val in PIECE_VALUES.items():
        if piece_type == chess.KING:
            continue
        white_count = len(board.pieces(piece_type, chess.WHITE))
        black_count = len(board.pieces(piece_type, chess.BLACK))
        balance += (white_count - black_count) * val
    return balance


def board_to_feature_vector(board: chess.Board) -> np.ndarray:
    """
    Encodes chess board into a dense feature vector of shape (773,):
    - 768 features: 12 piece types x 64 squares (1 if piece present, 0 otherwise)
    - 1 feature: side to move (1.0 for White, -1.0 for Black)
    - 4 features: castling rights [W_kingside, W_queenside, B_kingside, B_queenside]
    """
    features = np.zeros(768 + 1 + 4, dtype=np.float32)
    
    # 12 piece types: P, N, B, R, Q, K (White: 0..5, Black: 6..11)
    piece_to_index = {
        (chess.PAWN, chess.WHITE): 0,
        (chess.KNIGHT, chess.WHITE): 1,
        (chess.BISHOP, chess.WHITE): 2,
        (chess.ROOK, chess.WHITE): 3,
        (chess.QUEEN, chess.WHITE): 4,
        (chess.KING, chess.WHITE): 5,
        (chess.PAWN, chess.BLACK): 6,
        (chess.KNIGHT, chess.BLACK): 7,
        (chess.BISHOP, chess.BLACK): 8,
        (chess.ROOK, chess.BLACK): 9,
        (chess.QUEEN, chess.BLACK): 10,
        (chess.KING, chess.BLACK): 11,
    }

    for square in chess.SQUARES:
        piece = board.piece_at(square)
        if piece is not None:
            idx = piece_to_index[(piece.piece_type, piece.color)]
            features[idx * 64 + square] = 1.0

    offset = 768
    # Side to move: 1.0 for White, -1.0 for Black
    features[offset] = 1.0 if board.turn == chess.WHITE else -1.0
    offset += 1

    # Castling rights
    features[offset + 0] = 1.0 if board.has_kingside_castling_rights(chess.WHITE) else 0.0
    features[offset + 1] = 1.0 if board.has_queenside_castling_rights(chess.WHITE) else 0.0
    features[offset + 2] = 1.0 if board.has_kingside_castling_rights(chess.BLACK) else 0.0
    features[offset + 3] = 1.0 if board.has_queenside_castling_rights(chess.BLACK) else 0.0

    return features


def cp_to_win_prob(cp: float) -> float:
    """
    Standard conversion from centipawns to win probability in [0, 1].
    Uses the modern calibrated sigmoid: P(win) = 1 / (1 + 10^(-cp / 400)).
    """
    # Clamp extreme centipawns to avoid overflow
    cp = max(-2000.0, min(2000.0, cp))
    return float(1.0 / (1.0 + 10.0 ** (-cp / 400.0)))


def win_prob_to_cp(p: float) -> float:
    """
    Converts win probability in (0, 1) back to centipawns.
    """
    p = max(1e-5, min(1.0 - 1e-5, p))
    return float(-400.0 * np.log10((1.0 - p) / p))
