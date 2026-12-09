# Copyright (C) 2026 Amirhossein Haddadi
# SPDX-License-Identifier: GPL-3.0-only
"""
neural/policy/move_mapping.py — Universal UCI Move Vocabulary & Encoding.
Maps all 4,544 possible chess moves (standard moves + underpromotions) to dense integer indices.
"""

from typing import Dict, List, Optional, Tuple
import chess
import numpy as np

def build_move_vocabulary() -> Tuple[List[str], Dict[str, int]]:
    moves = set()
    for from_sq in range(64):
        for to_sq in range(64):
            if from_sq == to_sq:
                continue
            base = chess.square_name(from_sq) + chess.square_name(to_sq)
            moves.add(base)
            from_rank = chess.square_rank(from_sq)
            to_rank = chess.square_rank(to_sq)
            if (from_rank == 6 and to_rank == 7) or (from_rank == 1 and to_rank == 0):
                for p in ["q", "r", "b", "n"]:
                    moves.add(base + p)
    sorted_moves = sorted(list(moves))
    move_to_idx = {m: i for i, m in enumerate(sorted_moves)}
    return sorted_moves, move_to_idx

MOVE_LIST, MOVE_TO_IDX = build_move_vocabulary()
NUM_MOVES = len(MOVE_LIST)  # 4,544

def encode_move(move_uci: str) -> int:
    """Encodes a UCI move string into an integer class index (0 to 4543)."""
    return MOVE_TO_IDX.get(move_uci, -1)

def decode_move(idx: int) -> str:
    """Decodes an integer class index back into a UCI move string."""
    if 0 <= idx < NUM_MOVES:
        return MOVE_LIST[idx]
    return ""

def get_legal_move_mask(board: chess.Board) -> np.ndarray:
    """Returns a boolean mask of shape (NUM_MOVES,) with True for legal moves."""
    mask = np.zeros(NUM_MOVES, dtype=bool)
    for m in board.legal_moves:
        idx = encode_move(m.uci())
        if idx >= 0:
            mask[idx] = True
    return mask
