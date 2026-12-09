# Copyright (C) 2026 Amirhossein Haddadi
# SPDX-License-Identifier: GPL-3.0-only
"""
Board Encoder for EvilTwin (Mahix).
Converts chess.Board or FEN into PyTorch tensors for neural networks.
"""

from typing import List, Union
import chess
import numpy as np
import torch
from engine.board.representation import board_to_feature_vector


class BoardEncoder:
    INPUT_DIM = 773  # 768 piece-square + 1 side to move + 4 castling rights

    @staticmethod
    def encode_board(board: chess.Board) -> torch.Tensor:
        feat = board_to_feature_vector(board)
        return torch.from_numpy(feat)

    @staticmethod
    def encode_fen(fen: str) -> torch.Tensor:
        board = chess.Board(fen)
        return BoardEncoder.encode_board(board)

    @staticmethod
    def encode_batch(boards_or_fens: List[Union[chess.Board, str]]) -> torch.Tensor:
        features = []
        for item in boards_or_fens:
            if isinstance(item, str):
                b = chess.Board(item)
            else:
                b = item
            features.append(board_to_feature_vector(b))
        arr = np.stack(features, axis=0)
        return torch.from_numpy(arr)
