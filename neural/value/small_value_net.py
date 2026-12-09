# Copyright (C) 2026 Amirhossein Haddadi
# SPDX-License-Identifier: GPL-3.0-only
"""
Small NNUE / Value Network for EvilTwin (Mahix).
Compact architecture predicting win probability and position evaluation.
"""

from typing import Union
import chess
import numpy as np
import torch
import torch.nn as nn
from engine.board.representation import win_prob_to_cp
from neural.encoder.board_encoder import BoardEncoder


class SmallValueNet(nn.Module):
    def __init__(self, input_dim: int = 773, hidden_dims: tuple = (256, 128, 64)):
        super().__init__()
        self.input_dim = input_dim
        
        layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            # Clipped ReLU activation standard in NNUE architectures
            layers.append(nn.ReLU())
            prev_dim = h_dim

        self.backbone = nn.Sequential(*layers)
        self.value_head = nn.Linear(prev_dim, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Input: (batch_size, input_dim)
        Output: (batch_size, 1) representing win probability for White in [0, 1].
        """
        features = self.backbone(x)
        logits = self.value_head(features)
        win_prob = self.sigmoid(logits)
        return win_prob

    @torch.no_grad()
    def predict_win_prob(self, board_or_fen: Union[chess.Board, str]) -> float:
        self.eval()
        x = BoardEncoder.encode_board(
            chess.Board(board_or_fen) if isinstance(board_or_fen, str) else board_or_fen
        ).unsqueeze(0)
        p = self.forward(x).item()
        return float(p)

    @torch.no_grad()
    def evaluate_board(self, board: chess.Board) -> int:
        """
        Returns centipawns from perspective of board.turn (Negamax convention).
        """
        p_white = self.predict_win_prob(board)
        cp_white = win_prob_to_cp(p_white)
        # Convert to side-to-move perspective
        return int(cp_white if board.turn == chess.WHITE else -cp_white)

    def save_weights(self, path: str):
        torch.save(self.state_dict(), path)

    def load_weights(self, path: str):
        self.load_state_dict(torch.load(path, map_location=torch.device("cpu")))
        self.eval()
