"""
Feed-Forward Depth Baseline for EvilTwin (Mahix).
Standard stacked non-recurrent feed-forward network with matched parameter count
to test Recurrent Latent Computation vs Ordinary Forward Depth.
"""

from typing import Optional, Tuple
import chess
import torch
import torch.nn as nn
from engine.board.representation import win_prob_to_cp
from neural.encoder.board_encoder import BoardEncoder


class FeedForwardBaseline(nn.Module):
    def __init__(
        self,
        input_dim: int = 773,
        latent_dim: int = 128,
        num_layers: int = 4,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim

        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim),
            nn.LayerNorm(latent_dim),
        )

        # Non-tied stacked layers (each layer has its own independent weights)
        layers = []
        for _ in range(num_layers):
            block = nn.Sequential(
                nn.LayerNorm(latent_dim),
                nn.Linear(latent_dim, 256),
                nn.GELU(),
                nn.Linear(256, latent_dim),
            )
            layers.append(block)
        self.stacked_layers = nn.ModuleList(layers)

        # Output heads
        self.value_head = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )
        self.uncertainty_head = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        for layer in self.stacked_layers:
            z = z + layer(z)
        val = self.value_head(z)
        unc = self.uncertainty_head(z)
        return val, unc

    @torch.no_grad()
    def evaluate_board(self, board: chess.Board) -> int:
        self.eval()
        x = BoardEncoder.encode_board(board).unsqueeze(0)
        val, _ = self.forward(x)
        p_white = val.item()
        cp_white = win_prob_to_cp(p_white)
        return int(cp_white if board.turn == chess.WHITE else -cp_white)

    def save_weights(self, path: str):
        torch.save(self.state_dict(), path)

    def load_weights(self, path: str):
        self.load_state_dict(torch.load(path, map_location=torch.device("cpu")))
        self.eval()
