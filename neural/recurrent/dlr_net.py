"""
Dynamic Latent Rollout (DLR) Neural Network for EvilTwin (Mahix).
Implements weight-tied recurrent internal computation with intermediate
supervision, uncertainty estimation, and thought-consistency training.
"""

from typing import Dict, List, Optional, Tuple, Union
import chess
import torch
import torch.nn as nn
from engine.board.representation import win_prob_to_cp
from neural.encoder.board_encoder import BoardEncoder


class ThoughtBlock(nn.Module):
    """
    Weight-tied recurrent reasoning block.
    Transforms latent chess thought state z_t -> z_{t+1}.
    """
    def __init__(self, latent_dim: int = 128, expansion_dim: int = 256, dropout: float = 0.05):
        super().__init__()
        self.norm = nn.LayerNorm(latent_dim)
        self.dense1 = nn.Linear(latent_dim, expansion_dim)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.dense2 = nn.Linear(expansion_dim, latent_dim)
        self.gate = nn.Linear(latent_dim, latent_dim)
        self.sigmoid = nn.Sigmoid()

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # Pre-norm residual stream with highway gating
        normed = self.norm(z)
        h = self.dense2(self.dropout(self.act(self.dense1(normed))))
        g = self.sigmoid(self.gate(normed))
        return z + g * h


class DLRNetwork(nn.Module):
    def __init__(
        self,
        input_dim: int = 773,
        latent_dim: int = 128,
        expansion_dim: int = 256,
        default_steps: int = 4,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.default_steps = default_steps

        # 1. Board Encoder: Encodes physical chess geometry into latent space z0
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim),
            nn.LayerNorm(latent_dim),
        )

        # 2. Shared Weight-Tied Recurrent Thought Block
        self.recurrent_block = ThoughtBlock(latent_dim=latent_dim, expansion_dim=expansion_dim)

        # 3. Value Head: V(z_t) -> Win Probability for White in [0, 1]
        self.value_head = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

        # 4. Uncertainty Head: U(z_t) -> Predicted Evaluation Dispersion / Uncertainty in [0, 1]
        self.uncertainty_head = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

    def forward(
        self, x: torch.Tensor, steps: Optional[int] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor], List[torch.Tensor]]:
        """
        x: (batch_size, input_dim)
        steps: number of recurrent thought iterations T (defaults to self.default_steps)

        Returns:
            final_value: V(z_T) of shape (batch_size, 1)
            final_uncertainty: U(z_T) of shape (batch_size, 1)
            all_values: list of [V(z_1), ..., V(z_T)]
            all_uncertainties: list of [U(z_1), ..., U(z_T)]
        """
        T = steps or self.default_steps
        z = self.encoder(x)

        all_values = []
        all_uncertainties = []

        for t in range(T):
            z = self.recurrent_block(z)
            v_t = self.value_head(z)
            u_t = self.uncertainty_head(z)
            all_values.append(v_t)
            all_uncertainties.append(u_t)

        final_value = all_values[-1]
        final_uncertainty = all_uncertainties[-1]

        return final_value, final_uncertainty, all_values, all_uncertainties

    @torch.no_grad()
    def evaluate_board(self, board: chess.Board, steps: Optional[int] = None) -> Tuple[int, float]:
        """
        Returns (centipawns_side_to_move, uncertainty_prob).
        """
        self.eval()
        x = BoardEncoder.encode_board(board).unsqueeze(0)
        final_val, final_unc, _, _ = self.forward(x, steps=steps)

        p_white = final_val.item()
        cp_white = win_prob_to_cp(p_white)
        cp_side = int(cp_white if board.turn == chess.WHITE else -cp_white)
        uncertainty = final_unc.item()

        return cp_side, float(uncertainty)

    def save_weights(self, path: str):
        torch.save(self.state_dict(), path)

    def load_weights(self, path: str):
        self.load_state_dict(torch.load(path, map_location=torch.device("cpu")))
        self.eval()
