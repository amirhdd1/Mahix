"""
neural/recurrent/dlr_policy_net.py — Dual-Head Policy & Value Network for Mahix.
Combines recurrent latent reasoning (T=2) with joint Value estimation,
Uncertainty quantification, and Master Move Policy prediction (4,544 move classes).
"""

from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
from neural.recurrent.dlr_net import ThoughtBlock
from neural.policy.move_mapping import NUM_MOVES

class DLRPolicyValueNetwork(nn.Module):
    def __init__(
        self,
        input_dim: int = 773,
        latent_dim: int = 256,
        expansion_dim: int = 512,
        num_moves: int = NUM_MOVES,
        default_steps: int = 2,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.expansion_dim = expansion_dim
        self.num_moves = num_moves
        self.default_steps = default_steps

        # 1. Physical Board Encoder (773 -> 256)
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim),
            nn.LayerNorm(latent_dim),
        )

        # 2. Shared Weight-Tied Recurrent Thought Block
        self.recurrent_block = ThoughtBlock(
            latent_dim=latent_dim,
            expansion_dim=expansion_dim,
            dropout=0.05
        )

        # 3. Value Head (256 -> 64 -> 1 -> Sigmoid)
        self.value_head = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

        # 4. Uncertainty Head (256 -> 64 -> 1 -> Sigmoid)
        self.uncertainty_head = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

        # 5. Policy Head (256 -> 512 -> 4544 move logits)
        self.policy_head = nn.Sequential(
            nn.Linear(latent_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.05),
            nn.Linear(512, num_moves),
        )

    def forward(self, x: torch.Tensor, steps: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if steps is None:
            steps = self.default_steps

        z = self.encoder(x)
        for _ in range(steps):
            z = self.recurrent_block(z)

        val = self.value_head(z)
        unc = self.uncertainty_head(z)
        policy_logits = self.policy_head(z)
        return val, unc, policy_logits

    def predict_move_probabilities(self, x: torch.Tensor) -> torch.Tensor:
        """Returns softmax move probabilities [batch, num_moves]."""
        with torch.no_grad():
            _, _, logits = self.forward(x)
            return torch.softmax(logits, dim=-1)
