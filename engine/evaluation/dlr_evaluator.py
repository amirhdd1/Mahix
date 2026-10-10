"""
DLR Evaluator for EvilTwin (Mahix).
Integrates Dynamic Latent Rollout network into search engines with configurable thought steps.
"""

from typing import Optional, Tuple
import chess
from engine.evaluation.base import BaseEvaluator
from neural.recurrent.dlr_net import DLRNetwork


class DLREvaluator(BaseEvaluator):
    def __init__(self, model: DLRNetwork, thought_steps: int = 4):
        self.model = model
        self.thought_steps = thought_steps
        self.model.eval()

    def set_thought_steps(self, steps: int):
        self.thought_steps = max(1, steps)

    def evaluate(self, board: chess.Board) -> int:
        if board.is_checkmate():
            return -30000
        if board.is_insufficient_material() or board.is_repetition(2):
            return 0

        score, _ = self.model.evaluate_board(board, steps=self.thought_steps)
        return score

    def evaluate_with_uncertainty(self, board: chess.Board) -> Tuple[int, float]:
        if board.is_checkmate():
            return -30000, 0.0
        if board.is_insufficient_material() or board.is_repetition(2):
            return 0, 0.0

        return self.model.evaluate_board(board, steps=self.thought_steps)
