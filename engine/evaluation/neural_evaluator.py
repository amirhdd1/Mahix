# Copyright (C) 2026 Amirhossein Haddadi
# SPDX-License-Identifier: GPL-3.0-only
"""
Neural Evaluator integrating SmallValueNet into SearchEngine for EvilTwin (Mahix).
"""

import chess
from engine.evaluation.base import BaseEvaluator
from neural.value.small_value_net import SmallValueNet


class NeuralEvaluator(BaseEvaluator):
    def __init__(self, model: SmallValueNet):
        self.model = model
        self.model.eval()

    def evaluate(self, board: chess.Board) -> int:
        if board.is_checkmate():
            return -30000
        if board.is_stalemate() or board.is_insufficient_material() or board.can_claim_draw():
            return 0

        return self.model.evaluate_board(board)
