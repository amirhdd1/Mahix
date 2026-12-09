# Copyright (C) 2026 Amirhossein Haddadi
# SPDX-License-Identifier: GPL-3.0-only
"""
Base Evaluator interface for EvilTwin (Mahix).
All evaluators (classical, neural, ensemble) implement this contract.
"""

from abc import ABC, abstractmethod
import chess


class BaseEvaluator(ABC):
    @abstractmethod
    def evaluate(self, board: chess.Board) -> int:
        """
        Evaluates the board position.
        Returns integer score in centipawns from the perspective of board.turn
        (positive means advantage for the side to move, suitable for Negamax).
        """
        pass

    def evaluate_white(self, board: chess.Board) -> int:
        """
        Returns centipawns from White's perspective.
        """
        score = self.evaluate(board)
        return score if board.turn == chess.WHITE else -score
