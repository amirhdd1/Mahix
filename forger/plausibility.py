"""
Plausibility Filter and Forge Scoring for EvilTwin (Mahix).
Ensures adversarial positions remain reachable, legal, and grounded in plausible play.
"""

import math
from typing import List, Tuple


class PlausibilityFilter:
    def __init__(self, temperature: float = 120.0, alpha: float = 1.0):
        """
        temperature: centipawn scale controlling move plausibility tolerance.
                     120 cp means a 1.2-pawn mistake has exp(-1) ~= 0.37 plausibility.
        alpha: exponent controlling how aggressively plausibility is factored into forge score.
        """
        self.temperature = temperature
        self.alpha = alpha

    def move_plausibility(self, eval_move_cp: float, eval_best_cp: float) -> float:
        """
        Computes transition plausibility:
        P(move) = exp(-max(0, eval_best - eval_move) / temperature)
        Note: eval is from perspective of the player making the move!
        """
        loss = max(0.0, eval_best_cp - eval_move_cp)
        return math.exp(-loss / self.temperature)

    def sequence_plausibility(
        self, transitions: List[Tuple[float, float]]
    ) -> float:
        """
        Computes cumulative plausibility for a sequence of moves:
        P(sequence) = product(P(move_i))
        transitions: list of (eval_chosen_move_cp, eval_best_move_cp)
        """
        if not transitions:
            return 1.0

        p = 1.0
        for eval_move, eval_best in transitions:
            p *= self.move_plausibility(eval_move, eval_best)
            if p < 1e-6:
                return 1e-6
        return p

    def compute_forge_score(self, difficulty: float, plausibility: float) -> float:
        """
        forge_score = difficulty * (plausibility ^ alpha)
        """
        return difficulty * (plausibility ** self.alpha)
