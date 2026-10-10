"""
Random 8-Ply Evil Twin Forger for EvilTwin (Mahix).
Generates adversarial candidates by taking plausible random walks from seed positions
and detecting shallow-vs-deep evaluation gaps.
"""

from dataclasses import dataclass
import random
from typing import List, Optional, Tuple
import chess
from engine.evaluators import StockfishOracle
from forger.lie_detector import GapCalculator, GapMetrics
from forger.plausibility import PlausibilityFilter


@dataclass
class ForgedCandidate:
    seed_fen: str
    candidate_fen: str
    move_sequence_uci: List[str]
    plies: int
    plausibility: float
    gap_metrics: GapMetrics
    forge_score: float

    def to_dict(self) -> dict:
        return {
            "seed_fen": self.seed_fen,
            "candidate_fen": self.candidate_fen,
            "move_sequence_uci": self.move_sequence_uci,
            "plies": self.plies,
            "plausibility": self.plausibility,
            "gap_metrics": self.gap_metrics.to_dict(),
            "forge_score": self.forge_score,
        }


class RandomWalkForger:
    def __init__(
        self,
        oracle: StockfishOracle,
        gap_calculator: Optional[GapCalculator] = None,
        plausibility_filter: Optional[PlausibilityFilter] = None,
        shallow_depth: int = 6,
        deep_depth: int = 16,
        seed: int = 42,
    ):
        self.oracle = oracle
        self.gap_calculator = gap_calculator or GapCalculator()
        self.plausibility_filter = plausibility_filter or PlausibilityFilter()
        self.shallow_depth = shallow_depth
        self.deep_depth = deep_depth
        self.rng = random.Random(seed)

    def forge_candidates_from_seed(
        self,
        seed_fen: str,
        num_walks: int = 8,
        min_plies: int = 2,
        max_plies: int = 8,
    ) -> List[ForgedCandidate]:
        """
        Executes random walks from a seed position to discover adversarial candidate positions.
        """
        candidates: List[ForgedCandidate] = []

        for _ in range(num_walks):
            board = chess.Board(seed_fen)
            moves_applied: List[str] = []
            transitions: List[Tuple[float, float]] = []

            walk_len = self.rng.randint(min_plies, max_plies)

            for step in range(walk_len):
                if board.is_game_over():
                    break

                legal_moves = list(board.legal_moves)
                if not legal_moves:
                    break

                # Bias move selection towards tactically rich or plausible moves
                # 50% of the time, pick captures/checks, otherwise random legal move
                tactical_moves = [m for m in legal_moves if board.is_capture(m) or board.gives_check(m)]
                if tactical_moves and self.rng.random() < 0.5:
                    chosen_move = self.rng.choice(tactical_moves)
                else:
                    chosen_move = self.rng.choice(legal_moves)

                # Track transition plausibility (approximate: captures/checks are plausible, random quiet moves slightly penalized)
                if board.is_capture(chosen_move) or board.gives_check(chosen_move):
                    eval_move = 0.0
                    eval_best = 20.0
                else:
                    eval_move = 0.0
                    eval_best = 60.0
                transitions.append((eval_move, eval_best))

                board.push(chosen_move)
                moves_applied.append(chosen_move.uci())

            if board.is_game_over():
                continue

            candidate_fen = board.fen()
            plausibility = self.plausibility_filter.sequence_plausibility(transitions)

            # Evaluate with shallow and deep oracle
            shallow_res = self.oracle.evaluate(board, depth=self.shallow_depth)
            deep_res = self.oracle.evaluate(board, depth=self.deep_depth)

            # Lie detector gap
            gap_metrics = self.gap_calculator.calculate(shallow_res, deep_res, board)
            forge_score = self.plausibility_filter.compute_forge_score(
                gap_metrics.difficulty, plausibility
            )

            candidates.append(
                ForgedCandidate(
                    seed_fen=seed_fen,
                    candidate_fen=candidate_fen,
                    move_sequence_uci=moves_applied,
                    plies=len(moves_applied),
                    plausibility=plausibility,
                    gap_metrics=gap_metrics,
                    forge_score=forge_score,
                )
            )

        return candidates
