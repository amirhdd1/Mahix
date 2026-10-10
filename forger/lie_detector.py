"""
The Lie Detector & Gap Calculator for EvilTwin (Mahix).
Measures evaluation disagreement, move disagreement, and PV instability
between shallow and deep searches, normalized by position phase.
"""

from dataclasses import dataclass
from typing import List, Optional
import chess
from engine.board.representation import calculate_phase
from engine.evaluators import OracleEvalResult


@dataclass
class GapMetrics:
    eval_shallow_cp: float
    eval_deep_cp: float
    gap_cp: float
    best_move_shallow: Optional[chess.Move]
    best_move_deep: Optional[chess.Move]
    move_disagreement: bool
    pv_instability: float
    phase: float
    difficulty: float

    def to_dict(self) -> dict:
        return {
            "eval_shallow_cp": self.eval_shallow_cp,
            "eval_deep_cp": self.eval_deep_cp,
            "gap_cp": self.gap_cp,
            "best_move_shallow": self.best_move_shallow.uci() if self.best_move_shallow else None,
            "best_move_deep": self.best_move_deep.uci() if self.best_move_deep else None,
            "move_disagreement": self.move_disagreement,
            "pv_instability": self.pv_instability,
            "phase": self.phase,
            "difficulty": self.difficulty,
        }


class GapCalculator:
    def __init__(
        self,
        w_eval: float = 1.0,        # Weight on eval gap (in pawns, i.e. cp/100)
        w_move: float = 1.5,        # Weight on move disagreement (0 or 1)
        w_pv: float = 0.5,          # Weight on PV instability [0, 1]
    ):
        self.w_eval = w_eval
        self.w_move = w_move
        self.w_pv = w_pv

    def _compute_pv_instability(
        self, pv1: List[chess.Move], pv2: List[chess.Move]
    ) -> float:
        """
        Computes instability in [0.0, 1.0] between two PV move sequences.
        1.0 means completely disjoint, 0.0 means identical prefix.
        """
        if not pv1 or not pv2:
            return 1.0 if (pv1 or pv2) else 0.0

        min_len = min(len(pv1), len(pv2))
        matching_prefix = 0
        for m1, m2 in zip(pv1[:min_len], pv2[:min_len]):
            if m1 == m2:
                matching_prefix += 1
            else:
                break

        return 1.0 - (matching_prefix / max(1, min_len))

    def calculate(
        self,
        eval_shallow: OracleEvalResult,
        eval_deep: OracleEvalResult,
        board: chess.Board,
    ) -> GapMetrics:
        gap_cp = abs(eval_shallow.score_cp - eval_deep.score_cp)
        # Cap huge mate score discrepancies to avoid numerical instability
        gap_cp_capped = min(1500.0, gap_cp)

        move_disagree = (
            eval_shallow.best_move != eval_deep.best_move
            if (eval_shallow.best_move and eval_deep.best_move)
            else False
        )

        pv_instab = self._compute_pv_instability(eval_shallow.pv, eval_deep.pv)
        phase = calculate_phase(board)

        # Endgame normalization: 1 pawn in an endgame (phase ~ 0) is more decisive than in a complex middlegame
        # Phase multiplier: 1.0 for middlegame, up to 1.5 for endgames
        phase_multiplier = 1.0 + 0.5 * (1.0 - phase)

        # Raw difficulty
        raw_difficulty = (
            self.w_eval * (gap_cp_capped / 100.0)
            + self.w_move * (1.0 if move_disagree else 0.0)
            + self.w_pv * pv_instab
        )

        difficulty = raw_difficulty * phase_multiplier

        return GapMetrics(
            eval_shallow_cp=eval_shallow.score_cp,
            eval_deep_cp=eval_deep.score_cp,
            gap_cp=gap_cp,
            best_move_shallow=eval_shallow.best_move,
            best_move_deep=eval_deep.best_move,
            move_disagreement=move_disagree,
            pv_instability=pv_instab,
            phase=phase,
            difficulty=difficulty,
        )
