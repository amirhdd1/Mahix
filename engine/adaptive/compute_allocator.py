"""
Adaptive Compute Allocator for EvilTwin (Mahix).
Implements the core Milestone 3 pipeline:
DLR -> Uncertainty -> Adaptive Thought -> Tactical Verification.
Dynamically directs computation to positions where uncertainty is high,
halting early when positions are quiet.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import chess

from engine.search.alpha_beta import SearchEngine, SearchResult
from engine.verifier.tactical_verifier import TacticalVerifier
from neural.recurrent.dlr_net import DLRNetwork
from engine.evaluation.base import BaseEvaluator
from engine.board.representation import win_prob_to_cp


@dataclass
class AdaptiveEvalResult:
    score_cp: int
    uncertainty: float
    steps_used: int
    verifier_triggered: bool
    is_falsified: bool


class AdaptiveEvaluator(BaseEvaluator):
    def __init__(
        self,
        model: DLRNetwork,
        verifier: Optional[TacticalVerifier] = None,
        tau_low: float = 0.08,
        tau_high: float = 0.18,
    ):
        self.model = model
        self.verifier = verifier or TacticalVerifier(max_depth=4)
        self.tau_low = tau_low
        self.tau_high = tau_high
        self.model.eval()

        # Profiling stats
        self.total_evals = 0
        self.t1_halts = 0
        self.t4_deliberations = 0
        self.t8_deliberations = 0
        self.verifier_triggers = 0
        self.falsifications = 0

    def evaluate_adaptive(self, board: chess.Board) -> AdaptiveEvalResult:
        self.total_evals += 1

        if board.is_checkmate():
            return AdaptiveEvalResult(-30000, 0.0, 0, False, False)
        if board.is_stalemate() or board.is_insufficient_material() or board.can_claim_draw():
            return AdaptiveEvalResult(0, 0.0, 0, False, False)

        # 1. Fast Path: Initial Cheap Thought (T=1)
        cp_t1, u_t1 = self.model.evaluate_board(board, steps=1)

        forcing_count = sum(1 for m in board.legal_moves if board.is_capture(m) or board.gives_check(m))
        is_forcing = forcing_count >= 3 or board.is_check()

        # Gate 1: If uncertainty is low and position is quiet -> Halt early at T=1!
        if u_t1 <= self.tau_low and not is_forcing:
            self.t1_halts += 1
            return AdaptiveEvalResult(
                score_cp=cp_t1,
                uncertainty=u_t1,
                steps_used=1,
                verifier_triggered=False,
                is_falsified=False,
            )

        # Gate 2: Moderate uncertainty -> Recurrent deliberation at T=4
        if u_t1 <= self.tau_high and not is_forcing:
            self.t4_deliberations += 1
            cp_t4, u_t4 = self.model.evaluate_board(board, steps=4)
            return AdaptiveEvalResult(
                score_cp=cp_t4,
                uncertainty=u_t4,
                steps_used=4,
                verifier_triggered=False,
                is_falsified=False,
            )

        # Gate 3: High uncertainty or sharp forcing tension -> Full thought T=8 + Tactical Verifier
        self.t8_deliberations += 1
        cp_t8, u_t8 = self.model.evaluate_board(board, steps=8)

        # Tactical Verification check
        self.verifier_triggers += 1
        legal = list(board.legal_moves)
        if legal:
            # Check candidate move
            candidate_move = legal[0]
            is_falsified, verified_score, _ = self.verifier.verify_candidate_move(
                board, candidate_move, cp_t8, depth=4
            )
            if is_falsified:
                self.falsifications += 1
                return AdaptiveEvalResult(
                    score_cp=verified_score,
                    uncertainty=u_t8,
                    steps_used=8,
                    verifier_triggered=True,
                    is_falsified=True,
                )

        return AdaptiveEvalResult(
            score_cp=cp_t8,
            uncertainty=u_t8,
            steps_used=8,
            verifier_triggered=True,
            is_falsified=False,
        )

    def evaluate(self, board: chess.Board) -> int:
        res = self.evaluate_adaptive(board)
        return res.score_cp

    def get_profiling_stats(self) -> dict:
        tot = max(1, self.total_evals)
        return {
            "total_evals": self.total_evals,
            "t1_halts_pct": (self.t1_halts / tot) * 100,
            "t4_deliberations_pct": (self.t4_deliberations / tot) * 100,
            "t8_deliberations_pct": (self.t8_deliberations / tot) * 100,
            "verifier_triggers_pct": (self.verifier_triggers / tot) * 100,
            "falsifications": self.falsifications,
        }
