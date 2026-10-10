"""
Grounded Adaptive Search (GAS) for EvilTwin (Mahix) — Milestone 3B.
Three tightly integrated stages:
1. Uncertainty Router: Estimates U(s) and tactical volatility V(s).
2. Adaptive DLR: Selects T in {1, 2, 4} based on uncertainty routing.
3. Tactical Verifier: Runs exact forcing search when U > tau or tactical detector fires.
"""

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import chess

from engine.evaluation.base import BaseEvaluator
from engine.verifier.tactical_verifier import TacticalVerifier
from neural.recurrent.dlr_net import DLRNetwork
from engine.board.representation import win_prob_to_cp


@dataclass
class GASMetrics:
    score_cp: int
    uncertainty: float
    chosen_t: int
    tactical_detector_fired: bool
    verifier_triggered: bool
    is_falsified: bool


class TacticalDetector:
    """
    Fast rule-based tactical volatility detector.
    Detects checks, captures, promotions, and king exposure without full tree search.
    """
    @staticmethod
    def detect(board: chess.Board) -> Tuple[bool, float, int]:
        """
        Returns (fired, volatility_score, forcing_move_count)
        """
        if board.is_check():
            return True, 1.0, 1

        forcing_moves = 0
        checks = 0
        captures = 0

        for m in board.legal_moves:
            if board.gives_check(m):
                checks += 1
                forcing_moves += 1
            elif board.is_capture(m):
                captures += 1
                forcing_moves += 1
            elif m.promotion is not None:
                forcing_moves += 1

        total_legal = board.legal_moves.count()
        if total_legal == 0:
            return False, 0.0, 0

        volatility = min(1.0, (forcing_moves / total_legal) * 2.0)
        # Tactical detector fires if checks exist or >= 3 forcing moves or volatility > 0.35
        fired = checks > 0 or forcing_moves >= 3 or volatility > 0.35

        return fired, volatility, forcing_moves


class UncertaintyRouter:
    """
    Stage 1: Evaluates initial uncertainty U(s) and routes to T in {1, 2, 4}.
    Supports modes:
    - 'combined': U(s) + tactical volatility V(s) (Full GAS)
    - 'uncertainty': U(s) only (tactical detector ignored)
    - 'tactical': V(s) only (uncertainty ignored)
    - 'random': matched probability distribution
    - 't1': fixed T=1
    - 't4': fixed T=4
    """
    def __init__(
        self,
        tau_t1: float = 0.025,   # Below this -> T=1
        tau_t2: float = 0.045,   # Below this -> T=2, above -> T=4
        tau_verify: float = 0.040, # Above this -> trigger Tactical Verifier
        mode: str = "combined",
        random_probs: Optional[Tuple[float, float, float]] = None,
    ):
        self.tau_t1 = tau_t1
        self.tau_t2 = tau_t2
        self.tau_verify = tau_verify
        self.mode = mode
        self.random_probs = random_probs or (0.204, 0.152, 0.644)

    def route(self, uncertainty: float, tactical_fired: bool) -> Tuple[int, bool]:
        """
        Returns (chosen_T, should_verify)
        """
        if self.mode == "t1":
            return 1, False
        elif self.mode == "t4":
            return 4, True
        elif self.mode == "random":
            import random
            r = random.random()
            p1, p2, p4 = self.random_probs
            if r < p1:
                return 1, False
            elif r < p1 + p2:
                return 2, False
            else:
                return 4, True
        elif self.mode == "tactical":
            if tactical_fired:
                return 4, True
            else:
                # Moderate tension fallback to balance compute
                return 2 if uncertainty > self.tau_t2 else 1, False
        elif self.mode == "uncertainty":
            # Pure uncertainty routing without tactical rules
            if uncertainty <= self.tau_t1:
                return 1, False
            elif uncertainty <= self.tau_t2:
                return 2, uncertainty > self.tau_verify
            else:
                return 4, True
        else:
            # Default: 'combined'
            if tactical_fired:
                return 4, True

            if uncertainty <= self.tau_t1:
                return 1, False
            elif uncertainty <= self.tau_t2:
                should_verify = uncertainty > self.tau_verify
                return 2, should_verify
            else:
                return 4, True


class GroundedAdaptiveEvaluator(BaseEvaluator):
    """
    Full 3-stage Grounded Adaptive Search Evaluator.
    """
    def __init__(
        self,
        model: DLRNetwork,
        verifier: Optional[TacticalVerifier] = None,
        router: Optional[UncertaintyRouter] = None,
        enable_verifier: bool = True,
        force_fixed_t: Optional[int] = None,
    ):
        self.model = model
        self.verifier = verifier or TacticalVerifier(max_depth=4)
        self.router = router or UncertaintyRouter()
        self.enable_verifier = enable_verifier
        self.force_fixed_t = force_fixed_t
        self.model.eval()

        # Profiling counters
        self.eval_count = 0
        self.t1_count = 0
        self.t2_count = 0
        self.t4_count = 0
        self.verifier_count = 0
        self.falsification_count = 0
        self.total_time_ms = 0.0
        self.probe_time_ms = 0.0
        self.dlr_time_ms = 0.0
        self.verifier_time_ms = 0.0

    def reset_stats(self):
        self.eval_count = 0
        self.t1_count = 0
        self.t2_count = 0
        self.t4_count = 0
        self.verifier_count = 0
        self.falsification_count = 0
        self.total_time_ms = 0.0
        self.probe_time_ms = 0.0
        self.dlr_time_ms = 0.0
        self.verifier_time_ms = 0.0
        if self.verifier:
            self.verifier.reset_stats()

    def evaluate_gas(self, board: chess.Board) -> GASMetrics:
        t_start = time.perf_counter()
        self.eval_count += 1

        if board.is_checkmate():
            return GASMetrics(-30000, 0.0, 0, False, False, False)
        if board.is_stalemate() or board.is_insufficient_material() or board.can_claim_draw():
            return GASMetrics(0, 0.0, 0, False, False, False)

        # Stage 1: Fast Probe (T=1) for initial evaluation and uncertainty U(s)
        t_probe0 = time.perf_counter()
        cp_t1, u_s = self.model.evaluate_board(board, steps=1)
        tactical_fired, volatility, _ = TacticalDetector.detect(board)
        self.probe_time_ms += (time.perf_counter() - t_probe0) * 1000.0

        # Routing decision
        if self.force_fixed_t is not None:
            chosen_t = self.force_fixed_t
            should_verify = (u_s > self.router.tau_verify or tactical_fired) if self.enable_verifier else False
        else:
            chosen_t, should_verify = self.router.route(u_s, tactical_fired)
            if not self.enable_verifier:
                should_verify = False

        # Stage 2: Adaptive DLR Rollout
        t_dlr0 = time.perf_counter()
        if chosen_t == 1:
            self.t1_count += 1
            eval_score = cp_t1
        elif chosen_t == 2:
            self.t2_count += 1
            eval_score, _ = self.model.evaluate_board(board, steps=2)
            self.dlr_time_ms += (time.perf_counter() - t_dlr0) * 1000.0
        else:
            self.t4_count += 1
            eval_score, _ = self.model.evaluate_board(board, steps=4)
            self.dlr_time_ms += (time.perf_counter() - t_dlr0) * 1000.0

        # Stage 3: Tactical Verifier Grounding
        is_falsified = False
        if should_verify and self.enable_verifier:
            self.verifier_count += 1
            t_verif0 = time.perf_counter()
            falsified, verified_score, _ = self.verifier.verify_position(
                board, eval_score, depth=4
            )
            self.verifier_time_ms += (time.perf_counter() - t_verif0) * 1000.0
            if falsified:
                self.falsification_count += 1
                is_falsified = True
                eval_score = verified_score

        self.total_time_ms += (time.perf_counter() - t_start) * 1000.0

        return GASMetrics(
            score_cp=eval_score,
            uncertainty=u_s,
            chosen_t=chosen_t,
            tactical_detector_fired=tactical_fired,
            verifier_triggered=should_verify,
            is_falsified=is_falsified,
        )

    def evaluate(self, board: chess.Board) -> int:
        return self.evaluate_gas(board).score_cp

    def get_profiling_stats(self) -> dict:
        tot = max(1, self.eval_count)
        v_nodes = getattr(self.verifier, "total_nodes_evaluated", 0) if self.verifier else 0
        return {
            "total_evals": self.eval_count,
            "t1_pct": (self.t1_count / tot) * 100,
            "t2_pct": (self.t2_count / tot) * 100,
            "t4_pct": (self.t4_count / tot) * 100,
            "avg_t": (self.t1_count * 1 + self.t2_count * 2 + self.t4_count * 4) / tot,
            "verifier_trigger_pct": (self.verifier_count / tot) * 100,
            "falsifications": self.falsification_count,
            "total_time_ms": self.total_time_ms,
            "probe_time_ms": self.probe_time_ms,
            "dlr_time_ms": self.dlr_time_ms,
            "verifier_time_ms": self.verifier_time_ms,
            "verifier_nodes_evaluated": v_nodes,
            "ms_per_eval": self.total_time_ms / tot,
            "ms_per_dlr": (self.probe_time_ms + self.dlr_time_ms) / tot,
            "ms_per_verifier": self.verifier_time_ms / max(1, self.verifier_count),
        }
