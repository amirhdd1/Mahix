"""
Efficient Grounded Search (EGS) for EvilTwin (Mahix) — Milestone 3D.

Clean Architecture:
                 Position s
                     │
                     ▼
               DLR T=1 probe
                     │
           ┌─────────┴─────────┐
           │                   │
      Quiet position      Tactical Volatility V(s)
           │                   │
           ▼                   ▼
        Trust T1        DLR T=4 Rollout
                               │
                               ▼
                      Tactical Verification
                               │
                       ┌───────┴───────┐
                       │               │
                     Safe          Grounded
                       │               │
                       ▼               ▼
                     T=4 cp     Verified Tactical cp
"""

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import chess

from engine.evaluation.base import BaseEvaluator
from engine.board.representation import PIECE_VALUES, win_prob_to_cp, cp_to_win_prob
from engine.tt.transposition_table import TranspositionTable, FLAG_EXACT, FLAG_LOWERBOUND, FLAG_UPPERBOUND
from neural.recurrent.dlr_net import DLRNetwork

MATE_SCORE = 30000
FORCING_DELTA = 150  # 1.5 pawns loss considered a tactical falsification


@dataclass
class EGSMetrics:
    score_cp: int
    chosen_t: int
    is_volatile: bool
    volatility_score: float
    verifier_triggered: bool
    is_falsified: bool
    verifier_nodes: int


class SelectiveTacticalDetector:
    """
    Evaluates: Trigger = f(V, checks, captures, king_exposure, material_imbalance)
    Identifies positions requiring concrete tactical verification without wasting
    search budget on quiet nodes.
    """
    @staticmethod
    def detect(board: chess.Board) -> Tuple[bool, float, Dict]:
        if board.is_check():
            return True, 1.0, {"in_check": True, "forcing": 1, "king_exp": 1.0, "hanging": 0}

        total_legal = board.legal_moves.count()
        if total_legal == 0:
            return False, 0.0, {}

        checks = 0
        captures = 0
        promotions = 0
        for m in board.legal_moves:
            if board.gives_check(m):
                checks += 1
            elif board.is_capture(m):
                captures += 1
            elif m.promotion is not None:
                promotions += 1

        forcing_count = checks + captures + promotions
        forcing_ratio = min(1.0, forcing_count / max(1, total_legal))

        # King exposure: enemy piece attacks to king ring squares
        king_sq = board.king(board.turn)
        king_exposure = 0.0
        if king_sq is not None:
            king_ring = chess.SquareSet(chess.BB_KING_ATTACKS[king_sq])
            opp_color = not board.turn
            attacks_on_ring = sum(1 for sq in king_ring if board.is_attacked_by(opp_color, sq))
            king_exposure = min(1.0, attacks_on_ring / 3.0)

        # Hanging / attacked pieces (material imbalance threat)
        hanging_count = 0
        for sq in board.piece_map():
            piece = board.piece_at(sq)
            if piece.color == board.turn and piece.piece_type != chess.KING:
                if board.is_attacked_by(not board.turn, sq) and not board.is_attacked_by(board.turn, sq):
                    hanging_count += 1

        hanging_score = min(1.0, hanging_count * 0.5)

        # Composite tactical volatility score
        score = (
            (0.50 if checks > 0 else 0.0) +
            (0.35 * forcing_ratio) +
            (0.25 * king_exposure) +
            (0.30 * hanging_score)
        )
        score = min(1.0, score)

        # Selective trigger rule
        is_volatile = (checks > 0) or (hanging_count > 0 and forcing_count >= 1) or (score >= 0.40)

        return is_volatile, score, {
            "checks": checks,
            "forcing": forcing_count,
            "ratio": forcing_ratio,
            "king_exp": king_exposure,
            "hanging": hanging_count,
            "score": score,
        }


class EfficientTacticalVerifier:
    """
    High-efficiency tactical verification engine.
    Key optimizations:
    1. Breakthrough focus: prioritizes winning checks/captures/mate, suppressing harmful null-move noise.
    2. Transposition Table caching: reuses forcing tree evaluations across transpositions.
    3. Node capping: bounds verification tree search to max_nodes per call.
    """
    def __init__(
        self,
        max_depth: int = 4,
        max_nodes_per_eval: int = 40,
        mode: str = "integrated",
        tt: Optional[TranspositionTable] = None,
    ):
        self.max_depth = max_depth
        self.max_nodes_per_eval = max_nodes_per_eval
        self.mode = mode
        self.tt = tt or TranspositionTable(size_power_of_two=16)

        # Telemetry
        self.total_nodes_evaluated = 0
        self.total_time_ms = 0.0
        self.total_verifications = 0
        self.nodes_evaluated_this_call = 0
        self.controller = None

    def set_controller(self, controller):
        self.controller = controller

    def is_stopped(self) -> bool:
        if self.controller is not None:
            if hasattr(self.controller, "is_time_up") and self.controller.is_time_up():
                return True
            if getattr(self.controller, "stop_search", False):
                return True
        return False

    def reset_stats(self):
        self.total_nodes_evaluated = 0
        self.total_time_ms = 0.0
        self.total_verifications = 0
        self.nodes_evaluated_this_call = 0

    def _get_forcing_moves(self, board: chess.Board) -> List[chess.Move]:
        forcing = []
        for m in board.legal_moves:
            if board.is_capture(m) or board.gives_check(m) or m.promotion is not None:
                forcing.append(m)
        return forcing

    def _static_exchange_eval(self, board: chess.Board) -> int:
        score = 0
        for sq, piece in board.piece_map().items():
            val = PIECE_VALUES.get(piece.piece_type, 0)
            if piece.color == board.turn:
                score += val
            else:
                score -= val
        return score

    def _forcing_search(
        self,
        board: chess.Board,
        depth: int,
        alpha: int,
        beta: int,
        ply: int,
        use_tt: bool = True,
    ) -> int:
        self.nodes_evaluated_this_call += 1
        self.total_nodes_evaluated += 1

        if self.nodes_evaluated_this_call >= self.max_nodes_per_eval or self.is_stopped():
            return alpha

        if board.is_checkmate():
            return -MATE_SCORE + ply
        if board.is_stalemate():
            return 0

        # TT probe
        key = None
        if use_tt and self.tt is not None:
            key = self.tt.get_hash(board)
            tt_val, tt_move = self.tt.probe(key, depth, alpha, beta)
            if tt_val is not None:
                return tt_val

        in_check = board.is_check()
        stand_pat = None
        if not in_check:
            stand_pat = self._static_exchange_eval(board)
            if stand_pat >= beta:
                if use_tt and key is not None:
                    self.tt.store(key, depth, beta, FLAG_LOWERBOUND, None)
                return beta
            if stand_pat > alpha:
                alpha = stand_pat

        if depth <= 0:
            val = stand_pat if not in_check else alpha
            if use_tt and key is not None:
                self.tt.store(key, depth, val, FLAG_EXACT, None)
            return val

        forcing_moves = list(board.legal_moves) if in_check else self._get_forcing_moves(board)
        if not forcing_moves:
            val = -MATE_SCORE + ply if in_check else alpha
            if use_tt and key is not None:
                self.tt.store(key, depth, val, FLAG_EXACT, None)
            return val

        orig_alpha = alpha
        best_score = -32000
        best_move = None

        for m in forcing_moves:
            board.push(m)
            score = -self._forcing_search(board, depth - 1, -beta, -alpha, ply + 1, use_tt=use_tt)
            board.pop()

            if score > best_score:
                best_score = score
                best_move = m

            if score >= beta:
                if use_tt and key is not None:
                    self.tt.store(key, depth, beta, FLAG_LOWERBOUND, best_move)
                return beta
            if score > alpha:
                alpha = score

        if use_tt and key is not None:
            flag = FLAG_EXACT if alpha > orig_alpha else FLAG_UPPERBOUND
            self.tt.store(key, depth, alpha, flag, best_move)

        return alpha

    def verify_position(
        self,
        board: chess.Board,
        neural_eval_cp: int,
        depth: Optional[int] = None,
    ) -> Tuple[bool, int, str, int]:
        """
        Grounded Tactical Verification.
        Returns: (is_falsified, grounded_score_cp, verification_type, nodes_searched)
        """
        t0 = time.perf_counter()
        self.total_verifications += 1
        self.nodes_evaluated_this_call = 0

        d = depth or self.max_depth
        use_tt = self.mode in ("tt_shared", "integrated")
        allow_null_move = self.mode == "full"  # Baseline full mode includes null-move

        in_check = board.is_check()
        mat_base = self._static_exchange_eval(board)

        # 1. Search our forcing moves for tactical breakthrough
        tactical_score = self._forcing_search(board, d, -32000, 32000, 0, use_tt=use_tt)

        result = (False, neural_eval_cp, "quiescent")

        if tactical_score >= mat_base + 150 or tactical_score >= 10000:
            result = (True, tactical_score, "tactical_breakthrough")
        elif in_check and tactical_score <= -10000:
            result = (True, tactical_score, "checkmate_loss")
        elif allow_null_move and not in_check and len(board.piece_map()) > 4:
            # Null-move test only in baseline mode
            board.push(chess.Move.null())
            opp_score = self._forcing_search(board, d - 1, -32000, 32000, 0, use_tt=use_tt)
            board.pop()
            if opp_score >= -mat_base + 200 or opp_score >= 10000:
                punish_score = -opp_score
                if punish_score < neural_eval_cp - FORCING_DELTA:
                    result = (True, punish_score, "opponent_threat")

        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.total_time_ms += dt_ms

        return result[0], result[1], result[2]


class EfficientGroundedEvaluator(BaseEvaluator):
    """
    Clean Architecture:
    - Fast Probe at T=1
    - If Quiet: Trust T=1 (skip verifier, 0 verifier nodes, save compute)
    - If Tactical: Roll out T=4 + run Selective Integrated Verifier
    """
    def __init__(
        self,
        model: DLRNetwork,
        verifier: Optional[EfficientTacticalVerifier] = None,
        enable_verifier: bool = True,
        tactical_only_adaptive: bool = False,
        force_fixed_t: Optional[int] = None,
    ):
        self.model = model
        self.verifier = verifier or EfficientTacticalVerifier(mode="integrated")
        self.enable_verifier = enable_verifier
        self.tactical_only_adaptive = tactical_only_adaptive
        self.force_fixed_t = force_fixed_t
        self.model.eval()

        # Telemetry
        self.eval_count = 0
        self.t1_count = 0
        self.t4_count = 0
        self.verifier_count = 0
        self.falsification_count = 0
        self.total_time_ms = 0.0
        self.probe_time_ms = 0.0
        self.dlr_time_ms = 0.0
        self.verifier_time_ms = 0.0
        self.controller = None

    def set_search_controller(self, controller):
        self.controller = controller
        if self.verifier:
            self.verifier.set_controller(controller)

    def is_stopped(self) -> bool:
        if self.controller is not None:
            if hasattr(self.controller, "is_time_up") and self.controller.is_time_up():
                return True
            if getattr(self.controller, "stop_search", False):
                return True
        return False

    def reset_stats(self):
        self.eval_count = 0
        self.t1_count = 0
        self.t4_count = 0
        self.verifier_count = 0
        self.falsification_count = 0
        self.total_time_ms = 0.0
        self.probe_time_ms = 0.0
        self.dlr_time_ms = 0.0
        self.verifier_time_ms = 0.0
        if self.verifier:
            self.verifier.reset_stats()

    def evaluate_egs(self, board: chess.Board) -> EGSMetrics:
        t_start = time.perf_counter()
        self.eval_count += 1

        if board.is_checkmate():
            return EGSMetrics(-30000, 0, False, 0.0, False, False, 0)
        if board.is_stalemate() or board.is_insufficient_material() or board.can_claim_draw():
            return EGSMetrics(0, 0, False, 0.0, False, False, 0)

        # Handle forced fixed modes if configured
        if self.force_fixed_t is not None:
            chosen_t = self.force_fixed_t
            score, _ = self.model.evaluate_board(board, steps=chosen_t)
            dt_ms = (time.perf_counter() - t_start) * 1000.0
            self.total_time_ms += dt_ms
            return EGSMetrics(score, chosen_t, False, 0.0, False, False, 0)

        # Stage 1: Fast Probe T=1
        t_p0 = time.perf_counter()
        cp_t1, u_s = self.model.evaluate_board(board, steps=1)
        is_volatile, vol_score, info = SelectiveTacticalDetector.detect(board)
        self.probe_time_ms += (time.perf_counter() - t_p0) * 1000.0

        # Branching: Quiet vs Tactical
        if not is_volatile or self.is_stopped():
            # Quiet Position or Stopped -> Trust T=1 immediately! Zero verifier nodes!
            self.t1_count += 1
            dt_ms = (time.perf_counter() - t_start) * 1000.0
            self.total_time_ms += dt_ms
            return EGSMetrics(
                score_cp=cp_t1,
                chosen_t=1,
                is_volatile=is_volatile,
                volatility_score=vol_score,
                verifier_triggered=False,
                is_falsified=False,
                verifier_nodes=0,
            )

        # Tactical Position -> Deliberate at T=4
        self.t4_count += 1
        t_d0 = time.perf_counter()
        cp_t4, _ = self.model.evaluate_board(board, steps=4)
        self.dlr_time_ms += (time.perf_counter() - t_d0) * 1000.0
        final_score = cp_t4

        # If tactical_only_adaptive, verifier disabled, or stopped: return T=4 without running verifier
        if self.tactical_only_adaptive or not self.enable_verifier or self.is_stopped():
            dt_ms = (time.perf_counter() - t_start) * 1000.0
            self.total_time_ms += dt_ms
            return EGSMetrics(
                score_cp=final_score,
                chosen_t=4,
                is_volatile=True,
                volatility_score=vol_score,
                verifier_triggered=False,
                is_falsified=False,
                verifier_nodes=0,
            )

        # Stage 3: Selective Tactical Verification
        self.verifier_count += 1
        t_v0 = time.perf_counter()
        falsified, verif_score, verif_type = self.verifier.verify_position(board, cp_t4, depth=4)
        v_nodes = self.verifier.nodes_evaluated_this_call
        self.verifier_time_ms += (time.perf_counter() - t_v0) * 1000.0

        if falsified:
            self.falsification_count += 1
            final_score = verif_score

        dt_ms = (time.perf_counter() - t_start) * 1000.0
        self.total_time_ms += dt_ms

        return EGSMetrics(
            score_cp=final_score,
            chosen_t=4,
            is_volatile=True,
            volatility_score=vol_score,
            verifier_triggered=True,
            is_falsified=falsified,
            verifier_nodes=v_nodes,
        )

    def evaluate(self, board: chess.Board) -> int:
        return self.evaluate_egs(board).score_cp

    def get_profiling_stats(self) -> dict:
        tot = max(1, self.eval_count)
        v_nodes = self.verifier.total_nodes_evaluated if self.verifier else 0
        return {
            "total_evals": self.eval_count,
            "t1_quiet_pct": (self.t1_count / tot) * 100,
            "t4_tactical_pct": (self.t4_count / tot) * 100,
            "avg_t": (self.t1_count * 1 + self.t4_count * 4) / tot,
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
