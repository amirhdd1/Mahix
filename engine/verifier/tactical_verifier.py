# Copyright (C) 2026 Amirhossein Haddadi
# SPDX-License-Identifier: GPL-3.0-only
"""
Tactical Verifier for EvilTwin (Mahix).
A lightweight, exact tactical falsification engine that calculates
forcing lines (checks, captures, promotion threats) to prevent
latent-model tactical hallucinations.
"""

import time
from typing import List, Optional, Tuple
import chess
from engine.board.representation import PIECE_VALUES

MATE_SCORE = 30000
FORCING_DELTA = 200  # 2 pawns loss considered a tactical falsification


class TacticalVerifier:
    def __init__(self, max_depth: int = 4):
        self.max_depth = max_depth
        self.nodes_evaluated = 0
        self.total_nodes_evaluated = 0
        self.total_time_ms = 0.0

    def reset_stats(self):
        self.nodes_evaluated = 0
        self.total_nodes_evaluated = 0
        self.total_time_ms = 0.0

    def _get_forcing_moves(self, board: chess.Board) -> List[chess.Move]:
        """
        Extracts exclusively checks, captures, and promotions.
        """
        forcing = []
        for m in board.legal_moves:
            if board.is_capture(m) or board.gives_check(m) or m.promotion is not None:
                forcing.append(m)
        return forcing

    def _static_exchange_eval(self, board: chess.Board) -> int:
        """
        Material evaluation from perspective of board.turn.
        """
        score = 0
        for sq, piece in board.piece_map().items():
            val = PIECE_VALUES.get(piece.piece_type, 0)
            if piece.color == board.turn:
                score += val
            else:
                score -= val
        return score

    def _forcing_search(
        self, board: chess.Board, depth: int, alpha: int, beta: int, ply: int
    ) -> int:
        self.nodes_evaluated += 1

        if board.is_checkmate():
            return -MATE_SCORE + ply
        if board.is_stalemate():
            return 0

        in_check = board.is_check()

        # Stand-pat is only valid if NOT in check (cannot stand-pat while king is attacked)
        if not in_check:
            stand_pat = self._static_exchange_eval(board)
            if stand_pat >= beta:
                return beta
            if stand_pat > alpha:
                alpha = stand_pat

        if depth <= 0:
            return stand_pat if not in_check else alpha

        # When in check, all legal moves are evasions and must be searched
        forcing_moves = list(board.legal_moves) if in_check else self._get_forcing_moves(board)
        if not forcing_moves:
            if in_check:
                return -MATE_SCORE + ply
            return alpha

        for m in forcing_moves:
            board.push(m)
            score = -self._forcing_search(board, depth - 1, -beta, -alpha, ply + 1)
            board.pop()

            if score >= beta:
                return beta
            if score > alpha:
                alpha = score

        return alpha

    def verify_position(
        self,
        board: chess.Board,
        neural_eval_cp: int,
        depth: Optional[int] = None,
    ) -> Tuple[bool, int, str]:
        """
        Grounded Tactical Verification for a board position.
        Checks for:
        1. Tactical Breakthroughs: side-to-move can force material win or checkmate.
        2. Immediate Refutations / Losses: side-to-move is in checkmate or losing material.
        3. Opponent Threats: null-move test reveals unanswerable opponent tactics.
        Returns:
            (is_falsified, grounded_score_cp, verification_type)
        """
        t0 = time.perf_counter()
        initial_nodes = self.nodes_evaluated

        d = depth or self.max_depth
        in_check = board.is_check()
        mat_base = self._static_exchange_eval(board)

        # 1. Direct forcing search for side to move
        tactical_score = self._forcing_search(board, d, -32000, 32000, 0)

        result = (False, neural_eval_cp, "quiescent")

        # Tactical breakthrough: forces material gain (>= 1.5 pawns) or forced mate
        if tactical_score >= mat_base + 150 or tactical_score >= 10000:
            result = (True, tactical_score, "tactical_breakthrough")
        elif in_check and tactical_score <= -10000:
            result = (True, tactical_score, "checkmate_loss")
        elif not in_check and len(board.piece_map()) > 4:
            # 2. Opponent threat detection via null-move test
            board.push(chess.Move.null())
            opp_score = self._forcing_search(board, d - 1, -32000, 32000, 0)
            board.pop()

            # If opponent has a forcing tactical breakthrough on null move
            if opp_score >= -mat_base + 200 or opp_score >= 10000:
                punish_score = -opp_score
                if punish_score < neural_eval_cp - FORCING_DELTA:
                    result = (True, punish_score, "opponent_threat")

        # Accumulate stats
        nodes_used = self.nodes_evaluated - initial_nodes
        self.total_nodes_evaluated += nodes_used
        self.total_time_ms += (time.perf_counter() - t0) * 1000.0

        return result

    def verify_candidate_move(
        self,
        board: chess.Board,
        candidate_move: chess.Move,
        neural_eval_cp: int,
        depth: Optional[int] = None,
    ) -> Tuple[bool, int, Optional[chess.Move]]:
        """
        Attempts to falsify candidate_move.
        Returns:
            (is_falsified, verified_score_cp, refutation_move)
        """
        d = depth or self.max_depth
        self.nodes_evaluated = 0

        if candidate_move not in board.legal_moves:
            return True, -MATE_SCORE, None

        board.push(candidate_move)

        if board.is_checkmate():
            board.pop()
            return False, MATE_SCORE, None

        # Check opponent's forcing responses
        refutation_move = None
        worst_response_score = 32000

        # Opponent searches forcing moves to punish candidate_move
        opp_forcing = self._get_forcing_moves(board)
        if not opp_forcing:
            # No immediate tactical counter exists
            board.pop()
            return False, neural_eval_cp, None

        # Opponent wants to maximize their score (minimize side-to-move score)
        best_opponent_score = -32000
        for opp_move in opp_forcing:
            board.push(opp_move)
            opp_score = -self._forcing_search(board, d - 1, -32000, 32000, ply=1)
            board.pop()

            if opp_score > best_opponent_score:
                best_opponent_score = opp_score
                refutation_move = opp_move

        board.pop()

        # From our perspective, the resulting score after opponent's best response:
        resulting_our_score = -best_opponent_score

        # Falsification check: if opponent wins >= 2 pawns or delivers mate
        if resulting_our_score < neural_eval_cp - FORCING_DELTA:
            return True, resulting_our_score, refutation_move

        return False, neural_eval_cp, None
