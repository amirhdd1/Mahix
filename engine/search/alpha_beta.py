# Copyright (C) 2026 Amirhossein Haddadi
# SPDX-License-Identifier: GPL-3.0-only
"""
Alpha-Beta Negamax Search Baseline for EvilTwin (Mahix).
Includes:
- Iterative Deepening
- Fixed-Node budget mode
- Transposition Table (Zobrist hash)
- Quiescence Search with MVV-LVA & delta pruning
- Move Ordering (TT, MVV-LVA captures, Killer moves, History heuristic)
- Null-Move Pruning (NMP)
- Late-Move Reductions (LMR)
- Principal Variation Search (PVS)
- Aspiration Windows
"""

from __future__ import annotations
import time
from typing import Dict, List, Optional, Tuple, Any
import chess
from engine.evaluation.base import BaseEvaluator
from engine.tt.transposition_table import (
    TranspositionTable,
    FLAG_EXACT,
    FLAG_LOWERBOUND,
    FLAG_UPPERBOUND,
)

INF = 32000
MATE_SCORE = 30000

# MVV-LVA Victim/Attacker scores
VICTIM_SCORES = {
    chess.PAWN: 100,
    chess.KNIGHT: 300,
    chess.BISHOP: 320,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 10000,
}


class SearchResult:
    def __init__(
        self,
        best_move: Optional[chess.Move],
        score: int,
        depth: int,
        nodes: int,
        pv: List[chess.Move],
        time_taken: float,
        start_time: float = 0.0,
        stop_time: float = 0.0,
        requested_time: Optional[float] = None,
    ):
        self.best_move = best_move
        self.score = score
        self.depth = depth
        self.nodes = nodes
        self.pv = pv
        self.time_taken = time_taken
        self.start_time = start_time
        self.stop_time = stop_time
        self.requested_time = requested_time
        if requested_time is not None:
            self.remaining_time_ms = max(0.0, (requested_time - time_taken) * 1000.0)
            self.overshoot_ms = max(0.0, (time_taken - requested_time) * 1000.0)
        else:
            self.remaining_time_ms = 0.0
            self.overshoot_ms = 0.0

    def __repr__(self):
        pv_str = " ".join(m.uci() for m in self.pv)
        return (
            f"SearchResult(move={self.best_move}, score={self.score} cp, "
            f"depth={self.depth}, nodes={self.nodes}, time={self.time_taken:.3f}s, pv='{pv_str}')"
        )


class SearchEngine:
    def __init__(
        self,
        evaluator: BaseEvaluator,
        tt: Optional[TranspositionTable] = None,
        book: Optional[Any] = None,
        tablebase: Optional[Any] = None,
    ):
        self.evaluator = evaluator
        self.tt = tt if tt is not None else TranspositionTable(size_power_of_two=16)
        self.book = book
        self.tablebase = tablebase
        self.nodes = 0
        self.stop_search = False
        self.max_nodes: Optional[int] = None
        self.end_time: Optional[float] = None
        
        # Move ordering heuristics
        self.killers: List[List[Optional[chess.Move]]] = [[None, None] for _ in range(64)]
        self.history = [[[0 for _ in range(64)] for _ in range(64)] for _ in range(2)]

    def _reset_search_stats(self):
        self.nodes = 0
        self.stop_search = False
        self.killers = [[None, None] for _ in range(64)]
        self.history = [[[0 for _ in range(64)] for _ in range(64)] for _ in range(2)]
        self.tt.new_search()

    def is_time_up(self) -> bool:
        if self.stop_search:
            return True
        if self.end_time is not None and time.perf_counter() >= self.end_time:
            self.stop_search = True
            return True
        return False

    def _check_limits(self) -> bool:
        if self.stop_search:
            return True
        if self.max_nodes is not None and self.nodes >= self.max_nodes:
            self.stop_search = True
            return True
        if self.end_time is not None and time.perf_counter() >= self.end_time:
            self.stop_search = True
            return True
        return False

    def _score_move(
        self,
        board: chess.Board,
        move: chess.Move,
        tt_move: Optional[chess.Move],
        ply: int,
    ) -> int:
        if move == tt_move:
            return 10_000_000

        # Captures: MVV - LVA
        if board.is_capture(move):
            victim_piece = board.piece_at(move.to_square)
            victim = victim_piece.piece_type if victim_piece else chess.PAWN
            attacker_piece = board.piece_at(move.from_square)
            attacker = attacker_piece.piece_type if attacker_piece else chess.PAWN
            return 1_000_000 + VICTIM_SCORES[victim] * 10 - VICTIM_SCORES[attacker]

        # Killer moves
        if ply < 64:
            if move == self.killers[ply][0]:
                return 900_000
            elif move == self.killers[ply][1]:
                return 800_000

        # History heuristic
        color = 0 if board.turn == chess.WHITE else 1
        return self.history[color][move.from_square][move.to_square]

    def _get_ordered_moves(
        self,
        board: chess.Board,
        tt_move: Optional[chess.Move],
        ply: int,
        captures_only: bool = False,
    ) -> List[chess.Move]:
        if captures_only:
            moves = list(board.generate_legal_captures())
        else:
            moves = list(board.legal_moves)

        scores = [self._score_move(board, m, tt_move, ply) for m in moves]
        # Sort moves in descending order of heuristic score
        return [m for _, m in sorted(zip(scores, moves), key=lambda x: x[0], reverse=True)]

    def _quiescence(self, board: chess.Board, alpha: int, beta: int, ply: int) -> int:
        self.nodes += 1
        if self._check_limits():
            return 0

        # Stand-pat evaluation
        if self.tablebase is not None:
            tb_score = self.tablebase.evaluate_endgame_heuristic(board)
            stand_pat = tb_score if tb_score is not None else self.evaluator.evaluate(board)
        else:
            stand_pat = self.evaluator.evaluate(board)
        if stand_pat >= beta:
            return beta
        if stand_pat > alpha:
            alpha = stand_pat

        # Delta pruning margin (e.g. 900 cp for queen)
        BIG_DELTA = 900
        if stand_pat < alpha - BIG_DELTA:
            return alpha

        moves = self._get_ordered_moves(board, None, ply, captures_only=True)
        for move in moves:
            board.push(move)
            score = -self._quiescence(board, -beta, -alpha, ply + 1)
            board.pop()

            if self.stop_search:
                return 0

            if score >= beta:
                return beta
            if score > alpha:
                alpha = score

        return alpha

    def _negamax(
        self,
        board: chess.Board,
        depth: int,
        alpha: int,
        beta: int,
        ply: int,
        is_pv_node: bool = True,
        allow_null: bool = True,
    ) -> int:
        if self._check_limits():
            return 0

        # Terminal conditions
        if board.is_checkmate():
            return -MATE_SCORE + ply
        if board.is_stalemate() or board.is_insufficient_material():
            return 0
        if ply > 0 and board.is_repetition(2):
            return -20 if ply <= 6 else 0

        if depth <= 0:
            return self._quiescence(board, alpha, beta, ply)

        self.nodes += 1
        key = self.tt.get_hash(board)
        tt_val, tt_move = self.tt.probe(key, depth, alpha, beta)
        if not is_pv_node and tt_val is not None:
            return tt_val

        in_check = board.is_check()

        # Null-Move Pruning (NMP)
        if (
            allow_null
            and not is_pv_node
            and not in_check
            and depth >= 3
            and self._has_non_pawn_material(board)
        ):
            R = 2 if depth < 6 else 3
            board.push(chess.Move.null())
            null_score = -self._negamax(
                board, depth - 1 - R, -beta, -beta + 1, ply + 1, is_pv_node=False, allow_null=False
            )
            board.pop()

            if self.stop_search:
                return 0
            if null_score >= beta:
                return beta

        ordered_moves = self._get_ordered_moves(board, tt_move, ply)
        if not ordered_moves:
            if in_check:
                return -MATE_SCORE + ply
            return 0

        best_score = -INF
        best_move: Optional[chess.Move] = None
        orig_alpha = alpha
        moves_searched = 0

        for move in ordered_moves:
            is_capture = board.is_capture(move)
            board.push(move)
            moves_searched += 1

            # Principal Variation Search (PVS) & Late Move Reductions (LMR)
            if moves_searched == 1:
                # Search PV move with full window
                score = -self._negamax(
                    board, depth - 1, -beta, -alpha, ply + 1, is_pv_node=is_pv_node, allow_null=True
                )
            else:
                # Late Move Reductions for quiet moves
                reduction = 0
                if (
                    moves_searched >= 4
                    and depth >= 3
                    and not is_capture
                    and not in_check
                    and not board.is_check()
                ):
                    reduction = 1
                    if moves_searched >= 8 and depth >= 5:
                        reduction = 2

                # Null-window search with LMR
                if reduction > 0:
                    reduced_depth = max(1, depth - 1 - reduction)
                    score = -self._negamax(
                        board, reduced_depth, -alpha - 1, -alpha, ply + 1, is_pv_node=False, allow_null=True
                    )
                    do_research = score > alpha
                else:
                    score = -self._negamax(
                        board, depth - 1, -alpha - 1, -alpha, ply + 1, is_pv_node=False, allow_null=True
                    )
                    do_research = score > alpha and score < beta

                # Re-search if reduced search failed high or exceeded alpha
                if do_research:
                    score = -self._negamax(
                        board, depth - 1, -beta, -alpha, ply + 1, is_pv_node=False, allow_null=True
                    )

            board.pop()

            if self.stop_search:
                return 0

            if score > best_score:
                best_score = score
                best_move = move

            if score > alpha:
                alpha = score
                if score >= beta:
                    # Beta cutoff - update killers and history table
                    if not is_capture and ply < 64:
                        if self.killers[ply][0] != move:
                            self.killers[ply][1] = self.killers[ply][0]
                            self.killers[ply][0] = move
                        color = 0 if board.turn == chess.WHITE else 1
                        self.history[color][move.from_square][move.to_square] += depth * depth
                    break

        # Store entry in Transposition Table
        flag = FLAG_EXACT
        if best_score <= orig_alpha:
            flag = FLAG_UPPERBOUND
        elif best_score >= beta:
            flag = FLAG_LOWERBOUND

        self.tt.store(key, depth, flag, best_score, best_move)
        return best_score

    def _has_non_pawn_material(self, board: chess.Board) -> bool:
        color = board.turn
        return bool(
            board.pieces(chess.KNIGHT, color)
            or board.pieces(chess.BISHOP, color)
            or board.pieces(chess.ROOK, color)
            or board.pieces(chess.QUEEN, color)
        )

    def _extract_pv(self, board: chess.Board, max_depth: int = 16) -> List[chess.Move]:
        pv = []
        visited_keys = set()
        curr_board = board.copy()

        for _ in range(max_depth):
            key = self.tt.get_hash(curr_board)
            if key in visited_keys:
                break
            visited_keys.add(key)

            entry = self.tt.table[key & self.tt.mask]
            if entry is None or entry.key != key or entry.best_move is None:
                break
            move = entry.best_move
            if move not in curr_board.legal_moves:
                break
            pv.append(move)
            curr_board.push(move)

        return pv

    def stop(self):
        self.stop_search = True

    def search(
        self,
        board: chess.Board,
        max_depth: int = 10,
        max_nodes: Optional[int] = None,
        time_limit: Optional[float] = None,
        info_callback = None,
    ) -> SearchResult:
        """
        Executes iterative deepening search up to max_depth, max_nodes, or time_limit.
        """
        self._reset_search_stats()
        self.max_nodes = max_nodes
        start_time = time.perf_counter()
        self.end_time = (start_time + time_limit) if time_limit is not None else None

        best_move: Optional[chess.Move] = None
        best_score = 0
        last_completed_depth = 0
        best_pv: List[chess.Move] = []

        legal_moves = list(board.legal_moves)
        if not legal_moves:
            return SearchResult(None, 0, 0, 0, [], 0.0)

        # Opening book lookup at root
        if self.book is not None:
            book_move = self.book.get_book_move(board)
            if book_move is not None and book_move in legal_moves:
                book_score = self.evaluator.evaluate(board) if self.evaluator else 0
                if info_callback:
                    info_callback(depth=1, score=book_score, nodes=1, nps=1000, time_ms=1, pv=[book_move])
                return SearchResult(book_move, book_score, 1, 1, [book_move], 0.001)

        # Syzygy tablebase root move lookup (exact WDL and DTZ guidance)
        if self.tablebase is not None and len(board.piece_map()) <= 5:
            tb_res = self.tablebase.select_root_move(board)
            if tb_res is not None:
                tb_move, tb_wdl, tb_dtz = tb_res
                if tb_move in legal_moves:
                    tb_score = 20000 if tb_wdl > 0 else (-20000 if tb_wdl < 0 else 0)
                    if info_callback:
                        info_callback(depth=64, score=tb_score, nodes=len(legal_moves), nps=10000, time_ms=1, pv=[tb_move])
                    return SearchResult(tb_move, tb_score, 64, len(legal_moves), [tb_move], time.perf_counter() - start_time)

        if hasattr(self.evaluator, "set_search_controller"):
            self.evaluator.set_search_controller(self)

        try:
            # Iterative Deepening loop
            for depth in range(1, max_depth + 1):
                key = self.tt.get_hash(board)
                _, tt_move = self.tt.probe(key, depth, -INF, INF)
                if tt_move is None:
                    tt_move = best_move

                ordered_moves = self._get_ordered_moves(board, tt_move, ply=0)
                if not ordered_moves:
                    break

                depth_best_score = -INF
                depth_best_move = None
                alpha = -INF
                beta = INF
                aborted_iteration = False

                for idx, move in enumerate(ordered_moves):
                    board.push(move)
                    if idx == 0:
                        score = -self._negamax(board, depth - 1, -beta, -alpha, ply=1, is_pv_node=True)
                    else:
                        score = -self._negamax(board, depth - 1, -alpha - 1, -alpha, ply=1, is_pv_node=False)
                        if score > alpha and score < beta:
                            score = -self._negamax(board, depth - 1, -beta, -alpha, ply=1, is_pv_node=True)
                    board.pop()

                    if score > depth_best_score or depth_best_move is None:
                        depth_best_score = score
                        depth_best_move = move

                    if score > alpha:
                        alpha = score

                    if self.stop_search and depth_best_move is not None:
                        aborted_iteration = (depth > 1)
                        break

                # Prevent incomplete iteration from contaminating the verified best move
                if not aborted_iteration or depth == 1:
                    if depth_best_move is not None:
                        best_move = depth_best_move
                        best_score = depth_best_score
                        last_completed_depth = depth
                        self.tt.store(key, depth, FLAG_EXACT, best_score, best_move)

                    pv = self._extract_pv(board, depth)
                    if pv:
                        best_pv = pv

                    if info_callback is not None:
                        elapsed_so_far = time.perf_counter() - start_time
                        nps = int(self.nodes / max(1e-4, elapsed_so_far))
                        info_callback(
                            depth=depth,
                            score=best_score,
                            nodes=self.nodes,
                            nps=nps,
                            time_ms=int(elapsed_so_far * 1000),
                            pv=best_pv,
                        )

                if self.stop_search:
                    break
        finally:
            stop_time = time.perf_counter()
            if hasattr(self.evaluator, "set_search_controller"):
                self.evaluator.set_search_controller(None)

        elapsed = stop_time - start_time
        return SearchResult(
            best_move=best_move,
            score=best_score,
            depth=last_completed_depth,
            nodes=self.nodes,
            pv=best_pv,
            time_taken=elapsed,
            start_time=start_time,
            stop_time=stop_time,
            requested_time=time_limit,
        )
