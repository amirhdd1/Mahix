# Copyright (C) 2026 Amirhossein Haddadi
# SPDX-License-Identifier: GPL-3.0-only
"""
Transposition Table for EvilTwin (Mahix).
Supports Zobrist hashing, replacement schemes, exact/lower/upper bound flags,
and fixed-node budget tracking.
"""

from typing import Optional, Tuple
import chess
import chess.polyglot

# TT Entry flags
FLAG_EXACT = 0
FLAG_LOWERBOUND = 1
FLAG_UPPERBOUND = 2


class TTEntry:
    __slots__ = ("key", "depth", "flag", "value", "best_move", "age")

    def __init__(
        self,
        key: int,
        depth: int,
        flag: int,
        value: int,
        best_move: Optional[chess.Move] = None,
        age: int = 0,
    ):
        self.key = key
        self.depth = depth
        self.flag = flag
        self.value = value
        self.best_move = best_move
        self.age = age


class TranspositionTable:
    def __init__(self, size_power_of_two: int = 16):
        """
        Creates a TT with 2^size_power_of_two entries (default 65,536 entries).
        """
        self.size = 1 << size_power_of_two
        self.mask = self.size - 1
        self.table = [None] * self.size
        self.age = 0
        self.hits = 0
        self.misses = 0
        self.collisions = 0

    def new_search(self):
        """Increments table age for replacement heuristics."""
        self.age += 1

    def clear(self):
        self.table = [None] * self.size
        self.hits = 0
        self.misses = 0
        self.collisions = 0

    def get_hash(self, board: chess.Board) -> int:
        return chess.polyglot.zobrist_hash(board)

    def probe(
        self, key: int, depth: int, alpha: int, beta: int
    ) -> Tuple[Optional[int], Optional[chess.Move]]:
        """
        Probes the transposition table.
        Returns:
            (cutoff_value_or_None, best_move_hint)
        """
        idx = key & self.mask
        entry: Optional[TTEntry] = self.table[idx]

        if entry is None or entry.key != key:
            self.misses += 1
            return None, None

        self.hits += 1
        best_move = entry.best_move

        # Check if depth is sufficient to cause cutoff
        if entry.depth >= depth:
            if entry.flag == FLAG_EXACT:
                return entry.value, best_move
            elif entry.flag == FLAG_LOWERBOUND and entry.value >= beta:
                return entry.value, best_move
            elif entry.flag == FLAG_UPPERBOUND and entry.value <= alpha:
                return entry.value, best_move

        return None, best_move

    def store(
        self,
        key: int,
        depth: int,
        flag: int,
        value: int,
        best_move: Optional[chess.Move] = None,
    ):
        idx = key & self.mask
        existing: Optional[TTEntry] = self.table[idx]

        # Replacement strategy: replace if empty, different position,
        # older search generation, or searched to deeper depth
        if (
            existing is None
            or existing.key != key
            or existing.age != self.age
            or depth >= existing.depth
        ):
            if existing is not None and existing.key != key:
                self.collisions += 1
            self.table[idx] = TTEntry(
                key=key,
                depth=depth,
                flag=flag,
                value=value,
                best_move=best_move if best_move is not None else (existing.best_move if existing else None),
                age=self.age,
            )
