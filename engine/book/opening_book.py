# Copyright (C) 2026 Amirhossein Haddadi
# SPDX-License-Identifier: GPL-3.0-only
"""
Polyglot Opening Book Manager for Mahix.
Provides instant, zero-compute book moves during the opening phase (moves 1-12).
"""

import os
import random
from typing import Optional
import chess
import chess.polyglot

DEFAULT_BOOK_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "master_book.bin")

class OpeningBookManager:
    def __init__(self, book_path: Optional[str] = None):
        self.book_path = book_path or DEFAULT_BOOK_PATH
        self.reader = None
        self._init_reader()

    def _init_reader(self):
        if os.path.exists(self.book_path):
            try:
                self.reader = chess.polyglot.open_reader(self.book_path)
            except Exception:
                self.reader = None

    def get_book_move(self, board: chess.Board, weighted: bool = True) -> Optional[chess.Move]:
        """
        Looks up the current board in the Polyglot book.
        Returns a legal book move (weighted-random across strong candidates by default,
        or highest-weighted move when weighted=False), or None if out of book.
        """
        if self.reader is None:
            return None

        try:
            entries = [e for e in self.reader.find_all(board) if e.move in board.legal_moves]
            if not entries:
                return None
            if not weighted or len(entries) == 1:
                return max(entries, key=lambda e: e.weight).move
            max_w = max(e.weight for e in entries)
            filtered = [e for e in entries if max_w == 0 or e.weight * 100 >= max_w * 15]
            if not filtered:
                return max(entries, key=lambda e: e.weight).move
            weights = [max(1, e.weight) for e in filtered]
            return random.choices([e.move for e in filtered], weights=weights, k=1)[0]
        except IndexError:
            # Position not in book
            return None
        except Exception:
            return None

    def close(self):
        if self.reader:
            try:
                self.reader.close()
            except Exception:
                pass
            self.reader = None
