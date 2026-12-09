# Copyright (C) 2026 Amirhossein Haddadi
# SPDX-License-Identifier: GPL-3.0-only
"""
Polyglot Opening Book Manager for Mahix.
Provides instant, zero-compute book moves during the opening phase (moves 1-12).
"""

import os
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

    def get_book_move(self, board: chess.Board) -> Optional[chess.Move]:
        """
        Looks up the current board in the Polyglot book.
        Returns the best legal book move, or None if out of book.
        """
        if self.reader is None:
            return None

        try:
            # Pick the highest-weighted book entry
            entry = self.reader.find(board)
            if entry and entry.move in board.legal_moves:
                return entry.move
        except IndexError:
            # Position not in book
            return None
        except Exception:
            return None

        return None

    def close(self):
        if self.reader:
            try:
                self.reader.close()
            except Exception:
                pass
            self.reader = None
