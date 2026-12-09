# Copyright (C) 2026 Amirhossein Haddadi
# SPDX-License-Identifier: GPL-3.0-only
"""
Oracle Evaluators for EvilTwin (Mahix).
Provides high-throughput Depth-6 and Depth-16 evaluation via UCI engine.
"""

from dataclasses import dataclass
import os
from typing import List, Optional, Tuple
import chess
import chess.engine
from engine.board.representation import cp_to_win_prob


@dataclass
class OracleEvalResult:
    score_cp: float  # Centipawns from White's perspective
    win_prob: float  # Win probability in [0, 1] for White
    best_move: Optional[chess.Move]
    depth: int
    nodes: int
    pv: List[chess.Move]
    is_mate: bool = False
    mate_plies: Optional[int] = None


class StockfishOracle:
    DEFAULT_PATH = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "tools",
        "stockfish",
        "stockfish-windows-x86-64-universal.exe",
    )

    def __init__(self, binary_path: Optional[str] = None, threads: int = 1, hash_mb: int = 32):
        self.binary_path = binary_path or self.DEFAULT_PATH
        if not os.path.exists(self.binary_path):
            raise FileNotFoundError(f"Stockfish binary not found at: {self.binary_path}")

        self.threads = threads
        self.hash_mb = hash_mb
        self.engine = chess.engine.SimpleEngine.popen_uci(self.binary_path)
        self.engine.configure({"Threads": threads, "Hash": hash_mb})

    def close(self):
        if self.engine is not None:
            try:
                self.engine.quit()
            except Exception:
                pass
            self.engine = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def _ensure_engine(self):
        if self.engine is None:
            self.engine = chess.engine.SimpleEngine.popen_uci(self.binary_path)
            self.engine.configure({"Threads": self.threads, "Hash": self.hash_mb})

    def evaluate(self, board: chess.Board, depth: int = 6) -> OracleEvalResult:
        """
        Evaluates a position to a specified depth.
        """
        if not board.is_valid():
            return OracleEvalResult(0.0, 0.5, None, depth, 0, [], False, None)

        self._ensure_engine()
        try:
            info = self.engine.analyse(board, chess.engine.Limit(depth=depth))
        except Exception:
            # Reopen engine on unexpected failure and retry once
            self.close()
            self._ensure_engine()
            info = self.engine.analyse(board, chess.engine.Limit(depth=depth))

        score = info.get("score")
        pv = info.get("pv", [])
        best_move = pv[0] if pv else None
        nodes = info.get("nodes", 0)

        # Extract centipawns from White's perspective
        if score is not None:
            white_score = score.white()
            if white_score.is_mate():
                mate_plies = white_score.mate()
                cp = 30000.0 if mate_plies > 0 else -30000.0
                is_mate = True
            else:
                mate_plies = None
                cp = float(white_score.score())
                is_mate = False
        else:
            cp = 0.0
            mate_plies = None
            is_mate = False

        win_prob = cp_to_win_prob(cp)

        return OracleEvalResult(
            score_cp=cp,
            win_prob=win_prob,
            best_move=best_move,
            depth=depth,
            nodes=nodes,
            pv=pv,
            is_mate=is_mate,
            mate_plies=mate_plies,
        )

    def evaluate_multi_depth(
        self, board: chess.Board, depths: Tuple[int, ...] = (6, 16)
    ) -> List[OracleEvalResult]:
        """
        Evaluates board at multiple depths (e.g. depth 6 and depth 16).
        """
        return [self.evaluate(board, depth=d) for d in depths]
