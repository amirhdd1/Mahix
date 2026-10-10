"""
Novelty Metric and Diversity Filter for Evil Twin (Mahix).
Computes geometric and piece placement distances between positions
to prevent adversarial collapse and encourage broad tactical diversity.
"""

from typing import List, Set, Tuple
import chess
import numpy as np


class NoveltyFilter:
    def __init__(self, novelty_threshold: float = 0.15):
        """
        novelty_threshold: minimum normalized piece placement distance [0, 1]
        for a position to be considered genuinely novel compared to an existing archive.
        """
        self.novelty_threshold = novelty_threshold
        self.archive_signatures: List[np.ndarray] = []

    @staticmethod
    def position_signature(board: chess.Board) -> np.ndarray:
        """
        Fast 64-element array where each square contains piece code (-6 to +6).
        """
        sig = np.zeros(64, dtype=np.int8)
        for sq, piece in board.piece_map().items():
            val = piece.piece_type if piece.color == chess.WHITE else -piece.piece_type
            sig[sq] = val
        return sig

    def distance(self, sig1: np.ndarray, sig2: np.ndarray) -> float:
        """
        Normalized square disagreement fraction in [0.0, 1.0].
        """
        diff = np.count_nonzero(sig1 != sig2)
        return float(diff / 64.0)

    def is_novel(self, board: chess.Board) -> Tuple[bool, float]:
        """
        Checks if a position is novel relative to the archive.
        Returns: (is_novel, min_distance_to_archive)
        """
        sig = self.position_signature(board)
        if not self.archive_signatures:
            self.archive_signatures.append(sig)
            return True, 1.0

        # Compute minimum distance to any archived position
        min_dist = 1.0
        for arch_sig in self.archive_signatures:
            dist = self.distance(sig, arch_sig)
            if dist < min_dist:
                min_dist = dist
            if min_dist < self.novelty_threshold:
                return False, min_dist

        self.archive_signatures.append(sig)
        return True, min_dist

    def clear(self):
        self.archive_signatures = []
