"""
Dynamic Time Allocation and Clock Management for EvilTwin (Mahix).
Optimized for fixed-time external tournament play and UCI clock controls.
"""

from typing import Optional, Dict, Any
import chess
from engine.search.efficient_grounded_search import SelectiveTacticalDetector


class TimeManager:
    """
    Computes precise time limits for search based on:
    - Hard movetime constraints (e.g. go movetime 500)
    - Dynamic clock time controls (wtime, btime, winc, binc, movestogo)
    - Position complexity and tactical volatility V(s)
    """

    def __init__(self, move_overhead_ms: float = 20.0):
        self.move_overhead_sec = move_overhead_ms / 1000.0

    def allocate_time(
        self,
        board: chess.Board,
        movetime_ms: Optional[int] = None,
        wtime_ms: Optional[int] = None,
        btime_ms: Optional[int] = None,
        winc_ms: Optional[int] = None,
        binc_ms: Optional[int] = None,
        movestogo: Optional[int] = None,
    ) -> float:
        """
        Returns search time limit in seconds.
        """
        # Case 1: Exact movetime specified
        if movetime_ms is not None:
            raw_sec = movetime_ms / 1000.0
            # Safety margin to avoid pipe/UCI lag forfeit
            safe_sec = max(0.01, raw_sec - self.move_overhead_sec)
            return safe_sec

        # Case 2: Clock-based allocation
        is_white = board.turn == chess.WHITE
        time_left_ms = wtime_ms if is_white else btime_ms
        inc_ms = (winc_ms if is_white else binc_ms) or 0

        if time_left_ms is None:
            # Default fallback when no time given
            return 1.0

        time_left_sec = max(0.05, (time_left_ms / 1000.0) - self.move_overhead_sec)
        inc_sec = inc_ms / 1000.0

        # Number of legal moves
        num_legal = board.legal_moves.count()
        if num_legal <= 1:
            # Forced move: minimal compute
            return min(0.05, time_left_sec * 0.1)

        # Estimate moves remaining in control
        moves_to_go = movestogo if (movestogo is not None and movestogo > 0) else 28
        base_time = (time_left_sec / moves_to_go) + (inc_sec * 0.75)

        # Tactical volatility multiplier
        is_volatile, vol_score, _ = SelectiveTacticalDetector.detect(board)
        if is_volatile:
            # Allocate more deliberation time when position is sharp
            mult = 1.0 + (vol_score * 0.8)  # up to 1.8x
        else:
            # Save time on calm, quiet positions
            mult = 0.8

        target_sec = base_time * mult

        # Safety clamps
        hard_max = max(0.05, time_left_sec * 0.5)
        allocated = min(target_sec, hard_max)
        allocated = max(0.02, allocated)

        return allocated
