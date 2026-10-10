"""
Evaluation Bar for Tkinter Chessboard.
Displays a vertical balance-of-power bar with smooth sigmoid scaling
and formatted numerical/mate score overlay.
"""

import math
import tkinter as tk
from typing import Optional


class EvalBar(tk.Canvas):
    def __init__(self, parent, width: int = 30, height: int = 560, **kwargs):
        super().__init__(
            parent,
            width=width,
            height=height,
            highlightthickness=0,
            bg="#0F172A",
            **kwargs,
        )
        self.bar_width = width
        self.bar_height = height
        self.eval_white: float = 0.0  # in pawns (+1.2 = White is up 1.2)
        self.is_mate: bool = False
        self.mate_moves: int = 0
        self.flipped: bool = False
        self.redraw()

    def set_evaluation(
        self,
        eval_white: float,
        is_mate: bool = False,
        mate_moves: int = 0,
        flipped: Optional[bool] = None,
    ):
        """Updates evaluation and redraws gauge."""
        self.eval_white = eval_white
        self.is_mate = is_mate
        self.mate_moves = mate_moves
        if flipped is not None:
            self.flipped = flipped
        self.redraw()

    def set_flipped(self, flipped: bool):
        self.flipped = flipped
        self.redraw()

    def _calc_white_percentage(self) -> float:
        """Computes percentage (0.0 to 1.0) of the bar belonging to White."""
        if self.is_mate:
            return 1.0 if self.mate_moves > 0 else 0.0

        cp = self.eval_white * 100.0
        # Smooth calibrated sigmoid mapping
        win_prob = 1.0 / (1.0 + math.exp(-0.0035 * cp))
        # Clamp to [0.03, 0.97] so bar never completely disappears unless mate
        return max(0.04, min(0.96, win_prob))

    def redraw(self):
        self.delete("all")

        white_pct = self._calc_white_percentage()
        if self.flipped:
            white_pct = 1.0 - white_pct

        split_y = self.bar_height * (1.0 - white_pct)

        # Top section (Black if not flipped, White if flipped)
        top_color = "#1E293B" if not self.flipped else "#F8FAFC"
        bot_color = "#F8FAFC" if not self.flipped else "#1E293B"

        self.create_rectangle(
            0, 0, self.bar_width, split_y, fill=top_color, outline=""
        )
        self.create_rectangle(
            0, split_y, self.bar_width, self.bar_height, fill=bot_color, outline=""
        )

        # Subtle divider line
        self.create_line(
            0, split_y, self.bar_width, split_y, fill="#38BDF8", width=2
        )

        # Text score badge
        if self.is_mate:
            sign = "+" if self.mate_moves > 0 else "-"
            text = f"M{abs(self.mate_moves)}"
        else:
            sign = "+" if self.eval_white > 0 else ("-" if self.eval_white < 0 else "")
            text = f"{sign}{abs(self.eval_white):.1f}"

        # Place badge on the winning side of the bar
        if white_pct >= 0.5:
            text_y = self.bar_height - 18 if not self.flipped else 18
            text_fg = "#0F172A" if not self.flipped else "#0F172A"
        else:
            text_y = 18 if not self.flipped else self.bar_height - 18
            text_fg = "#F8FAFC" if not self.flipped else "#F8FAFC"

        self.create_text(
            self.bar_width / 2,
            text_y,
            text=text,
            font=("Segoe UI", 8, "bold"),
            fill=text_fg,
        )
