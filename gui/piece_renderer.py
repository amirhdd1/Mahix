"""
Piece Renderer for Tkinter Chessboard.
Provides high-contrast, scalable chess piece graphics using styled canvas
tokens and high-visibility glyphs with dual-pass outline contours.
"""

import tkinter as tk
from typing import Dict, Tuple
import chess

# Unicode chess glyphs
PIECE_GLYPHS: Dict[str, str] = {
    # White pieces
    "P": "♟",
    "N": "♞",
    "B": "♝",
    "R": "♜",
    "Q": "♛",
    "K": "♚",
    # Black pieces
    "p": "♟",
    "n": "♞",
    "b": "♝",
    "r": "♜",
    "q": "♛",
    "k": "♚",
}

# Outline offsets for crisp anti-aliased look
CONTOUR_OFFSETS_8 = [
    (-1, -1), (0, -1), (1, -1),
    (-1,  0),          (1,  0),
    (-1,  1), (0,  1), (1,  1),
    (-2, 0), (2, 0), (0, -2), (0, 2)
]

CONTOUR_OFFSETS_4 = [
    (-1, 0), (1, 0), (0, -1), (0, 1)
]


class PieceRenderer:
    """Renders crisp chess pieces with high contrast and modern token aesthetics."""

    def __init__(self, style: str = "tokens"):
        # Styles: "tokens" (luxury round badges) or "silhouettes" (pure glyphs with outlines)
        self.style = style

    def draw_piece(
        self,
        canvas: tk.Canvas,
        piece: chess.Piece,
        center_x: float,
        center_y: float,
        square_size: float,
        tag: str = "piece",
        is_dragged: bool = False,
    ):
        """Draws a chess piece centered at (center_x, center_y)."""
        symbol = piece.symbol()
        glyph = PIECE_GLYPHS.get(symbol, "?")
        is_white = piece.color == chess.WHITE

        font_size = int(square_size * 0.54)
        font = ("Segoe UI Symbol", font_size, "bold")

        if self.style == "tokens":
            self._draw_token_piece(
                canvas, glyph, is_white, center_x, center_y, square_size, font, tag, is_dragged
            )
        else:
            self._draw_silhouette_piece(
                canvas, glyph, is_white, center_x, center_y, square_size, font, tag, is_dragged
            )

    def _draw_token_piece(
        self,
        canvas: tk.Canvas,
        glyph: str,
        is_white: bool,
        cx: float,
        cy: float,
        sq_size: float,
        font: Tuple,
        tag: str,
        is_dragged: bool,
    ):
        radius = sq_size * 0.38
        shadow_offset = 3 if is_dragged else 2

        # Shadow
        canvas.create_oval(
            cx - radius + shadow_offset,
            cy - radius + shadow_offset,
            cx + radius + shadow_offset,
            cy + radius + shadow_offset,
            fill="#111827",
            stipple="gray50" if is_dragged else "gray25",
            outline="",
            tags=tag,
        )

        # Base token disc
        if is_white:
            disc_fill = "#FFFFFF"
            disc_rim = "#CBD5E1"
            disc_inner_rim = "#F8FAFC"
            glyph_color = "#1E293B"
            outline_color = "#0F172A"
        else:
            disc_fill = "#1E293B"
            disc_rim = "#0F172A"
            disc_inner_rim = "#334155"
            glyph_color = "#F8FAFC"
            outline_color = "#CBD5E1"

        # Outer rim
        canvas.create_oval(
            cx - radius,
            cy - radius,
            cx + radius,
            cy + radius,
            fill=disc_fill,
            outline=disc_rim,
            width=2,
            tags=tag,
        )

        # Subtle inner ring
        inner_r = radius - 3
        canvas.create_oval(
            cx - inner_r,
            cy - inner_r,
            cx + inner_r,
            cy + inner_r,
            outline=disc_inner_rim,
            width=1,
            tags=tag,
        )

        # Subtle glyph outline for crispness
        for dx, dy in CONTOUR_OFFSETS_4:
            canvas.create_text(
                cx + dx,
                cy + dy - 1,
                text=glyph,
                font=font,
                fill=outline_color if not is_white else "#64748B",
                tags=tag,
            )

        # Main glyph
        canvas.create_text(
            cx,
            cy - 1,
            text=glyph,
            font=font,
            fill=glyph_color,
            tags=tag,
        )

    def _draw_silhouette_piece(
        self,
        canvas: tk.Canvas,
        glyph: str,
        is_white: bool,
        cx: float,
        cy: float,
        sq_size: float,
        font: Tuple,
        tag: str,
        is_dragged: bool,
    ):
        font_size = int(sq_size * 0.62)
        font = ("Segoe UI Symbol", font_size, "bold")

        if is_white:
            main_color = "#FFFFFF"
            shadow_color = "#0F172A"
            offsets = CONTOUR_OFFSETS_8
        else:
            main_color = "#1E293B"
            shadow_color = "#F1F5F9"
            offsets = CONTOUR_OFFSETS_8

        # Dual-layer stroke for clear separation
        for dx, dy in offsets:
            canvas.create_text(
                cx + dx,
                cy + dy - 1,
                text=glyph,
                font=font,
                fill=shadow_color,
                tags=tag,
            )

        canvas.create_text(
            cx,
            cy - 1,
            text=glyph,
            font=font,
            fill=main_color,
            tags=tag,
        )
