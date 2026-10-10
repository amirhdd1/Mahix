"""
Interactive Chessboard View for Tkinter.
Handles square rendering, coordinate notations, move highlighting,
drag-and-drop piece manipulation, click-to-move, and pawn promotion dialog.
"""

import tkinter as tk
from typing import Optional, List, Tuple, Callable
import chess
from gui.piece_renderer import PieceRenderer

BOARD_THEMES = {
    "Tournament Green": {
        "light": "#EEEED2",
        "dark": "#769656",
        "last_light": "#F7EC72",
        "last_dark": "#BACA44",
        "selected": "#7FC8F8",
        "check": "#F87171",
        "text_light": "#769656",
        "text_dark": "#EEEED2",
    },
    "Classic Wood": {
        "light": "#F0D9B5",
        "dark": "#B58863",
        "last_light": "#CED26A",
        "last_dark": "#AAA23B",
        "selected": "#5EEAD4",
        "check": "#F87171",
        "text_light": "#B58863",
        "text_dark": "#F0D9B5",
    },
    "Midnight Slate": {
        "light": "#E2E8F0",
        "dark": "#475569",
        "last_light": "#CBD5E1",
        "last_dark": "#64748B",
        "selected": "#38BDF8",
        "check": "#EF4444",
        "text_light": "#475569",
        "text_dark": "#E2E8F0",
    },
}


class ChessboardView(tk.Canvas):
    def __init__(
        self,
        parent,
        square_size: int = 70,
        theme: str = "Tournament Green",
        flipped: bool = False,
        piece_style: str = "tokens",
        on_move_attempt: Optional[Callable[[chess.Move], None]] = None,
        **kwargs,
    ):
        self.square_size = square_size
        self.board_pixel_size = square_size * 8
        super().__init__(
            parent,
            width=self.board_pixel_size,
            height=self.board_pixel_size,
            highlightthickness=0,
            bg="#1E293B",
            **kwargs,
        )

        self.theme_name = theme
        self.theme = BOARD_THEMES.get(theme, BOARD_THEMES["Tournament Green"])
        self.flipped = flipped
        self.piece_renderer = PieceRenderer(style=piece_style)
        self.on_move_attempt = on_move_attempt

        self.board: chess.Board = chess.Board()
        self.selected_square: Optional[chess.Square] = None
        self.legal_destinations: List[chess.Move] = []
        self.last_move: Optional[chess.Move] = None

        # Drag state
        self.dragged_square: Optional[chess.Square] = None
        self.drag_current_x: float = 0
        self.drag_current_y: float = 0
        self.is_dragging = False

        # Bind mouse events
        self.bind("<ButtonPress-1>", self._on_mouse_down)
        self.bind("<B1-Motion>", self._on_mouse_drag)
        self.bind("<ButtonRelease-1>", self._on_mouse_up)

        self.redraw()

    def set_board(self, board: chess.Board, last_move: Optional[chess.Move] = None):
        """Updates internal board reference and redraws."""
        self.board = board
        self.last_move = last_move
        self.selected_square = None
        self.legal_destinations.clear()
        self.dragged_square = None
        self.is_dragging = False
        self.redraw()

    def set_theme(self, theme_name: str):
        if theme_name in BOARD_THEMES:
            self.theme_name = theme_name
            self.theme = BOARD_THEMES[theme_name]
            self.redraw()

    def set_piece_style(self, style: str):
        self.piece_renderer.style = style
        self.redraw()

    def flip_board(self):
        self.flipped = not self.flipped
        self.redraw()

    def square_to_screen_coords(self, square: chess.Square) -> Tuple[float, float, float, float]:
        """Returns (x1, y1, x2, y2) bounds for a board square."""
        file = chess.square_file(square)
        rank = chess.square_rank(square)

        col = 7 - file if self.flipped else file
        row = rank if self.flipped else 7 - rank

        x1 = col * self.square_size
        y1 = row * self.square_size
        x2 = x1 + self.square_size
        y2 = y1 + self.square_size
        return x1, y1, x2, y2

    def screen_coords_to_square(self, x: float, y: float) -> Optional[chess.Square]:
        """Converts pixel coordinate (x, y) to chess.Square, or None if out of bounds."""
        if x < 0 or x >= self.board_pixel_size or y < 0 or y >= self.board_pixel_size:
            return None

        col = int(x // self.square_size)
        row = int(y // self.square_size)

        file = 7 - col if self.flipped else col
        rank = row if self.flipped else 7 - row
        return chess.square(file, rank)

    def redraw(self):
        """Full canvas redraw."""
        self.delete("all")

        # 1. Squares & Highlights
        self._draw_squares()

        # 2. Check highlight
        if self.board.is_check():
            king_sq = self.board.king(self.board.turn)
            if king_sq is not None:
                x1, y1, x2, y2 = self.square_to_screen_coords(king_sq)
                self.create_rectangle(
                    x1, y1, x2, y2, fill=self.theme["check"], outline="", stipple="gray75"
                )

        # 3. Selected square highlight
        if self.selected_square is not None:
            x1, y1, x2, y2 = self.square_to_screen_coords(self.selected_square)
            self.create_rectangle(
                x1, y1, x2, y2, outline=self.theme["selected"], width=3
            )

        # 4. Legal destination indicators
        for move in self.legal_destinations:
            x1, y1, x2, y2 = self.square_to_screen_coords(move.to_square)
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2
            is_capture = self.board.is_capture(move) or self.board.is_en_passant(move)

            if is_capture:
                # Capture target: ring around square
                r = self.square_size * 0.42
                self.create_oval(
                    cx - r, cy - r, cx + r, cy + r,
                    outline="#E11D48", width=3
                )
            else:
                # Normal move: small dot
                r = self.square_size * 0.14
                self.create_oval(
                    cx - r, cy - r, cx + r, cy + r,
                    fill="#475569", outline="", stipple="gray75"
                )

        # 5. Coordinate letters & numbers along edge squares
        self._draw_coordinates()

        # 6. Pieces
        for sq in chess.SQUARES:
            piece = self.board.piece_at(sq)
            if piece is not None:
                # Skip drawing if this piece is actively being dragged
                if self.is_dragging and sq == self.dragged_square:
                    continue
                x1, y1, x2, y2 = self.square_to_screen_coords(sq)
                cx = (x1 + x2) / 2
                cy = (y1 + y2) / 2
                self.piece_renderer.draw_piece(
                    self, piece, cx, cy, self.square_size, tag=f"sq_{sq}"
                )

        # 7. Dragged piece ghost on top
        if self.is_dragging and self.dragged_square is not None:
            piece = self.board.piece_at(self.dragged_square)
            if piece:
                self.piece_renderer.draw_piece(
                    self,
                    piece,
                    self.drag_current_x,
                    self.drag_current_y,
                    self.square_size * 1.08,
                    tag="dragged_piece",
                    is_dragged=True,
                )

    def _draw_squares(self):
        for sq in chess.SQUARES:
            file = chess.square_file(sq)
            rank = chess.square_rank(sq)
            is_light = (file + rank) % 2 != 0

            # Check if this square is part of last move
            is_last_move = self.last_move and (
                sq == self.last_move.from_square or sq == self.last_move.to_square
            )

            if is_last_move:
                color = self.theme["last_light"] if is_light else self.theme["last_dark"]
            else:
                color = self.theme["light"] if is_light else self.theme["dark"]

            x1, y1, x2, y2 = self.square_to_screen_coords(sq)
            self.create_rectangle(x1, y1, x2, y2, fill=color, outline="")

    def _draw_coordinates(self):
        files = ["a", "b", "c", "d", "e", "f", "g", "h"]
        ranks = ["1", "2", "3", "4", "5", "6", "7", "8"]

        coord_font = ("Segoe UI", 9, "bold")

        for col in range(8):
            file_idx = 7 - col if self.flipped else col
            char = files[file_idx]

            # Bottom rank
            sq = chess.square(file_idx, 7 if self.flipped else 0)
            is_light = (chess.square_file(sq) + chess.square_rank(sq)) % 2 != 0
            txt_color = self.theme["text_light"] if is_light else self.theme["text_dark"]

            x1, y1, x2, y2 = self.square_to_screen_coords(sq)
            self.create_text(
                x2 - 8, y2 - 8, text=char, font=coord_font, fill=txt_color
            )

        for row in range(8):
            rank_idx = row if self.flipped else 7 - row
            char = ranks[rank_idx]

            # Left column
            sq = chess.square(7 if self.flipped else 0, rank_idx)
            is_light = (chess.square_file(sq) + chess.square_rank(sq)) % 2 != 0
            txt_color = self.theme["text_light"] if is_light else self.theme["text_dark"]

            x1, y1, x2, y2 = self.square_to_screen_coords(sq)
            self.create_text(
                x1 + 8, y1 + 8, text=char, font=coord_font, fill=txt_color
            )

    # ------------------ User Interactions ------------------

    def _on_mouse_down(self, event):
        clicked_sq = self.screen_coords_to_square(event.x, event.y)
        if clicked_sq is None:
            return

        piece = self.board.piece_at(clicked_sq)

        # Check if clicking on an already selected piece's legal destination
        if self.selected_square is not None and clicked_sq in [m.to_square for m in self.legal_destinations]:
            self._handle_move_attempt(self.selected_square, clicked_sq)
            return

        # Start selecting or dragging a piece of the current turn's color
        if piece is not None and piece.color == self.board.turn:
            self.selected_square = clicked_sq
            self.legal_destinations = [
                m for m in self.board.legal_moves if m.from_square == clicked_sq
            ]
            self.dragged_square = clicked_sq
            self.drag_current_x = event.x
            self.drag_current_y = event.y
            self.is_dragging = True
            self.redraw()
        else:
            # Deselect if clicking elsewhere
            self.selected_square = None
            self.legal_destinations.clear()
            self.dragged_square = None
            self.is_dragging = False
            self.redraw()

    def _on_mouse_drag(self, event):
        if self.is_dragging and self.dragged_square is not None:
            self.drag_current_x = event.x
            self.drag_current_y = event.y
            self.redraw()

    def _on_mouse_up(self, event):
        if not self.is_dragging or self.dragged_square is None:
            return

        from_sq = self.dragged_square
        to_sq = self.screen_coords_to_square(event.x, event.y)

        self.is_dragging = False
        self.dragged_square = None

        if to_sq is not None and to_sq != from_sq:
            # Drop onto a destination square
            self._handle_move_attempt(from_sq, to_sq)
        else:
            # Kept selection for click-to-move
            self.redraw()

    def _handle_move_attempt(self, from_sq: chess.Square, to_sq: chess.Square):
        """Validates move, handles promotion dialog if needed, and calls callback."""
        candidate_moves = [
            m for m in self.board.legal_moves
            if m.from_square == from_sq and m.to_square == to_sq
        ]

        if not candidate_moves:
            self.selected_square = None
            self.legal_destinations.clear()
            self.redraw()
            return

        # Check for pawn promotion
        if any(m.promotion is not None for m in candidate_moves):
            self._prompt_pawn_promotion(from_sq, to_sq)
            return

        # Normal move
        move = candidate_moves[0]
        self.selected_square = None
        self.legal_destinations.clear()
        if self.on_move_attempt:
            self.on_move_attempt(move)
        self.redraw()

    def _prompt_pawn_promotion(self, from_sq: chess.Square, to_sq: chess.Square):
        """Displays modal promotion dialog for Queen, Rook, Bishop, Knight."""
        dialog = tk.Toplevel(self)
        dialog.title("Promote Pawn")
        dialog.transient(self.winfo_toplevel())
        dialog.grab_set()
        dialog.resizable(False, False)
        dialog.configure(bg="#0F172A", padx=16, pady=16)

        # Center dialog over board
        root_x = self.winfo_rootx() + (self.board_pixel_size // 4)
        root_y = self.winfo_rooty() + (self.board_pixel_size // 4)
        dialog.geometry(f"+{root_x}+{root_y}")

        title_lbl = tk.Label(
            dialog,
            text="Choose Promotion Piece:",
            font=("Segoe UI", 12, "bold"),
            fg="#F8FAFC",
            bg="#0F172A",
            pady=8,
        )
        title_lbl.pack()

        btn_frame = tk.Frame(dialog, bg="#0F172A")
        btn_frame.pack(pady=8)

        is_white = self.board.turn == chess.WHITE
        options = [
            ("Queen", chess.QUEEN, "♛" if is_white else "♛"),
            ("Rook", chess.ROOK, "♜" if is_white else "♜"),
            ("Bishop", chess.BISHOP, "♝" if is_white else "♝"),
            ("Knight", chess.KNIGHT, "♞" if is_white else "♞"),
        ]

        def choose(piece_type):
            dialog.destroy()
            move = chess.Move(from_sq, to_sq, promotion=piece_type)
            self.selected_square = None
            self.legal_destinations.clear()
            if self.on_move_attempt:
                self.on_move_attempt(move)
            self.redraw()

        for name, p_type, glyph in options:
            btn = tk.Button(
                btn_frame,
                text=f"{glyph}\n{name}",
                font=("Segoe UI Symbol", 13, "bold"),
                width=6,
                height=2,
                bg="#1E293B",
                fg="#F8FAFC",
                activebackground="#334155",
                activeforeground="#FFFFFF",
                relief=tk.FLAT,
                bd=0,
                cursor="hand2",
                command=lambda pt=p_type: choose(pt),
            )
            btn.pack(side=tk.LEFT, padx=6)
