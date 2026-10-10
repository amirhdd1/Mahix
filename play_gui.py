#!/usr/bin/env python3
"""
EvilTwin (Mahix 1.0) — Desktop Chess GUI.
Interactive paired play against the Mahix Chess Engine.
Features real-time evaluation bar, engine telemetry, move history,
drag-and-drop piece manipulation, customizable depth/time, and game modes.
"""

import os
import sys
import time
import tkinter as tk
from tkinter import ttk, messagebox
import chess

PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from gui.engine_controller import EngineGameController
from gui.chessboard_view import ChessboardView, BOARD_THEMES
from gui.eval_bar import EvalBar


class MahixChessGUI:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("EvilTwin (Mahix 1.0) — Chess Engine GUI")
        self.root.geometry("1060x780")
        self.root.minsize(980, 720)
        self.root.configure(bg="#0F172A")

        # Set taskbar icon if available or default style
        try:
            self.root.iconbitmap(default="")
        except Exception:
            pass

        # Controller initialization
        self.controller = EngineGameController()

        # Connect controller callbacks (thread-safe through root.after)
        self.controller.on_move_callback = self._on_move_played_safe
        self.controller.on_telemetry_callback = self._on_telemetry_updated_safe
        self.controller.on_status_callback = self._on_status_updated_safe
        self.controller.on_evaluator_loaded_callback = self._on_evaluator_loaded_safe

        # UI State variables
        self.status_var = tk.StringVar(value="Initializing Mahix Neural Evaluator...")
        self.eval_str_var = tk.StringVar(value="0.0")
        self.depth_str_var = tk.StringVar(value="Depth 0")
        self.nodes_str_var = tk.StringVar(value="0 nodes (0 NPS)")
        self.pv_str_var = tk.StringVar(value="—")
        self.time_var = tk.DoubleVar(value=1.5)
        self.depth_limit_var = tk.IntVar(value=10)
        self.game_mode_var = tk.StringVar(value="Human (White) vs Mahix")
        self.evaluator_type_var = tk.StringVar(value="egs_full")
        self.model_choice_var = tk.StringVar(value="")
        self.theme_var = tk.StringVar(value="Tournament Green")
        self.piece_style_var = tk.StringVar(value="tokens")

        # Discover models
        self.available_models = self.controller.find_available_models()
        if self.available_models:
            # Prefer dlr_model.pt if present
            default_m = [m for m in self.available_models if "dlr_model.pt" in m]
            self.model_choice_var.set(default_m[0] if default_m else self.available_models[0])

        self._setup_styles()
        self._build_ui()

        # Asynchronously load neural evaluator
        self.controller.load_evaluator_async()

    def _setup_styles(self):
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except Exception:
            pass

        style.configure(".", background="#0F172A", foreground="#F8FAFC")
        style.configure("TFrame", background="#0F172A")
        style.configure("Card.TFrame", background="#1E293B", relief=tk.FLAT)
        style.configure("TLabel", background="#1E293B", foreground="#F8FAFC", font=("Segoe UI", 10))
        style.configure("Title.TLabel", background="#0F172A", foreground="#F8FAFC", font=("Segoe UI", 14, "bold"))
        style.configure("Sub.TLabel", background="#0F172A", foreground="#94A3B8", font=("Segoe UI", 9))
        style.configure("Section.TLabel", background="#1E293B", foreground="#38BDF8", font=("Segoe UI", 11, "bold"))
        style.configure("TCombobox", fieldbackground="#0F172A", background="#334155", foreground="#F8FAFC")

    def _build_ui(self):
        # Top Header
        header_frame = tk.Frame(self.root, bg="#0F172A", pady=8, padx=16)
        header_frame.pack(fill=tk.X)

        tk.Label(
            header_frame,
            text="EvilTwin (Mahix 1.0) — Adversarial Recurrent Chess",
            font=("Segoe UI", 15, "bold"),
            fg="#F8FAFC",
            bg="#0F172A",
        ).pack(side=tk.LEFT)

        tk.Label(
            header_frame,
            text="Dynamic Latent Rollout (DLR) • EGS • Fixed-Node Baseline",
            font=("Segoe UI", 9),
            fg="#94A3B8",
            bg="#0F172A",
        ).pack(side=tk.RIGHT, pady=4)

        # Central Layout: Board on Left, Controls on Right
        main_content = tk.Frame(self.root, bg="#0F172A", padx=12, pady=4)
        main_content.pack(fill=tk.BOTH, expand=True)

        # ----------------- LEFT SIDE: EVAL BAR + BOARD -----------------
        board_container = tk.Frame(main_content, bg="#0F172A")
        board_container.pack(side=tk.LEFT, fill=tk.BOTH, padx=(0, 14))

        board_row = tk.Frame(board_container, bg="#0F172A")
        board_row.pack()

        # Vertical Eval Bar
        self.eval_bar = EvalBar(board_row, width=24, height=560)
        self.eval_bar.pack(side=tk.LEFT, padx=(0, 10))

        # Chessboard View
        self.board_view = ChessboardView(
            board_row,
            square_size=70,
            theme=self.theme_var.get(),
            flipped=False,
            piece_style=self.piece_style_var.get(),
            on_move_attempt=self._handle_user_move,
        )
        self.board_view.pack(side=tk.LEFT)

        # Status Banner directly below board
        self.status_banner = tk.Label(
            board_container,
            textvariable=self.status_var,
            font=("Segoe UI", 11, "bold"),
            bg="#1E293B",
            fg="#38BDF8",
            pady=8,
            relief=tk.FLAT,
        )
        self.status_banner.pack(fill=tk.X, pady=(10, 0))

        # ----------------- RIGHT SIDE: PANELS & CONTROLS -----------------
        sidebar = tk.Frame(main_content, bg="#0F172A")
        sidebar.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        # Quick Action Buttons
        actions_card = tk.LabelFrame(
            sidebar, text=" Quick Actions ", font=("Segoe UI", 9, "bold"),
            bg="#1E293B", fg="#38BDF8", padx=10, pady=8, bd=1, relief=tk.SOLID
        )
        actions_card.pack(fill=tk.X, pady=(0, 8))

        btn_row = tk.Frame(actions_card, bg="#1E293B")
        btn_row.pack(fill=tk.X)

        self._create_button(btn_row, "★ New Game", self._on_new_game, "#2563EB", width=11).pack(side=tk.LEFT, padx=3)
        self._create_button(btn_row, "⟲ Takeback", self._on_undo, "#475569", width=11).pack(side=tk.LEFT, padx=3)
        self._create_button(btn_row, "⇄ Flip Board", self._on_flip_board, "#475569", width=11).pack(side=tk.LEFT, padx=3)
        self._create_button(btn_row, "⚡ Move Now", self._on_force_move, "#059669", width=11).pack(side=tk.LEFT, padx=3)

        # Engine Telemetry Card
        telem_card = tk.LabelFrame(
            sidebar, text=" Engine Telemetry & Live Analysis ", font=("Segoe UI", 9, "bold"),
            bg="#1E293B", fg="#38BDF8", padx=10, pady=8, bd=1, relief=tk.SOLID
        )
        telem_card.pack(fill=tk.X, pady=(0, 8))

        t_row1 = tk.Frame(telem_card, bg="#1E293B")
        t_row1.pack(fill=tk.X, pady=2)
        tk.Label(t_row1, text="Evaluation:", font=("Segoe UI", 9, "bold"), bg="#1E293B", fg="#94A3B8").pack(side=tk.LEFT)
        tk.Label(t_row1, textvariable=self.eval_str_var, font=("Segoe UI", 11, "bold"), bg="#1E293B", fg="#F8FAFC").pack(side=tk.LEFT, padx=8)

        tk.Label(t_row1, text="Search Depth:", font=("Segoe UI", 9, "bold"), bg="#1E293B", fg="#94A3B8").pack(side=tk.LEFT, padx=(16, 0))
        tk.Label(t_row1, textvariable=self.depth_str_var, font=("Segoe UI", 10, "bold"), bg="#1E293B", fg="#F8FAFC").pack(side=tk.LEFT, padx=6)

        t_row2 = tk.Frame(telem_card, bg="#1E293B")
        t_row2.pack(fill=tk.X, pady=2)
        tk.Label(t_row2, text="Nodes / Speed:", font=("Segoe UI", 9, "bold"), bg="#1E293B", fg="#94A3B8").pack(side=tk.LEFT)
        tk.Label(t_row2, textvariable=self.nodes_str_var, font=("Segoe UI", 9), bg="#1E293B", fg="#F8FAFC").pack(side=tk.LEFT, padx=8)

        t_row3 = tk.Frame(telem_card, bg="#1E293B")
        t_row3.pack(fill=tk.X, pady=(4, 0))
        tk.Label(t_row3, text="Best Line (PV):", font=("Segoe UI", 9, "bold"), bg="#1E293B", fg="#94A3B8").pack(side=tk.LEFT)
        tk.Label(t_row3, textvariable=self.pv_str_var, font=("Segoe UI", 9), bg="#1E293B", fg="#38BDF8").pack(side=tk.LEFT, padx=8)

        # Move History Table Card
        history_card = tk.LabelFrame(
            sidebar, text=" Move History ", font=("Segoe UI", 9, "bold"),
            bg="#1E293B", fg="#38BDF8", padx=8, pady=6, bd=1, relief=tk.SOLID
        )
        history_card.pack(fill=tk.BOTH, expand=True, pady=(0, 8))

        hist_scroll_frame = tk.Frame(history_card, bg="#1E293B")
        hist_scroll_frame.pack(fill=tk.BOTH, expand=True)

        columns = ("move_num", "white_move", "black_move")
        self.move_tree = ttk.Treeview(
            hist_scroll_frame, columns=columns, show="headings", height=7, selectmode="browse"
        )
        self.move_tree.heading("move_num", text="#")
        self.move_tree.heading("white_move", text="White")
        self.move_tree.heading("black_move", text="Black")
        self.move_tree.column("move_num", width=42, anchor=tk.CENTER)
        self.move_tree.column("white_move", width=120, anchor=tk.W)
        self.move_tree.column("black_move", width=120, anchor=tk.W)

        tree_scroll = ttk.Scrollbar(hist_scroll_frame, orient=tk.VERTICAL, command=self.move_tree.yview)
        self.move_tree.configure(yscrollcommand=tree_scroll.set)

        self.move_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        tree_scroll.pack(side=tk.RIGHT, fill=tk.Y)

        # Settings & Game Mode Card
        settings_card = tk.LabelFrame(
            sidebar, text=" Engine & Match Settings ", font=("Segoe UI", 9, "bold"),
            bg="#1E293B", fg="#38BDF8", padx=10, pady=8, bd=1, relief=tk.SOLID
        )
        settings_card.pack(fill=tk.X, pady=(0, 4))

        # Mode row
        s_row1 = tk.Frame(settings_card, bg="#1E293B")
        s_row1.pack(fill=tk.X, pady=3)
        tk.Label(s_row1, text="Mode:", width=11, anchor=tk.W, font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT)
        mode_cb = ttk.Combobox(
            s_row1,
            textvariable=self.game_mode_var,
            values=[
                "Human (White) vs Mahix",
                "Mahix vs Human (Black)",
                "Human vs Human (Two Player)",
                "Mahix vs Mahix (Self-Play)",
            ],
            state="readonly",
            width=26,
        )
        mode_cb.pack(side=tk.LEFT)
        mode_cb.bind("<<ComboboxSelected>>", self._on_game_mode_changed)

        # Evaluator type row
        s_row2 = tk.Frame(settings_card, bg="#1E293B")
        s_row2.pack(fill=tk.X, pady=3)
        tk.Label(s_row2, text="Evaluator:", width=11, anchor=tk.W, font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT)
        eval_cb = ttk.Combobox(
            s_row2,
            textvariable=self.evaluator_type_var,
            values=["egs_full", "dlr_t4", "dlr_t1", "tactical_adaptive", "baseline"],
            state="readonly",
            width=26,
        )
        eval_cb.pack(side=tk.LEFT)
        eval_cb.bind("<<ComboboxSelected>>", self._on_evaluator_changed)

        # Model Weights Row
        s_row3 = tk.Frame(settings_card, bg="#1E293B")
        s_row3.pack(fill=tk.X, pady=3)
        tk.Label(s_row3, text="Weights:", width=11, anchor=tk.W, font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT)
        model_cb = ttk.Combobox(
            s_row3,
            textvariable=self.model_choice_var,
            values=self.available_models,
            state="readonly",
            width=26,
        )
        model_cb.pack(side=tk.LEFT)
        model_cb.bind("<<ComboboxSelected>>", self._on_model_changed)

        # Sliders: Time & Depth
        s_row4 = tk.Frame(settings_card, bg="#1E293B")
        s_row4.pack(fill=tk.X, pady=3)
        tk.Label(s_row4, text="Time/Move:", width=11, anchor=tk.W, font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT)
        time_slider = tk.Scale(
            s_row4,
            from_=0.2,
            to=10.0,
            resolution=0.1,
            orient=tk.HORIZONTAL,
            variable=self.time_var,
            bg="#1E293B",
            fg="#F8FAFC",
            troughcolor="#0F172A",
            highlightthickness=0,
            command=self._on_time_changed,
        )
        time_slider.pack(side=tk.LEFT, fill=tk.X, expand=True)

        s_row5 = tk.Frame(settings_card, bg="#1E293B")
        s_row5.pack(fill=tk.X, pady=3)
        tk.Label(s_row5, text="Max Depth:", width=11, anchor=tk.W, font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT)
        depth_slider = tk.Scale(
            s_row5,
            from_=1,
            to=20,
            orient=tk.HORIZONTAL,
            variable=self.depth_limit_var,
            bg="#1E293B",
            fg="#F8FAFC",
            troughcolor="#0F172A",
            highlightthickness=0,
            command=self._on_depth_changed,
        )
        depth_slider.pack(side=tk.LEFT, fill=tk.X, expand=True)

        # Footer Tools Row: FEN, PGN, Board Theme
        tools_row = tk.Frame(sidebar, bg="#0F172A", pady=4)
        tools_row.pack(fill=tk.X)

        self._create_button(tools_row, "📋 Copy FEN", self._on_copy_fen, "#334155", width=11).pack(side=tk.LEFT, padx=2)
        self._create_button(tools_row, "📥 Load FEN", self._on_load_fen, "#334155", width=11).pack(side=tk.LEFT, padx=2)
        self._create_button(tools_row, "📜 Copy PGN", self._on_copy_pgn, "#334155", width=11).pack(side=tk.LEFT, padx=2)

        theme_cb = ttk.Combobox(
            tools_row,
            textvariable=self.theme_var,
            values=list(BOARD_THEMES.keys()),
            state="readonly",
            width=16,
        )
        theme_cb.pack(side=tk.RIGHT, padx=2)
        theme_cb.bind("<<ComboboxSelected>>", lambda e: self.board_view.set_theme(self.theme_var.get()))

    def _create_button(self, parent, text: str, command, bg_color: str, width: int = 12) -> tk.Button:
        btn = tk.Button(
            parent,
            text=text,
            command=command,
            bg=bg_color,
            fg="#F8FAFC",
            activebackground="#475569",
            activeforeground="#FFFFFF",
            font=("Segoe UI", 9, "bold"),
            relief=tk.FLAT,
            bd=0,
            padx=6,
            pady=4,
            cursor="hand2",
            width=width,
        )
        return btn

    # ----------------- User Actions -----------------

    def _handle_user_move(self, move: chess.Move):
        """Called when user executes a move on the board."""
        success = self.controller.make_human_move(move)
        if success:
            self._sync_board_and_history()

    def _on_new_game(self):
        self.controller.new_game()
        self._sync_board_and_history()
        self.status_var.set(self.controller.get_game_status_text())

    def _on_undo(self):
        if self.controller.undo_move():
            self._sync_board_and_history()
            self.status_var.set(self.controller.get_game_status_text())

    def _on_flip_board(self):
        self.board_view.flip_board()
        self.eval_bar.set_flipped(self.board_view.flipped)

    def _on_force_move(self):
        self.controller.trigger_engine_move()

    def _on_time_changed(self, val):
        self.controller.time_limit = float(val)

    def _on_depth_changed(self, val):
        self.controller.max_depth = int(val)

    def _on_game_mode_changed(self, event=None):
        mode_str = self.game_mode_var.get()
        if "Human (White) vs Mahix" in mode_str:
            self.controller.game_mode = "human_vs_engine"
            self.controller.human_color = chess.WHITE
            if self.board_view.flipped:
                self._on_flip_board()
        elif "Mahix vs Human (Black)" in mode_str:
            self.controller.game_mode = "engine_vs_human"
            self.controller.human_color = chess.BLACK
            if not self.board_view.flipped:
                self._on_flip_board()
        elif "Human vs Human" in mode_str:
            self.controller.game_mode = "human_vs_human"
        elif "Self-Play" in mode_str:
            self.controller.game_mode = "engine_vs_engine"

        self.controller._check_engine_turn()
        self.status_var.set(self.controller.get_game_status_text())

    def _on_evaluator_changed(self, event=None):
        eval_type = self.evaluator_type_var.get()
        model_path = self.model_choice_var.get()
        self.status_var.set(f"Reloading evaluator ({eval_type})...")
        self.controller.set_evaluator_config(eval_type, model_path)

    def _on_model_changed(self, event=None):
        eval_type = self.evaluator_type_var.get()
        model_path = self.model_choice_var.get()
        self.status_var.set(f"Loading weights {os.path.basename(model_path)}...")
        self.controller.set_evaluator_config(eval_type, model_path)

    def _on_copy_fen(self):
        fen = self.controller.board.fen()
        self.root.clipboard_clear()
        self.root.clipboard_append(fen)
        messagebox.showinfo("FEN Copied", f"Current FEN copied to clipboard:\n\n{fen}")

    def _on_load_fen(self):
        dialog = tk.Toplevel(self.root)
        dialog.title("Load Custom FEN")
        dialog.geometry("520x150")
        dialog.configure(bg="#0F172A", padx=16, pady=16)
        dialog.transient(self.root)
        dialog.grab_set()

        tk.Label(
            dialog, text="Paste FEN string:", font=("Segoe UI", 10, "bold"),
            bg="#0F172A", fg="#F8FAFC"
        ).pack(anchor=tk.W, pady=(0, 6))

        fen_entry = tk.Entry(dialog, font=("Consolas", 10), bg="#1E293B", fg="#F8FAFC", insertbackground="white")
        fen_entry.pack(fill=tk.X, pady=(0, 12))
        fen_entry.insert(0, self.controller.board.fen())

        def apply_fen():
            val = fen_entry.get().strip()
            if self.controller.set_fen(val):
                dialog.destroy()
                self._sync_board_and_history()
                self.status_var.set(self.controller.get_game_status_text())
            else:
                messagebox.showerror("Invalid FEN", "The provided FEN string is invalid.")

        btn_row = tk.Frame(dialog, bg="#0F172A")
        btn_row.pack(anchor=tk.E)
        self._create_button(btn_row, "Cancel", dialog.destroy, "#475569", width=9).pack(side=tk.LEFT, padx=4)
        self._create_button(btn_row, "Load Position", apply_fen, "#2563EB", width=13).pack(side=tk.LEFT, padx=4)

    def _on_copy_pgn(self):
        pgn = self.controller.export_pgn()
        self.root.clipboard_clear()
        self.root.clipboard_append(pgn)
        messagebox.showinfo("PGN Copied", "Game PGN copied to clipboard!")

    # ----------------- Thread-Safe Callbacks -----------------

    def _on_move_played_safe(self, move: chess.Move, san: str):
        self.root.after(0, self._sync_board_and_history)

    def _on_telemetry_updated_safe(self, telemetry: dict):
        self.root.after(0, lambda: self._apply_telemetry(telemetry))

    def _on_status_updated_safe(self, text: str):
        self.root.after(0, lambda: self.status_var.set(text))

    def _on_evaluator_loaded_safe(self):
        self.root.after(0, lambda: self.status_var.set("Mahix Evaluator Loaded & Ready!"))

    def _apply_telemetry(self, telemetry: dict):
        eval_w = telemetry.get("eval_white", 0.0)
        is_mate = telemetry.get("is_mate", False)
        mate_moves = telemetry.get("mate_moves", 0)

        # Update eval string
        if is_mate:
            sign = "+" if mate_moves > 0 else "-"
            self.eval_str_var.set(f"Mate in {abs(mate_moves)} ({sign})")
        else:
            sign = "+" if eval_w > 0 else ""
            self.eval_str_var.set(f"{sign}{eval_w:.2f} pawns")

        # Update eval bar
        self.eval_bar.set_evaluation(
            eval_white=eval_w,
            is_mate=is_mate,
            mate_moves=mate_moves,
            flipped=self.board_view.flipped,
        )

        depth = telemetry.get("depth", 0)
        self.depth_str_var.set(f"Depth {depth}")

        nodes = telemetry.get("nodes", 0)
        nps = telemetry.get("nps", 0)
        self.nodes_str_var.set(f"{nodes:,} nodes ({nps:,} NPS)")

        pv_san = telemetry.get("pv_san", "")
        self.pv_str_var.set(pv_san if pv_san else "—")

    def _sync_board_and_history(self):
        last_mv = self.controller.history[-1].move if self.controller.history else None
        self.board_view.set_board(self.controller.board, last_move=last_mv)
        self.status_var.set(self.controller.get_game_status_text())

        # Refresh move treeview
        for item in self.move_tree.get_children():
            self.move_tree.delete(item)

        history = self.controller.history
        move_pairs = []
        for i in range(0, len(history), 2):
            move_num = (i // 2) + 1
            white_san = history[i].san
            black_san = history[i + 1].san if i + 1 < len(history) else ""
            move_pairs.append((f"{move_num}.", white_san, black_san))

        for pair in move_pairs:
            item_id = self.move_tree.insert("", tk.END, values=pair)
            self.move_tree.see(item_id)


def main():
    root = tk.Tk()
    app = MahixChessGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
