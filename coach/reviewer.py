# Copyright (C) 2026 Amirhossein Haddadi
# SPDX-License-Identifier: GPL-3.0-only
"""Asynchronous PGN Game Reviewer powered by a dedicated Mahix UCI worker."""

from __future__ import annotations

import threading
from typing import Any, Dict, List, Optional, Tuple

import chess

from .classifier import classify_move, compute_game_summary
from .config import REVIEW_PRESETS
from .evidence import CoachEngineWorker, format_eval_label
from .openings import probe_book_options


class GameReviewer:
    """Evaluates all plies of a game asynchronously without interrupting live analysis."""

    def __init__(self, worker: Optional[CoachEngineWorker] = None):
        self.worker = worker or CoachEngineWorker(threads=1, hash_mb=64)
        self._owns_worker = worker is None
        self._lock = threading.Lock()
        self._gen = 0
        self._thread: Optional[threading.Thread] = None
        self._cache: Dict[Tuple[Any, ...], Dict[str, Any]] = {}

        self._status: str = "idle"
        self._progress_ply: int = 0
        self._total_plies: int = 0
        self._preset: str = "balanced"
        self._game_token: Any = None
        self._moves: List[Dict[str, Any]] = []
        self._eval_curve: List[Dict[str, Any]] = []
        self._summary: Optional[Dict[str, Any]] = None
        self._error: Optional[str] = None

    def start_review(
        self,
        root_fen: str,
        moves_uci: List[str],
        model_path: Optional[str],
        preset: str = "balanced",
        book: Any = None,
        game_token: Any = None,
    ) -> Dict[str, Any]:
        preset_key = preset if preset in REVIEW_PRESETS else "balanced"
        cache_key = (root_fen, tuple(moves_uci), model_path or "", preset_key)

        with self._lock:
            self._gen += 1
            my_gen = self._gen
            self._preset = preset_key
            self._game_token = game_token
            self._total_plies = len(moves_uci)
            self._error = None

            if not moves_uci:
                self._status = "completed"
                self._progress_ply = 0
                self._moves = []
                self._eval_curve = []
                self._summary = compute_game_summary([], [])
                return self.get_status(game_token=game_token)

            cached = self._cache.get(cache_key)
            if cached is not None:
                self._status = "completed"
                self._progress_ply = len(moves_uci)
                self._moves = list(cached["moves"])
                self._eval_curve = list(cached["eval_curve"])
                self._summary = dict(cached["summary"])
                return self.get_status(game_token=game_token)

            self._status = "running"
            self._progress_ply = 0
            self._moves = []
            self._eval_curve = []
            self._summary = None

        t = threading.Thread(
            target=self._run_review,
            args=(my_gen, root_fen, list(moves_uci), model_path, preset_key, book, cache_key),
            daemon=True,
            name="MahixGameReviewer",
        )
        self._thread = t
        t.start()
        return self.get_status(game_token=game_token)

    def _run_review(
        self,
        gen: int,
        root_fen: str,
        moves_uci: List[str],
        model_path: Optional[str],
        preset_key: str,
        book: Any,
        cache_key: Tuple[Any, ...],
    ):
        cfg = REVIEW_PRESETS[preset_key]
        depth = int(cfg["depth"])
        time_sec = float(cfg["time_sec"])

        try:
            board = chess.Board(root_fen)
        except Exception as exc:
            with self._lock:
                if self._gen == gen:
                    self._status = "error"
                    self._error = f"Invalid starting FEN: {exc}"
            return

        eval_before = self.worker.analyze(board, model_path=model_path, depth=depth, time_sec=time_sec)
        if eval_before is None:
            with self._lock:
                if self._gen == gen:
                    self._status = "error"
                    self._error = "Mahix engine binary is unavailable for Game Review."
            return

        curve: List[Dict[str, Any]] = [
            {
                "ply": 0,
                "cp_white": eval_before["cp_white"],
                "is_mate": eval_before["is_mate"],
                "mate_moves": eval_before["mate_moves"],
                "eval_text": eval_before["eval_text"],
            }
        ]
        reviewed_moves: List[Dict[str, Any]] = []

        with self._lock:
            if self._gen != gen:
                return
            self._eval_curve = list(curve)

        for idx, uci in enumerate(moves_uci):
            with self._lock:
                if self._gen != gen:
                    return

            try:
                mv = chess.Move.from_uci(uci)
            except Exception:
                break
            if mv not in board.legal_moves:
                break

            is_book = False
            if book is not None and idx < 20:
                try:
                    book_probe = probe_book_options(book, board, mv)
                    is_book = bool(book_probe.get("move_in_book"))
                except Exception:
                    is_book = False

            board_before = board.copy(stack=False)
            board.push(mv)
            eval_after = self.worker.analyze(board, model_path=model_path, depth=depth, time_sec=time_sec)
            if eval_after is None:
                with self._lock:
                    if self._gen == gen:
                        self._status = "error"
                        self._error = "Engine stopped unexpectedly during review."
                return

            item = classify_move(
                ply=idx,
                board_before=board_before,
                played_move=mv,
                best_move_uci=eval_before.get("best_move_uci"),
                eval_before=eval_before,
                eval_after=eval_after,
                is_book_move=is_book,
                pv_before=eval_before.get("pv_uci"),
                pv_after=eval_after.get("pv_uci"),
            )
            reviewed_moves.append(item)
            curve.append({
                "ply": idx + 1,
                "cp_white": eval_after["cp_white"],
                "is_mate": eval_after["is_mate"],
                "mate_moves": eval_after["mate_moves"],
                "eval_text": format_eval_label(
                    eval_after["cp_white"],
                    eval_after["is_mate"],
                    eval_after["mate_moves"],
                ),
            })

            eval_before = eval_after

            with self._lock:
                if self._gen != gen:
                    return
                self._progress_ply = idx + 1
                self._moves = list(reviewed_moves)
                self._eval_curve = list(curve)

        summary = compute_game_summary(reviewed_moves, curve)
        with self._lock:
            if self._gen != gen:
                return
            self._moves = reviewed_moves
            self._eval_curve = curve
            self._summary = summary
            self._status = "completed"
            self._cache[cache_key] = {
                "moves": list(reviewed_moves),
                "eval_curve": list(curve),
                "summary": dict(summary),
            }
            if len(self._cache) > 16:
                oldest = next(iter(self._cache))
                self._cache.pop(oldest, None)

    def get_move_review(self, ply: int, game_token: Any = None) -> Optional[Dict[str, Any]]:
        with self._lock:
            if game_token is not None and self._game_token != game_token:
                return None
            if 0 <= ply < len(self._moves):
                return self._moves[ply]
            return None

    def get_status(self, game_token: Any = None) -> Dict[str, Any]:
        with self._lock:
            matches = (game_token is None) or (self._game_token == game_token)
            if not matches:
                return {
                    "status": "idle",
                    "progress_ply": 0,
                    "total_plies": 0,
                    "preset": self._preset,
                    "matches_current_game": False,
                    "summary": None,
                    "moves": [],
                    "error": None,
                }
            return {
                "status": self._status,
                "progress_ply": self._progress_ply,
                "total_plies": self._total_plies,
                "preset": self._preset,
                "matches_current_game": True,
                "summary": self._summary,
                "moves": list(self._moves),
                "error": self._error,
            }

    def cancel(self):
        with self._lock:
            self._gen += 1
            if self._status == "running":
                self._status = "cancelled"

    def shutdown(self):
        self.cancel()
        if self._owns_worker:
            self.worker.shutdown()
