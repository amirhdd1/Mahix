"""
Engine Game Controller for EvilTwin (Mahix).
Manages chess board state, move history, evaluator loading,
threaded search execution, telemetry callbacks, and game mode logic.
"""

import os
import sys
import time
import threading
from typing import Optional, List, Dict, Callable, Any
import chess
import chess.pgn

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from engine.search.alpha_beta import SearchEngine, SearchResult
from engine.search.time_manager import TimeManager
from engine.search.efficient_grounded_search import EfficientGroundedEvaluator
from engine.evaluation.dlr_evaluator import DLREvaluator
from engine.evaluation.neural_evaluator import NeuralEvaluator
from engine.tt.transposition_table import TranspositionTable
from engine.search.native_search import NativeSearchEngine
from engine.search.policy_guided_search import PolicyGuidedSearchEngine
from engine.book.opening_book import OpeningBookManager
from engine.endgame.tablebase import TablebaseManager
from neural.recurrent.dlr_net import DLRNetwork
from neural.value.small_value_net import SmallValueNet


class MoveRecord:
    def __init__(self, move: chess.Move, san: str, fen_before: str, eval_score: Optional[int] = None):
        self.move = move
        self.san = san
        self.fen_before = fen_before
        self.eval_score = eval_score  # centipawns (from White's perspective)


class EngineGameController:
    """Controls game flow, threading, and engine interaction."""

    def __init__(self):
        self.board = chess.Board()
        self.root_fen = chess.STARTING_FEN
        self.history: List[MoveRecord] = []
        self.view_ply: Optional[int] = None

        # Game mode: "analysis", "human_vs_engine", "engine_vs_human", "human_vs_human", "engine_vs_engine"
        self.game_mode = "human_vs_engine"
        self.human_color = chess.WHITE

        # Analysis state
        self.is_analyzing = True
        self.analysis_depth = 32
        self.analysis_time_limit = 0.35

        # Engine settings
        self.default_model_path = os.path.join(PROJECT_ROOT, "models", "mahix_nnue_v18_mnn7_frozen_backbone.bin")
        self.model_path = self.default_model_path
        self.evaluator_type = "frontier_nnue"
        self.time_limit: float = 0.25      # seconds per move (250 ms standard tournament budget)
        self.max_depth: int = 32          # search depth limit (unlocked for Lazy SMP + NNUE v13)
        self.hash_size_mb: int = 128      # 128 MB shared transposition table for 4-thread Lazy SMP
        self.threads: int = 4             # 4-thread Lazy SMP multi-threaded search

        # Search components & resources
        self.tt = TranspositionTable(size_power_of_two=16)
        self.book: Optional[OpeningBookManager] = None
        self.tb: Optional[TablebaseManager] = None
        self.evaluator = None
        self.search_engine: Optional[Any] = None
        self.is_evaluator_loaded = False
        self.evaluator_lock = threading.Lock()
        self.search_lock = threading.Lock()

        # Search execution state
        self.search_thread: Optional[threading.Thread] = None
        self.is_searching = False
        self.search_gen: int = 0
        self.current_search_board: Optional[chess.Board] = None

        # Telemetry
        self.last_telemetry: Dict[str, Any] = {
            "depth": 0,
            "score": 0,
            "eval_white": 0.0,
            "nodes": 0,
            "nps": 0,
            "time_ms": 0,
            "pv": [],
            "pv_san": "",
            "is_mate": False,
            "mate_moves": 0,
            "best_move": None,
            "best_move_uci": "",
            "continuation_uci": "",
        }

        # Event callbacks
        self.on_move_callback: Optional[Callable[[chess.Move, str], None]] = None
        self.on_telemetry_callback: Optional[Callable[[Dict[str, Any]], None]] = None
        self.on_status_callback: Optional[Callable[[str], None]] = None
        self.on_evaluator_loaded_callback: Optional[Callable[[], None]] = None

    def _get_resources(self):
        if self.book is None:
            try:
                self.book = OpeningBookManager()
            except Exception:
                self.book = None
        if self.tb is None:
            try:
                self.tb = TablebaseManager()
            except Exception:
                self.tb = None
        return self.book, self.tb

    def find_available_models(self) -> List[str]:
        """Finds all available NNUE, ONNX, and PT model weights inside the repository."""
        models = []
        preferred = [
            "models/mahix_nnue_v18_mnn7_frozen_backbone.bin",
            "models/mahix_nnue_v19_mnn7_step3_candidate.bin",
            "models/mahix_nnue_v17_mnn6_gen11_100pct_sf.bin",
            "models/mahix_nnue_v16_mnn6_gen10_clean.bin",
            "models/mahix_nnue_v15_mnn6_gen9_clean.bin",
            "models/mahix_nnue_v14_mnn6_gen7.bin",
            "models/mahix_nnue_v13_mnn5_step3.bin",
            "models/mahix_nnue_v12_mnn4_gen4.bin",
            "models/mahix_nnue_v11.bin",
            "models/mahix_nnue_v10.bin",
            "models/fixed_pv_v5.onnx",
            "models/fixed_t2_v4.onnx",
            "models/fixed_t1_v4.onnx",
            "models/fixed_t1_v3.onnx",
            "models/fixed_t1_v2.onnx",
            "models/fixed_t1_v1.onnx",
            "models/fixed_t4_v2.onnx",
            "models/fixed_t4_v1.onnx",
        ]
        for p in preferred:
            full = os.path.join(PROJECT_ROOT, p)
            if os.path.exists(full):
                models.append(p)

        for root, _, files in os.walk(PROJECT_ROOT):
            for f in files:
                if f.endswith(".onnx") or f.endswith(".pt") or (f.startswith("mahix_nnue") and f.endswith(".bin")):
                    rel = os.path.relpath(os.path.join(root, f), PROJECT_ROOT).replace("\\", "/")
                    if rel not in models and not rel.startswith("."):
                        models.append(rel)
        return models

    def load_evaluator_async(self, on_complete: Optional[Callable[[], None]] = None):
        """Loads engine model in background to keep GUI snappy."""
        def loader():
            self._init_evaluator()
            if on_complete:
                on_complete()
            if self.on_evaluator_loaded_callback:
                self.on_evaluator_loaded_callback()

        t = threading.Thread(target=loader, daemon=True)
        t.start()

    def _init_evaluator(self):
        with self.evaluator_lock:
            if self.is_evaluator_loaded and self.search_engine is not None:
                return
            book, tb = self._get_resources()

            # 1. Pure NNUE Frontier Engine (MNN7/MNN6/MNN5 SCReLU + AVX2 SIMD)
            if self.evaluator_type in ("frontier_nnue", "pure_nnue", "frontier", "nnue", "nnue_v18", "nnue_v19", "nnue_v13", "nnue_v12", "nnue_v11", "nnue_v10"):
                if self.evaluator_type == "nnue_v11":
                    nnue_full = os.path.join(PROJECT_ROOT, "models", "mahix_nnue_v11.bin")
                elif self.evaluator_type == "nnue_v10":
                    nnue_full = os.path.join(PROJECT_ROOT, "models", "mahix_nnue_v10.bin")
                elif self.evaluator_type == "nnue_v12":
                    nnue_full = os.path.join(PROJECT_ROOT, "models", "mahix_nnue_v12_mnn4_gen4.bin")
                elif self.evaluator_type == "nnue_v13":
                    nnue_full = os.path.join(PROJECT_ROOT, "models", "mahix_nnue_v13_mnn5_step3.bin")
                elif self.evaluator_type == "nnue_v19":
                    nnue_full = os.path.join(PROJECT_ROOT, "models", "mahix_nnue_v19_mnn7_step3_candidate.bin")
                else:
                    nnue_full = os.path.join(PROJECT_ROOT, "models", "mahix_nnue_v18_mnn7_frozen_backbone.bin")
                    if self.model_path and self.model_path.endswith(".bin"):
                        cand_model = self.model_path if os.path.isabs(self.model_path) else os.path.join(PROJECT_ROOT, self.model_path)
                        if os.path.exists(cand_model):
                            try:
                                with open(cand_model, "rb") as mf:
                                    if mf.read(4) in (b"MNN1", b"MNN3", b"MNN4", b"MNN5", b"MNN6", b"MNN7"):
                                        nnue_full = cand_model
                            except Exception:
                                pass
                if not os.path.exists(nnue_full):
                    for cand_name in [
                        "mahix_nnue_v18_mnn7_frozen_backbone.bin",
                        "mahix_nnue_v19_mnn7_step3_candidate.bin",
                        "mahix_nnue_v17_mnn6_gen11_100pct_sf.bin",
                        "mahix_nnue_v16_mnn6_gen10_clean.bin",
                        "mahix_nnue_v15_mnn6_gen9_clean.bin",
                        "mahix_nnue_v14_mnn6_gen7.bin",
                        "mahix_nnue_v13_mnn5_step3.bin",
                        "mahix_nnue_v12_mnn4_gen4.bin",
                        "mahix_nnue_v11.bin",
                        "mahix_nnue_v10.bin",
                    ]:
                        cand = os.path.join(PROJECT_ROOT, "models", cand_name)
                        if os.path.exists(cand):
                            nnue_full = cand
                            break
                dll_full = os.path.join(PROJECT_ROOT, "native", "mahix_m18_core.dll")
                self.search_engine = NativeSearchEngine(
                    model_path="",
                    use_nnue=True,
                    nnue_path=nnue_full,
                    hash_size_mb=self.hash_size_mb,
                    book=book,
                    tablebase=tb,
                    search_policy="tactical_adaptive",
                    use_see=True,
                    dll_path=dll_full,
                )
                if hasattr(self.search_engine, "set_threads"):
                    self.search_engine.set_threads(self.threads)
                self.evaluator = self.search_engine
                self.is_evaluator_loaded = True
                return

            # 2. Dual-Head Policy-Guided Champion (Milestone 26)
            elif self.evaluator_type in ("champion_pv_v5", "pv_v5", "champion", "default"):
                model_full = os.path.join(PROJECT_ROOT, "models", "fixed_pv_v5.onnx")
                dll_full = os.path.join(PROJECT_ROOT, "native", "mahix_m18_core.dll")
                self.search_engine = PolicyGuidedSearchEngine(
                    model_path=model_full,
                    hash_size_mb=self.hash_size_mb,
                    book=book,
                    tablebase=tb,
                    search_policy="tactical_adaptive",
                    use_see=True,
                    dll_path=dll_full,
                )
                self.evaluator = self.search_engine
                self.is_evaluator_loaded = True
                return

            # 2. Native C++ Champions and Candidates
            elif self.evaluator_type in ("champion_ta_v4_t2", "ta_v4_t2"):
                model_full = os.path.join(PROJECT_ROOT, "models", "fixed_t2_v4.onnx")
                dll_full = os.path.join(PROJECT_ROOT, "native", "mahix_m18_core.dll")
                self.search_engine = NativeSearchEngine(
                    model_path=model_full,
                    hash_size_mb=self.hash_size_mb,
                    book=book,
                    tablebase=tb,
                    search_policy="tactical_adaptive",
                    use_see=True,
                    dll_path=dll_full,
                )
                self.evaluator = self.search_engine
                self.is_evaluator_loaded = True
                return

            elif self.evaluator_type in ("champion_egs_v4_t2", "egs_v4_t2"):
                model_full = os.path.join(PROJECT_ROOT, "models", "fixed_t2_v4.onnx")
                dll_full = os.path.join(PROJECT_ROOT, "native", "mahix_m18_core.dll")
                self.search_engine = NativeSearchEngine(
                    model_path=model_full,
                    hash_size_mb=self.hash_size_mb,
                    book=book,
                    tablebase=tb,
                    search_policy="egs",
                    use_see=True,
                    dll_path=dll_full,
                )
                self.evaluator = self.search_engine
                self.is_evaluator_loaded = True
                return

            elif self.evaluator_type in ("champion_ta_v4_t1", "ta_v4_t1"):
                model_full = os.path.join(PROJECT_ROOT, "models", "fixed_t1_v4.onnx")
                dll_full = os.path.join(PROJECT_ROOT, "native", "mahix_m18_core.dll")
                self.search_engine = NativeSearchEngine(
                    model_path=model_full,
                    hash_size_mb=self.hash_size_mb,
                    book=book,
                    tablebase=tb,
                    search_policy="tactical_adaptive",
                    use_see=True,
                    dll_path=dll_full,
                )
                self.evaluator = self.search_engine
                self.is_evaluator_loaded = True
                return

            elif self.evaluator_type == "custom_native":
                model_full = self.model_path if os.path.isabs(self.model_path) else os.path.join(PROJECT_ROOT, self.model_path)
                dll_full = os.path.join(PROJECT_ROOT, "native", "mahix_m18_core.dll")
                self.search_engine = NativeSearchEngine(
                    model_path=model_full,
                    hash_size_mb=self.hash_size_mb,
                    book=book,
                    tablebase=tb,
                    search_policy="tactical_adaptive",
                    use_see=True,
                    dll_path=dll_full,
                )
                self.evaluator = self.search_engine
                self.is_evaluator_loaded = True
                return

            elif self.evaluator_type in ("champion_m18_prealloc", "m18_prealloc"):
                model_full = os.path.join(PROJECT_ROOT, "models", "fixed_t1_v2.onnx")
                dll_full = os.path.join(PROJECT_ROOT, "native", "mahix_m18_core.dll")
                self.search_engine = NativeSearchEngine(
                    model_path=model_full,
                    hash_size_mb=self.hash_size_mb,
                    book=book,
                    tablebase=tb,
                    search_policy="tactical_adaptive",
                    use_see=True,
                    dll_path=dll_full,
                )
                self.evaluator = self.search_engine
                self.is_evaluator_loaded = True
                return

            elif self.evaluator_type in ("champion_m17_evalcache", "m17_evalcache"):
                model_full = os.path.join(PROJECT_ROOT, "models", "fixed_t1_v2.onnx")
                dll_full = os.path.join(PROJECT_ROOT, "native", "mahix_m18_core.dll")
                self.search_engine = NativeSearchEngine(
                    model_path=model_full,
                    hash_size_mb=self.hash_size_mb,
                    book=book,
                    tablebase=tb,
                    search_policy="tactical_adaptive",
                    use_see=True,
                    dll_path=dll_full,
                )
                self.evaluator = self.search_engine
                self.is_evaluator_loaded = True
                return

            elif self.evaluator_type in ("champion_ta_v2", "ta_v2"):
                model_full = os.path.join(PROJECT_ROOT, "models", "fixed_t1_v2.onnx")
                dll_full = os.path.join(PROJECT_ROOT, "native", "mahix_core.dll")
                self.search_engine = NativeSearchEngine(
                    model_path=model_full,
                    hash_size_mb=self.hash_size_mb,
                    book=book,
                    tablebase=tb,
                    search_policy="tactical_adaptive",
                    use_see=True,
                    dll_path=dll_full,
                )
                self.evaluator = self.search_engine
                self.is_evaluator_loaded = True
                return

            elif self.evaluator_type == "egs_v2":
                model_full = os.path.join(PROJECT_ROOT, "models", "fixed_t1_v2.onnx")
                dll_full = os.path.join(PROJECT_ROOT, "native", "mahix_core.dll")
                self.search_engine = NativeSearchEngine(
                    model_path=model_full,
                    hash_size_mb=self.hash_size_mb,
                    book=book,
                    tablebase=tb,
                    search_policy="egs",
                    use_see=False,
                    dll_path=dll_full,
                )
                self.evaluator = self.search_engine
                self.is_evaluator_loaded = True
                return

            elif self.evaluator_type == "d_baseline":
                model_full = os.path.join(PROJECT_ROOT, "models", "fixed_t1_v2.onnx")
                dll_full = os.path.join(PROJECT_ROOT, "native", "mahix_core.dll")
                self.search_engine = NativeSearchEngine(
                    model_path=model_full,
                    hash_size_mb=self.hash_size_mb,
                    book=book,
                    tablebase=tb,
                    search_policy="fixed_t1",
                    use_see=True,
                    dll_path=dll_full,
                )
                self.evaluator = self.search_engine
                self.is_evaluator_loaded = True
                return

            elif self.evaluator_type == "m14_synergy":
                model_full = os.path.join(PROJECT_ROOT, "models", "fixed_t1_v2.onnx")
                dll_full = os.path.join(PROJECT_ROOT, "native", "mahix_m18_core.dll")
                self.search_engine = NativeSearchEngine(
                    model_path=model_full,
                    hash_size_mb=self.hash_size_mb,
                    book=book,
                    tablebase=tb,
                    search_policy="tactical_adaptive",
                    use_see=True,
                    dll_path=dll_full,
                    ablation_config={
                        "check_ext": True,
                        "see_ordering": True,
                        "q_checks": True,
                        "lmr_guard": True,
                        "uncertainty": 0.040,
                    },
                )
                self.evaluator = self.search_engine
                self.is_evaluator_loaded = True
                return

            elif self.evaluator_type == "m15_ordering":
                model_full = os.path.join(PROJECT_ROOT, "models", "fixed_t1_v2.onnx")
                dll_full = os.path.join(PROJECT_ROOT, "native", "mahix_m18_core.dll")
                self.search_engine = NativeSearchEngine(
                    model_path=model_full,
                    hash_size_mb=self.hash_size_mb,
                    book=book,
                    tablebase=tb,
                    search_policy="tactical_adaptive",
                    use_see=True,
                    dll_path=dll_full,
                    ablation_config={
                        "counter_moves": True,
                        "see_stage_mode": 1,
                    },
                )
                self.evaluator = self.search_engine
                self.is_evaluator_loaded = True
                return

            elif self.evaluator_type in ("hce", "classical"):
                dll_full = os.path.join(PROJECT_ROOT, "native", "mahix_m18_core.dll")
                self.search_engine = NativeSearchEngine(
                    model_path="",
                    use_nnue=False,
                    hash_size_mb=self.hash_size_mb,
                    book=book,
                    tablebase=tb,
                    search_policy="hce",
                    use_see=True,
                    dll_path=dll_full,
                )
                self.evaluator = self.search_engine
                self.is_evaluator_loaded = True
                return

            # 2. Legacy Python Evaluators (Fallback)
            resolved_path = self.model_path
            if not os.path.isabs(resolved_path):
                resolved_path = os.path.join(PROJECT_ROOT, resolved_path)

            if not os.path.exists(resolved_path):
                alt = os.path.join(PROJECT_ROOT, os.path.basename(resolved_path))
                if os.path.exists(alt):
                    resolved_path = alt
                else:
                    for root, _, files in os.walk(PROJECT_ROOT):
                        if os.path.basename(resolved_path) in files:
                            resolved_path = os.path.join(root, os.path.basename(resolved_path))
                            break

            if self.evaluator_type == "baseline":
                base_model_path = os.path.join(
                    PROJECT_ROOT, "experiments", "E001_baseline_vs_adversarial", "model_b_adversarial.pt"
                )
                net = SmallValueNet()
                import torch
                net.load_state_dict(torch.load(base_model_path, map_location="cpu"))
                net.eval()
                self.evaluator = NeuralEvaluator(net)
            else:
                net = DLRNetwork(latent_dim=128, expansion_dim=256, default_steps=4)
                if resolved_path.endswith(".pt") and os.path.exists(resolved_path):
                    net.load_weights(resolved_path)
                net.eval()

                if self.evaluator_type == "dlr_t1":
                    self.evaluator = DLREvaluator(net, thought_steps=1)
                elif self.evaluator_type == "dlr_t4":
                    self.evaluator = DLREvaluator(net, thought_steps=4)
                elif self.evaluator_type == "tactical_adaptive":
                    self.evaluator = EfficientGroundedEvaluator(
                        net, enable_verifier=False, tactical_only_adaptive=True
                    )
                else:  # egs_full
                    self.evaluator = EfficientGroundedEvaluator(net, enable_verifier=True)

            self.search_engine = SearchEngine(evaluator=self.evaluator, tt=self.tt)
            self.is_evaluator_loaded = True

    def set_evaluator_config(self, evaluator_type: str, model_path: Optional[str] = None):
        """Switches evaluator type or model path and reloads evaluator."""
        self.stop_search()
        with self.evaluator_lock:
            self.is_evaluator_loaded = False
            self.search_engine = None
        self.evaluator_type = evaluator_type
        if model_path:
            self.model_path = model_path
            if (
                model_path.endswith(".onnx")
                and evaluator_type not in ("frontier_nnue", "pure_nnue", "frontier", "nnue", "nnue_v13", "nnue_v12", "nnue_v11", "nnue_v10", "hce", "classical")
                and not evaluator_type.startswith("champion_")
            ):
                self.evaluator_type = "custom_native"
        self.load_evaluator_async()

    def new_game(self, fen: Optional[str] = None):
        """Starts a fresh game from starting position or custom FEN."""
        self.stop_search()
        self.tt.clear()
        if self.search_engine and hasattr(self.search_engine, "clear"):
            try:
                self.search_engine.clear()
            except Exception:
                pass
        if fen:
            self.board = chess.Board(fen)
            self.root_fen = fen
        else:
            self.board = chess.Board()
            self.root_fen = chess.STARTING_FEN
        self.history.clear()
        self.view_ply = None
        self.last_telemetry = {
            "depth": 0,
            "score": 0,
            "eval_white": 0.0,
            "nodes": 0,
            "nps": 0,
            "time_ms": 0,
            "pv": [],
            "pv_san": "",
            "is_mate": False,
            "mate_moves": 0,
            "best_move": None,
            "best_move_uci": "",
            "continuation_uci": "",
        }
        if self.game_mode == "analysis":
            if self.is_analyzing:
                self.start_analysis()
        else:
            self._check_engine_turn()

    def set_fen(self, fen: str) -> bool:
        """Sets a custom FEN position."""
        try:
            b = chess.Board(fen)
            self.stop_search()
            if self.search_engine and hasattr(self.search_engine, "clear"):
                try:
                    self.search_engine.clear()
                except Exception:
                    pass
            self.board = b
            self.root_fen = fen
            self.history.clear()
            self.view_ply = None
            if self.game_mode == "analysis":
                if self.is_analyzing:
                    self.start_analysis()
            else:
                self._check_engine_turn()
            return True
        except Exception:
            return False

    # ----------------- Move History Navigation -----------------

    def get_view_board(self) -> chess.Board:
        """Returns the board representing the currently viewed historical ply or live board."""
        if self.view_ply is None or self.view_ply >= len(self.history):
            return self.board
        b = chess.Board(self.root_fen)
        for i in range(self.view_ply):
            b.push(self.history[i].move)
        return b

    def get_view_last_move(self) -> Optional[chess.Move]:
        """Returns the last move leading to the current view_ply."""
        if self.view_ply is None or self.view_ply >= len(self.history):
            return self.history[-1].move if self.history else None
        if self.view_ply > 0 and self.view_ply <= len(self.history):
            return self.history[self.view_ply - 1].move
        return None

    def goto_start(self) -> chess.Board:
        """Navigates to the initial game position."""
        self.view_ply = 0
        self._on_view_changed()
        return self.get_view_board()

    def step_backward(self) -> chess.Board:
        """Steps back one ply in history."""
        cur = len(self.history) if self.view_ply is None else self.view_ply
        self.view_ply = max(0, cur - 1)
        self._on_view_changed()
        return self.get_view_board()

    def step_forward(self) -> chess.Board:
        """Steps forward one ply in history."""
        cur = len(self.history) if self.view_ply is None else self.view_ply
        new_ply = min(len(self.history), cur + 1)
        self.view_ply = None if new_ply >= len(self.history) else new_ply
        self._on_view_changed()
        return self.get_view_board()

    def goto_end(self) -> chess.Board:
        """Navigates to the latest active board position."""
        self.view_ply = None
        self._on_view_changed()
        return self.get_view_board()

    def goto_ply(self, ply: int) -> chess.Board:
        """Jumps directly to a specific move index in history."""
        if ply >= len(self.history):
            self.view_ply = None
        else:
            self.view_ply = max(0, ply)
        self._on_view_changed()
        return self.get_view_board()

    def _on_view_changed(self):
        """Called when the user browses through past positions."""
        if self.game_mode == "analysis" and self.is_analyzing:
            self.start_analysis()

    # ----------------- Game Control & Movement -----------------

    def is_engine_turn(self) -> bool:
        """Checks if the engine should move based on current game mode and board turn."""
        if self.board.is_game_over():
            return False
        if self.game_mode == "analysis":
            return False
        elif self.game_mode == "human_vs_engine":
            return self.board.turn != self.human_color
        elif self.game_mode == "engine_vs_human":
            return self.board.turn == self.human_color
        elif self.game_mode == "engine_vs_engine":
            return True
        elif self.game_mode == "human_vs_human":
            return False
        return False

    def make_human_move(self, move: chess.Move) -> bool:
        """Executes a move played on the board."""
        if self.is_searching and self.is_engine_turn():
            return False

        self.stop_search()

        target_board = self.get_view_board() if (self.view_ply is not None and self.view_ply < len(self.history)) else self.board
        if move not in target_board.legal_moves:
            return False

        # If user was viewing past moves in history, branch from that position
        if self.view_ply is not None and self.view_ply < len(self.history):
            self.board = target_board
            self.history = self.history[:self.view_ply]
            self.view_ply = None

        fen_before = self.board.fen()
        san = self.board.san(move)
        self.board.push(move)
        self.history.append(MoveRecord(move, san, fen_before))

        # Clear stale suggestion arrows from before the move
        self.last_telemetry["best_move"] = None
        self.last_telemetry["best_move_uci"] = ""
        self.last_telemetry["continuation_uci"] = ""
        self.last_telemetry["pv"] = []
        self.last_telemetry["pv_san"] = ""

        if self.on_move_callback:
            self.on_move_callback(move, san)

        if self.game_mode == "analysis":
            if self.is_analyzing:
                self.start_analysis()
        else:
            self._check_engine_turn()
        return True

    def apply_best_move(self) -> Optional[chess.Move]:
        """Applies the current engine suggested move onto the board."""
        best = self.last_telemetry.get("best_move")
        if not best and self.last_telemetry.get("best_move_uci"):
            try:
                best = chess.Move.from_uci(self.last_telemetry["best_move_uci"])
            except Exception:
                best = None
        if not best and self.last_telemetry.get("pv"):
            pv = self.last_telemetry["pv"]
            if pv:
                try:
                    best = chess.Move.from_uci(pv[0]) if isinstance(pv[0], str) else pv[0]
                except Exception:
                    best = None

        board = self.get_view_board()
        if best is not None and best in board.legal_moves:
            self.make_human_move(best)
            return best
        return None

    def update_static_evaluation(self):
        """Computes quick static evaluation for immediate UI response if idle."""
        if not self.is_evaluator_loaded or self.evaluator is None or self.is_searching:
            return
        try:
            target_board = self.get_view_board()
            score = self.evaluator.evaluate(target_board)
            eval_white = (score if target_board.turn == chess.WHITE else -score) / 100.0
            self.last_telemetry["eval_white"] = round(eval_white, 2)
            if self.on_telemetry_callback:
                self.on_telemetry_callback(self.last_telemetry)
        except Exception:
            pass

    def undo_move(self) -> bool:
        """
        Takes back the last move(s).
        If playing against the engine, takes back 2 plies (both engine and human move).
        If in analysis mode or human vs human, takes back 1 ply.
        """
        self.stop_search()
        self.view_ply = None
        if not self.history:
            return False

        plies_to_undo = 1
        if self.game_mode in ("human_vs_engine", "engine_vs_human"):
            is_human_turn = not self.is_engine_turn()
            if is_human_turn and len(self.history) >= 2:
                plies_to_undo = 2

        for _ in range(plies_to_undo):
            if self.history:
                self.board.pop()
                self.history.pop()

        if self.game_mode == "analysis" and self.is_analyzing:
            self.start_analysis()
        else:
            self.update_static_evaluation()
        return True

    def stop_search(self):
        """Immediately halts active engine search."""
        self.search_gen += 1
        if self.search_engine and hasattr(self.search_engine, "stop"):
            try:
                self.search_engine.stop()
            except Exception:
                pass
        if self.search_thread and self.search_thread.is_alive() and threading.current_thread() is not self.search_thread:
            for _ in range(10):
                if not self.search_thread.is_alive():
                    break
                if self.search_engine and hasattr(self.search_engine, "stop"):
                    try:
                        self.search_engine.stop()
                    except Exception:
                        pass
                try:
                    self.search_thread.join(timeout=0.03)
                except Exception:
                    break
        self.is_searching = False

    def trigger_engine_move(self):
        """Forces the engine to move now in play modes."""
        if not self.board.is_game_over() and not self.is_searching:
            self._start_search()

    def _check_engine_turn(self):
        if self.is_engine_turn() and not self.is_searching:
            self._start_search()

    # ----------------- Analysis & Search Execution -----------------

    def start_analysis(self, target_board: Optional[chess.Board] = None):
        """Starts continuous deep engine analysis on the specified or view board."""
        self.stop_search()

        if not self.is_evaluator_loaded or self.search_engine is None:
            self._init_evaluator()

        board_to_search = (target_board or self.get_view_board()).copy()
        if board_to_search.is_game_over():
            is_mate = board_to_search.is_checkmate()
            eval_w = 0.0
            if is_mate:
                eval_w = -100.0 if board_to_search.turn == chess.WHITE else 100.0
            self.last_telemetry.update({
                "depth": 0,
                "score": 0,
                "eval_white": eval_w,
                "nodes": 0,
                "nps": 0,
                "time_ms": 0,
                "pv": [],
                "pv_san": "Game Over",
                "is_mate": is_mate,
                "mate_moves": -1 if is_mate and board_to_search.turn == chess.WHITE else (1 if is_mate else 0),
                "best_move": None,
                "best_move_uci": "",
            })
            if self.on_telemetry_callback:
                self.on_telemetry_callback(self.last_telemetry)
            if self.on_status_callback:
                self.on_status_callback(self.get_game_status_text())
            return

        root_turn = board_to_search.turn
        my_gen = self.search_gen

        def worker():
            with self.search_lock:
                if self.search_gen != my_gen:
                    return
                self.is_searching = True
                if self.on_status_callback:
                    self.on_status_callback("Analyzing with Mahix...")

                def info_cb(**kwargs):
                    if self.search_gen == my_gen:
                        self._process_search_info(root_turn=root_turn, **kwargs)

                try:
                    search_kwargs = {
                        "max_depth": self.analysis_depth,
                        "time_limit": self.analysis_time_limit,
                        "info_callback": info_cb,
                    }
                    if isinstance(self.search_engine, NativeSearchEngine):
                        search_kwargs["skip_book"] = True
                    res = self.search_engine.search(
                        board_to_search,
                        **search_kwargs,
                    )
                    # Final verification update
                    if self.search_gen == my_gen and res and res.best_move:
                        self._process_search_info(
                            root_turn=root_turn,
                            depth=res.depth,
                            score=res.score,
                            nodes=res.nodes,
                            nps=int(res.nodes / max(0.001, res.time_taken)),
                            time_ms=int(res.time_taken * 1000),
                            pv=res.pv,
                        )
                except Exception:
                    pass
                finally:
                    if self.search_gen == my_gen:
                        self.is_searching = False
                        if self.on_status_callback:
                            self.on_status_callback("Analysis Complete")

        self.search_thread = threading.Thread(target=worker, daemon=True)
        self.search_thread.start()

    def _process_search_info(self, root_turn: chess.Color, **kwargs):
        """Translates search info into thread-safe GUI telemetry dict with White-perspective eval."""
        depth = kwargs.get("depth", 0)
        score = kwargs.get("score", 0)
        nodes = kwargs.get("nodes", 0)
        nps = kwargs.get("nps", 0)
        time_ms = kwargs.get("time_ms", 0)
        pv = kwargs.get("pv", [])

        is_mate = abs(score) >= 29000
        mate_moves = 0
        if is_mate:
            mate_plies = 30000 - abs(score)
            mate_moves = (mate_plies + 1) // 2
            if score < 0:
                mate_moves = -mate_moves

        # Negamax score perspective: score is strictly relative to root_turn!
        turn_multiplier = 1 if root_turn == chess.WHITE else -1
        eval_white = (score * turn_multiplier) / 100.0

        best_move = pv[0] if pv else None

        # Construct SAN PV string
        pv_san_list = []
        sim_board = self.get_view_board().copy()
        for mv in pv[:8]:
            if mv in sim_board.legal_moves:
                pv_san_list.append(sim_board.san(mv))
                sim_board.push(mv)
            else:
                break
        pv_san_str = " ".join(pv_san_list)

        continuation_uci = ""
        if len(pv) >= 2:
            try:
                continuation_uci = pv[1].uci() if hasattr(pv[1], "uci") else str(pv[1])
            except Exception:
                pass

        self.last_telemetry = {
            "depth": depth,
            "score": score,
            "eval_white": round(eval_white, 2),
            "nodes": nodes,
            "nps": nps,
            "time_ms": time_ms,
            "pv": [m.uci() if hasattr(m, "uci") else str(m) for m in pv],
            "pv_san": pv_san_str,
            "is_mate": is_mate,
            "mate_moves": mate_moves,
            "best_move": best_move,
            "best_move_uci": best_move.uci() if best_move and hasattr(best_move, "uci") else (str(best_move) if best_move else ""),
            "continuation_uci": "",
        }

        if self.on_telemetry_callback:
            self.on_telemetry_callback(self.last_telemetry)

    def _start_search(self):
        """Executes engine search for competitive play."""
        self.stop_search()
        if not self.is_evaluator_loaded or self.search_engine is None:
            self._init_evaluator()

        if self.board.is_game_over():
            return

        search_board = self.board.copy()
        root_turn = search_board.turn
        my_gen = self.search_gen

        def worker():
            with self.search_lock:
                if self.search_gen != my_gen:
                    return
                self.is_searching = True
                if self.on_status_callback:
                    self.on_status_callback("Engine is thinking...")

                def info_cb(**kwargs):
                    if self.search_gen == my_gen:
                        self._process_search_info(root_turn=root_turn, **kwargs)

                try:
                    res = self.search_engine.search(
                        search_board,
                        max_depth=self.max_depth,
                        time_limit=self.time_limit,
                        info_callback=info_cb,
                    )
                except Exception:
                    res = None
                finally:
                    if self.search_gen == my_gen:
                        self.is_searching = False

                if res is None or self.search_gen != my_gen:
                    return

                best = res.best_move
                if best is None or best not in self.board.legal_moves:
                    legals = list(self.board.legal_moves)
                    best = legals[0] if legals else None

                if best and not self.board.is_game_over():
                    fen_before = self.board.fen()
                    san = self.board.san(best)
                    self.board.push(best)
                    self.history.append(MoveRecord(best, san, fen_before, res.score))

                    if self.on_move_callback:
                        self.on_move_callback(best, san)

                    # Populate human's suggested reply from PV[1] without spawning a new blocking search thread
                    populated_next = False
                    if res.pv and len(res.pv) >= 2:
                        next_pv = [m for m in res.pv[1:] if isinstance(m, chess.Move)]
                        if next_pv and next_pv[0] in self.board.legal_moves:
                            self._process_search_info(
                                root_turn=self.board.turn,
                                depth=max(1, res.depth - 1),
                                score=-res.score,
                                nodes=res.nodes,
                                nps=int(res.nodes / max(0.001, res.time_taken)),
                                time_ms=int(res.time_taken * 1000),
                                pv=next_pv,
                            )
                            populated_next = True
                    if not populated_next:
                        self.last_telemetry["best_move"] = None
                        self.last_telemetry["best_move_uci"] = ""
                        self.last_telemetry["continuation_uci"] = ""
                        self.last_telemetry["pv"] = []
                        self.last_telemetry["pv_san"] = ""

                    if self.on_status_callback:
                        self.on_status_callback("Ready")

                    if self.game_mode == "engine_vs_engine" and not self.board.is_game_over():
                        time.sleep(0.3)
                        self._check_engine_turn()

        self.search_thread = threading.Thread(target=worker, daemon=True)
        self.search_thread.start()

    def get_game_status_text(self) -> str:
        """Returns human-readable game outcome or turn status."""
        if self.board.is_checkmate():
            winner = "Black" if self.board.turn == chess.WHITE else "White"
            return f"Checkmate! {winner} wins!"
        elif self.board.is_stalemate():
            return "Draw by Stalemate (1/2-1/2)"
        elif self.board.is_insufficient_material():
            return "Draw by Insufficient Material (1/2-1/2)"
        elif self.board.can_claim_threefold_repetition():
            return "Draw by Threefold Repetition (1/2-1/2)"
        elif self.board.can_claim_fifty_moves():
            return "Draw by 50-Move Rule (1/2-1/2)"
        elif self.board.is_check():
            turn_name = "White" if self.board.turn == chess.WHITE else "Black"
            return f"Check! {turn_name} to move"
        else:
            turn_name = "White" if self.board.turn == chess.WHITE else "Black"
            return f"{turn_name} to move"

    def export_pgn(self) -> str:
        """Generates PGN text for the current game."""
        game = chess.pgn.Game()
        game.headers["Event"] = "EvilTwin / Mahix Match"
        game.headers["Site"] = "Local GUI"
        game.headers["Date"] = time.strftime("%Y.%m.%d")
        game.headers["Round"] = "1"
        game.headers["White"] = "Human" if self.human_color == chess.WHITE else f"Mahix ({self.evaluator_type})"
        game.headers["Black"] = f"Mahix ({self.evaluator_type})" if self.human_color == chess.WHITE else "Human"

        if self.board.is_checkmate():
            game.headers["Result"] = "1-0" if self.board.turn == chess.BLACK else "0-1"
        elif self.board.is_game_over():
            game.headers["Result"] = "1/2-1/2"
        else:
            game.headers["Result"] = "*"

        node = game
        for rec in self.history:
            node = node.add_variation(rec.move)

        return str(game)
