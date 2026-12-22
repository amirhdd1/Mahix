# Copyright (C) 2026 Amirhossein Haddadi
# SPDX-License-Identifier: GPL-3.0-only
"""
engine/search/native_search.py — Native C++ Search Engine Bridge for EvilTwin (Mahix).
Integrates the compiled C++ search core via ctypes into Python, preserving the exact
API contract of engine.search.alpha_beta.SearchEngine.
"""

import os
import sys
import time
import ctypes
from typing import Optional, List, Any
import chess

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from engine.search.alpha_beta import SearchResult

# Ensure ONNX Runtime library directory is discoverable by Windows DLL loader
try:
    import onnxruntime
    ort_dir = os.path.join(os.path.dirname(onnxruntime.__file__), "capi")
    if os.path.exists(ort_dir):
        if hasattr(os, "add_dll_directory"):
            try:
                os.add_dll_directory(ort_dir)
            except Exception:
                pass
        os.environ["PATH"] = ort_dir + os.pathsep + os.environ.get("PATH", "")
except Exception:
    pass

_LIB_EXT = ".dll" if sys.platform == "win32" else ".so"
DLL_PATH = None
for cand in [f"mahix_m18_core{_LIB_EXT}", f"mahix_core{_LIB_EXT}"]:
    cand_path = os.path.join(PROJECT_ROOT, "native", cand)
    if os.path.exists(cand_path):
        DLL_PATH = cand_path
        break

if DLL_PATH is None:
    DLL_PATH = os.path.join(PROJECT_ROOT, "native", f"mahix_m18_core{_LIB_EXT}")

_dll = None
if os.path.exists(DLL_PATH):
    try:
        _dll = ctypes.CDLL(DLL_PATH)
    except Exception:
        _dll = None

# Function signatures
if _dll is not None:
    _dll.mahix_create_engine.argtypes = [ctypes.c_char_p, ctypes.c_int]
    _dll.mahix_create_engine.restype = ctypes.c_void_p

    _dll.mahix_destroy_engine.argtypes = [ctypes.c_void_p]
    _dll.mahix_destroy_engine.restype = None

    _dll.mahix_search.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    _dll.mahix_search.restype = ctypes.c_int

    if hasattr(_dll, "mahix_search_with_moves"):
        _dll.mahix_search_with_moves.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_uint64,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_uint64),
        ]
        _dll.mahix_search_with_moves.restype = ctypes.c_int

    if hasattr(_dll, "mahix_is_repetition"):
        _dll.mahix_is_repetition.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
        _dll.mahix_is_repetition.restype = ctypes.c_int

    _dll.mahix_request_stop.argtypes = [ctypes.c_void_p]
    _dll.mahix_request_stop.restype = None

    _dll.mahix_set_search_policy.argtypes = [ctypes.c_void_p, ctypes.c_int]
    _dll.mahix_set_search_policy.restype = None

    _dll.mahix_get_search_policy.argtypes = [ctypes.c_void_p]
    _dll.mahix_get_search_policy.restype = ctypes.c_int

    _dll.mahix_set_use_see.argtypes = [ctypes.c_void_p, ctypes.c_int]
    _dll.mahix_set_use_see.restype = None

    _dll.mahix_get_use_see.argtypes = [ctypes.c_void_p]
    _dll.mahix_get_use_see.restype = ctypes.c_int

    _dll.mahix_evaluate_fen.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    _dll.mahix_evaluate_fen.restype = ctypes.c_int

    _dll.mahix_evaluate_raw_fen.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    _dll.mahix_evaluate_raw_fen.restype = ctypes.c_float

    if hasattr(_dll, "mahix_set_root_scores"):
        _dll.mahix_set_root_scores.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
        _dll.mahix_set_root_scores.restype = None


class NativeSearchEngine:
    """
    Drop-in replacement for SearchEngine running the entire tree search,
    move generation, quiescence, and NNUE/ONNX inference in native C++20.
    Supports selectable search policies:
    - 'fixed_t1' (0): Standard Variant D champion behavior
    - 'egs' (1): Efficient Grounded Search with native tactical verification
    - 'tactical_adaptive' (2): Uncertainty routing + native adaptive verification
    """
    POLICY_MAP = {
        "fixed_t1": 0,
        "egs": 1,
        "tactical_adaptive": 2,
        "hybrid": 3,
        "hce": 4,
    }

    def __init__(
        self,
        model_path: Optional[str] = None,
        hash_size_mb: int = 64,
        book: Optional[Any] = None,
        tablebase: Optional[Any] = None,
        search_policy: str = "tactical_adaptive",
        use_see: bool = True,
        use_nnue: bool = True,
        nnue_path: Optional[str] = None,
        dll_path: Optional[str] = None,
        ablation_config: Optional[dict] = None,
    ):
        self.model_path = model_path if model_path is not None else ""
        self.use_nnue = use_nnue
        if nnue_path is not None:
            self.nnue_path = nnue_path
        else:
            self.nnue_path = os.path.join(PROJECT_ROOT, "models", "mahix_nnue_scratch_gen12_mnn10_k768.bin")
            for cand_name in [
                "mahix_nnue_scratch_gen12_mnn10_k768.bin",
                "mahix_nnue_scratch_gen11_mnn11_k512.bin",
                "mahix_nnue_scratch_gen11_mnn7.bin",
                "mahix_nnue_scratch_gen10.bin",
                "mahix_nnue_scratch_gen9.bin",
                "mahix_nnue_scratch_gen8.bin",
                "mahix_nnue_scratch_gen7.bin",
                "mahix_nnue_scratch_gen6.bin",
                "mahix_nnue_scratch_gen5.bin",
                "mahix_nnue_scratch_gen4.bin",
                "mahix_nnue_scratch_gen3.bin",
                "mahix_nnue_scratch_gen2.bin",
                "mahix_nnue_scratch_gen1.bin",
                "mahix_nnue_v18_mnn7_frozen_backbone.bin",
                "mahix_nnue_v19_mnn7_step3_candidate.bin",
                "mahix_nnue_v17_mnn6_gen11_100pct_sf.bin",
                "mahix_nnue_v16_mnn6_gen10_clean.bin",
            ]:
                cand = os.path.join(PROJECT_ROOT, "models", cand_name)
                if os.path.exists(cand):
                    try:
                        with open(cand, "rb") as mf:
                            if mf.read(4) in (b"MNN1", b"MNN3", b"MNN4", b"MNN5", b"MNN6", b"MNN7", b"MNN8", b"MNN9", b"MN10", b"MN11"):
                                self.nnue_path = cand
                                break
                    except Exception:
                        pass
        self.hash_size_mb = hash_size_mb
        
        # Automatic book initialization
        if book is not False:
            if book is not None:
                self.book = book
            else:
                try:
                    from engine.book.opening_book import OpeningBookManager
                    self.book = OpeningBookManager()
                except Exception:
                    self.book = None
        else:
            self.book = None

        # Automatic tablebase initialization
        if tablebase is not False:
            if tablebase is not None:
                self.tablebase = tablebase
            else:
                try:
                    from engine.endgame.tablebase import TablebaseManager
                    self.tablebase = TablebaseManager()
                except Exception:
                    self.tablebase = None
        else:
            self.tablebase = None

        self.search_policy = search_policy.lower()
        self.use_see = use_see

        target_dll_path = dll_path if (dll_path and os.path.exists(dll_path)) else None
        if target_dll_path is None:
            for cand in [f"mahix_m18_core{_LIB_EXT}", f"mahix_core{_LIB_EXT}"]:
                p = os.path.join(PROJECT_ROOT, "native", cand)
                if os.path.exists(p):
                    target_dll_path = p
                    break

        if target_dll_path is not None and os.path.exists(target_dll_path):
            if _dll is not None and os.path.abspath(target_dll_path) == os.path.abspath(DLL_PATH):
                self._engine_dll = _dll
            else:
                self._engine_dll = ctypes.CDLL(target_dll_path)
            self._engine_dll.mahix_create_engine.argtypes = [ctypes.c_char_p, ctypes.c_int]
            self._engine_dll.mahix_create_engine.restype = ctypes.c_void_p
            self._engine_dll.mahix_destroy_engine.argtypes = [ctypes.c_void_p]
            self._engine_dll.mahix_destroy_engine.restype = None
            self._engine_dll.mahix_search.argtypes = [
                ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_uint64,
                ctypes.c_int, ctypes.c_char_p, ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_uint64)
            ]
            self._engine_dll.mahix_search.restype = ctypes.c_int
            if hasattr(self._engine_dll, "mahix_search_with_moves"):
                self._engine_dll.mahix_search_with_moves.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_char_p,
                    ctypes.c_char_p,
                    ctypes.c_int,
                    ctypes.c_uint64,
                    ctypes.c_int,
                    ctypes.c_char_p,
                    ctypes.POINTER(ctypes.c_int),
                    ctypes.POINTER(ctypes.c_int),
                    ctypes.POINTER(ctypes.c_uint64),
                ]
                self._engine_dll.mahix_search_with_moves.restype = ctypes.c_int
            self._engine_dll.mahix_request_stop.argtypes = [ctypes.c_void_p]
            self._engine_dll.mahix_request_stop.restype = None
            self._engine_dll.mahix_set_search_policy.argtypes = [ctypes.c_void_p, ctypes.c_int]
            self._engine_dll.mahix_set_search_policy.restype = None
            self._engine_dll.mahix_get_search_policy.argtypes = [ctypes.c_void_p]
            self._engine_dll.mahix_get_search_policy.restype = ctypes.c_int
            self._engine_dll.mahix_set_use_see.argtypes = [ctypes.c_void_p, ctypes.c_int]
            self._engine_dll.mahix_set_use_see.restype = None
            self._engine_dll.mahix_get_use_see.argtypes = [ctypes.c_void_p]
            self._engine_dll.mahix_get_use_see.restype = ctypes.c_int
            self._engine_dll.mahix_evaluate_fen.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
            self._engine_dll.mahix_evaluate_fen.restype = ctypes.c_int
            self._engine_dll.mahix_evaluate_raw_fen.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
            self._engine_dll.mahix_evaluate_raw_fen.restype = ctypes.c_float
            if hasattr(self._engine_dll, "mahix_set_root_scores"):
                self._engine_dll.mahix_set_root_scores.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
                self._engine_dll.mahix_set_root_scores.restype = None
        elif _dll is not None:
            self._engine_dll = _dll
        else:
            raise FileNotFoundError(f"Native core library not found in: {os.path.join(PROJECT_ROOT, 'native')}")

        # Instantiate native core instance
        self._handle = self._engine_dll.mahix_create_engine(self.model_path.encode(), self.hash_size_mb)
        if not self._handle:
            raise RuntimeError("Failed to initialize native C++ engine core.")

        policy_code = self.POLICY_MAP.get(self.search_policy, 0)
        self._engine_dll.mahix_set_search_policy(self._handle, policy_code)
        self._engine_dll.mahix_set_use_see(self._handle, 1 if use_see else 0)

        # Native NNUE Setup
        if hasattr(self._engine_dll, "mahix_load_nnue"):
            self._engine_dll.mahix_load_nnue.argtypes = [ctypes.c_char_p]
            self._engine_dll.mahix_load_nnue.restype = ctypes.c_int
            self._engine_dll.mahix_evaluate_nnue.argtypes = [ctypes.c_char_p]
            self._engine_dll.mahix_evaluate_nnue.restype = ctypes.c_int
            self._engine_dll.mahix_set_use_nnue.argtypes = [ctypes.c_void_p, ctypes.c_int]
            self._engine_dll.mahix_set_use_nnue.restype = None
            self._engine_dll.mahix_get_use_nnue.argtypes = [ctypes.c_void_p]
            self._engine_dll.mahix_get_use_nnue.restype = ctypes.c_int

            if self.use_nnue and os.path.exists(self.nnue_path):
                self._engine_dll.mahix_load_nnue(self.nnue_path.encode("utf-8"))
                self._engine_dll.mahix_set_use_nnue(self._handle, 1)
            else:
                self._engine_dll.mahix_set_use_nnue(self._handle, 0)

        if ablation_config and hasattr(self._engine_dll, "mahix_configure_ablation"):
            self._engine_dll.mahix_configure_ablation.argtypes = [
                ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float
            ]
            self._engine_dll.mahix_configure_ablation.restype = None
            self._engine_dll.mahix_configure_ablation(
                self._handle,
                1 if ablation_config.get("check_ext", False) else 0,
                1 if ablation_config.get("see_ordering", False) else 0,
                1 if ablation_config.get("q_checks", False) else 0,
                1 if ablation_config.get("lmr_guard", False) else 0,
                float(ablation_config.get("uncertainty", 0.040))
            )
        elif ablation_config and hasattr(self._engine_dll, "mahix_configure_m15"):
            self._engine_dll.mahix_configure_m15.argtypes = [
                ctypes.c_void_p, ctypes.c_int, ctypes.c_int
            ]
            self._engine_dll.mahix_configure_m15.restype = None
            self._engine_dll.mahix_configure_m15(
                self._handle,
                1 if ablation_config.get("counter_moves", True) else 0,
                int(ablation_config.get("see_stage_mode", 1))
            )

        if hasattr(self._engine_dll, "mahix_load_root_model"):
            self._engine_dll.mahix_load_root_model.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
            self._engine_dll.mahix_load_root_model.restype = ctypes.c_int
            self._engine_dll.mahix_set_root_ordering.argtypes = [ctypes.c_void_p, ctypes.c_int]
            self._engine_dll.mahix_set_root_ordering.restype = None

            if ablation_config and ablation_config.get("root_ordering", False):
                self._engine_dll.mahix_set_root_ordering(self._handle, 1)

            root_model = ablation_config.get("root_model_path") if ablation_config else None
            if root_model:
                if not os.path.isabs(root_model):
                    root_model = os.path.join(PROJECT_ROOT, root_model)
                if os.path.exists(root_model):
                    self._engine_dll.mahix_load_root_model(self._handle, root_model.encode())

        if hasattr(self._engine_dll, "mahix_set_root_scores"):
            self._engine_dll.mahix_set_root_scores.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
            self._engine_dll.mahix_set_root_scores.restype = None

        if hasattr(self._engine_dll, "mahix_clear_engine"):
            self._engine_dll.mahix_clear_engine.argtypes = [ctypes.c_void_p]
            self._engine_dll.mahix_clear_engine.restype = None

        if hasattr(self._engine_dll, "mahix_set_threads"):
            self._engine_dll.mahix_set_threads.argtypes = [ctypes.c_void_p, ctypes.c_int]
            self._engine_dll.mahix_set_threads.restype = None

        if hasattr(self._engine_dll, "mahix_get_last_pv"):
            self._engine_dll.mahix_get_last_pv.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
            self._engine_dll.mahix_get_last_pv.restype = None

    def clear(self):
        if hasattr(self._engine_dll, "mahix_clear_engine") and self._handle:
            self._engine_dll.mahix_clear_engine(self._handle)

    def set_threads(self, threads: int):
        if hasattr(self._engine_dll, "mahix_set_threads") and self._handle:
            self._engine_dll.mahix_set_threads(self._handle, int(threads))

    def set_root_scores(self, scores_flat: List[int]):
        if hasattr(self._engine_dll, "mahix_set_root_scores") and self._handle:
            arr_type = ctypes.c_int * len(scores_flat)
            c_arr = arr_type(*scores_flat)
            self._engine_dll.mahix_set_root_scores(self._handle, c_arr)

    def set_use_see(self, enable: bool):
        self.use_see = enable
        if self._handle:
            self._engine_dll.mahix_set_use_see(self._handle, 1 if enable else 0)

    def get_use_see(self) -> bool:
        if self._handle:
            return bool(self._engine_dll.mahix_get_use_see(self._handle))
        return self.use_see

    def __del__(self):
        if hasattr(self, "_handle") and self._handle:
            self._engine_dll.mahix_destroy_engine(self._handle)
            self._handle = None

    def stop(self):
        self.stop_search = True
        if self._handle:
            self._engine_dll.mahix_request_stop(self._handle)

    def evaluate(self, board: chess.Board) -> int:
        if self._handle:
            fen = board.fen().encode()
            if self.use_nnue and hasattr(self._engine_dll, "mahix_evaluate_nnue") and (not self.model_path or self.search_policy in ("frontier", "frontier_nnue")):
                return int(self._engine_dll.mahix_evaluate_nnue(fen))
            return int(self._engine_dll.mahix_evaluate_fen(self._handle, fen))
        return 0

    def search(
        self,
        board: chess.Board,
        max_depth: int = 32,
        max_nodes: Optional[int] = None,
        time_limit: Optional[float] = None,
        info_callback = None,
        skip_book: bool = False,
    ) -> SearchResult:
        start_time = time.perf_counter()
        legal_moves = list(board.legal_moves)
        if not legal_moves:
            return SearchResult(None, 0, 0, 0, [], 0.0)

        # 1. Opening book lookup at root (Opening phase moves 1-12)
        if not skip_book and self.book is not None and board.fullmove_number <= 12:
            book_move = self.book.get_book_move(board)
            if book_move is not None and book_move in legal_moves:
                book_score = self.evaluate(board)
                if info_callback:
                    info_callback(
                        depth=1,
                        score=book_score,
                        nodes=1,
                        nps=1000,
                        time_ms=1,
                        pv=[book_move],
                    )
                return SearchResult(
                    best_move=book_move,
                    score=book_score,
                    depth=1,
                    nodes=1,
                    pv=[book_move],
                    time_taken=time.perf_counter() - start_time,
                )

        # 2. Syzygy tablebase root move lookup
        if self.tablebase is not None and len(board.piece_map()) <= 5:
            tb_budget = min(0.035, max(0.005, time_limit * 0.15)) if time_limit is not None else None
            tb_res = self.tablebase.select_root_move(board, max_time_s=tb_budget)
            if tb_res is not None:
                tb_move, tb_wdl, tb_dtz = tb_res
                if tb_move in legal_moves:
                    tb_score = 20000 if tb_wdl > 0 else (-20000 if tb_wdl < 0 else 0)
                    if info_callback:
                        info_callback(depth=64, score=tb_score, nodes=len(legal_moves), nps=10000, time_ms=1, pv=[tb_move])
                    return SearchResult(
                        tb_move, tb_score, 64, len(legal_moves), [tb_move], time.perf_counter() - start_time
                    )

        # 3. Native search execution
        fen = board.fen().encode()
        if time_limit is not None:
            # Pass nearly the full budget to C++ (leaving 4ms for ctypes return; C++ enforces hard_limit_ms)
            ceiling_limit = max(time_limit * 0.97, time_limit - 0.004)
            elapsed_so_far = time.perf_counter() - start_time
            remaining_s = max(0.010, ceiling_limit - elapsed_so_far)
            time_ms = int(remaining_s * 1000)
        else:
            time_ms = 0

        nodes_limit = max_nodes if max_nodes is not None else 0
        out_move_buf = ctypes.create_string_buffer(16)
        out_score = ctypes.c_int(0)
        out_depth = ctypes.c_int(0)
        out_nodes = ctypes.c_uint64(0)

        initial_fen = board.__dict__.get("starting_fen") or board.root().fen()
        moves_list = [m.uci() for m in board.move_stack]
        moves_uci_str = " ".join(moves_list) if moves_list else ""

        ok = 0
        if hasattr(self._engine_dll, "mahix_search_with_moves") and moves_uci_str:
            ok = self._engine_dll.mahix_search_with_moves(
                self._handle,
                initial_fen.encode(),
                moves_uci_str.encode(),
                max_depth,
                nodes_limit,
                time_ms,
                out_move_buf,
                ctypes.byref(out_score),
                ctypes.byref(out_depth),
                ctypes.byref(out_nodes),
            )

        if not ok:
            ok = self._engine_dll.mahix_search(
                self._handle,
                fen,
                max_depth,
                nodes_limit,
                time_ms,
                out_move_buf,
                ctypes.byref(out_score),
                ctypes.byref(out_depth),
                ctypes.byref(out_nodes),
            )

        elapsed = time.perf_counter() - start_time
        self.nodes = out_nodes.value

        if not ok or not out_move_buf.value:
            best_move = legal_moves[0]
        else:
            try:
                best_move = chess.Move.from_uci(out_move_buf.value.decode())
                if best_move not in legal_moves:
                    best_move = legal_moves[0]
            except Exception:
                best_move = legal_moves[0]

        best_score = out_score.value
        depth = out_depth.value
        nps = int(self.nodes / max(1e-4, elapsed))

        pv_moves = [best_move]
        if hasattr(self._engine_dll, "mahix_get_last_pv") and self._handle:
            try:
                pv_buf = ctypes.create_string_buffer(256)
                self._engine_dll.mahix_get_last_pv(self._handle, pv_buf, 256)
                pv_raw = pv_buf.value.decode("utf-8").strip()
                if pv_raw:
                    parsed_pv = []
                    sim_b = board.copy()
                    for tok in pv_raw.split():
                        mv = chess.Move.from_uci(tok)
                        if mv in sim_b.legal_moves:
                            parsed_pv.append(mv)
                            sim_b.push(mv)
                        else:
                            break
                    if parsed_pv:
                        pv_moves = parsed_pv
            except Exception:
                pass

        if info_callback:
            info_callback(
                depth=depth,
                score=best_score,
                nodes=self.nodes,
                nps=nps,
                time_ms=int(elapsed * 1000),
                pv=pv_moves,
            )

        return SearchResult(
            best_move=best_move,
            score=best_score,
            depth=depth,
            nodes=self.nodes,
            pv=pv_moves,
            time_taken=elapsed,
            start_time=start_time,
            stop_time=start_time + elapsed,
            requested_time=time_limit,
        )
