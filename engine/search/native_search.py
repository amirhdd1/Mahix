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
ort_dir = r"site-packages\onnxruntime\capi"
if os.path.exists(ort_dir):
    try:
        os.add_dll_directory(ort_dir)
    except Exception:
        pass
    os.environ["PATH"] = ort_dir + os.pathsep + os.environ.get("PATH", "")

DLL_PATH = os.path.join(PROJECT_ROOT, "native", "mahix_core.dll")
if not os.path.exists(DLL_PATH):
    raise FileNotFoundError(f"Native core library not found at: {DLL_PATH}. Run python native/build_native.py first.")

_dll = ctypes.CDLL(DLL_PATH)

# Function signatures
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
    }

    def __init__(
        self,
        model_path: Optional[str] = None,
        hash_size_mb: int = 64,
        book: Optional[Any] = None,
        tablebase: Optional[Any] = None,
        search_policy: str = "fixed_t1",
        use_see: bool = True,
        dll_path: Optional[str] = None,
        ablation_config: Optional[dict] = None,
    ):
        self.model_path = model_path or os.path.join(PROJECT_ROOT, "models", "fixed_t1_v1.onnx")
        self.hash_size_mb = hash_size_mb
        self.book = book
        self.tablebase = tablebase
        self.search_policy = search_policy.lower()
        self.use_see = use_see

        if dll_path is not None and os.path.exists(dll_path):
            self._engine_dll = ctypes.CDLL(dll_path)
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
        else:
            self._engine_dll = _dll

        # Instantiate native core instance
        self._handle = self._engine_dll.mahix_create_engine(self.model_path.encode(), self.hash_size_mb)
        if not self._handle:
            raise RuntimeError("Failed to initialize native C++ engine core.")

        policy_code = self.POLICY_MAP.get(self.search_policy, 0)
        self._engine_dll.mahix_set_search_policy(self._handle, policy_code)
        self._engine_dll.mahix_set_use_see(self._handle, 1 if use_see else 0)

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

        self.nodes = 0
        self.stop_search = False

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

    def search(
        self,
        board: chess.Board,
        max_depth: int = 10,
        max_nodes: Optional[int] = None,
        time_limit: Optional[float] = None,
        info_callback = None,
    ) -> SearchResult:
        start_time = time.perf_counter()
        legal_moves = list(board.legal_moves)
        if not legal_moves:
            return SearchResult(None, 0, 0, 0, [], 0.0)

        # 1. Opening book lookup at root
        if self.book is not None:
            book_move = self.book.get_book_move(board)
            if book_move is not None and book_move in legal_moves:
                if info_callback:
                    info_callback(depth=1, score=0, nodes=1, nps=1000, time_ms=1, pv=[book_move])
                return SearchResult(book_move, 0, 1, 1, [book_move], 0.001)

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
            # External deadline clamp (230ms for 250ms budget) guarantees zero overshoots under OS jitter
            ceiling_limit = time_limit * 0.92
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

        if info_callback:
            info_callback(
                depth=depth,
                score=best_score,
                nodes=self.nodes,
                nps=nps,
                time_ms=int(elapsed * 1000),
                pv=[best_move],
            )

        return SearchResult(
            best_move=best_move,
            score=best_score,
            depth=depth,
            nodes=self.nodes,
            pv=[best_move],
            time_taken=elapsed,
            start_time=start_time,
            stop_time=start_time + elapsed,
            requested_time=time_limit,
        )
