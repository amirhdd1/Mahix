"""
experiments/M14_tactical_search/search_instrumentation.py — Search Behavior Instrumentation Engine
Measures:
- Effective depth (completed depth + selective depth)
- Nodes (main tree vs quiescence tree)
- Evaluation calls (NNUE/ONNX evaluations vs verifier evaluations)
- Quiescence cost (% of total tree nodes)
- Re-search cost (PVS re-searches + LMR re-searches)
- Decisions affected by SEE (evaluations vs prunes vs prune ratio)
"""

import os
import sys
import ctypes
from typing import Dict, Any, List, Optional
import chess

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DLL_PATH = os.path.join(PROJECT_ROOT, "native", "mahix_m14_core.dll")

class MahixSearchStats(ctypes.Structure):
    _fields_ = [
        ("total_nodes", ctypes.c_uint64),
        ("main_nodes", ctypes.c_uint64),
        ("q_nodes", ctypes.c_uint64),
        ("eval_calls", ctypes.c_uint64),
        ("verifier_calls", ctypes.c_uint64),
        ("pvs_researches", ctypes.c_uint64),
        ("lmr_researches", ctypes.c_uint64),
        ("see_evals", ctypes.c_uint64),
        ("see_pruned", ctypes.c_uint64),
        ("max_seldepth", ctypes.c_int),
        ("completed_depth", ctypes.c_int),
    ]

class InstrumentedSearchCore:
    def __init__(
        self,
        model_path: Optional[str] = None,
        hash_size_mb: int = 32,
        search_policy: int = 2, # 2 = tactical_adaptive, 1 = egs, 0 = fixed_t1
        use_see: bool = True,
        check_ext: bool = False,
        see_ordering: bool = False,
        q_checks: bool = False,
        lmr_guard: bool = False,
        uncertainty_threshold: float = 0.040,
    ):
        if not os.path.exists(DLL_PATH):
            raise FileNotFoundError(f"DLL not found: {DLL_PATH}")
        self._dll = ctypes.CDLL(DLL_PATH)

        # Set signatures
        self._dll.mahix_create_engine.argtypes = [ctypes.c_char_p, ctypes.c_int]
        self._dll.mahix_create_engine.restype = ctypes.c_void_p
        self._dll.mahix_destroy_engine.argtypes = [ctypes.c_void_p]
        self._dll.mahix_destroy_engine.restype = None

        self._dll.mahix_search.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_uint64,
            ctypes.c_int, ctypes.c_char_p, ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_uint64)
        ]
        self._dll.mahix_search.restype = ctypes.c_int

        self._dll.mahix_request_stop.argtypes = [ctypes.c_void_p]
        self._dll.mahix_request_stop.restype = None
        self._dll.mahix_set_search_policy.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self._dll.mahix_set_search_policy.restype = None
        self._dll.mahix_set_use_see.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self._dll.mahix_set_use_see.restype = None

        self._dll.mahix_get_last_search_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(MahixSearchStats)]
        self._dll.mahix_get_last_search_stats.restype = None

        self._dll.mahix_configure_ablation.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float
        ]
        self._dll.mahix_configure_ablation.restype = None

        m_path = model_path or os.path.join(PROJECT_ROOT, "models", "fixed_t1_v2.onnx")
        self.handle = self._dll.mahix_create_engine(m_path.encode(), hash_size_mb)
        if not self.handle:
            raise RuntimeError("Failed to create engine handle")

        self._dll.mahix_set_search_policy(self.handle, search_policy)
        self._dll.mahix_set_use_see(self.handle, 1 if use_see else 0)
        self._dll.mahix_configure_ablation(
            self.handle,
            1 if check_ext else 0,
            1 if see_ordering else 0,
            1 if q_checks else 0,
            1 if lmr_guard else 0,
            float(uncertainty_threshold)
        )

    def search_fen(self, fen: str, time_limit_ms: int = 250, max_depth: int = 64) -> Dict[str, Any]:
        out_move = ctypes.create_string_buffer(16)
        out_score = ctypes.c_int(0)
        out_depth = ctypes.c_int(0)
        out_nodes = ctypes.c_uint64(0)

        ok = self._dll.mahix_search(
            self.handle, fen.encode(), max_depth, 0, time_limit_ms,
            out_move, ctypes.byref(out_score), ctypes.byref(out_depth), ctypes.byref(out_nodes)
        )

        stats = MahixSearchStats()
        self._dll.mahix_get_last_search_stats(self.handle, ctypes.byref(stats))

        total_nodes = stats.total_nodes
        q_nodes = stats.q_nodes
        main_nodes = stats.main_nodes
        q_cost = (q_nodes / max(1, total_nodes)) * 100.0

        see_evals = stats.see_evals
        see_pruned = stats.see_pruned
        see_prune_ratio = (see_pruned / max(1, see_evals)) * 100.0

        return {
            "best_move": out_move.value.decode(),
            "score_cp": out_score.value,
            "completed_depth": stats.completed_depth,
            "max_seldepth": stats.max_seldepth,
            "total_nodes": total_nodes,
            "main_nodes": main_nodes,
            "q_nodes": q_nodes,
            "quiescence_cost_pct": q_cost,
            "eval_calls": stats.eval_calls,
            "verifier_calls": stats.verifier_calls,
            "pvs_researches": stats.pvs_researches,
            "lmr_researches": stats.lmr_researches,
            "total_researches": stats.pvs_researches + stats.lmr_researches,
            "see_evals": see_evals,
            "see_pruned": see_pruned,
            "see_prune_pct": see_prune_ratio
        }

    def close(self):
        if hasattr(self, "handle") and self.handle:
            self._dll.mahix_destroy_engine(self.handle)
            self.handle = None

    def __del__(self):
        self.close()
