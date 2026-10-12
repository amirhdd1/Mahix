"""
engine/search/policy_guided_search.py — Milestone 26 Dual-Head Policy-Guided Search Engine.
Combines ultra-fast C++ tactical search (6,000 NPS, SEE, Check Extension, Null Move Pruning)
powered by the certified fixed_t2_v4.onnx value backbone with the Dual-Head Policy Network (fixed_pv_v5.onnx)
to eliminate passive piece-shuffling and tactical blunders, playing active, master-level chess.
"""

import os
import sys
import time
from typing import Optional, List, Any
import chess
import onnxruntime as ort
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from engine.search.alpha_beta import SearchResult
from engine.search.native_search import NativeSearchEngine
from engine.board.representation import board_to_feature_vector
from neural.policy.move_mapping import encode_move


class PolicyGuidedSearchEngine:
    """
    Dual-Head Policy-Guided Native Search Engine.
    Blends native C++ tactical alpha-beta verification (fixed_t2_v4) with neural move priors (fixed_pv_v5).
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        value_model_path: Optional[str] = None,
        hash_size_mb: int = 64,
        book: Optional[Any] = None,
        tablebase: Optional[Any] = None,
        search_policy: str = "tactical_adaptive",
        use_see: bool = True,
        dll_path: Optional[str] = None,
        safety_margin_cp: int = 45,
        max_policy_candidates: int = 3,
    ):
        self.model_path = model_path or os.path.join(PROJECT_ROOT, "models", "fixed_pv_v5.onnx")
        self.value_model_path = value_model_path or os.path.join(PROJECT_ROOT, "models", "fixed_t2_v4.onnx")
        self.hash_size_mb = hash_size_mb
        self.safety_margin_cp = safety_margin_cp
        self.max_policy_candidates = max_policy_candidates

        # 1. Initialize C++ Native Search Core with certified T2 value backbone
        self.native_engine = NativeSearchEngine(
            model_path=self.value_model_path,
            hash_size_mb=hash_size_mb,
            book=book,
            tablebase=tablebase,
            search_policy=search_policy,
            use_see=use_see,
            dll_path=dll_path,
        )

        # Reference book and tablebase from native engine
        self.book = self.native_engine.book
        self.tablebase = self.native_engine.tablebase

        # 2. Initialize ONNX Policy Session for fast root inference (~2ms)
        ort_opts = ort.SessionOptions()
        ort_opts.intra_op_num_threads = 1
        ort_opts.inter_op_num_threads = 1
        self.pv_sess = ort.InferenceSession(
            self.model_path,
            sess_options=ort_opts,
            providers=["CPUExecutionProvider"],
        )

        self._stop_requested = False

    def stop(self):
        self._stop_requested = True
        self.native_engine.stop()

    def evaluate(self, board: chess.Board) -> int:
        return self.native_engine.evaluate(board)

    def search(
        self,
        board: chess.Board,
        max_depth: int = 20,
        max_nodes: Optional[int] = None,
        time_limit: Optional[float] = None,
        info_callback = None,
    ) -> SearchResult:
        self._stop_requested = False
        start_time = time.perf_counter()
        legal_moves = list(board.legal_moves)
        if not legal_moves:
            return SearchResult(None, 0, 0, 0, [], 0.0)

        if len(legal_moves) == 1:
            only_m = legal_moves[0]
            if info_callback:
                info_callback(depth=1, score=0, nodes=1, nps=1000, time_ms=1, pv=[only_m])
            return SearchResult(only_m, 0, 1, 1, [only_m], 0.001)

        # 1. Opening book lookup at root
        if self.book is not None:
            book_move = self.book.get_book_move(board)
            if book_move is not None and book_move in legal_moves:
                book_score = self.evaluate(board)
                if info_callback:
                    info_callback(depth=1, score=book_score, nodes=1, nps=1000, time_ms=1, pv=[book_move])
                return SearchResult(book_move, book_score, 1, 1, [book_move], 0.001)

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

        # 3. Policy Head Evaluation at Root (~2ms)
        feat = board_to_feature_vector(board).reshape(1, 773).astype(np.float32)
        outs = self.pv_sess.run(None, {"input": feat})
        logits = outs[2][0]

        move_priors = {}
        for m in legal_moves:
            idx = encode_move(m.uci())
            move_priors[m] = logits[idx]

        max_l = max(move_priors.values())
        sum_exp = sum(np.exp(l - max_l) for l in move_priors.values())
        prob_dict = {m: float(np.exp(l - max_l) / sum_exp) for m, l in move_priors.items()}
        sorted_policy = sorted(prob_dict.items(), key=lambda x: x[1], reverse=True)

        # 4. Inject Policy Priors directly into Native C++ Root Move Ordering
        scores_64x64 = [0] * (64 * 64)
        for m, p in prob_dict.items():
            idx = m.from_square * 64 + m.to_square
            scores_64x64[idx] = int(p * 500000)

        self.native_engine.set_root_scores(scores_64x64)

        # 5. Primary Search Execution
        if time_limit is not None:
            t_primary = max(0.04, time_limit * 0.60)
            res_primary = self.native_engine.search(
                board,
                max_depth=max_depth,
                max_nodes=max_nodes,
                time_limit=t_primary,
                info_callback=info_callback,
            )
        else:
            res_primary = self.native_engine.search(
                board,
                max_depth=max_depth,
                max_nodes=max_nodes,
                time_limit=None,
                info_callback=info_callback,
            )

        best_tactical_move = res_primary.best_move
        best_tactical_score = res_primary.score
        total_nodes = res_primary.nodes

        top_policy_move, top_policy_prob = sorted_policy[0]

        # Fast path: If primary search already chose the top policy move, return immediately
        if best_tactical_move == top_policy_move:
            elapsed = time.perf_counter() - start_time
            return SearchResult(
                best_tactical_move,
                best_tactical_score,
                res_primary.depth,
                total_nodes,
                res_primary.pv,
                elapsed,
            )

        # 6. Tactical Verification of Top Policy Candidates
        # Select candidates with substantial prior (> 5%) different from best_tactical_move
        candidates = [
            m for m, p in sorted_policy[:self.max_policy_candidates]
            if p >= 0.05 and m != best_tactical_move
        ]

        if not candidates:
            elapsed = time.perf_counter() - start_time
            return SearchResult(
                best_tactical_move,
                best_tactical_score,
                res_primary.depth,
                total_nodes,
                res_primary.pv,
                elapsed,
            )

        candidate_scores = {best_tactical_move: best_tactical_score}
        candidate_pvs = {best_tactical_move: res_primary.pv}

        # Allocate verification budget
        if time_limit is not None:
            time_spent = time.perf_counter() - start_time
            remaining_time = max(0.02, time_limit - time_spent)
            t_per_cand = max(0.015, remaining_time / len(candidates))
        else:
            t_per_cand = None

        cand_depth = max(2, res_primary.depth - 1) if res_primary.depth > 2 else res_primary.depth
        self.native_engine.set_root_scores([0] * (64 * 64))

        for cand in candidates:
            if self._stop_requested:
                break
            # Check elapsed time
            if time_limit is not None and (time.perf_counter() - start_time) >= (time_limit * 0.95):
                break

            board.push(cand)
            r = self.native_engine.search(
                board,
                max_depth=cand_depth,
                time_limit=t_per_cand,
            )
            cand_score = -r.score
            cand_pv = [cand] + r.pv
            board.pop()

            total_nodes += r.nodes
            candidate_scores[cand] = cand_score
            candidate_pvs[cand] = cand_pv

        # 7. Apply Tactical Safety Filter
        max_score = max(candidate_scores.values())
        threshold = max_score - self.safety_margin_cp

        safe_candidates = [m for m, sc in candidate_scores.items() if sc >= threshold]
        safe_candidates.sort(key=lambda m: prob_dict.get(m, 0.0), reverse=True)

        chosen_move = safe_candidates[0]
        chosen_score = candidate_scores[chosen_move]
        chosen_pv = candidate_pvs.get(chosen_move, [chosen_move])

        elapsed = time.perf_counter() - start_time
        if info_callback:
            nps = int(total_nodes / max(0.001, elapsed))
            info_callback(
                depth=res_primary.depth,
                score=chosen_score,
                nodes=total_nodes,
                nps=nps,
                time_ms=int(elapsed * 1000),
                pv=chosen_pv,
            )

        return SearchResult(
            chosen_move,
            chosen_score,
            res_primary.depth,
            total_nodes,
            chosen_pv,
            elapsed,
        )
