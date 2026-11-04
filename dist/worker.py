#!/usr/bin/env python3
"""
worker.py — High-Throughput Persistent Cluster Worker for Second Laptop (Laptop 2 @ 192.168.50.2).
Connects to Master Coordinator on Laptop 1 (http://192.168.50.1:8000).

Supports 3 Distributed Modes:
  1. PHASE 1A (selfplay_chunk): Native C++ AVX2 Self-Play Game Generation (Mahix NNUE v12 vs itself)
     across all CPU cores on Laptop 2, harvesting quiet positions, search scores, static scores,
     TD-Leaf surprise, and game outcomes.
  2. PHASE 1B (label_chunk): Multi-core Stockfish 19 position evaluation pool.
  3. PHASE 3  (play_pair): Paired Stockfish Rating Ladder & Head-to-Head certification games.
"""

import os
import sys
import time
import math
import json
import random
import ctypes
import argparse
import urllib.request
import urllib.error
from concurrent.futures import ProcessPoolExecutor
from typing import List, Dict, Any, Tuple, Optional

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

import chess
import chess.engine
import chess.pgn

_WORKER_SF: Optional[chess.engine.SimpleEngine] = None
_WORKER_DLL: Optional[ctypes.CDLL] = None
_WORKER_HANDLE: Optional[int] = None
_WORKER_NNUE_PATH: Optional[str] = None


def cp_to_win_prob(cp: float) -> float:
    return 1.0 / (1.0 + math.pow(10.0, -max(-3000.0, min(3000.0, float(cp))) / 400.0))


# ============================================================================
# 1. Native C++ AVX2 Self-Play Worker Pool (v12 vs v12)
# ============================================================================

_WORKER_BOOK_PATH: Optional[str] = None
_WORKER_SYZYGY_TB: Optional[Any] = None


def _init_selfplay_worker(dll_path: str, nnue_path: str):
    global _WORKER_DLL, _WORKER_HANDLE, _WORKER_NNUE_PATH, _WORKER_BOOK_PATH, _WORKER_SYZYGY_TB
    if _WORKER_DLL is None or _WORKER_NNUE_PATH != nnue_path:
        _WORKER_DLL = ctypes.CDLL(dll_path)
        _WORKER_DLL.mahix_create_engine.argtypes = [ctypes.c_char_p, ctypes.c_int]
        _WORKER_DLL.mahix_create_engine.restype = ctypes.c_void_p
        _WORKER_DLL.mahix_destroy_engine.argtypes = [ctypes.c_void_p]
        _WORKER_DLL.mahix_destroy_engine.restype = None
        _WORKER_DLL.mahix_search.argtypes = [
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
        _WORKER_DLL.mahix_search.restype = ctypes.c_int
        if hasattr(_WORKER_DLL, "mahix_search_with_moves"):
            _WORKER_DLL.mahix_search_with_moves.argtypes = [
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
            _WORKER_DLL.mahix_search_with_moves.restype = ctypes.c_int
        _WORKER_DLL.mahix_set_search_policy.argtypes = [ctypes.c_void_p, ctypes.c_int]
        _WORKER_DLL.mahix_set_search_policy.restype = None
        _WORKER_DLL.mahix_set_use_see.argtypes = [ctypes.c_void_p, ctypes.c_int]
        _WORKER_DLL.mahix_set_use_see.restype = None
        _WORKER_DLL.mahix_load_nnue.argtypes = [ctypes.c_char_p]
        _WORKER_DLL.mahix_load_nnue.restype = ctypes.c_int
        _WORKER_DLL.mahix_evaluate_nnue.argtypes = [ctypes.c_char_p]
        _WORKER_DLL.mahix_evaluate_nnue.restype = ctypes.c_int
        _WORKER_DLL.mahix_set_use_nnue.argtypes = [ctypes.c_void_p, ctypes.c_int]
        _WORKER_DLL.mahix_set_use_nnue.restype = None

        _WORKER_HANDLE = _WORKER_DLL.mahix_create_engine(b"", 16)
        _WORKER_DLL.mahix_set_search_policy(_WORKER_HANDLE, 2)  # tactical_adaptive
        _WORKER_DLL.mahix_set_use_see(_WORKER_HANDLE, 1)
        _WORKER_DLL.mahix_load_nnue(nnue_path.encode("utf-8"))
        _WORKER_DLL.mahix_set_use_nnue(_WORKER_HANDLE, 1)
        _WORKER_NNUE_PATH = nnue_path

        for b_cand in [
            os.path.join("data", "master_book.bin"),
            os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "master_book.bin"),
        ]:
            if os.path.exists(b_cand):
                _WORKER_BOOK_PATH = b_cand
                break

        if _WORKER_SYZYGY_TB is None:
            try:
                import chess.syzygy
                for s_cand in [
                    os.path.join("data", "syzygy"),
                    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "syzygy"),
                ]:
                    if os.path.exists(s_cand):
                        _WORKER_SYZYGY_TB = chess.syzygy.open_tablebase(s_cand)
                        break
            except Exception:
                _WORKER_SYZYGY_TB = None


def _play_selfplay_subbatch(args: Tuple[str, str, List[Dict[str, Any]], int, int]) -> Dict[str, Any]:
    global _WORKER_DLL, _WORKER_HANDLE, _WORKER_BOOK_PATH, _WORKER_SYZYGY_TB
    dll_path, nnue_path, game_specs, max_depth, max_nodes = args
    _init_selfplay_worker(dll_path, nnue_path)

    out_move_buf = ctypes.create_string_buffer(16)
    out_score = ctypes.c_int(0)
    out_depth = ctypes.c_int(0)
    out_nodes = ctypes.c_uint64(0)

    harvested = []
    w_wins = 0
    b_wins = 0
    draws = 0
    total_plies = 0

    book_reader = None
    if _WORKER_BOOK_PATH and os.path.exists(_WORKER_BOOK_PATH):
        try:
            import chess.polyglot
            book_reader = chess.polyglot.open_reader(_WORKER_BOOK_PATH)
        except Exception:
            book_reader = None

    try:
        for spec in game_specs:
            seed = spec.get("seed", 42)
            rng = random.Random(seed)
            start_fen = spec.get("start_fen", chess.STARTING_FEN)
            opening_moves = spec.get("opening_moves", [])

            b = chess.Board(start_fen)
            for om in opening_moves:
                try:
                    b.push_san(om)
                except Exception:
                    try:
                        b.push_uci(om)
                    except Exception:
                        pass

            # Consult Polyglot Opening Book (data/master_book.bin) for master book continuation up to ply 10
            if book_reader is not None:
                while len(b.move_stack) < 10 and not b.is_game_over():
                    try:
                        entries = [e for e in book_reader.find_all(b) if e.move in b.legal_moves]
                        if not entries:
                            break
                        weights = [max(1, int(e.weight)) for e in entries]
                        chosen_entry = rng.choices(entries, weights=weights, k=1)[0]
                        b.push(chosen_entry.move)
                    except Exception:
                        break

            # Add 2 Pure-NNUE plausible exploration moves after book exit for high self-play diversity
            explore_plies = spec.get("explore_plies", 2)
            for _ in range(explore_plies):
                if b.is_game_over():
                    break
                legals = list(b.legal_moves)
                if not legals:
                    break
                scored_moves = []
                for cand_mv in legals:
                    b.push(cand_mv)
                    if b.is_checkmate():
                        sc = 10000
                    else:
                        sc = -int(_WORKER_DLL.mahix_evaluate_nnue(b.fen().encode("utf-8")))
                    b.pop()
                    scored_moves.append((sc, cand_mv))
                scored_moves.sort(key=lambda x: x[0], reverse=True)
                top_k = scored_moves[: min(4, len(scored_moves))]
                best_sc = top_k[0][0]
                viable = [m for sc, m in top_k if best_sc - sc <= 35]
                b.push(rng.choice(viable))

            game_positions = []
            win_streak = 0
            adjudicated_result = None
            init_fen_bytes = start_fen.encode("utf-8")

            for ply_idx in range(130):
                if b.is_game_over(claim_draw=True):
                    break
                legals = list(b.legal_moves)
                if not legals:
                    break

                # Syzygy 3-4 man Endgame Tablebase exact adjudication & labeling
                if _WORKER_SYZYGY_TB is not None and len(b.piece_map()) <= 4:
                    try:
                        wdl = _WORKER_SYZYGY_TB.probe_wdl(b)
                        if wdl is not None:
                            if wdl >= 2:
                                adjudicated_result = 1.0 if b.turn == chess.WHITE else 0.0
                            elif wdl <= -2:
                                adjudicated_result = 0.0 if b.turn == chess.WHITE else 1.0
                            else:
                                adjudicated_result = 0.5
                            break
                    except Exception:
                        pass

                fen_str = b.fen()
                fen_bytes = fen_str.encode("utf-8")
                moves_uci = " ".join(m.uci() for m in b.move_stack).encode("utf-8")

                ok = 0
                if hasattr(_WORKER_DLL, "mahix_search_with_moves") and moves_uci:
                    ok = _WORKER_DLL.mahix_search_with_moves(
                        _WORKER_HANDLE,
                        init_fen_bytes,
                        moves_uci,
                        max_depth,
                        max_nodes,
                        0,
                        out_move_buf,
                        ctypes.byref(out_score),
                        ctypes.byref(out_depth),
                        ctypes.byref(out_nodes),
                    )
                if not ok:
                    ok = _WORKER_DLL.mahix_search(
                        _WORKER_HANDLE,
                        fen_bytes,
                        max_depth,
                        max_nodes,
                        0,
                        out_move_buf,
                        ctypes.byref(out_score),
                        ctypes.byref(out_depth),
                        ctypes.byref(out_nodes),
                    )

                best_mv = None
                if ok and out_move_buf.value:
                    try:
                        cand = chess.Move.from_uci(out_move_buf.value.decode("utf-8"))
                        if cand in legals:
                            best_mv = cand
                    except Exception:
                        pass
                if best_mv is None:
                    best_mv = legals[0]

                search_cp_stm = int(out_score.value)
                search_cp_white = search_cp_stm if b.turn == chess.WHITE else -search_cp_stm

                # Record quiet position if eligible (100% Pure NNUE depth-8 vs 0-ply static NNUE)
                total_game_ply = len(b.move_stack)
                is_cap_or_prom = b.is_capture(best_mv) or (best_mv.promotion is not None)
                if total_game_ply >= 10 and not b.is_check() and not is_cap_or_prom and abs(search_cp_stm) <= 2200:
                    static_cp_stm = int(_WORKER_DLL.mahix_evaluate_nnue(fen_bytes))
                    static_cp_white = static_cp_stm if b.turn == chess.WHITE else -static_cp_stm
                    p_search_w = cp_to_win_prob(search_cp_white)
                    p_static_w = cp_to_win_prob(static_cp_white)
                    td_surprise = abs(p_search_w - p_static_w)

                    w_pawns = int(b.pieces(chess.PAWN, chess.WHITE))
                    b_pawns = int(b.pieces(chess.PAWN, chess.BLACK))
                    # White pawns on ranks 5, 6, 7 (bits 32..55) or Black pawns on ranks 4, 3, 2 (bits 8..31)
                    has_adv_pawn = bool((w_pawns & 0x00FFFFFF00000000) or (b_pawns & 0x00000000FFFFFF00))
                    pc_cnt = len(b.piece_map())

                    game_positions.append({
                        "fen": fen_str,
                        "search_cp_white": float(search_cp_white),
                        "static_cp_white": float(static_cp_white),
                        "p_search_white": float(p_search_w),
                        "p_static_white": float(p_static_w),
                        "td_surprise": float(td_surprise),
                        "has_adv_pawn": bool(has_adv_pawn),
                        "piece_count": int(pc_cnt),
                    })

                # Win adjudication if |search_cp_white| >= 700 cp for 4 consecutive plies
                if abs(search_cp_white) >= 700:
                    win_streak += 1
                    if win_streak >= 4:
                        adjudicated_result = 1.0 if search_cp_white > 0 else 0.0
                        break
                else:
                    win_streak = 0

                b.push(best_mv)
                total_plies += 1

            if adjudicated_result is not None:
                outcome_w = adjudicated_result
            else:
                res_str = b.result(claim_draw=True)
                if res_str == "1-0":
                    outcome_w = 1.0
                elif res_str == "0-1":
                    outcome_w = 0.0
                else:
                    outcome_w = 0.5

            if outcome_w == 1.0:
                w_wins += 1
            elif outcome_w == 0.0:
                b_wins += 1
            else:
                draws += 1

            # Compute blended RL target: 80% Deep Pure-NNUE Search + 20% Self-Play/Tablebase Outcome
            for rec in game_positions:
                p_sw = rec["p_search_white"]
                blended_w = 0.80 * p_sw + 0.20 * outcome_w
                rec["game_outcome"] = float(outcome_w)
                rec["target_win_prob"] = float(blended_w)
                harvested.append(rec)
    finally:
        if book_reader is not None:
            try:
                book_reader.close()
            except Exception:
                pass

    return {
        "positions": harvested,
        "games": len(game_specs),
        "w_wins": w_wins,
        "b_wins": b_wins,
        "draws": draws,
        "total_plies": total_plies,
    }


class PersistentSelfPlayPool:
    """Maintains a persistent multi-core pool of native C++ AVX2 Mahix self-play workers."""
    def __init__(self, dll_path: str, nnue_path: str, workers: int = 4):
        self.dll_path = dll_path
        self.nnue_path = nnue_path
        self.workers = workers
        self.pool: Optional[ProcessPoolExecutor] = None

    def ensure_started(self, dll_path: str, nnue_path: str):
        if self.pool is not None and (self.dll_path != dll_path or self.nnue_path != nnue_path):
            self.close()
        self.dll_path = dll_path
        self.nnue_path = nnue_path
        if self.pool is None:
            self.pool = ProcessPoolExecutor(
                max_workers=self.workers,
                initializer=_init_selfplay_worker,
                initargs=(self.dll_path, self.nnue_path),
            )

    def run_selfplay_chunk(
        self,
        dll_path: str,
        nnue_path: str,
        game_specs: List[Dict[str, Any]],
        max_depth: int = 7,
        max_nodes: int = 4000,
    ) -> Dict[str, Any]:
        self.ensure_started(dll_path, nnue_path)
        sub_size = max(1, (len(game_specs) + self.workers - 1) // self.workers)
        subbatches = [
            (dll_path, nnue_path, game_specs[i : i + sub_size], max_depth, max_nodes)
            for i in range(0, len(game_specs), sub_size)
        ]
        all_positions = []
        tot_games = 0
        tot_w = 0
        tot_b = 0
        tot_d = 0
        tot_plies = 0
        for res in self.pool.map(_play_selfplay_subbatch, subbatches):
            all_positions.extend(res["positions"])
            tot_games += res["games"]
            tot_w += res["w_wins"]
            tot_b += res["b_wins"]
            tot_d += res["draws"]
            tot_plies += res["total_plies"]
        return {
            "positions": all_positions,
            "games": tot_games,
            "w_wins": tot_w,
            "b_wins": tot_b,
            "draws": tot_d,
            "total_plies": tot_plies,
        }

    def close(self):
        if self.pool is not None:
            self.pool.shutdown(wait=False)
            self.pool = None


# ============================================================================
# 2. Persistent Stockfish Labeling Pool & Ladder Match Runner
# ============================================================================

def _init_persistent_sf(sf_exe: str):
    global _WORKER_SF
    if _WORKER_SF is None:
        _WORKER_SF = chess.engine.SimpleEngine.popen_uci(sf_exe)
        _WORKER_SF.configure({"Threads": 1, "Hash": 16})


def _close_persistent_sf(_: int = 0):
    global _WORKER_SF
    if _WORKER_SF is not None:
        try:
            _WORKER_SF.quit()
        except Exception:
            pass
        _WORKER_SF = None


def _eval_persistent_subbatch(args: Tuple[str, List[Tuple[str, float]], int]) -> List[Dict[str, Any]]:
    global _WORKER_SF
    sf_exe, items, depth = args
    if _WORKER_SF is None:
        _init_persistent_sf(sf_exe)
    results = []
    for fen, outcome in items:
        b = chess.Board(fen)
        info = _WORKER_SF.analyse(b, chess.engine.Limit(depth=depth))
        score = info.get("score")
        if score is None:
            continue
        if score.is_mate():
            m = score.white().mate()
            cp = 3000.0 if (m and m > 0) else -3000.0
        else:
            cp = float(score.white().score() or 0.0)
        sf_prob = cp_to_win_prob(cp)
        blended_prob = 0.80 * sf_prob + 0.20 * float(outcome)
        results.append({
            "fen": fen,
            "target_win_prob": float(blended_prob),
            "sf_cp": float(cp),
        })
    return results


class PersistentSFLabeler:
    """Maintains a persistent multi-core pool of Stockfish 19 engines across chunks."""
    def __init__(self, sf_exe: str, workers: int = 4):
        self.sf_exe = sf_exe
        self.workers = workers
        self.pool: Optional[ProcessPoolExecutor] = None

    def ensure_started(self):
        if self.pool is None:
            self.pool = ProcessPoolExecutor(
                max_workers=self.workers,
                initializer=_init_persistent_sf,
                initargs=(self.sf_exe,),
            )

    def evaluate_chunk(self, items: List[Tuple[str, float]], depth: int = 8) -> List[Dict[str, Any]]:
        if not items:
            return []
        self.ensure_started()
        sub_size = max(1, (len(items) + self.workers - 1) // self.workers)
        subbatches = [(self.sf_exe, items[i:i + sub_size], depth) for i in range(0, len(items), sub_size)]
        out = []
        for res in self.pool.map(_eval_persistent_subbatch, subbatches):
            out.extend(res)
        return out

    def close(self):
        if self.pool is not None:
            try:
                list(self.pool.map(_close_persistent_sf, range(self.workers)))
            except Exception:
                pass
            self.pool.shutdown(wait=False)
            self.pool = None


def find_stockfish():
    candidates = [
        os.path.join("tools", "stockfish", "stockfish-windows-x86-64-universal.exe"),
        os.path.join("tools", "stockfish", "stockfish.exe"),
        "stockfish-windows-x86-64-universal.exe",
        "stockfish.exe",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools", "stockfish", "stockfish-windows-x86-64-universal.exe"),
    ]
    for c in candidates:
        if os.path.exists(c):
            return os.path.abspath(c)
    return None


def find_or_fetch_stockfish(server_url: str) -> str:
    sf = find_stockfish()
    if sf and os.path.exists(sf):
        return sf
    print(f"Stockfish not found locally. Auto-fetching from master coordinator ({server_url}/stockfish.exe)...")
    os.makedirs(os.path.join("tools", "stockfish"), exist_ok=True)
    target = os.path.abspath(os.path.join("tools", "stockfish", "stockfish-windows-x86-64-universal.exe"))
    url = f"{server_url}/stockfish.exe"
    urllib.request.urlretrieve(url, target)
    print(f"Stockfish binary downloaded successfully to {target}!")
    return target


def ensure_native_selfplay_assets(server_url: str, model_tag: str = "v12_pure_gen2") -> Tuple[str, str]:
    os.makedirs("native", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    os.makedirs("data", exist_ok=True)
    dll_target = os.path.abspath(os.path.join("native", f"mahix_m18_core_{model_tag}.dll"))
    nnue_target = os.path.abspath(os.path.join("models", f"mahix_nnue_{model_tag}.bin"))
    book_target = os.path.abspath(os.path.join("data", "master_book.bin"))

    if not os.path.exists(dll_target) or os.path.getsize(dll_target) < 100000:
        print(f"Fetching Pure-NNUE C++ AVX2 engine core ({server_url}/mahix_m18_core.dll)...", flush=True)
        urllib.request.urlretrieve(f"{server_url}/mahix_m18_core.dll", dll_target)

    if not os.path.exists(nnue_target):
        print(f"Fetching NNUE weights ({server_url}/current_nnue.bin -> {nnue_target})...", flush=True)
        urllib.request.urlretrieve(f"{server_url}/current_nnue.bin", nnue_target)

    if not os.path.exists(book_target):
        try:
            urllib.request.urlretrieve(f"{server_url}/master_book.bin", book_target)
        except Exception:
            pass

    return dll_target, nnue_target


def query_master_move(server_url: str, fen: str, time_limit: float, moves: Optional[List[str]] = None) -> str:
    url = f"{server_url}/api/search"
    payload = json.dumps({"fen": fen, "time": time_limit, "moves": moves or []}).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30.0) as res:
            data = json.loads(res.read().decode("utf-8"))
            return data.get("move")
    except Exception as e:
        print(f"Error querying move from {url}: {e}")
        return None


def play_single_game(
    game_idx: int,
    server_url: str,
    sf_exe: str,
    mahix_is_white: bool,
    opening_info: tuple,
    skill_level: int = 2,
    time_limit_s: float = 0.250,
    max_moves: int = 150,
    engine_name: str = "Mahix-NNUE-v12-PureSP",
    worker_id: str = "Worker",
):
    b = chess.Board()
    op_name, eco, op_moves = opening_info
    for om in op_moves:
        try:
            b.push_san(om)
        except Exception:
            try:
                b.push_uci(om)
            except Exception:
                pass

    sf_engine = chess.engine.SimpleEngine.popen_uci(sf_exe)
    sf_engine.configure({"Threads": 1, "Hash": 16, "Skill Level": skill_level})

    t_start = time.perf_counter()
    moves_played = 0

    try:
        while not b.is_game_over() and b.fullmove_number <= max_moves:
            is_mahix_turn = (b.turn == chess.WHITE) if mahix_is_white else (b.turn == chess.BLACK)
            if is_mahix_turn:
                mv_uci = query_master_move(
                    server_url, b.fen(), time_limit_s, moves=[m.uci() for m in b.move_stack]
                )
                if not mv_uci:
                    mv = list(b.legal_moves)[0]
                else:
                    try:
                        mv = chess.Move.from_uci(mv_uci)
                        if mv not in b.legal_moves:
                            mv = list(b.legal_moves)[0]
                    except Exception:
                        mv = list(b.legal_moves)[0]
                b.push(mv)
            else:
                try:
                    res = sf_engine.play(b, chess.engine.Limit(time=time_limit_s))
                    mv = res.move if (res and res.move in b.legal_moves) else list(b.legal_moves)[0]
                except Exception:
                    try:
                        sf_engine.quit()
                    except Exception:
                        pass
                    sf_engine = chess.engine.SimpleEngine.popen_uci(sf_exe)
                    sf_engine.configure({"Skill Level": int(skill_level), "Threads": 1, "Hash": 16})
                    mv = list(b.legal_moves)[0]
                b.push(mv)
            moves_played += 1
    finally:
        sf_engine.quit()

    elapsed_sec = time.perf_counter() - t_start
    res_str = b.result(claim_draw=True)
    if res_str == "*":
        res_str = "1/2-1/2"
        term = "Max moves adjudication"
    else:
        outcome = b.outcome(claim_draw=True)
        term = outcome.termination.name if outcome else "Normal"

    if res_str == "1-0":
        m_score = 1.0 if mahix_is_white else 0.0
    elif res_str == "0-1":
        m_score = 0.0 if mahix_is_white else 1.0
    else:
        m_score = 0.5

    pgn_game = chess.pgn.Game()
    pgn_game.headers["Event"] = f"Mahix Distributed Ladder (Skill {skill_level})"
    pgn_game.headers["Site"] = f"Dual-Laptop Ethernet ({worker_id})"
    pgn_game.headers["Date"] = time.strftime("%Y.%m.%d")
    pgn_game.headers["Round"] = str(game_idx)
    pgn_game.headers["White"] = engine_name if mahix_is_white else f"Stockfish-Skill{skill_level}"
    pgn_game.headers["Black"] = f"Stockfish-Skill{skill_level}" if mahix_is_white else engine_name
    pgn_game.headers["Result"] = res_str
    pgn_game.headers["Opening"] = op_name
    pgn_game.headers["ECO"] = eco
    pgn_game.headers["Termination"] = term

    node = pgn_game
    for move in b.move_stack:
        node = node.add_variation(move)

    return {
        "game_idx": game_idx,
        "mahix_is_white": mahix_is_white,
        "result": res_str,
        "mahix_score": m_score,
        "moves": moves_played,
        "termination": term,
        "elapsed_sec": elapsed_sec,
        "opening": op_name,
        "eco": eco,
        "pgn": str(pgn_game),
    }


def main():
    parser = argparse.ArgumentParser(description="High-Throughput Persistent Distributed Worker for Second Laptop.")
    parser.add_argument("--server", type=str, default="http://192.168.50.1:8000", help="Master server URL")
    parser.add_argument("--sf-path", type=str, default=None, help="Stockfish executable path")
    parser.add_argument("--worker-id", type=str, default="Worker-2 (Laptop-2)", help="Worker name")
    parser.add_argument("--cores", type=int, default=max(2, (os.cpu_count() or 4) - 1), help="Parallel worker threads")
    args = parser.parse_args()

    server_url = args.server.rstrip("/")
    sf_exe = args.sf_path or find_or_fetch_stockfish(server_url)
    labeler = PersistentSFLabeler(sf_exe, workers=args.cores)
    sp_pool: Optional[PersistentSelfPlayPool] = None

    print("=" * 85)
    print(f"MAHIX PERSISTENT DISTRIBUTED SELF-PLAY & CLUSTER WORKER: {args.worker_id}")
    print(f"  Connected to Master : {server_url}")
    print(f"  Local Stockfish     : {sf_exe}")
    print(f"  Parallel Cores      : {args.cores}")
    print("=" * 85, flush=True)

    try:
        while True:
            try:
                req = urllib.request.Request(
                    f"{server_url}/api/claim_pair?worker={urllib.request.quote(args.worker_id)}&sp=1"
                )
                with urllib.request.urlopen(req, timeout=15.0) as res:
                    task = json.loads(res.read().decode("utf-8"))
            except Exception as e:
                print(f"Waiting for master coordinator ({e})...")
                time.sleep(2.0)
                continue

            if task.get("done"):
                print("\n[COMPLETE] All distributed pipeline stages completed! Worker exiting cleanly.")
                break

            if task.get("wait"):
                status_msg = task.get("status", "Master node busy...")
                print(f"\r[STANDBY] {status_msg}   ", end="", flush=True)
                time.sleep(2.0)
                continue

            task_type = task.get("task_type", "play_pair")

            if task_type == "selfplay_chunk":
                labeler.close()
                chunk_id = task["chunk_id"]
                model_tag = task.get("model_tag", "v12_gen0")
                max_depth = task.get("max_depth", 7)
                max_nodes = task.get("max_nodes", 4000)
                game_specs = task["game_specs"]

                dll_path, nnue_path = ensure_native_selfplay_assets(server_url, model_tag=model_tag)
                if sp_pool is None:
                    sp_pool = PersistentSelfPlayPool(dll_path, nnue_path, workers=args.cores)

                t0 = time.perf_counter()
                sp_res = sp_pool.run_selfplay_chunk(
                    dll_path, nnue_path, game_specs, max_depth=max_depth, max_nodes=max_nodes
                )
                dt = time.perf_counter() - t0
                pos_list = sp_res["positions"]
                g_cnt = sp_res["games"]

                submit_data = {
                    "task_type": "selfplay_chunk",
                    "chunk_id": chunk_id,
                    "worker_id": args.worker_id,
                    "games": g_cnt,
                    "w_wins": sp_res["w_wins"],
                    "b_wins": sp_res["b_wins"],
                    "draws": sp_res["draws"],
                    "positions": pos_list,
                }
                try:
                    sub_req = urllib.request.Request(
                        f"{server_url}/api/submit_pair",
                        data=json.dumps(submit_data).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                    )
                    with urllib.request.urlopen(sub_req, timeout=20.0) as sub_res:
                        sub_resp = json.loads(sub_res.read().decode("utf-8"))
                        prog = sub_resp.get("progress", {})
                        print(
                            f"\n[{args.worker_id}] Self-Play Chunk #{chunk_id:02d}: {g_cnt} games -> {len(pos_list)} quiet pos "
                            f"in {dt:.1f}s ({len(pos_list)/max(0.1, dt):.0f} pos/s) | "
                            f"Cluster Total: {prog.get('positions', 0):,d} pos ({prog.get('games', 0)}/{prog.get('target_games', 0)} games)",
                            flush=True,
                        )
                except Exception as e:
                    print(f"Error submitting self-play chunk: {e}")

            elif task_type == "label_chunk":
                if sp_pool is not None:
                    sp_pool.close()
                    sp_pool = None
                chunk_id = task["chunk_id"]
                items = task["items"]
                depth = task.get("depth", 8)
                t0 = time.perf_counter()
                labeled = labeler.evaluate_chunk(items, depth=depth)
                dt = time.perf_counter() - t0
                rate = len(labeled) / dt if dt > 0 else 0

                submit_data = {
                    "task_type": "label_chunk",
                    "chunk_id": chunk_id,
                    "worker_id": args.worker_id,
                    "results": labeled,
                }
                try:
                    sub_req = urllib.request.Request(
                        f"{server_url}/api/submit_pair",
                        data=json.dumps(submit_data).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                    )
                    with urllib.request.urlopen(sub_req, timeout=15.0) as sub_res:
                        sub_resp = json.loads(sub_res.read().decode("utf-8"))
                        prog = sub_resp.get("progress", {})
                        print(
                            f"[{args.worker_id}] Chunk #{chunk_id:03d} ({len(labeled)} pos in {dt:.1f}s @ {rate:.0f} pos/s) | "
                            f"Total: {prog.get('done', 0):,d}/{prog.get('total', 0):,d} ({prog.get('pct', 0):.1f}%) | "
                            f"ETA: {prog.get('eta_min', 0):.1f}m",
                            flush=True,
                        )
                except Exception as e:
                    print(f"Error submitting labeled chunk: {e}")

            elif task_type == "play_pair":
                labeler.close()
                if sp_pool is not None:
                    sp_pool.close()
                    sp_pool = None

                task_id = task.get("task_id", f"p_{task.get('pair_idx')}")
                pair_idx = task["pair_idx"]
                op_info = (task["opening_name"], task["eco"], task["opening_moves"])
                skill_level = task.get("skill_level", 2)
                time_limit = task.get("time_limit", 0.250)
                engine_name = task.get("engine_name", "Mahix-NNUE-v12-SP")

                print(f"\n[{args.worker_id}] CLAIMED MATCH [{task_id}] (Skill {skill_level}): {task['opening_name']} ({task['eco']})")

                g1_idx = task.get("g1_idx", (pair_idx - 1) * 2 + 1)
                res1 = play_single_game(
                    game_idx=g1_idx,
                    server_url=server_url,
                    sf_exe=sf_exe,
                    mahix_is_white=True,
                    opening_info=op_info,
                    skill_level=skill_level,
                    time_limit_s=time_limit,
                    engine_name=engine_name,
                    worker_id=args.worker_id,
                )
                print(f"  Game {g1_idx:02d} [White]: {res1['result']:7s} | {res1['moves']:3d} moves | {res1['termination']} ({res1['elapsed_sec']:.1f}s)")

                g2_idx = task.get("g2_idx", (pair_idx - 1) * 2 + 2)
                res2 = play_single_game(
                    game_idx=g2_idx,
                    server_url=server_url,
                    sf_exe=sf_exe,
                    mahix_is_white=False,
                    opening_info=op_info,
                    skill_level=skill_level,
                    time_limit_s=time_limit,
                    engine_name=engine_name,
                    worker_id=args.worker_id,
                )
                print(f"  Game {g2_idx:02d} [Black]: {res2['result']:7s} | {res2['moves']:3d} moves | {res2['termination']} ({res2['elapsed_sec']:.1f}s)")

                submit_data = {
                    "task_type": "play_pair",
                    "task_id": task_id,
                    "skill_level": skill_level,
                    "pair_idx": pair_idx,
                    "worker_id": args.worker_id,
                    "g1": res1,
                    "g2": res2,
                }
                try:
                    sub_req = urllib.request.Request(
                        f"{server_url}/api/submit_pair",
                        data=json.dumps(submit_data).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                    )
                    with urllib.request.urlopen(sub_req, timeout=15.0) as sub_res:
                        sub_resp = json.loads(sub_res.read().decode("utf-8"))
                        scoreboard = sub_resp.get("scoreboard", {})
                        print(f"  >> Submitted [{task_id}]! Score: {scoreboard.get('score', 0):.1f}/{scoreboard.get('games', 0)} ({scoreboard.get('pct', 0):.1f}%) | ETA: {scoreboard.get('eta_min', 0):.1f}m")
                except Exception as e:
                    print(f"Error submitting pair results: {e}")
    finally:
        labeler.close()
        if sp_pool is not None:
            sp_pool.close()


if __name__ == "__main__":
    main()
