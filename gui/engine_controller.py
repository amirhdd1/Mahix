"""
Engine Game Controller for Mahix 2.0.
Manages chess board state, move history, and dual asynchronous UCI runners:
- Latest native Mahix 2.0 C++ engine (mahix_uci.exe + auto-discovered latest NNUE)
- Stockfish 19 reference analyzer for live dual evaluation bars & telemetry comparison
"""

import atexit
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import weakref
from typing import Any, Callable, Dict, List, Optional

import chess
import chess.engine
import chess.pgn

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from engine.book.opening_book import OpeningBookManager

# Suppress transient python-chess UCI info warnings (e.g. Stockfish thread banners)
logging.getLogger("chess.engine").setLevel(logging.ERROR)

VALID_NNUE_MAGICS = (
    b"MNN1", b"MNN3", b"MNN4", b"MNN5", b"MNN6",
    b"MNN7", b"MNN8", b"MNN9", b"MN10", b"MN11",
)


def _empty_telemetry(fen: str = chess.STARTING_FEN) -> Dict[str, Any]:
    return {
        "fen": fen,
        "depth": 0,
        "seldepth": 0,
        "score": 0,
        "cp_white": 0,
        "eval_white": 0.0,
        "nodes": 0,
        "nps": 0,
        "hashfull": 0,
        "time_ms": 0,
        "pv": [],
        "pv_san": "",
        "is_mate": False,
        "mate_moves": 0,
        "best_move": None,
        "best_move_uci": "",
        "continuation_uci": "",
        "wdl": None,
    }


def _gen_sort_key(rel_path: str) -> tuple:
    name = os.path.basename(rel_path).lower()
    m = re.match(r"^mahix_nnue_scratch_gen(\d+)\.bin$", name)
    if m:
        return (0, -int(m.group(1)), name)
    m_mnn = re.match(r"^mahix_nnue_scratch_gen(\d+)_mnn\d+\.bin$", name)
    if m_mnn:
        return (1, -int(m_mnn.group(1)), name)
    m_ver = re.match(r"^mahix_nnue_v(\d+)", name)
    if m_ver:
        return (2, -int(m_ver.group(1)), name)
    return (3, 0, name)


def _is_valid_nnue_file(path: str) -> bool:
    if not path or not os.path.isfile(path):
        return False
    try:
        with open(path, "rb") as fp:
            return fp.read(4) in VALID_NNUE_MAGICS
    except Exception:
        return False


def _extract_gen_number(path: str) -> Optional[int]:
    m = re.search(r"gen(\d+)", os.path.basename(path).lower())
    return int(m.group(1)) if m else None


def discover_available_nnue_models() -> List[str]:
    """Discovers all NNUE weight binaries in models/, sorted newest generation first."""
    models_dir = os.path.join(PROJECT_ROOT, "models")
    candidates: List[str] = []
    if os.path.isdir(models_dir):
        for fname in os.listdir(models_dir):
            if fname.startswith("mahix_nnue") and fname.endswith(".bin"):
                rel = os.path.join("models", fname).replace("\\", "/")
                candidates.append(rel)
    candidates.sort(key=_gen_sort_key)
    return candidates


def discover_latest_nnue() -> str:
    """Returns absolute path to the highest-generation scratch NNUE model (or best fallback)."""
    models_dir = os.path.join(PROJECT_ROOT, "models")
    best_gen = -1
    best_path: Optional[str] = None
    if os.path.isdir(models_dir):
        for fname in os.listdir(models_dir):
            m = re.match(r"^mahix_nnue_scratch_gen(\d+)\.bin$", fname, re.IGNORECASE)
            if m:
                gen_num = int(m.group(1))
                full = os.path.join(models_dir, fname)
                if gen_num > best_gen and _is_valid_nnue_file(full):
                    best_gen = gen_num
                    best_path = full
    if best_path:
        return best_path

    for rel in discover_available_nnue_models():
        full = os.path.join(PROJECT_ROOT, rel)
        if _is_valid_nnue_file(full):
            return full
    return os.path.join(PROJECT_ROOT, "models", "mahix_nnue_scratch_gen10.bin")


def build_model_presets() -> List[Dict[str, str]]:
    """Builds curated NNUE model presets for the Web UI dropdown."""
    latest_path = discover_latest_nnue()
    latest_rel = os.path.relpath(latest_path, PROJECT_ROOT).replace("\\", "/")
    latest_gen = _extract_gen_number(latest_path)

    presets: List[Dict[str, str]] = []
    seen_paths = set()

    if latest_gen is not None:
        elo_tag = " • 2792 Elo" if latest_gen == 9 else ""
        presets.append({
            "id": "frontier_nnue",
            "label": f"Gen-{latest_gen} MNN7 (Latest{elo_tag})",
            "short": f"Gen-{latest_gen} MNN7",
            "path": latest_rel,
        })
        seen_paths.add(latest_rel)
    elif os.path.exists(latest_path):
        presets.append({
            "id": "frontier_nnue",
            "label": f"Latest NNUE ({os.path.basename(latest_path)})",
            "short": os.path.basename(latest_path),
            "path": latest_rel,
        })
        seen_paths.add(latest_rel)

    known = [
        ("gen10_mn11", "Gen-10 MN11 (Pairwise k=512)", "Gen-10 MN11", "models/mahix_nnue_scratch_gen10_mnn11_ep9.bin"),
        ("gen10_mn10", "Gen-10 MN10 (Wide k=768)", "Gen-10 MN10", "models/mahix_nnue_scratch_gen10_mnn10.bin"),
        ("gen9", "Gen-9 MNN7 (2792 Elo)", "Gen-9 MNN7", "models/mahix_nnue_scratch_gen9.bin"),
        ("gen9_mnn9", "Gen-9 MNN9 (8-Bucket)", "Gen-9 MNN9", "models/mahix_nnue_scratch_gen9_mnn9.bin"),
        ("gen8", "Gen-8 MNN7 (2714 Elo)", "Gen-8 MNN7", "models/mahix_nnue_scratch_gen8.bin"),
        ("gen7", "Gen-7 MNN7 (2683 Elo)", "Gen-7 MNN7", "models/mahix_nnue_scratch_gen7.bin"),
        ("gen6", "Gen-6 MNN7", "Gen-6 MNN7", "models/mahix_nnue_scratch_gen6.bin"),
        ("gen5", "Gen-5 k=256 MNN7", "Gen-5 MNN7", "models/mahix_nnue_scratch_gen5.bin"),
    ]
    for pid, label, short, rel in known:
        if rel in seen_paths:
            continue
        full = os.path.join(PROJECT_ROOT, rel)
        if _is_valid_nnue_file(full):
            presets.append({"id": pid, "label": label, "short": short, "path": rel})
            seen_paths.add(rel)

    return presets


def find_mahix_binary() -> Optional[str]:
    """Locates the newest native mahix_uci binary."""
    candidates = [
        os.path.join(PROJECT_ROOT, "mahix_uci.exe"),
        os.path.join(PROJECT_ROOT, "native", "mahix_uci.exe"),
        os.path.join(PROJECT_ROOT, "mahix_uci"),
        os.path.join(PROJECT_ROOT, "native", "mahix_uci"),
    ]
    existing = [p for p in candidates if os.path.isfile(p)]
    if not existing:
        return None
    existing.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return existing[0]


def find_stockfish_binary() -> Optional[str]:
    """Locates the Stockfish UCI binary under tools/stockfish or PATH."""
    preferred = os.path.join(
        PROJECT_ROOT, "tools", "stockfish", "stockfish-windows-x86-64-universal.exe"
    )
    if os.path.isfile(preferred):
        return preferred

    sf_dir = os.path.join(PROJECT_ROOT, "tools", "stockfish")
    if os.path.isdir(sf_dir):
        for fname in sorted(os.listdir(sf_dir)):
            lower = fname.lower()
            if lower.startswith("stockfish") and (lower.endswith(".exe") or "." not in lower):
                full = os.path.join(sf_dir, fname)
                if os.path.isfile(full):
                    return full

    return shutil.which("stockfish")


def _format_uci_telemetry(
    board: chess.Board,
    info: Dict[str, Any],
    fallback_move: Optional[chess.Move] = None,
) -> Dict[str, Any]:
    """Converts a python-chess InfoDict into strictly White-perspective GUI telemetry."""
    depth = int(info.get("depth", 0) or 0)
    seldepth = int(info.get("seldepth", depth) or depth)
    nodes = int(info.get("nodes", 0) or 0)
    nps = int(info.get("nps", 0) or 0)
    hashfull = int(info.get("hashfull", 0) or 0)
    t_sec = info.get("time", 0.0) or 0.0
    time_ms = int(float(t_sec) * 1000)

    is_mate = False
    mate_moves = 0
    cp_white = 0
    eval_white = 0.0

    pov_score = info.get("score")
    if pov_score is not None:
        w_score = pov_score.white()
        if w_score.is_mate():
            is_mate = True
            mate_val = w_score.mate()
            mate_moves = int(mate_val) if mate_val is not None else 0
            eval_white = 100.0 if mate_moves >= 0 else -100.0
            cp_white = 30000 if mate_moves >= 0 else -30000
        else:
            cp_white = int(w_score.score(mate_score=30000) or 0)
            eval_white = round(cp_white / 100.0, 2)

    wdl_list = None
    pov_wdl = info.get("wdl")
    if pov_wdl is not None:
        try:
            w_wdl = pov_wdl.white()
            wdl_list = [int(w_wdl.wins), int(w_wdl.draws), int(w_wdl.losses)]
        except Exception:
            wdl_list = None

    raw_pv = list(info.get("pv") or [])
    if not raw_pv and fallback_move is not None:
        raw_pv = [fallback_move]

    pv_uci: List[str] = []
    pv_san_list: List[str] = []
    sim_board = board.copy(stack=False)
    for mv in raw_pv[:10]:
        if isinstance(mv, chess.Move) and mv in sim_board.legal_moves:
            pv_uci.append(mv.uci())
            pv_san_list.append(sim_board.san(mv))
            sim_board.push(mv)
        else:
            break

    best_uci = pv_uci[0] if pv_uci else (fallback_move.uci() if fallback_move else "")
    return {
        "fen": board.fen(),
        "depth": depth,
        "seldepth": seldepth,
        "score": cp_white,
        "cp_white": cp_white,
        "eval_white": eval_white,
        "nodes": nodes,
        "nps": nps,
        "hashfull": hashfull,
        "time_ms": time_ms,
        "pv": pv_uci,
        "pv_san": " ".join(pv_san_list),
        "is_mate": is_mate,
        "mate_moves": mate_moves,
        "best_move": best_uci or None,
        "best_move_uci": best_uci,
        "continuation_uci": "",
        "wdl": wdl_list,
    }


def _make_gameover_telemetry(board: chess.Board) -> Dict[str, Any]:
    is_mate = board.is_checkmate()
    if is_mate:
        eval_w = -100.0 if board.turn == chess.WHITE else 100.0
        cp_w = -30000 if board.turn == chess.WHITE else 30000
        mate_moves = -1 if board.turn == chess.WHITE else 1
        pv_san = "Checkmate"
        wdl = [0, 0, 1000] if board.turn == chess.WHITE else [1000, 0, 0]
    else:
        eval_w = 0.0
        cp_w = 0
        mate_moves = 0
        pv_san = "Game Over (Draw)"
        wdl = [0, 1000, 0]
    return {
        "fen": board.fen(),
        "depth": 0,
        "seldepth": 0,
        "score": cp_w,
        "cp_white": cp_w,
        "eval_white": eval_w,
        "nodes": 0,
        "nps": 0,
        "hashfull": 0,
        "time_ms": 0,
        "pv": [],
        "pv_san": pv_san,
        "is_mate": is_mate,
        "mate_moves": mate_moves,
        "best_move": None,
        "best_move_uci": "",
        "continuation_uci": "",
        "wdl": wdl,
    }


class MoveRecord:
    def __init__(self, move: chess.Move, san: str, fen_before: str, eval_score: Optional[int] = None):
        self.move = move
        self.san = san
        self.fen_before = fen_before
        self.eval_score = eval_score  # centipawns (from White's perspective)


class UCIProcessRunner:
    """
    Manages a persistent UCI subprocess on one dedicated worker thread.
    Supports instant non-blocking cancellation and job coalescing so rapid
    board clicks or history navigation never freeze the server or queue up stale searches.
    """

    def __init__(self, name: str, binary_path: Optional[str], options: Optional[Dict[str, Any]] = None):
        self.name = name
        self.binary_path = binary_path
        self._desired_options: Dict[str, Any] = dict(options or {})
        self._dirty_options: Dict[str, Any] = {}
        self._needs_reconfig = False

        self._cond = threading.Condition()
        self._worker: Optional[threading.Thread] = None
        self._engine: Optional[chess.engine.SimpleEngine] = None
        self._pending_job: Optional[Dict[str, Any]] = None
        self._job_gen: int = 0
        self._active_analysis: Optional[chess.engine.SimpleAnalysisResult] = None
        self._shutting_down = False

        self.is_running = False
        self.is_ready = False
        self.engine_id_name = name
        self.last_error = ""

    def ensure_started(self) -> bool:
        """Idempotently launches the dedicated worker thread."""
        if not self.binary_path or not os.path.isfile(self.binary_path):
            return False
        with self._cond:
            if self._shutting_down:
                return False
            if self._worker is None or not self._worker.is_alive():
                self._worker = threading.Thread(
                    target=self._worker_loop,
                    name=f"UCI-{self.name}",
                    daemon=True,
                )
                self._worker.start()
            return True

    def current_gen(self) -> int:
        with self._cond:
            return self._job_gen

    def submit(
        self,
        board: chess.Board,
        limit: chess.engine.Limit,
        game_token: Any,
        on_info: Optional[Callable[[int, chess.Board, Dict[str, Any]], None]] = None,
        on_complete: Optional[Callable[[int, chess.Board, Any, Optional[Dict[str, Any]]], None]] = None,
        job_type: str = "analysis",
    ) -> int:
        """Queues the latest board job and immediately interrupts any older in-flight search."""
        if not self.ensure_started():
            return self.current_gen()

        board_copy = board.copy(stack=True)
        with self._cond:
            if self._shutting_down:
                return self._job_gen
            self._job_gen += 1
            gen = self._job_gen
            self._pending_job = {
                "gen": gen,
                "board": board_copy,
                "limit": limit,
                "game_token": game_token,
                "on_info": on_info,
                "on_complete": on_complete,
                "job_type": job_type,
            }
            active = self._active_analysis
            self._cond.notify_all()

        if active is not None:
            try:
                active.stop()
            except Exception:
                pass
        return gen

    def cancel(self) -> int:
        """Cancels any pending or active search without blocking."""
        with self._cond:
            self._job_gen += 1
            gen = self._job_gen
            self._pending_job = None
            active = self._active_analysis
            self._cond.notify_all()

        if active is not None:
            try:
                active.stop()
            except Exception:
                pass
        return gen

    def force_finish_current(self):
        """Stops active search so it finishes immediately with its best move (preserving job_gen)."""
        with self._cond:
            active = self._active_analysis
        if active is not None:
            try:
                active.stop()
            except Exception:
                pass

    def reconfigure(self, options: Dict[str, Any]):
        """Updates UCI options, interrupts any active search, and applies changes safely."""
        with self._cond:
            self._desired_options.update(options)
            self._dirty_options.update(options)
            self._needs_reconfig = True
            self._job_gen += 1
            self._pending_job = None
            active = self._active_analysis
            self._cond.notify_all()

        if active is not None:
            try:
                active.stop()
            except Exception:
                pass

    def shutdown(self):
        """Cleanly stops and terminates the UCI subprocess."""
        with self._cond:
            self._shutting_down = True
            self._job_gen += 1
            self._pending_job = None
            active = self._active_analysis
            worker = self._worker
            self._cond.notify_all()

        if active is not None:
            try:
                active.stop()
            except Exception:
                pass

        if worker is not None and worker.is_alive() and threading.current_thread() is not worker:
            worker.join(timeout=1.5)

        engine = self._engine
        self._engine = None
        self.is_running = False
        self.is_ready = False
        if engine is not None:
            try:
                engine.quit()
            except Exception:
                try:
                    engine.close()
                except Exception:
                    pass

    def _open_engine(self, options_snapshot: Dict[str, Any]) -> chess.engine.SimpleEngine:
        kwargs: Dict[str, Any] = {}
        if os.name == "nt" and hasattr(subprocess, "CREATE_NO_WINDOW"):
            kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
        engine = chess.engine.SimpleEngine.popen_uci(self.binary_path, **kwargs)
        self.engine_id_name = engine.id.get("name", self.name) or self.name
        self._apply_options(engine, options_snapshot)
        return engine

    def _apply_options(self, engine: chess.engine.SimpleEngine, opts: Dict[str, Any]):
        to_apply: Dict[str, Any] = {}
        for k, v in opts.items():
            if v is None:
                continue
            if k in engine.options:
                if k == "SyzygyPath" and (not v or v == "<empty>" or not os.path.isdir(str(v))):
                    continue
                if k == "EvalFile" and (not v or not os.path.isfile(str(v))):
                    continue
                to_apply[k] = v
        if to_apply:
            engine.configure(to_apply)
        engine.ping()

    def _close_engine(self):
        engine = self._engine
        self._engine = None
        self.is_ready = False
        if engine is not None:
            try:
                engine.quit()
            except Exception:
                try:
                    engine.close()
                except Exception:
                    pass

    def _worker_loop(self):
        try:
            with self._cond:
                init_opts = dict(self._desired_options)
                self._needs_reconfig = False
                self._dirty_options.clear()

            try:
                self._engine = self._open_engine(init_opts)
                self.is_ready = True
                self.last_error = ""
            except Exception as exc:
                self.last_error = str(exc)
                self.is_ready = False
                return

            while True:
                job: Optional[Dict[str, Any]] = None
                reconfig_opts: Optional[Dict[str, Any]] = None

                with self._cond:
                    while (
                        not self._shutting_down
                        and not self._needs_reconfig
                        and self._pending_job is None
                    ):
                        self._cond.wait()

                    if self._shutting_down:
                        break

                    if self._needs_reconfig:
                        reconfig_opts = dict(self._dirty_options or self._desired_options)
                        self._dirty_options.clear()
                        self._needs_reconfig = False
                    elif self._pending_job is not None:
                        job = self._pending_job
                        self._pending_job = None

                # Ensure engine handle is open (auto-respawn after unexpected termination)
                if self._engine is None:
                    with self._cond:
                        if self._shutting_down:
                            break
                        respawn_opts = dict(self._desired_options)
                        self._needs_reconfig = False
                        self._dirty_options.clear()
                    try:
                        self._engine = self._open_engine(respawn_opts)
                        self.is_ready = True
                        self.last_error = ""
                        reconfig_opts = None
                    except Exception as exc:
                        self.last_error = str(exc)
                        self.is_ready = False
                        time.sleep(0.25)
                        continue

                if reconfig_opts is not None:
                    try:
                        self._apply_options(self._engine, reconfig_opts)
                    except (chess.engine.EngineTerminatedError, chess.engine.EngineError, OSError) as exc:
                        self.last_error = str(exc)
                        self._close_engine()
                    continue

                if job is None:
                    continue

                with self._cond:
                    if self._shutting_down or job["gen"] != self._job_gen:
                        continue

                last_info: Optional[Dict[str, Any]] = None
                best_move_res: Any = None
                try:
                    with self._engine.analysis(
                        job["board"],
                        job["limit"],
                        game=job["game_token"],
                    ) as analysis:
                        with self._cond:
                            self._active_analysis = analysis
                            self.is_running = True
                            stale_immediately = self._shutting_down or (job["gen"] != self._job_gen)

                        if stale_immediately:
                            try:
                                analysis.stop()
                            except Exception:
                                pass
                        else:
                            for info in analysis:
                                with self._cond:
                                    stale = self._shutting_down or (job["gen"] != self._job_gen)
                                if stale:
                                    try:
                                        analysis.stop()
                                    except Exception:
                                        pass
                                    break
                                if "score" in info and "depth" in info:
                                    last_info = info
                                    if job["on_info"] is not None:
                                        try:
                                            job["on_info"](job["gen"], job["board"], info)
                                        except Exception:
                                            pass

                        try:
                            best_move_res = analysis.wait()
                        except Exception:
                            best_move_res = None
                except (chess.engine.EngineTerminatedError, chess.engine.EngineError, OSError) as exc:
                    self.last_error = str(exc)
                    self._close_engine()
                except Exception as exc:
                    self.last_error = str(exc)
                finally:
                    with self._cond:
                        self._active_analysis = None
                        self.is_running = False

                with self._cond:
                    should_deliver = (not self._shutting_down) and (job["gen"] == self._job_gen)

                if should_deliver and job["on_complete"] is not None:
                    try:
                        job["on_complete"](job["gen"], job["board"], best_move_res, last_info)
                    except Exception:
                        pass
        finally:
            self._close_engine()


def _cleanup_controller(ref: "weakref.ref[EngineGameController]") -> None:
    ctrl = ref()
    if ctrl is not None:
        ctrl.shutdown()


class EngineGameController:
    """Controls game flow, opening book lookup, and dual Mahix + Stockfish UCI workers."""

    def __init__(self):
        self.board = chess.Board()
        self.root_fen = chess.STARTING_FEN
        self.history: List[MoveRecord] = []
        self.view_ply: Optional[int] = None

        # Game mode: "analysis", "human_vs_engine", "engine_vs_human", "human_vs_human", "engine_vs_engine"
        self.game_mode = "human_vs_engine"
        self.human_color = chess.WHITE

        # Analysis & Play parameters
        self.is_analyzing = True
        self.infinite_analysis = False
        self.use_book = True

        self.default_model_path = discover_latest_nnue()
        self.model_path = self.default_model_path
        self.evaluator_type = "frontier_nnue"

        self.time_limit: float = 0.5        # seconds per move in play modes
        self.max_depth: int = 32            # max search depth in play modes
        self.analysis_depth: int = 26       # bounded analysis depth unless infinite_analysis=True
        self.analysis_time_limit: float = 3.5

        self.sf_enabled: bool = True
        self.sf_analysis_depth: int = 24
        self.sf_analysis_time_limit: float = 3.5

        # Allocate 2 threads to Mahix and 2 threads to Stockfish (4 of 8 cores total)
        self.threads: int = 2
        self.sf_threads: int = 2
        self.hash_size_mb: int = 128
        self.sf_hash_size_mb: int = 128

        self.state_lock = threading.RLock()
        self._game_token = object()
        self._play_gen: int = 0
        self._engines_started: bool = False
        self._mahix_playing: bool = False
        self.is_searching: bool = False
        self.is_sf_searching: bool = False
        self.is_evaluator_loaded: bool = False

        # Polyglot opening book (loaded safely and quickly in <1ms)
        self.book: Optional[OpeningBookManager] = None
        try:
            self.book = OpeningBookManager()
        except Exception:
            self.book = None

        syzygy_dir = os.path.join(PROJECT_ROOT, "data", "syzygy")
        syzygy_opt = syzygy_dir if os.path.isdir(syzygy_dir) else None

        mahix_opts: Dict[str, Any] = {
            "Threads": self.threads,
            "Hash": self.hash_size_mb,
            "EvalFile": self.model_path,
            "OwnBook": False,
        }
        sf_opts: Dict[str, Any] = {
            "Threads": self.sf_threads,
            "Hash": self.sf_hash_size_mb,
            "UCI_ShowWDL": True,
        }
        if syzygy_opt:
            mahix_opts["SyzygyPath"] = syzygy_opt
            sf_opts["SyzygyPath"] = syzygy_opt

        self.mahix_runner = UCIProcessRunner("Mahix", find_mahix_binary(), mahix_opts)
        self.sf_runner = UCIProcessRunner("Stockfish", find_stockfish_binary(), sf_opts)
        self.sf_available = bool(
            self.sf_runner.binary_path and os.path.isfile(self.sf_runner.binary_path)
        )

        # Latest telemetry dicts (atomically swapped on update)
        self.last_telemetry: Dict[str, Any] = _empty_telemetry(self.board.fen())
        self.sf_telemetry: Dict[str, Any] = _empty_telemetry(self.board.fen())

        # Event callbacks
        self.on_move_callback: Optional[Callable[[chess.Move, str], None]] = None
        self.on_telemetry_callback: Optional[Callable[[Dict[str, Any]], None]] = None
        self.on_status_callback: Optional[Callable[[str], None]] = None
        self.on_evaluator_loaded_callback: Optional[Callable[[], None]] = None

        atexit.register(_cleanup_controller, weakref.ref(self))

    # ----------------- Discovery & Model Helpers -----------------

    def find_available_models(self) -> List[str]:
        """Finds all available NNUE binary weights inside the repository."""
        return discover_available_nnue_models()

    def get_available_presets(self) -> List[Dict[str, str]]:
        """Returns model preset options for the Web GUI selector."""
        return build_model_presets()

    def get_model_label(self) -> str:
        """Returns a concise human-readable label for the active Mahix NNUE model."""
        for preset in build_model_presets():
            if preset["id"] == self.evaluator_type:
                return preset["short"]
            full_preset = os.path.abspath(os.path.join(PROJECT_ROOT, preset["path"]))
            if os.path.abspath(self.model_path) == full_preset:
                return preset["short"]
        gen = _extract_gen_number(self.model_path)
        if gen is not None:
            return f"Gen-{gen} NNUE"
        return os.path.basename(self.model_path)

    def _resolve_model_path(self, evaluator_type: str, model_path: Optional[str] = None) -> str:
        if model_path:
            cand = model_path if os.path.isabs(model_path) else os.path.join(PROJECT_ROOT, model_path)
            if _is_valid_nnue_file(cand):
                return cand
        for preset in build_model_presets():
            if preset["id"] == evaluator_type:
                cand = os.path.join(PROJECT_ROOT, preset["path"])
                if _is_valid_nnue_file(cand):
                    return cand
        return discover_latest_nnue()

    # ----------------- Lifecycle & Configuration -----------------

    def load_evaluator_async(self, on_complete: Optional[Callable[[], None]] = None):
        """Starts both UCI processes asynchronously without blocking server startup."""
        self._engines_started = True

        def loader():
            mahix_started = self.mahix_runner.ensure_started()
            if self.sf_enabled and self.sf_available:
                self.sf_runner.ensure_started()

            deadline = time.time() + 4.0
            while mahix_started and not self.mahix_runner.is_ready and time.time() < deadline:
                if self.mahix_runner.last_error:
                    break
                time.sleep(0.02)

            self.is_evaluator_loaded = True
            self._sync_evaluators(force_mahix=True, force_sf=True)
            if on_complete:
                try:
                    on_complete()
                except Exception:
                    pass

            if self.on_evaluator_loaded_callback:
                try:
                    self.on_evaluator_loaded_callback()
                except Exception:
                    pass

        threading.Thread(target=loader, daemon=True).start()

    def set_evaluator_config(self, evaluator_type: str, model_path: Optional[str] = None):
        """Switches Mahix NNUE weights on the fly via UCI setoption EvalFile."""
        resolved = self._resolve_model_path(evaluator_type, model_path)
        with self.state_lock:
            self._play_gen += 1
            self.evaluator_type = evaluator_type
            self.model_path = resolved
            self._mahix_playing = False
            self.is_searching = False

        if self._engines_started:
            self.mahix_runner.reconfigure({"EvalFile": resolved})
            self._sync_evaluators(force_mahix=True, force_sf=False)

    def set_sf_enabled(self, enabled: bool):
        """Enables or disables live Stockfish 19 dual analysis."""
        with self.state_lock:
            self.sf_enabled = bool(enabled) and self.sf_available
            if not self.sf_enabled:
                self.is_sf_searching = False
                self.sf_runner.cancel()
                return
        if self._engines_started:
            self._sync_evaluators(force_mahix=False, force_sf=True)

    def set_infinite_analysis(self, enabled: bool):
        """Switches between bounded fast analysis and unlimited infinite analysis."""
        with self.state_lock:
            self.infinite_analysis = bool(enabled)
        if self._engines_started:
            self._sync_evaluators(force_mahix=True, force_sf=True)

    def stop_search(self):
        """Immediately halts any active Mahix search without blocking."""
        with self.state_lock:
            self._play_gen += 1
            self._mahix_playing = False
            self.is_searching = False
        self.mahix_runner.cancel()

    def shutdown(self):
        """Terminates all managed UCI engine subprocesses."""
        self.stop_search()
        self.is_sf_searching = False
        try:
            self.mahix_runner.shutdown()
        except Exception:
            pass
        try:
            self.sf_runner.shutdown()
        except Exception:
            pass
        if self.book is not None:
            try:
                self.book.close()
            except Exception:
                pass

    # ----------------- Game & Board State Operations -----------------

    def new_game(self, fen: Optional[str] = None):
        """Starts a fresh game from starting position or custom FEN."""
        with self.state_lock:
            self._play_gen += 1
            self._mahix_playing = False
            self.is_searching = False
            self.mahix_runner.cancel()
            if self.sf_enabled:
                self.sf_runner.cancel()
            self._game_token = object()
            if fen:
                self.board = chess.Board(fen)
                self.root_fen = fen
            else:
                self.board = chess.Board()
                self.root_fen = chess.STARTING_FEN
            self.history.clear()
            self.view_ply = None
            cur_fen = self.board.fen()
            self.last_telemetry = _empty_telemetry(cur_fen)
            self.sf_telemetry = _empty_telemetry(cur_fen)

        self._sync_evaluators(force_mahix=True, force_sf=True)

    def set_fen(self, fen: str) -> bool:
        """Sets a custom FEN position."""
        try:
            b = chess.Board(fen)
        except Exception:
            return False

        with self.state_lock:
            self._play_gen += 1
            self._mahix_playing = False
            self.is_searching = False
            self.mahix_runner.cancel()
            if self.sf_enabled:
                self.sf_runner.cancel()
            self._game_token = object()
            self.board = b
            self.root_fen = fen
            self.history.clear()
            self.view_ply = None
            cur_fen = self.board.fen()
            self.last_telemetry = _empty_telemetry(cur_fen)
            self.sf_telemetry = _empty_telemetry(cur_fen)

        self._sync_evaluators(force_mahix=True, force_sf=True)
        return True

    def set_mode(self, mode: str):
        """Switches between analysis and play modes cleanly."""
        with self.state_lock:
            self._play_gen += 1
            self._mahix_playing = False
            self.is_searching = False
            self.mahix_runner.cancel()
            self.game_mode = mode
            if mode == "human_vs_engine":
                self.human_color = chess.WHITE
            elif mode == "engine_vs_human":
                self.human_color = chess.BLACK

        self._sync_evaluators(force_mahix=True, force_sf=True)

    # ----------------- Move History Navigation -----------------

    def get_view_board(self) -> chess.Board:
        """Returns the board representing the currently viewed historical ply or live board."""
        with self.state_lock:
            if self.view_ply is None or self.view_ply >= len(self.history):
                return self.board.copy(stack=True)
            b = chess.Board(self.root_fen)
            for i in range(self.view_ply):
                b.push(self.history[i].move)
            return b

    def get_view_last_move(self) -> Optional[chess.Move]:
        """Returns the last move leading to the current view_ply."""
        with self.state_lock:
            if self.view_ply is None or self.view_ply >= len(self.history):
                return self.history[-1].move if self.history else None
            if 0 < self.view_ply <= len(self.history):
                return self.history[self.view_ply - 1].move
            return None

    def goto_start(self) -> chess.Board:
        with self.state_lock:
            self.view_ply = 0
        self._on_view_changed()
        return self.get_view_board()

    def step_backward(self) -> chess.Board:
        with self.state_lock:
            cur = len(self.history) if self.view_ply is None else self.view_ply
            self.view_ply = max(0, cur - 1)
        self._on_view_changed()
        return self.get_view_board()

    def step_forward(self) -> chess.Board:
        with self.state_lock:
            cur = len(self.history) if self.view_ply is None else self.view_ply
            new_ply = min(len(self.history), cur + 1)
            self.view_ply = None if new_ply >= len(self.history) else new_ply
        self._on_view_changed()
        return self.get_view_board()

    def goto_end(self) -> chess.Board:
        with self.state_lock:
            self.view_ply = None
        self._on_view_changed()
        return self.get_view_board()

    def goto_ply(self, ply: int) -> chess.Board:
        with self.state_lock:
            if ply >= len(self.history):
                self.view_ply = None
            else:
                self.view_ply = max(0, ply)
        self._on_view_changed()
        return self.get_view_board()

    def _on_view_changed(self):
        self._sync_evaluators(force_mahix=True, force_sf=True)

    # ----------------- Game Control & Movement -----------------

    def is_engine_turn(self) -> bool:
        """Checks if Mahix should move based on current game mode and live board turn."""
        if self.board.is_game_over():
            return False
        if self.game_mode == "analysis":
            return False
        if self.game_mode == "human_vs_engine":
            return self.board.turn != self.human_color
        if self.game_mode == "engine_vs_human":
            return self.board.turn == self.human_color
        if self.game_mode == "engine_vs_engine":
            return True
        return False

    def make_human_move(self, move: chess.Move) -> bool:
        """Executes a user move on the board (branching if viewing history)."""
        cb_info = None
        with self.state_lock:
            is_live_view = self.view_ply is None or self.view_ply >= len(self.history)
            if self._mahix_playing and self.is_engine_turn() and is_live_view:
                return False

            target_board = self.board if is_live_view else self.get_view_board()
            if move not in target_board.legal_moves:
                return False

            self._play_gen += 1
            self._mahix_playing = False
            self.is_searching = False
            self.mahix_runner.cancel()

            if not is_live_view and self.view_ply is not None:
                self.board = target_board
                self.history = self.history[:self.view_ply]
                self.view_ply = None

            fen_before = self.board.fen()
            san = self.board.san(move)
            self.board.push(move)
            self.history.append(MoveRecord(move, san, fen_before))

            self._reset_telemetry_for_position(self.board.fen(), reset_eval=False)
            cb_info = (move, san)

        if self.on_move_callback and cb_info is not None:
            try:
                self.on_move_callback(*cb_info)
            except Exception:
                pass

        self._sync_evaluators(force_mahix=True, force_sf=True)
        return True

    def undo_move(self) -> bool:
        """Takes back the last 2 plies against engine, or 1 ply in analysis/HvH."""
        with self.state_lock:
            self._play_gen += 1
            self._mahix_playing = False
            self.is_searching = False
            self.mahix_runner.cancel()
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

            self._reset_telemetry_for_position(self.board.fen(), reset_eval=False)

        self._sync_evaluators(force_mahix=True, force_sf=True)
        return True

    def apply_best_move(self, engine: str = "mahix") -> Optional[chess.Move]:
        """Applies the current best move from either Mahix or Stockfish onto the board."""
        telem = self.sf_telemetry if engine == "sf" else self.last_telemetry
        board = self.get_view_board()
        best_uci = telem.get("best_move_uci") or telem.get("best_move")
        if not best_uci and telem.get("pv"):
            best_uci = telem["pv"][0]

        best: Optional[chess.Move] = None
        if best_uci:
            try:
                best = best_uci if isinstance(best_uci, chess.Move) else chess.Move.from_uci(str(best_uci))
            except Exception:
                best = None

        if best is not None and best in board.legal_moves:
            self.make_human_move(best)
            return best
        return None

    def trigger_engine_move(self):
        """Stops thinking immediately to play now if thinking, or forces an engine move."""
        with self.state_lock:
            if self.board.is_game_over():
                return
            if self._mahix_playing:
                self.mahix_runner.force_finish_current()
                return
        self._engines_started = True
        self._start_engine_move_search()

    def start_analysis(self, target_board: Optional[chess.Board] = None):
        """Starts or refreshes dual analysis on the current view board."""
        self._engines_started = True
        with self.state_lock:
            self.is_analyzing = True
        self._sync_evaluators(force_mahix=True, force_sf=True)

    # ----------------- Dual Search Coordination -----------------

    def _reset_telemetry_for_position(self, fen: str, reset_eval: bool = False):
        for attr in ("last_telemetry", "sf_telemetry"):
            cur = getattr(self, attr)
            nxt = _empty_telemetry(fen)
            if not reset_eval and cur:
                nxt["eval_white"] = cur.get("eval_white", 0.0)
                nxt["cp_white"] = cur.get("cp_white", 0)
                nxt["is_mate"] = cur.get("is_mate", False)
                nxt["mate_moves"] = cur.get("mate_moves", 0)
                nxt["wdl"] = cur.get("wdl")
            setattr(self, attr, nxt)

    def _check_engine_turn(self):
        if self.is_engine_turn() and not self._mahix_playing:
            self._engines_started = True
            self._start_engine_move_search()

    def _analysis_limit(self, is_sf: bool) -> chess.engine.Limit:
        if self.infinite_analysis and self.game_mode == "analysis":
            return chess.engine.Limit()
        if is_sf:
            return chess.engine.Limit(time=self.sf_analysis_time_limit, depth=self.sf_analysis_depth)
        return chess.engine.Limit(time=self.analysis_time_limit, depth=self.analysis_depth)

    def _sync_evaluators(self, force_mahix: bool = False, force_sf: bool = False):
        """Synchronizes Stockfish 19 and Mahix 2.0 workers to the current board/view state."""
        with self.state_lock:
            view_board = self.get_view_board()
            view_fen = view_board.fen()
            is_viewing_history = self.view_ply is not None and self.view_ply < len(self.history)
            mode = self.game_mode
            game_token = self._game_token
            is_game_over = view_board.is_game_over()
            wants_move = (not is_viewing_history) and self.is_engine_turn()

        if is_game_over:
            self.mahix_runner.cancel()
            self.sf_runner.cancel()
            over_telem = _make_gameover_telemetry(view_board)
            with self.state_lock:
                self._mahix_playing = False
                self.is_searching = False
                self.is_sf_searching = False
                self.last_telemetry = dict(over_telem)
                self.sf_telemetry = dict(over_telem)
            if self.on_status_callback:
                self.on_status_callback(self.get_game_status_text())
            return

        # 1. Stockfish 19 reference analysis (tracks view_board whenever enabled & started)
        if self._engines_started and self.sf_enabled and self.sf_available:
            sf_needs = (
                force_sf
                or self.sf_telemetry.get("fen") != view_fen
                or (not self.is_sf_searching and self.sf_telemetry.get("depth", 0) == 0)
            )
            if sf_needs:
                sf_limit = (
                    self._analysis_limit(is_sf=True)
                    if (mode == "analysis" or is_viewing_history)
                    else chess.engine.Limit(time=min(self.sf_analysis_time_limit, 2.5), depth=22)
                )
                self._submit_sf_analysis(view_board, sf_limit, game_token)
        elif not self.sf_enabled:
            self.is_sf_searching = False
            self.sf_runner.cancel()

        # 2. Mahix 2.0 (plays move if engine turn on live board, else computes live eval/analysis)
        if wants_move:
            if self._engines_started:
                if not self._mahix_playing:
                    self._start_engine_move_search()
            return

        if mode == "analysis" and not self.is_analyzing:
            self.mahix_runner.cancel()
            with self.state_lock:
                self.is_searching = False
            return

        if not self._engines_started:
            return

        mahix_needs = (
            force_mahix
            or self.last_telemetry.get("fen") != view_fen
            or (not self.is_searching and self.last_telemetry.get("depth", 0) == 0)
        )
        if mahix_needs:
            if mode == "analysis" or is_viewing_history:
                mhx_limit = self._analysis_limit(is_sf=False)
            else:
                mhx_limit = chess.engine.Limit(time=min(self.analysis_time_limit, 1.5), depth=22)
            self._submit_mahix_analysis(view_board, mhx_limit, game_token)

    def _submit_sf_analysis(self, board: chess.Board, limit: chess.engine.Limit, game_token: Any):
        target_fen = board.fen()
        self.is_sf_searching = True

        def on_info(_gen: int, b: chess.Board, info: Dict[str, Any]):
            if self.get_view_board().fen() != target_fen:
                return
            self.sf_telemetry = _format_uci_telemetry(b, info)

        def on_complete(_gen: int, b: chess.Board, _best_res: Any, last_info: Optional[Dict[str, Any]]):
            self.is_sf_searching = False
            if last_info is not None and self.get_view_board().fen() == target_fen:
                self.sf_telemetry = _format_uci_telemetry(b, last_info)

        self.sf_runner.submit(
            board=board,
            limit=limit,
            game_token=game_token,
            on_info=on_info,
            on_complete=on_complete,
            job_type="sf_analysis",
        )

    def _submit_mahix_analysis(self, board: chess.Board, limit: chess.engine.Limit, game_token: Any):
        target_fen = board.fen()
        with self.state_lock:
            self.is_searching = True
            self._mahix_playing = False

        if self.on_status_callback:
            self.on_status_callback("Analyzing with Mahix...")

        def on_info(_gen: int, b: chess.Board, info: Dict[str, Any]):
            if self.get_view_board().fen() != target_fen:
                return
            telem = _format_uci_telemetry(b, info)
            self.last_telemetry = telem
            if self.on_telemetry_callback:
                try:
                    self.on_telemetry_callback(telem)
                except Exception:
                    pass

        def on_complete(_gen: int, b: chess.Board, best_res: Any, last_info: Optional[Dict[str, Any]]):
            with self.state_lock:
                self.is_searching = False
            if last_info is not None and self.get_view_board().fen() == target_fen:
                fallback = getattr(best_res, "move", None)
                telem = _format_uci_telemetry(b, last_info, fallback_move=fallback)
                self.last_telemetry = telem
                if self.on_telemetry_callback:
                    try:
                        self.on_telemetry_callback(telem)
                    except Exception:
                        pass
            if self.on_status_callback:
                self.on_status_callback("Analysis Complete")

        self.mahix_runner.submit(
            board=board,
            limit=limit,
            game_token=game_token,
            on_info=on_info,
            on_complete=on_complete,
            job_type="analysis",
        )

    def _start_engine_move_search(self):
        """Executes a competitive Mahix move search via native UCI without blocking HTTP threads."""
        book_cb = None
        book_mode = None

        with self.state_lock:
            if self.board.is_game_over():
                return
            self._play_gen += 1
            my_play_gen = self._play_gen
            search_board = self.board.copy(stack=True)
            search_fen = search_board.fen()
            game_token = self._game_token

            # Optional fast opening book lookup for moves 1-12
            if self.use_book and self.book is not None and search_board.fullmove_number <= 12:
                book_move = self.book.get_book_move(search_board)
                if book_move is not None and book_move in search_board.legal_moves:
                    san = self.board.san(book_move)
                    self.board.push(book_move)
                    self.history.append(MoveRecord(book_move, san, search_fen, None))
                    self._mahix_playing = False
                    self.is_searching = False
                    self._reset_telemetry_for_position(self.board.fen(), reset_eval=False)
                    book_cb = (book_move, san)
                    book_mode = self.game_mode

            if book_cb is None:
                self._mahix_playing = True
                self.is_searching = True

        if book_cb is not None:
            if self.on_move_callback:
                try:
                    self.on_move_callback(*book_cb)
                except Exception:
                    pass
            if self.on_status_callback:
                try:
                    self.on_status_callback("Book move played")
                except Exception:
                    pass
            self._sync_after_engine_move(book_mode or self.game_mode, force_mahix_eval=True)
            return

        if self.on_status_callback:
            self.on_status_callback("Mahix is thinking...")

        def on_info(_gen: int, b: chess.Board, info: Dict[str, Any]):
            if my_play_gen != self._play_gen:
                return
            if self.get_view_board().fen() != search_fen:
                return
            telem = _format_uci_telemetry(b, info)
            self.last_telemetry = telem
            if self.on_telemetry_callback:
                try:
                    self.on_telemetry_callback(telem)
                except Exception:
                    pass

        def on_complete(_gen: int, b: chess.Board, best_res: Any, last_info: Optional[Dict[str, Any]]):
            pushed_move: Optional[chess.Move] = None
            pushed_san: str = ""
            next_mode: str = "analysis"
            need_eval_refresh = False

            with self.state_lock:
                self._mahix_playing = False
                self.is_searching = False
                if my_play_gen != self._play_gen or self.board.fen() != search_fen or self.board.is_game_over():
                    return

                legals = list(self.board.legal_moves)
                if not legals:
                    return

                candidate = getattr(best_res, "move", None)
                if candidate is None or candidate not in legals:
                    if last_info and last_info.get("pv"):
                        pv0 = last_info["pv"][0]
                        if pv0 in legals:
                            candidate = pv0
                if candidate is None or candidate not in legals:
                    candidate = legals[0]

                pushed_move = candidate
                pushed_san = self.board.san(pushed_move)

                final_telem = _format_uci_telemetry(b, last_info or {}, fallback_move=pushed_move)
                self.board.push(pushed_move)
                self.history.append(MoveRecord(pushed_move, pushed_san, search_fen, final_telem["cp_white"]))

                # Prepare telemetry for the resulting position (keep fresh eval & PV[1:] if valid)
                next_fen = self.board.fen()
                nxt = _empty_telemetry(next_fen)
                nxt["eval_white"] = final_telem["eval_white"]
                nxt["cp_white"] = final_telem["cp_white"]
                nxt["is_mate"] = final_telem["is_mate"]
                nxt["mate_moves"] = final_telem["mate_moves"]
                nxt["depth"] = max(1, final_telem["depth"] - 1) if final_telem["depth"] else 0
                nxt["nodes"] = final_telem["nodes"]
                nxt["nps"] = final_telem["nps"]

                raw_pv = list((last_info or {}).get("pv") or [])
                if len(raw_pv) >= 2 and raw_pv[0] == pushed_move:
                    reply_uci: List[str] = []
                    reply_san: List[str] = []
                    sim_b = self.board.copy(stack=False)
                    for mv in raw_pv[1:10]:
                        if isinstance(mv, chess.Move) and mv in sim_b.legal_moves:
                            reply_uci.append(mv.uci())
                            reply_san.append(sim_b.san(mv))
                            sim_b.push(mv)
                        else:
                            break
                    if reply_uci:
                        nxt["pv"] = reply_uci
                        nxt["pv_san"] = " ".join(reply_san)
                        nxt["best_move_uci"] = reply_uci[0]
                        nxt["best_move"] = reply_uci[0]
                self.last_telemetry = nxt
                next_mode = self.game_mode
                need_eval_refresh = (
                    next_mode in ("human_vs_engine", "engine_vs_human")
                    and not self.board.is_game_over()
                )

            if self.on_move_callback and pushed_move is not None:
                try:
                    self.on_move_callback(pushed_move, pushed_san)
                except Exception:
                    pass
            if self.on_status_callback:
                try:
                    self.on_status_callback("Ready")
                except Exception:
                    pass

            self._sync_after_engine_move(next_mode, force_mahix_eval=need_eval_refresh)

        if self._engines_started and self.sf_enabled and self.sf_available and self.sf_telemetry.get("fen") != search_fen:
            self._submit_sf_analysis(
                search_board,
                chess.engine.Limit(time=min(self.sf_analysis_time_limit, 2.5), depth=22),
                game_token,
            )

        limit = chess.engine.Limit(time=self.time_limit, depth=self.max_depth)
        self.mahix_runner.submit(
            board=search_board,
            limit=limit,
            game_token=game_token,
            on_info=on_info,
            on_complete=on_complete,
            job_type="play",
        )

    def _sync_after_engine_move(self, mode: str, force_mahix_eval: bool = True):
        """Updates Stockfish and Mahix eval bars onto the post-move position and chains engine_vs_engine."""
        if mode == "engine_vs_engine" and not self.board.is_game_over():
            self._sync_evaluators(force_mahix=False, force_sf=True)

            def schedule_next():
                time.sleep(0.25)
                if (
                    self.game_mode == "engine_vs_engine"
                    and self.is_engine_turn()
                    and not self._mahix_playing
                ):
                    self._start_engine_move_search()

            threading.Thread(target=schedule_next, daemon=True).start()
        else:
            self._sync_evaluators(force_mahix=force_mahix_eval, force_sf=True)

    # ----------------- Helpers & PGN -----------------

    def get_eval_diff(self) -> Optional[float]:
        """Returns (Mahix eval - SF eval) in pawns when both evaluated the live view position."""
        view_fen = self.get_view_board().fen()
        m = self.last_telemetry
        s = self.sf_telemetry
        if (
            not self.sf_enabled
            or m.get("fen") != view_fen
            or s.get("fen") != view_fen
            or m.get("depth", 0) <= 0
            or s.get("depth", 0) <= 0
            or m.get("is_mate")
            or s.get("is_mate")
        ):
            return None
        return round(float(m.get("eval_white", 0.0)) - float(s.get("eval_white", 0.0)), 2)

    def get_game_status_text(self) -> str:
        """Returns human-readable game outcome or turn status."""
        if self.board.is_checkmate():
            winner = "Black" if self.board.turn == chess.WHITE else "White"
            return f"Checkmate! {winner} wins!"
        if self.board.is_stalemate():
            return "Draw by Stalemate (1/2-1/2)"
        if self.board.is_insufficient_material():
            return "Draw by Insufficient Material (1/2-1/2)"
        if self.board.can_claim_threefold_repetition():
            return "Draw by Threefold Repetition (1/2-1/2)"
        if self.board.can_claim_fifty_moves():
            return "Draw by 50-Move Rule (1/2-1/2)"
        turn_name = "White" if self.board.turn == chess.WHITE else "Black"
        if self.board.is_check():
            return f"Check! {turn_name} to move"
        return f"{turn_name} to move"

    def export_pgn(self) -> str:
        """Generates PGN text for the current game."""
        game = chess.pgn.Game()
        game.headers["Event"] = "Mahix 2.0 Web Arena"
        game.headers["Site"] = "Local Web GUI"
        game.headers["Date"] = time.strftime("%Y.%m.%d")
        game.headers["Round"] = "1"
        model_tag = self.get_model_label()
        if self.game_mode == "analysis":
            game.headers["White"] = "White"
            game.headers["Black"] = "Black"
        elif self.game_mode == "human_vs_human":
            game.headers["White"] = "Human (White)"
            game.headers["Black"] = "Human (Black)"
        elif self.game_mode == "engine_vs_engine":
            game.headers["White"] = f"Mahix 2.0 ({model_tag})"
            game.headers["Black"] = f"Mahix 2.0 ({model_tag})"
        else:
            game.headers["White"] = "Human" if self.human_color == chess.WHITE else f"Mahix 2.0 ({model_tag})"
            game.headers["Black"] = f"Mahix 2.0 ({model_tag})" if self.human_color == chess.WHITE else "Human"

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
