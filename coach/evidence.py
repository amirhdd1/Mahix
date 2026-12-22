# Copyright (C) 2026 Amirhossein Haddadi
# SPDX-License-Identifier: GPL-3.0-only
"""Engine-grounded Evidence Packet builder (Mahix search + threats + classical features + NNUE)."""

from __future__ import annotations

import ctypes
import os
import threading
from typing import Any, Dict, List, Optional

import chess
import chess.engine

from .classifier import classify_move, cp_to_win_pct
from .motifs import (
    PIECE_LABEL,
    PIECE_VALUE,
    _color_name,
    analyze_pv,
    detect_hanging_pieces,
    detect_move_motifs,
    material_balance,
)
from .openings import describe_opening_move_purpose, identify_opening, probe_book_options

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

_dll_lock = threading.Lock()
_cached_dll: Any = None
_dll_checked = False


def _get_native_dll() -> Any:
    """Lazily locates and binds `mahix_extract_classical_features` from mahix_m18_core.dll."""
    global _cached_dll, _dll_checked
    with _dll_lock:
        if _dll_checked:
            return _cached_dll
        _dll_checked = True
        dll = None
        try:
            from engine.search import native_search  # type: ignore

            dll = getattr(native_search, "_dll", None)
        except Exception:
            dll = None

        if dll is None:
            for name in ("mahix_m18_core.dll", "mahix_core.dll", "mahix_m18_core.so", "libmahix_m18_core.so"):
                cand = os.path.join(PROJECT_ROOT, "native", name)
                if os.path.isfile(cand):
                    try:
                        dll = ctypes.CDLL(cand)
                        break
                    except Exception:
                        dll = None

        if dll is not None and hasattr(dll, "mahix_extract_classical_features"):
            try:
                dll.mahix_extract_classical_features.argtypes = [
                    ctypes.c_char_p,
                    ctypes.POINTER(ctypes.c_float),
                ]
                dll.mahix_extract_classical_features.restype = ctypes.c_int
                _cached_dll = dll
            except Exception:
                _cached_dll = None
        return _cached_dll


def extract_classical_features(fen: str) -> Optional[List[float]]:
    """Extracts the 24 interpretable classical features from `classical_eval.cpp` (White POV)."""
    dll = _get_native_dll()
    if dll is None:
        return None
    buf = (ctypes.c_float * 24)()
    try:
        rc = dll.mahix_extract_classical_features(fen.encode("utf-8"), buf)
        if rc == 0:
            return None
        return [float(buf[i]) for i in range(24)]
    except Exception:
        return None


def describe_classical_deltas(
    fen_a: str,
    fen_b: str,
    pov_white: bool,
) -> List[str]:
    """Converts native 24-feature deltas between two positions into factual chess statements."""
    fa = extract_classical_features(fen_a)
    fb = extract_classical_features(fen_b)
    if fa is None or fb is None:
        return []

    sign = 1.0 if pov_white else -1.0
    deltas = [(fb[i] - fa[i]) * sign for i in range(24)]
    notes: List[tuple[float, str]] = []

    if abs(deltas[9]) >= 0.5:
        notes.append((40.0, "gains the bishop pair" if deltas[9] > 0 else "gives up the bishop pair"))
    if abs(deltas[10]) >= 0.5:
        notes.append((30.0, "claims an open file with a rook" if deltas[10] > 0 else "yields an open rook file"))
    if abs(deltas[11]) >= 0.5:
        notes.append((20.0, "places a rook on a half-open file" if deltas[11] > 0 else "loses a half-open rook file"))

    passed_delta = sum(deltas[12:17])
    if abs(passed_delta) >= 0.5:
        notes.append((35.0, "creates or advances a passed pawn" if passed_delta > 0 else "concedes a passed pawn"))
    if deltas[17] <= -0.5:
        notes.append((18.0, "fixes an isolated pawn structure"))
    elif deltas[17] >= 0.5:
        notes.append((18.0, "leaves an isolated pawn weakness"))
    if deltas[18] <= -0.5:
        notes.append((16.0, "resolves doubled pawns"))
    elif deltas[18] >= 0.5:
        notes.append((16.0, "creates doubled pawns"))

    mob_delta = deltas[19] + deltas[20] + deltas[21]
    if mob_delta >= 2.5:
        notes.append((abs(mob_delta) * 4.0, f"improves piece mobility (+{mob_delta:.0f} squares)"))
    elif mob_delta <= -2.5:
        notes.append((abs(mob_delta) * 4.0, f"reduces piece mobility ({mob_delta:.0f} squares)"))

    # Feature 22: White king-zone attack danger minus Black king-zone attack danger
    if deltas[22] >= 12.0:
        notes.append((deltas[22], f"increases attack pressure against enemy king zone (+{deltas[22]:.0f})"))
    elif deltas[22] <= -12.0:
        notes.append((abs(deltas[22]), f"exposes own king to enemy attack ({deltas[22]:.0f})"))

    # Feature 23: Pawn shield benefit (positive = healthier shield for pov_white)
    if deltas[23] >= 10.0:
        notes.append((deltas[23], "strengthens king pawn shield"))
    elif deltas[23] <= -10.0:
        notes.append((abs(deltas[23]), "weakens king pawn shield"))

    notes.sort(key=lambda item: item[0], reverse=True)
    return [text for _, text in notes[:4]]


def extract_nnue_delta(
    fen_before: str,
    fen_after: str,
    move_uci: str,
    model_path: Optional[str],
    pov_white: bool,
) -> Optional[Dict[str, Any]]:
    """Extracts Mahix NNUE leave-one-out piece attribution & head deltas across a move."""
    if not model_path or not os.path.isfile(model_path):
        return None
    try:
        from visualizer.nnue_inspector import NNUEInspector  # type: ignore

        b_info = NNUEInspector.inspect(fen_before, model_path)
        a_info = NNUEInspector.inspect(fen_after, model_path, prev_fen=fen_before, move_uci=move_uci)
    except Exception:
        return None

    # Convert side-to-move head scores into White POV, then POV of `pov_white`
    def _to_pov(val: float, turn_str: str) -> float:
        w_val = val if turn_str == "w" else -val
        return w_val if pov_white else -w_val

    b_turn = b_info.get("turn", "w")
    a_turn = a_info.get("turn", "b")
    b_heads = b_info.get("heads") or {}
    a_heads = a_info.get("heads") or {}

    psqt_delta = round(
        _to_pov(float(a_heads.get("psqt_skip_cp", 0.0)), a_turn)
        - _to_pov(float(b_heads.get("psqt_skip_cp", 0.0)), b_turn),
        1,
    )
    deep_delta = round(
        _to_pov(float(a_heads.get("deep_h2_cp", 0.0)), a_turn)
        - _to_pov(float(b_heads.get("deep_h2_cp", 0.0)), b_turn),
        1,
    )
    dense2_delta = round(
        _to_pov(float(a_heads.get("dense2_skip_cp", 0.0)), a_turn)
        - _to_pov(float(b_heads.get("dense2_skip_cp", 0.0)), b_turn),
        1,
    )

    # Top pieces in resulting position by absolute NNUE contribution (and delta vs before)
    before_by_sq: Dict[int, float] = {}
    for feat in b_info.get("active_features") or []:
        before_by_sq[int(feat["sq"])] = _to_pov(float(feat.get("piece_cp_contrib", 0)), b_turn)

    piece_shifts: List[Dict[str, Any]] = []
    for feat in a_info.get("active_features") or []:
        if feat.get("piece_type") == "king":
            continue
        sq = int(feat["sq"])
        after_cp = _to_pov(float(feat.get("piece_cp_contrib", 0)), a_turn)
        before_cp = before_by_sq.get(sq, 0.0)
        piece_shifts.append({
            "piece": feat.get("piece_type"),
            "color": feat.get("color"),
            "square": feat.get("sq_name"),
            "contrib_cp": round(after_cp, 1),
            "delta_cp": round(after_cp - before_cp, 1),
        })

    piece_shifts.sort(key=lambda item: abs(item["contrib_cp"]), reverse=True)
    return {
        "model_name": a_info.get("model_name"),
        "arch": a_info.get("arch"),
        "is_wide": bool(a_info.get("is_wide")),
        "is_pairwise": bool(a_info.get("is_pairwise")),
        "k": a_info.get("k"),
        "phase_bucket": a_info.get("active_phase_bucket"),
        "king_bucket_refreshed": bool(a_info.get("king_bucket_refreshed")),
        "psqt_delta_cp": psqt_delta,
        "dense2_delta_cp": dense2_delta,
        "deep_h2_delta_cp": deep_delta,
        "top_piece_drivers": piece_shifts[:3],
    }


def _find_mahix_exe() -> Optional[str]:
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


def format_eval_label(cp_white: int, is_mate: bool, mate_moves: int) -> str:
    if is_mate:
        sign = "+" if (mate_moves > 0 or (mate_moves == 0 and cp_white >= 0)) else "-"
        n = abs(int(mate_moves))
        return f"{sign}M{n}" if n > 0 else f"{sign}M"
    pawns = cp_white / 100.0
    return f"{'+' if pawns >= 0 else ''}{pawns:.2f}"


def parse_info_to_eval(board: chess.Board, info: Dict[str, Any]) -> Dict[str, Any]:
    """Converts python-chess InfoDict into normalized White-POV evaluation dict."""
    cp_white = 0
    is_mate = False
    mate_moves = 0
    pov_score = info.get("score")
    if pov_score is not None:
        w_score = pov_score.white()
        if w_score.is_mate():
            is_mate = True
            mate_val = w_score.mate()
            mate_moves = int(mate_val) if mate_val is not None else 0
            cp_white = 30000 if mate_moves >= 0 else -30000
        else:
            cp_white = int(w_score.score(mate_score=30000) or 0)

    pv = info.get("pv") or []
    pv_uci = [m.uci() for m in pv if isinstance(m, chess.Move)]
    best_move_uci = pv_uci[0] if pv_uci else None

    return {
        "cp_white": cp_white,
        "is_mate": is_mate,
        "mate_moves": mate_moves,
        "eval_text": format_eval_label(cp_white, is_mate, mate_moves),
        "depth": int(info.get("depth", 0) or 0),
        "nodes": int(info.get("nodes", 0) or 0),
        "pv_uci": pv_uci,
        "best_move_uci": best_move_uci,
    }


class CoachEngineWorker:
    """Thread-safe dedicated Mahix UCI worker for Coach evidence probes & PGN review."""

    def __init__(self, threads: int = 1, hash_mb: int = 64):
        self.threads = threads
        self.hash_mb = hash_mb
        self._lock = threading.Lock()
        self._engine: Optional[chess.engine.SimpleEngine] = None
        self._active_model: Optional[str] = None
        self._binary_path = _find_mahix_exe()

    def _ensure_engine(self, model_path: Optional[str]) -> Optional[chess.engine.SimpleEngine]:
        # Re-scan so Mac/Linux users who build mahix_uci after launching play.py still work.
        if not self._binary_path or not os.path.isfile(self._binary_path):
            self._binary_path = _find_mahix_exe()
        if not self._binary_path or not os.path.isfile(self._binary_path):
            return None
        target_model = os.path.abspath(model_path) if model_path else None
        if self._engine is not None and target_model and self._active_model != target_model:
            self._close_locked()
        if self._engine is None:
            try:
                eng = chess.engine.SimpleEngine.popen_uci(self._binary_path)
                opts: Dict[str, Any] = {
                    "Threads": self.threads,
                    "Hash": self.hash_mb,
                    "OwnBook": False,
                }
                if target_model and os.path.isfile(target_model):
                    opts["EvalFile"] = target_model
                try:
                    eng.configure(opts)
                except Exception:
                    pass
                self._engine = eng
                self._active_model = target_model
            except Exception:
                self._engine = None
        return self._engine

    def _close_locked(self):
        if self._engine is not None:
            try:
                self._engine.quit()
            except Exception:
                try:
                    self._engine.close()
                except Exception:
                    pass
            self._engine = None

    def analyze(
        self,
        board: chess.Board,
        model_path: Optional[str] = None,
        depth: int = 14,
        time_sec: float = 0.25,
    ) -> Optional[Dict[str, Any]]:
        if board.is_game_over():
            if board.is_checkmate():
                winner_white = board.turn == chess.BLACK
                cp = 30000 if winner_white else -30000
                return {
                    "cp_white": cp,
                    "is_mate": True,
                    "mate_moves": 0,
                    "eval_text": "#+" if winner_white else "#-",
                    "depth": 0,
                    "nodes": 0,
                    "pv_uci": [],
                    "best_move_uci": None,
                }
            return {
                "cp_white": 0,
                "is_mate": False,
                "mate_moves": 0,
                "eval_text": "0.00",
                "depth": 0,
                "nodes": 0,
                "pv_uci": [],
                "best_move_uci": None,
            }

        with self._lock:
            eng = self._ensure_engine(model_path)
            if eng is None:
                return None
            try:
                limit = chess.engine.Limit(time=float(time_sec), depth=int(depth))
                info = eng.analyse(board, limit)
                return parse_info_to_eval(board, info)
            except Exception:
                self._close_locked()
                return None

    def shutdown(self):
        with self._lock:
            self._close_locked()


def _probe_null_move_threat(
    worker: CoachEngineWorker,
    board: chess.Board,
    model_path: Optional[str],
    baseline_cp_white: int,
    baseline_is_mate: bool,
) -> Optional[Dict[str, Any]]:
    """Checks what the opponent threatens if the side to move passes (guarded against check/mate)."""
    if board.is_check() or board.is_game_over():
        return None
    null_board = board.copy(stack=False)
    try:
        null_board.push(chess.Move.null())
    except Exception:
        return None
    if null_board.is_game_over():
        return None

    threat_res = worker.analyze(null_board, model_path=model_path, depth=10, time_sec=0.12)
    if not threat_res or not threat_res.get("best_move_uci"):
        return None

    t_uci = threat_res["best_move_uci"]
    try:
        t_mv = chess.Move.from_uci(t_uci)
    except Exception:
        return None
    if t_mv not in null_board.legal_moves:
        return None

    mover_is_white = board.turn == chess.WHITE
    sign = 1 if mover_is_white else -1
    t_cp_white = int(threat_res["cp_white"])
    t_is_mate = bool(threat_res["is_mate"])
    t_mate = int(threat_res["mate_moves"])

    # How much worse does it get for `board.turn` if they pass?
    swing_cp = (sign * baseline_cp_white) - (sign * t_cp_white)
    threat_gives_mate = t_is_mate and ((t_mate < 0) if mover_is_white else (t_mate > 0))
    pv_info = analyze_pv(null_board, threat_res.get("pv_uci") or [t_uci], max_plies=5)

    if swing_cp < 60 and not threat_gives_mate and pv_info["material_delta"] <= 0:
        return None

    return {
        "move_uci": t_uci,
        "move_san": null_board.san(t_mv),
        "from_sq": chess.square_name(t_mv.from_square),
        "to_sq": chess.square_name(t_mv.to_square),
        "pv_san": pv_info["san_moves"],
        "eval_after_threat": threat_res["eval_text"],
        "swing_cp": int(max(0, swing_cp)),
        "tags": (pv_info.get("first_move_motifs") or {}).get("tags", []),
    }


def _probe_obvious_sacrifice_refutation(
    worker: CoachEngineWorker,
    board_after: chess.Board,
    model_path: Optional[str],
) -> Optional[Dict[str, Any]]:
    """Checks why accepting an offered/seemingly hanging piece after a sound move fails tactically."""
    if board_after.is_game_over():
        return None

    opp_color = board_after.turn
    mover_color = not opp_color
    candidates: List[tuple[int, int, chess.Move, chess.Piece, bool]] = []

    for cap in board_after.legal_moves:
        if not board_after.is_capture(cap):
            continue
        target = board_after.piece_at(cap.to_square)
        attacker = board_after.piece_at(cap.from_square)
        if target is None or attacker is None or target.color != mover_color:
            continue
        if target.piece_type not in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
            continue

        t_val = PIECE_VALUE[target.piece_type]
        a_val = 100 if attacker.piece_type == chess.KING else PIECE_VALUE[attacker.piece_type]
        defs = len(board_after.attackers(mover_color, cap.to_square))
        atts = len(board_after.attackers(opp_color, cap.to_square))
        is_undefended = defs == 0
        if not (is_undefended or a_val < t_val or atts > defs):
            continue

        temptation = t_val - (0 if is_undefended else a_val)
        candidates.append((temptation, t_val, cap, target, is_undefended))

    if not candidates:
        return None

    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    _, _, cap, target, _ = candidates[0]

    after_cap = board_after.copy(stack=False)
    after_cap.push(cap)
    punish_res = worker.analyze(after_cap, model_path=model_path, depth=12, time_sec=0.18)
    if not punish_res or not punish_res.get("pv_uci"):
        return None

    punish_pv = analyze_pv(after_cap, punish_res["pv_uci"], max_plies=7)
    sign = 1 if mover_color == chess.WHITE else -1
    pov_cp = sign * int(punish_res["cp_white"])
    mover_has_mate = bool(punish_res["is_mate"]) and (
        (int(punish_res["mate_moves"]) > 0) if mover_color == chess.WHITE else (int(punish_res["mate_moves"]) < 0)
    )

    pre_cap_mat = material_balance(board_after, mover_color)
    post_cap_mat = material_balance(after_cap, mover_color)
    leaf_mat = post_cap_mat + int(punish_pv["material_delta"])
    first_motifs = punish_pv.get("first_move_motifs") or {}
    traps_piece = bool(first_motifs.get("trapped_pieces")) or any(
        "traps " in h for h in (punish_pv.get("highlights") or [])
    )
    restores_material = leaf_mat >= pre_cap_mat
    gains_material = leaf_mat > pre_cap_mat

    if not (mover_has_mate or traps_piece or restores_material or pov_cp >= -75):
        return None

    if mover_has_mate or punish_pv["ends_in_checkmate"]:
        outcome = "forces checkmate"
    elif traps_piece and gains_material:
        outcome = "traps the capturing piece and wins material"
    elif traps_piece and restores_material:
        outcome = "traps the capturing piece and restores material"
    elif traps_piece:
        outcome = "traps the capturing piece"
    elif gains_material:
        outcome = "wins material in the counterattack"
    elif restores_material:
        outcome = "immediately recovers the sacrificed material"
    else:
        outcome = "gives strong tactical compensation for the sacrificed material"

    return {
        "tempting_capture_san": board_after.san(cap),
        "tempting_capture_uci": cap.uci(),
        "offered_piece": f"{_color_name(mover_color)} {PIECE_LABEL[target.piece_type]} on {chess.square_name(cap.to_square)}",
        "punishment_move_san": punish_pv["san_moves"][0] if punish_pv["san_moves"] else None,
        "punishment_move_uci": punish_pv["uci_moves"][0] if punish_pv["uci_moves"] else None,
        "punishment_pv_san": punish_pv["san_moves"],
        "punishment_pv_uci": punish_pv["uci_moves"],
        "punishment_motifs": list(first_motifs.get("tags") or []),
        "traps_piece": traps_piece,
        "restores_material": restores_material,
        "outcome": outcome,
    }


def _phase_label(board: chess.Board) -> str:
    non_king_pawns = sum(
        len(board.pieces(pt, c))
        for c in (chess.WHITE, chess.BLACK)
        for pt in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)
    )
    if board.fullmove_number <= 8 and non_king_pawns >= 12:
        return "opening"
    if non_king_pawns <= 5:
        return "endgame"
    return "middlegame"


def _build_opening_context(
    opening_match: Optional[Dict[str, Any]],
    book_info: Dict[str, Any],
    move_purpose: str,
    phase: str,
    include_move_in_book: bool = False,
) -> Optional[Dict[str, Any]]:
    if not opening_match and not book_info.get("in_book") and phase != "opening":
        return None
    ctx: Dict[str, Any] = {
        "eco": opening_match.get("eco") if opening_match else None,
        "name": opening_match.get("name") if opening_match else None,
        "white_plan": opening_match.get("white_plan") if opening_match else None,
        "black_plan": opening_match.get("black_plan") if opening_match else None,
        "themes": list(opening_match.get("themes") or []) if opening_match else [],
        "in_book": bool(book_info.get("in_book", False)),
        "book_top_move": book_info.get("book_top_move"),
        "book_alternatives": list(book_info.get("book_alternatives") or []),
        "move_opening_purpose": move_purpose or None,
    }
    if include_move_in_book:
        ctx["move_in_book"] = bool(book_info.get("move_in_book", False))
    return ctx


def build_position_evidence(
    worker: CoachEngineWorker,
    board: chess.Board,
    model_path: Optional[str] = None,
    cached_telemetry: Optional[Dict[str, Any]] = None,
    include_nnue: bool = True,
    root_fen: Optional[str] = None,
    moves_uci: Optional[List[str]] = None,
    book: Any = None,
) -> Dict[str, Any]:
    """Builds a deterministic Engine Evidence Packet for the current position's best move."""
    fen = board.fen()
    side_str = "White" if board.turn == chess.WHITE else "Black"
    mover_is_white = board.turn == chess.WHITE

    primary: Optional[Dict[str, Any]] = None
    if (
        cached_telemetry
        and cached_telemetry.get("fen") == fen
        and int(cached_telemetry.get("depth", 0) or 0) >= 10
        and cached_telemetry.get("best_move_uci")
    ):
        cp_w = int(cached_telemetry.get("cp_white", 0) or 0)
        is_m = bool(cached_telemetry.get("is_mate", False))
        m_m = int(cached_telemetry.get("mate_moves", 0) or 0)
        primary = {
            "cp_white": cp_w,
            "is_mate": is_m,
            "mate_moves": m_m,
            "eval_text": format_eval_label(cp_w, is_m, m_m),
            "depth": int(cached_telemetry.get("depth", 0) or 0),
            "nodes": int(cached_telemetry.get("nodes", 0) or 0),
            "pv_uci": list(cached_telemetry.get("pv") or []),
            "best_move_uci": cached_telemetry.get("best_move_uci"),
        }
    else:
        primary = worker.analyze(board, model_path=model_path, depth=13, time_sec=0.18)

    if primary is None:
        return {
            "kind": "position",
            "fen": fen,
            "side_to_move": side_str,
            "fullmove_number": board.fullmove_number,
            "phase": _phase_label(board),
            "engine_available": False,
        }

    best_uci = primary.get("best_move_uci")
    pv_uci = primary.get("pv_uci") or ([best_uci] if best_uci else [])
    pv_info = analyze_pv(board, pv_uci, max_plies=6)
    best_san = pv_info["san_moves"][0] if pv_info["san_moves"] else None
    best_motifs = pv_info.get("first_move_motifs") or {}

    after_best_board = board.copy(stack=False)
    best_from_sq, best_to_sq = None, None
    if best_uci:
        try:
            bmv = chess.Move.from_uci(best_uci)
            if bmv in after_best_board.legal_moves:
                best_from_sq = chess.square_name(bmv.from_square)
                best_to_sq = chess.square_name(bmv.to_square)
                after_best_board.push(bmv)
        except Exception:
            pass

    # PV leaf board for structural feature deltas
    pv_leaf = board.copy(stack=False)
    for u in pv_info["uci_moves"]:
        try:
            pv_leaf.push(chess.Move.from_uci(u))
        except Exception:
            break

    classical_deltas = (
        describe_classical_deltas(fen, pv_leaf.fen(), pov_white=mover_is_white)
        if pv_info["uci_moves"]
        else []
    )
    nnue_attr = (
        extract_nnue_delta(fen, after_best_board.fen(), best_uci, model_path, pov_white=mover_is_white)
        if include_nnue and best_uci and after_best_board.fen() != fen
        else None
    )

    threat = _probe_null_move_threat(
        worker,
        board,
        model_path=model_path,
        baseline_cp_white=int(primary["cp_white"]),
        baseline_is_mate=bool(primary["is_mate"]),
    )
    sacrifice_check = (
        _probe_obvious_sacrifice_refutation(worker, after_best_board, model_path=model_path)
        if after_best_board.fen() != fen
        else None
    )

    win_pct = round(
        cp_to_win_pct(primary["cp_white"], primary["is_mate"], primary["mate_moves"]),
        1,
    )
    phase = _phase_label(board)
    best_move_obj: Optional[chess.Move] = None
    if best_uci:
        try:
            cand = chess.Move.from_uci(best_uci)
            if cand in board.legal_moves:
                best_move_obj = cand
        except Exception:
            best_move_obj = None
    opening_match = identify_opening(board, root_fen=root_fen, moves_uci=moves_uci)
    book_info = probe_book_options(book, board)
    move_purpose = describe_opening_move_purpose(board, best_move_obj) if best_move_obj is not None else ""
    opening_ctx = _build_opening_context(opening_match, book_info, move_purpose, phase)

    return {
        "kind": "position",
        "engine_available": True,
        "fen": fen,
        "side_to_move": side_str,
        "fullmove_number": board.fullmove_number,
        "phase": phase,
        "eval": {
            "cp_white": primary["cp_white"],
            "is_mate": primary["is_mate"],
            "mate_moves": primary["mate_moves"],
            "eval_text": primary["eval_text"],
            "white_win_pct": win_pct,
            "depth": primary["depth"],
        },
        "best_move": {
            "uci": best_uci,
            "san": best_san,
            "from_sq": best_from_sq,
            "to_sq": best_to_sq,
            "motifs": best_motifs.get("tags", []),
        },
        "pv": {
            "san": pv_info["san_moves"],
            "uci": pv_info["uci_moves"],
            "material_delta_pawns": pv_info["material_delta"],
            "ends_in_checkmate": pv_info["ends_in_checkmate"],
            "highlights": pv_info["highlights"],
        },
        "opponent_threat": threat,
        "sacrifice_check": sacrifice_check,
        "hanging_own_pieces": detect_hanging_pieces(board, board.turn)[:3],
        "hanging_enemy_pieces": detect_hanging_pieces(board, not board.turn)[:3],
        "classical_deltas": classical_deltas,
        "nnue_attribution": nnue_attr,
        "opening_context": opening_ctx,
    }


def build_move_evidence(
    worker: CoachEngineWorker,
    board_before: chess.Board,
    played_move: chess.Move,
    ply: int,
    model_path: Optional[str] = None,
    review_item: Optional[Dict[str, Any]] = None,
    include_nnue: bool = True,
    root_fen: Optional[str] = None,
    moves_uci: Optional[List[str]] = None,
    book: Any = None,
) -> Dict[str, Any]:
    """Builds a deterministic Engine Evidence Packet explaining a played move vs. the engine best move."""
    fen_before = board_before.fen()
    mover_is_white = board_before.turn == chess.WHITE
    side_str = "White" if mover_is_white else "Black"

    board_after = board_before.copy(stack=False)
    board_after.push(played_move)
    fen_after = board_after.fen()

    book_info = probe_book_options(book, board_before, played_move)
    # Ignore stale review rows that belong to a different move at this ply.
    if review_item is not None and str(review_item.get("uci") or "") != played_move.uci():
        review_item = None
    is_book = bool(book_info.get("move_in_book")) or (
        review_item is not None and review_item.get("classification") == "book"
    )
    probe_depth, probe_time = (10, 0.06) if is_book else (13, 0.18)

    before_res = worker.analyze(board_before, model_path=model_path, depth=probe_depth, time_sec=probe_time)
    after_res = worker.analyze(board_after, model_path=model_path, depth=probe_depth, time_sec=probe_time)

    if before_res is None or after_res is None:
        return {
            "kind": "move",
            "engine_available": False,
            "fen_before": fen_before,
            "played_san": board_before.san(played_move),
        }

    feedback = review_item or classify_move(
        ply=ply,
        board_before=board_before,
        played_move=played_move,
        best_move_uci=before_res.get("best_move_uci"),
        eval_before=before_res,
        eval_after=after_res,
        is_book_move=bool(book_info.get("move_in_book")),
        pv_before=before_res.get("pv_uci"),
        pv_after=after_res.get("pv_uci"),
    )

    played_motifs = detect_move_motifs(board_before, played_move)
    best_uci = feedback.get("best_move_uci") or before_res.get("best_move_uci")
    best_pv_info = analyze_pv(board_before, before_res.get("pv_uci") or ([best_uci] if best_uci else []), max_plies=6)
    refutation_pv_info = analyze_pv(board_after, after_res.get("pv_uci") or [], max_plies=5)

    best_from_sq, best_to_sq = None, None
    best_after_board = None
    if best_uci:
        try:
            bmv = chess.Move.from_uci(best_uci)
            if bmv in board_before.legal_moves:
                best_from_sq = chess.square_name(bmv.from_square)
                best_to_sq = chess.square_name(bmv.to_square)
                best_after_board = board_before.copy(stack=False)
                best_after_board.push(bmv)
        except Exception:
            best_after_board = None

    refutation_move = None
    direct_blunder_summary: Optional[str] = None
    if refutation_pv_info["uci_moves"]:
        try:
            rmv = chess.Move.from_uci(refutation_pv_info["uci_moves"][0])
            ref_san = refutation_pv_info["san_moves"][0]
            refutation_move = {
                "uci": rmv.uci(),
                "san": ref_san,
                "from_sq": chess.square_name(rmv.from_square),
                "to_sq": chess.square_name(rmv.to_square),
                "motifs": (refutation_pv_info.get("first_move_motifs") or {}).get("tags", []),
            }
            if feedback.get("classification") in ("mistake", "blunder"):
                played_san = feedback["san"]
                opp_has_mate = bool(after_res.get("is_mate")) and (
                    (int(after_res.get("mate_moves", 0)) < 0)
                    if mover_is_white
                    else (int(after_res.get("mate_moves", 0)) > 0)
                )
                if opp_has_mate or refutation_pv_info.get("ends_in_checkmate"):
                    direct_blunder_summary = f"{played_san} allows a forced checkmate starting with {ref_san}"
                elif board_after.is_capture(rmv):
                    if rmv.to_square == played_move.to_square:
                        moved_p = board_after.piece_at(played_move.to_square)
                        if moved_p is not None and PIECE_VALUE.get(moved_p.piece_type, 0) >= 3:
                            if not board_after.attackers(board_before.turn, played_move.to_square) or int(refutation_pv_info.get("material_delta", 0) or 0) >= 2:
                                direct_blunder_summary = (
                                    f"{played_san} directly hangs the {side_str} "
                                    f"{PIECE_LABEL[moved_p.piece_type]} on {chess.square_name(played_move.to_square)} to {ref_san}"
                                )
                    else:
                        cap_p = board_after.piece_at(rmv.to_square)
                        if cap_p is not None and PIECE_VALUE.get(cap_p.piece_type, 0) >= 3 and int(refutation_pv_info.get("material_delta", 0) or 0) >= 2:
                            direct_blunder_summary = (
                                f"{played_san} leaves the {side_str} "
                                f"{PIECE_LABEL[cap_p.piece_type]} on {chess.square_name(rmv.to_square)} hanging to {ref_san}"
                            )
        except Exception:
            refutation_move = None

    skip_threat = is_book or feedback.get("classification") in ("mistake", "blunder")
    threat_before = (
        None
        if skip_threat
        else _probe_null_move_threat(
            worker,
            board_before,
            model_path=model_path,
            baseline_cp_white=int(before_res["cp_white"]),
            baseline_is_mate=bool(before_res["is_mate"]),
        )
    )
    if threat_before is not None:
        try:
            tmv = chess.Move.from_uci(threat_before["move_uci"])
            still_legal = tmv in board_after.legal_moves
            if still_legal and (after_res.get("best_move_uci") == threat_before["move_uci"] or int(threat_before.get("swing_cp", 0)) < 150):
                threat_before = None
        except Exception:
            threat_before = None

    sacrifice_check = (
        None
        if is_book or feedback.get("classification") in ("mistake", "blunder")
        else _probe_obvious_sacrifice_refutation(worker, board_after, model_path=model_path)
    )

    classical_deltas = describe_classical_deltas(fen_before, fen_after, pov_white=mover_is_white)
    nnue_attr = (
        extract_nnue_delta(fen_before, fen_after, played_move.uci(), model_path, pov_white=mover_is_white)
        if include_nnue
        else None
    )
    phase = _phase_label(board_before)
    opening_match = identify_opening(board_after, root_fen=root_fen, moves_uci=moves_uci)
    if opening_match is None:
        prior_moves = moves_uci[:-1] if moves_uci else None
        opening_match = identify_opening(board_before, root_fen=root_fen, moves_uci=prior_moves)
    move_purpose = describe_opening_move_purpose(board_before, played_move)
    opening_ctx = _build_opening_context(
        opening_match, book_info, move_purpose, phase, include_move_in_book=True
    )

    return {
        "kind": "move",
        "engine_available": True,
        "ply": int(ply),
        "move_number": (int(ply) // 2) + 1,
        "side": side_str,
        "phase": phase,
        "fen_before": fen_before,
        "fen_after": fen_after,
        "played_move": {
            "uci": played_move.uci(),
            "san": feedback["san"],
            "from_sq": feedback["from_sq"],
            "to_sq": feedback["to_sq"],
            "classification": feedback["classification"],
            "label": feedback["label"],
            "glyph": feedback["glyph"],
            "cp_loss": feedback["cp_loss"],
            "wp_loss": feedback["wp_loss"],
            "accuracy": feedback["accuracy"],
            "eval_before": before_res["eval_text"],
            "eval_after": after_res["eval_text"],
            "eval_before_cp_white": int(before_res["cp_white"]),
            "eval_after_cp_white": int(after_res["cp_white"]),
            "direct_blunder_summary": direct_blunder_summary,
            "motifs": played_motifs.get("tags", []),
            "left_hanging": detect_hanging_pieces(board_after, board_before.turn)[:3],
        },
        "best_move": {
            "uci": best_uci,
            "san": feedback.get("best_move_san") or (best_pv_info["san_moves"][0] if best_pv_info["san_moves"] else None),
            "from_sq": best_from_sq,
            "to_sq": best_to_sq,
            "pv_san": best_pv_info["san_moves"],
            "pv_uci": best_pv_info["uci_moves"],
            "motifs": (best_pv_info.get("first_move_motifs") or {}).get("tags", []),
            "pv_material_delta_pawns": best_pv_info["material_delta"],
        },
        "refutation": {
            "top_reply": refutation_move,
            "pv_san": refutation_pv_info["san_moves"],
            "pv_uci": refutation_pv_info["uci_moves"],
            "opponent_material_gain_pawns": refutation_pv_info["material_delta"],
            "highlights": refutation_pv_info["highlights"],
        },
        "opponent_threat_before_move": threat_before,
        "sacrifice_check": sacrifice_check,
        "classical_deltas": classical_deltas,
        "nnue_attribution": nnue_attr,
        "opening_context": opening_ctx,
    }
