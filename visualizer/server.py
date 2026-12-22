# Copyright (C) 2026 Amirhossein Haddadi
# SPDX-License-Identifier: GPL-3.0-only
"""HTTP server for the Mahix 3D NNUE + Alpha-Beta Search Observatory."""

from __future__ import annotations

import functools
import json
import os
import posixpath
import threading
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Tuple

import chess

from .nnue_inspector import NNUEInspector
from .search_tracer import NativeVerdictBridge, SearchTracer

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")

STRICT_MIME_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
    ".woff2": "font/woff2",
}

PRIORITY_MODEL_NAMES = [
    "mahix_nnue_scratch_gen12_mnn10_k768.bin",
    "mahix_nnue_scratch_gen11_mnn11_k512.bin",
    "mahix_nnue_scratch_gen10.bin",
]

REFERENCE_MODEL_LABELS = {
    "mahix_nnue_scratch_gen12_mnn10_k768.bin": "Gen-12 MN10 (Shallow-Wide k=768 • ~2923 Elo)",
    "mahix_nnue_scratch_gen11_mnn11_k512.bin": "Gen-11 MN11 (Pairwise k=512 • 2869 Elo)",
    "mahix_nnue_scratch_gen10.bin": "Gen-10 MNN7 (k=256)",
}

PRESETS = [
    {
        "id": "startpos",
        "name": "Starting Position",
        "fen": chess.STARTING_FEN,
        "description": "Standard opening position (phase bucket 7, 32 pieces).",
    },
    {
        "id": "italian_tactical",
        "name": "Italian Middlegame",
        "fen": "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/3P1N2/PPP2PPP/RNBQK2R w KQkq - 4 5",
        "description": "Sharp Giuoco Piano / castling tension with tactical forks and pins.",
    },
    {
        "id": "kiwipete",
        "name": "Kiwipete Tactical Stress",
        "fen": "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "description": "Rich tactical testbed with castling, captures, checks, and QSearch lines.",
    },
    {
        "id": "king_bucket_castle",
        "name": "King Bucket & HM-Flip",
        "fen": "r1bq1rk1/pp2bppp/2np1n2/2p1p3/2B1P3/2NP1N2/PPPB1PPP/R2QK2R w KQ - 4 7",
        "description": "Compare e1 vs O-O (g1) king bucket & horizontal-mirror refresh.",
    },
    {
        "id": "promotion_tactics",
        "name": "Promotion & QSearch",
        "fen": "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        "description": "Active d7 pawn capture-promotion & counter-tactics.",
    },
    {
        "id": "rook_endgame",
        "name": "Lucena Rook Endgame",
        "fen": "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "description": "Low-material endgame (phase bucket 1) testing PSQT & passed pawns.",
    },
]


def discover_models() -> List[Dict[str, Any]]:
    if not os.path.isdir(MODELS_DIR):
        return []

    found: Dict[str, Dict[str, Any]] = {}
    for fname in os.listdir(MODELS_DIR):
        if not fname.endswith(".bin"):
            continue
        full = os.path.join(MODELS_DIR, fname)
        if not os.path.isfile(full):
            continue
        info = NNUEInspector.probe_header(full)
        if info is None:
            continue
        rel_path = f"models/{fname}"
        found[fname] = {
            "id": fname,
            "name": fname,
            "path": rel_path,
            "arch": info["arch"],
            "k": info["k"],
            "m": info["m"],
            "d1_in": info["d1_in"],
            "num_king_buckets": info["num_king_buckets"],
            "num_phase_buckets": info["num_phase_buckets"],
            "label": REFERENCE_MODEL_LABELS.get(fname, f"{fname} ({info['arch']} k={info['k']})"),
        }

    ordered: List[Dict[str, Any]] = []
    seen = set()
    for name in PRIORITY_MODEL_NAMES:
        if name in found and name not in seen:
            ordered.append(found[name])
            seen.add(name)
    if not ordered:
        for name in sorted(found.keys())[:3]:
            ordered.append(found[name])
    return ordered


def resolve_model_path(model_path: Optional[str]) -> str:
    models = discover_models()
    if not models:
        raise FileNotFoundError("No valid NNUE .bin models found in models/")

    if not model_path:
        return os.path.join(PROJECT_ROOT, models[0]["path"])

    cleaned = model_path.strip().replace("\\", "/")
    # Direct match by id or relative path
    for m in models:
        if cleaned == m["path"] or cleaned == m["id"] or os.path.basename(cleaned) == m["id"]:
            return os.path.join(PROJECT_ROOT, m["path"])

    # Safe path resolution inside MODELS_DIR
    cand = os.path.abspath(os.path.join(PROJECT_ROOT, cleaned))
    models_abs = os.path.abspath(MODELS_DIR)
    if os.path.commonpath([cand, models_abs]) == models_abs and os.path.isfile(cand):
        if NNUEInspector.probe_header(cand) is not None:
            return cand

    raise ValueError(f"Unknown or invalid model path: {model_path}")


def serialize_legal_moves(board: chess.Board) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for m in board.legal_moves:
        out.append({
            "uci": m.uci(),
            "san": board.san(m),
            "from_sq": int(m.from_square),
            "to_sq": int(m.to_square),
            "promotion": chess.piece_symbol(m.promotion) if m.promotion else None,
            "is_capture": bool(board.is_capture(m)),
            "is_check": bool(board.gives_check(m)),
        })
    return out


_analyze_cache_lock = threading.Lock()


@functools.lru_cache(maxsize=64)
def _cached_analyze(fen: str, abs_model_path: str, depth: int) -> Dict[str, Any]:
    board = chess.Board(fen)
    canon_fen = board.fen()

    nnue_snap = NNUEInspector.inspect(canon_fen, abs_model_path)
    model = NNUEInspector.get_model(abs_model_path)
    tracer = SearchTracer(model, max_nodes=280)
    search_res = tracer.run(canon_fen, depth=depth)

    native_verdict = NativeVerdictBridge.evaluate_and_search(
        canon_fen,
        abs_model_path,
        nnue_py_cp=nnue_snap["heads"]["raw_cp"],
        max_depth=10,
        time_limit_ms=120,
    )

    return {
        "ok": True,
        "fen": canon_fen,
        "turn": "w" if board.turn == chess.WHITE else "b",
        "in_check": bool(board.is_check()),
        "halfmove_clock": int(board.halfmove_clock),
        "fullmove_number": int(board.fullmove_number),
        "legal_moves": serialize_legal_moves(board),
        "nnue": nnue_snap,
        "root_candidates": search_res["root_candidates"],
        "search": search_res["search"],
        "native_verdict": native_verdict,
    }


def analyze_position_cached(fen: str, model_path: Optional[str], depth: int) -> Dict[str, Any]:
    abs_model = resolve_model_path(model_path)
    canon_fen = chess.Board(fen).fen()
    clamped_depth = max(1, min(5, int(depth)))
    with _analyze_cache_lock:
        return _cached_analyze(canon_fen, abs_model, clamped_depth)


class MahixRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        # Keep terminal clean unless an error occurs
        return

    def _send_json(self, payload: Dict[str, Any], status: int = 200) -> None:
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, abs_path: str) -> None:
        ext = os.path.splitext(abs_path)[1].lower()
        mime = STRICT_MIME_TYPES.get(ext)
        if mime is None or not os.path.isfile(abs_path):
            self.send_error(HTTPStatus.NOT_FOUND, "Not found")
            return
        with open(abs_path, "rb") as f:
            data = f.read()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)

    def _read_json_body(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0:
            return {}
        if length > 2 * 1024 * 1024:
            raise ValueError("Request body too large")
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path == "/":
            self._send_file(os.path.join(STATIC_DIR, "index.html"))
            return

        if path == "/favicon.ico":
            self.send_response(HTTPStatus.NO_CONTENT)
            self.send_header("Content-Length", "0")
            self.send_header("Cache-Control", "public, max-age=86400")
            self.end_headers()
            return

        if path == "/api/meta":
            models = discover_models()
            default_model = models[0]["path"] if models else ""
            self._send_json({
                "models": models,
                "presets": PRESETS,
                "default_model": default_model,
                "default_fen": chess.STARTING_FEN,
            })
            return

        if path.startswith("/static/"):
            rel = urllib.parse.unquote(path[len("/static/"):])
            norm = posixpath.normpath("/" + rel).lstrip("/")
            if norm.startswith("..") or norm == "":
                self.send_error(HTTPStatus.FORBIDDEN, "Forbidden")
                return
            abs_static = os.path.abspath(STATIC_DIR)
            target = os.path.abspath(os.path.join(abs_static, *norm.split("/")))
            if os.path.commonpath([target, abs_static]) != abs_static:
                self.send_error(HTTPStatus.FORBIDDEN, "Forbidden")
                return
            self._send_file(target)
            return

        self.send_error(HTTPStatus.NOT_FOUND, "Not found")

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        try:
            body = self._read_json_body()
        except Exception as exc:
            self._send_json({"ok": False, "error": f"Invalid JSON: {exc}"}, status=400)
            return

        if path == "/api/analyze":
            fen = (body.get("fen") or chess.STARTING_FEN).strip()
            model_path = body.get("model_path") or body.get("model")
            depth = int(body.get("depth") or 3)
            try:
                res = analyze_position_cached(fen, model_path, depth)
                self._send_json(res)
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, status=400)
            return

        if path == "/api/nnue_inspect":
            fen = (body.get("fen") or chess.STARTING_FEN).strip()
            model_path = body.get("model_path") or body.get("model")
            prev_fen = body.get("prev_fen") or None
            move_uci = body.get("move_uci") or None
            try:
                abs_model = resolve_model_path(model_path)
                board = chess.Board(fen)
                nnue_snap = NNUEInspector.inspect(board.fen(), abs_model, prev_fen=prev_fen, move_uci=move_uci)
                self._send_json({
                    "ok": True,
                    "fen": board.fen(),
                    "legal_moves": serialize_legal_moves(board),
                    "nnue": nnue_snap,
                })
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, status=400)
            return

        if path == "/api/move":
            fen = (body.get("fen") or chess.STARTING_FEN).strip()
            try:
                board = chess.Board(fen)
            except Exception as exc:
                self._send_json({"ok": False, "valid": False, "error": f"Invalid FEN: {exc}"}, status=400)
                return

            move_uci = (body.get("move_uci") or "").strip()
            if not move_uci and body.get("from") is not None and body.get("to") is not None:
                fr = body["from"]
                to = body["to"]
                fr_name = chess.square_name(int(fr)) if isinstance(fr, int) or str(fr).isdigit() else str(fr)
                to_name = chess.square_name(int(to)) if isinstance(to, int) or str(to).isdigit() else str(to)
                promo = (body.get("promotion") or "").strip().lower()
                move_uci = f"{fr_name}{to_name}{promo}"

            if not move_uci:
                self._send_json({"ok": False, "valid": False, "error": "Missing move_uci"}, status=400)
                return

            try:
                mv = chess.Move.from_uci(move_uci)
            except Exception:
                self._send_json({"ok": False, "valid": False, "error": f"Malformed UCI: {move_uci}"}, status=400)
                return

            if mv not in board.legal_moves:
                # Auto-promote to queen if pawn promotion suffix omitted
                if mv.promotion is None and len(move_uci) == 4:
                    q_mv = chess.Move(mv.from_square, mv.to_square, promotion=chess.QUEEN)
                    if q_mv in board.legal_moves:
                        mv = q_mv
                if mv not in board.legal_moves:
                    self._send_json({
                        "ok": True,
                        "valid": False,
                        "fen": board.fen(),
                        "error": f"Illegal move: {move_uci}",
                    })
                    return

            prev_fen = board.fen()
            san = board.san(mv)
            board.push(mv)
            outcome = board.outcome()
            self._send_json({
                "ok": True,
                "valid": True,
                "fen": board.fen(),
                "prev_fen": prev_fen,
                "move_uci": mv.uci(),
                "move_san": san,
                "in_check": bool(board.is_check()),
                "is_game_over": bool(board.is_game_over()),
                "outcome": str(outcome.termination.name) if outcome else None,
                "legal_moves": serialize_legal_moves(board),
            })
            return

        self.send_error(HTTPStatus.NOT_FOUND, "Not found")


def create_server(host: str = "127.0.0.1", port: int = 8090) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), MahixRequestHandler)
