# Copyright (C) 2026 Amirhossein Haddadi
# SPDX-License-Identifier: GPL-3.0-only
"""Comprehensive unit and integration tests for PGN import, Game Review, and Local-LLM Coach."""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

import chess

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from coach import CoachConfig, CoachService, RECOMMENDED_OPEN_MODELS
from coach.config import is_loopback_base_url, is_safe_local_folder, is_unc_or_network_path
from coach.classifier import classify_move, compute_game_summary, cp_to_win_pct
from coach.evidence import (
    CoachEngineWorker,
    _probe_obvious_sacrifice_refutation,
    build_move_evidence,
    build_position_evidence,
    extract_classical_features,
    extract_nnue_delta,
)
from coach.explainer import (
    CoachExplainer,
    _build_move_brief,
    _extract_arrows,
    render_deterministic_move,
    verify_san_mentions,
)
from coach.llm_client import LocalLLMClient, strip_thinking_tags
from coach.motifs import analyze_pv, detect_hanging_pieces, detect_move_motifs, detect_trapped_pieces
from coach.openings import (
    OPENING_BOOK_KNOWLEDGE,
    describe_opening_move_purpose,
    identify_opening,
    probe_book_options,
)
from coach.reviewer import GameReviewer
from coach.runtime import LocalLLMRuntimeManager, scan_llm_folder
from gui.engine_controller import EngineGameController
import play


class _MockLLMHandler(BaseHTTPRequestHandler):
    reply_text = "<think>internal chain</think>Best move is **Nf3**, developing a knight and targeting e5."
    available_models = ["qwen3:8b", "qwen2.5:7b"]

    def log_message(self, format, *args):
        pass

    def do_GET(self):
        if self.path.endswith("/models"):
            body = json.dumps({
                "object": "list",
                "data": [{"id": m, "object": "model"} for m in self.available_models],
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        if self.path.endswith("/chat/completions"):
            length = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(length) if length > 0 else b""
            try:
                req_body = json.loads(raw.decode("utf-8")) if raw else {}
            except Exception:
                req_body = {}
            if req_body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                # Split across <think> boundary intentionally to test streaming tag filter
                parts = [
                    "<thi",
                    "nk>internal ",
                    "chain</thi",
                    "nk>Best move is ",
                    "**Nf3**, developing ",
                    "a knight and targeting e5.",
                ]
                for p in parts:
                    frame = json.dumps({
                        "id": "mock-1",
                        "model": self.available_models[0],
                        "choices": [{"index": 0, "delta": {"content": p}}],
                    }).encode("utf-8")
                    self.wfile.write(b"data: " + frame + b"\n\n")
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return

            body = json.dumps({
                "id": "mock-1",
                "model": self.available_models[0],
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": self.reply_text},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70},
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()


class TestPgnImportExport(unittest.TestCase):
    def test_standard_and_custom_fen_pgn(self):
        ctrl = EngineGameController()
        try:
            pgn = '[Event "Test Match"]\n[White "Alice"]\n[Black "Bob"]\n\n1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 *'
            res = ctrl.load_pgn(pgn)
            self.assertTrue(res["success"])
            self.assertEqual(res["moves_count"], 6)
            self.assertEqual(res["headers"]["White"], "Alice")
            self.assertEqual(ctrl.game_mode, "analysis")
            self.assertEqual(ctrl.view_ply, 0)

            exported = ctrl.export_pgn()
            self.assertIn('[White "Alice"]', exported)
            self.assertIn("1. e4 e5 2. Nf3 Nc6 3. Bb5 a6", exported)

            # Bare move list without headers
            res_bare = ctrl.load_pgn("1. d4 d5 2. c4")
            self.assertTrue(res_bare["success"])
            self.assertEqual(res_bare["moves_count"], 3)

            # Custom FEN PGN
            custom_pgn = (
                '[SetUp "1"]\n'
                '[FEN "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1"]\n\n'
                "1. e4 Kd7 2. e5 *"
            )
            res_fen = ctrl.load_pgn(custom_pgn)
            self.assertTrue(res_fen["success"])
            self.assertEqual(res_fen["moves_count"], 3)
            self.assertIn('[FEN "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1"]', ctrl.export_pgn())

            # Empty / invalid PGN
            self.assertFalse(ctrl.load_pgn("   ")["success"])
            self.assertFalse(ctrl.load_pgn("1. Qxf9??")["success"])
        finally:
            ctrl.shutdown()


class TestMotifsAndClassifier(unittest.TestCase):
    def test_tactical_motifs_fork_pin_hanging(self):
        # Knight fork on c7 forking king e8 and rook a8
        b_fork = chess.Board("r3k3/8/8/1N6/8/8/8/4K3 w - - 0 1")
        m_fork = detect_move_motifs(b_fork, chess.Move.from_uci("b5c7"))
        self.assertTrue(m_fork["gives_check"])
        self.assertTrue(len(m_fork["fork_targets"]) >= 2)
        self.assertTrue(any("forks" in t for t in m_fork["tags"]))

        # Pin: White bishop moves c2->b3 pinning Black knight on d5 to Black king on e6
        b_pin = chess.Board("8/8/4k3/3n4/8/8/2B5/4K3 w - - 0 1")
        m_pin = detect_move_motifs(b_pin, chess.Move.from_uci("c2b3"))
        self.assertTrue(any("knight on d5" in p for p in m_pin["new_pins"]))

        # Hanging piece detection
        b_hang = chess.Board("4k3/8/8/3q4/8/8/3R4/4K3 w - - 0 1")
        hanging = detect_hanging_pieces(b_hang, chess.BLACK)
        self.assertTrue(any("queen on d5" in h for h in hanging))

        # PV material gain
        b_cap = chess.Board("4k3/8/8/3q4/8/8/3R4/4K3 w - - 0 1")
        pv_info = analyze_pv(b_cap, ["d2d5"])
        self.assertEqual(pv_info["material_delta"], 9)

        # Trapped piece detection: a2a4 traps Black knight on b5 (Berlin / Ruy Lopez trap)
        b_trap = chess.Board("r1bqkb1r/pppp1ppp/2n5/1n2P3/8/5N2/PPP2PPP/RNBQ1RK1 w kq - 0 7")
        m_trap = detect_move_motifs(b_trap, chess.Move.from_uci("a2a4"))
        self.assertIn("Black knight on b5", m_trap["trapped_pieces"])
        self.assertTrue(any("traps Black knight on b5 with no safe retreat" in t for t in m_trap["tags"]))

    def test_classifier_and_summary(self):
        self.assertGreater(cp_to_win_pct(300), 70.0)
        self.assertEqual(cp_to_win_pct(0, is_mate=True, mate_moves=2), 100.0)
        self.assertEqual(cp_to_win_pct(0, is_mate=True, mate_moves=-2), 0.0)

        b = chess.Board()
        mv = chess.Move.from_uci("e2e4")
        best_res = classify_move(
            ply=0,
            board_before=b,
            played_move=mv,
            best_move_uci="e2e4",
            eval_before={"cp_white": 20, "is_mate": False, "mate_moves": 0},
            eval_after={"cp_white": 20, "is_mate": False, "mate_moves": 0},
        )
        self.assertEqual(best_res["classification"], "best")
        self.assertEqual(best_res["accuracy"], 100.0)

        book_res = classify_move(
            ply=0,
            board_before=b,
            played_move=mv,
            best_move_uci="d2d4",
            eval_before={"cp_white": 20, "is_mate": False, "mate_moves": 0},
            eval_after={"cp_white": 18, "is_mate": False, "mate_moves": 0},
            is_book_move=True,
        )
        self.assertEqual(book_res["classification"], "book")

        blunder_res = classify_move(
            ply=2,
            board_before=b,
            played_move=mv,
            best_move_uci="d2d4",
            eval_before={"cp_white": 50, "is_mate": False, "mate_moves": 0},
            eval_after={"cp_white": -450, "is_mate": False, "mate_moves": 0},
        )
        self.assertEqual(blunder_res["classification"], "blunder")
        self.assertLess(blunder_res["accuracy"], 60.0)

        summary = compute_game_summary([best_res, blunder_res], [])
        self.assertIsNotNone(summary["white"]["accuracy"])
        self.assertTrue(len(summary["critical_moments"]) >= 1)


class TestEvidenceLlmAndReviewer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mock_server = ThreadingHTTPServer(("127.0.0.1", 0), _MockLLMHandler)
        cls.mock_port = cls.mock_server.server_address[1]
        cls.mock_thread = threading.Thread(target=cls.mock_server.serve_forever, daemon=True)
        cls.mock_thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.mock_server.shutdown()
        cls.mock_server.server_close()

    def test_mock_llm_client_and_san_verifier(self):
        cfg = CoachConfig(
            enabled=True,
            base_url=f"http://127.0.0.1:{self.mock_port}/v1",
            model="qwen3:8b",
            timeout_sec=5.0,
        )
        client = LocalLLMClient(cfg)
        health = client.check_health()
        self.assertTrue(health["connected"])
        self.assertTrue(health["model_found"])
        self.assertIn("qwen3:8b", health["available_models"])

        self.assertEqual(strip_thinking_tags("<think>abc</think>Hello"), "Hello")

        board = chess.Board()
        ver_ok = verify_san_mentions("Consider Nf3 or e4.", board, [["g1f3"]])
        self.assertTrue(ver_ok["verified"])

        ver_sq = verify_san_mentions("The queen on d8 defends against threats on f7, so play Nf3.", board, [["g1f3"]])
        self.assertTrue(ver_sq["verified"])

        ver_bad = verify_san_mentions("Play Qh9# or Qxf7# immediately!", board, [["g1f3"]])
        self.assertFalse(ver_bad["verified"])
        self.assertIn("Qh9#", ver_bad["unverified_moves"])
        self.assertIn("Qxf7#", ver_bad["unverified_moves"])

        # Offline unreachable port fallback
        offline_cfg = CoachConfig(enabled=True, base_url="http://127.0.0.1:1/v1", model="qwen3:8b", timeout_sec=1.0)
        explainer = CoachExplainer(LocalLLMClient(offline_cfg))
        ev = {
            "kind": "position",
            "engine_available": True,
            "side_to_move": "White",
            "phase": "opening",
            "eval": {"cp_white": 35, "is_mate": False, "mate_moves": 0, "eval_text": "+0.35", "depth": 14, "white_win_pct": 53.2},
            "best_move": {"san": "Nf3", "from_sq": "g1", "to_sq": "f3", "motifs": ["develops the knight to f3"]},
            "pv": {"san": ["Nf3", "Nc6"], "uci": ["g1f3", "b8c6"], "material_delta_pawns": 0, "ends_in_checkmate": False},
            "opponent_threat": None,
            "classical_deltas": ["improves piece mobility (+3 squares)"],
            "nnue_attribution": None,
        }
        res_off = explainer.explain_position(ev, board, use_llm=True)
        self.assertEqual(res_off["source"], "deterministic")
        self.assertIn("Nf3", res_off["text"])
        self.assertNotIn("•", res_off["text"])
        self.assertNotIn("cp", res_off["text"])

        # Connected mock LLM path
        explainer_on = CoachExplainer(client)
        res_on = explainer_on.explain_position(ev, board, use_llm=True)
        self.assertEqual(res_on["source"], "local_llm")
        self.assertTrue(res_on["verification"]["verified"])
        self.assertNotIn("<think>", res_on["text"])

        # Streaming LLM path strips split <think> tags while yielding live deltas
        stream_evs = list(client.generate_stream("sys", "usr"))
        deltas = [e["token"] for e in stream_evs if e.get("event") == "delta"]
        done_evs = [e for e in stream_evs if e.get("event") == "done"]
        self.assertTrue(deltas)
        self.assertEqual(len(done_evs), 1)
        self.assertTrue(done_evs[0]["ok"])
        joined_deltas = "".join(deltas)
        self.assertNotIn("internal chain", joined_deltas)
        self.assertNotIn("<think>", joined_deltas)
        self.assertIn("Nf3", joined_deltas)
        self.assertIn("Best move is **Nf3**", done_evs[0]["text"])

    def test_native_evidence_and_async_reviewer(self):
        feats = extract_classical_features(chess.STARTING_FEN)
        if feats is not None:
            self.assertEqual(len(feats), 24)

        worker = CoachEngineWorker(threads=1, hash_mb=32)
        reviewer = GameReviewer(worker=worker)
        try:
            # Position where Black to move must stop Qxf7#
            threat_fen = "r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 3 3"
            b_threat = chess.Board(threat_fen)
            ev = build_position_evidence(worker, b_threat, model_path=None, include_nnue=False)
            self.assertTrue(ev["engine_available"])
            self.assertIsNotNone(ev["opponent_threat"])
            self.assertEqual(ev["opponent_threat"]["move_san"], "Qxf7#")

            # NNUE attribution check if default Gen-12 MN10-768 or Gen-11 MN11-512 model exists
            self.assertEqual(len(RECOMMENDED_OPEN_MODELS), 3)
            gen12_bin = os.path.join(PROJECT_ROOT, "models", "mahix_nnue_scratch_gen12_mnn10_k768.bin")
            if os.path.isfile(gen12_bin):
                b_start = chess.Board()
                b_after = b_start.copy()
                b_after.push_uci("e2e4")
                nnue_info = extract_nnue_delta(b_start.fen(), b_after.fen(), "e2e4", gen12_bin, pov_white=True)
                self.assertIsNotNone(nnue_info)
                self.assertEqual(nnue_info.get("arch"), "MN10")
                self.assertTrue(nnue_info.get("is_wide"))
                self.assertIn("top_piece_drivers", nnue_info)

            gen11_bin = os.path.join(PROJECT_ROOT, "models", "mahix_nnue_scratch_gen11_mnn11_k512.bin")
            if os.path.isfile(gen11_bin):
                b_start = chess.Board()
                b_after = b_start.copy()
                b_after.push_uci("e2e4")
                nnue_info = extract_nnue_delta(b_start.fen(), b_after.fen(), "e2e4", gen11_bin, pov_white=True)
                self.assertIsNotNone(nnue_info)
                self.assertEqual(nnue_info.get("arch"), "MN11")
                self.assertTrue(nnue_info.get("is_pairwise"))
                self.assertIn("top_piece_drivers", nnue_info)

            # Move evidence on an obvious blunder (leaving queen hanging)
            b_blunder = chess.Board("rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2")
            # Move evidence on an obvious blunder (leaving queen hanging)
            b_ke7 = chess.Board("rnbqkbnr/pppp1ppp/8/4p2Q/4P3/8/PPPP1PPP/RNB1KBNR b KQkq - 1 2")
            mev = build_move_evidence(worker, b_ke7, chess.Move.from_uci("e8e7"), ply=3, include_nnue=False)
            self.assertTrue(mev["engine_available"])
            self.assertIn(mev["played_move"]["classification"], ("mistake", "blunder"))

            # Sacrifice refutation check: Berlin dxe5 leaving Bb5 offered to ...Nxb5, refuted by a4!
            b_before_dxe5 = chess.Board("r1bqkb1r/pppp1ppp/2nn4/1B2p3/3P4/5N2/PPP2PPP/RNBQ1RK1 w kq - 0 6")
            gen11_bin = os.path.join(PROJECT_ROOT, "models", "mahix_nnue_scratch_gen11_mnn11_k512.bin")
            has_gen11 = os.path.isfile(gen11_bin)
            mev_sac = build_move_evidence(
                worker,
                b_before_dxe5,
                chess.Move.from_uci("d4e5"),
                ply=10,
                model_path=gen11_bin if has_gen11 else None,
                include_nnue=False,
            )
            det_text = render_deterministic_move(mev_sac)
            if has_gen11:
                sc = mev_sac.get("sacrifice_check")
                self.assertIsNotNone(sc)
                self.assertEqual(sc["tempting_capture_san"], "Nxb5")
                self.assertEqual(sc["punishment_move_san"], "a4")
                self.assertTrue(sc["traps_piece"])
                self.assertTrue(sc["restores_material"])
                self.assertIn("Nxb5", det_text)
                self.assertIn("a4", det_text)
            else:
                b_after_dxe5 = b_before_dxe5.copy(stack=False)
                b_after_dxe5.push_uci("d4e5")
                sc = mev_sac.get("sacrifice_check") or _probe_obvious_sacrifice_refutation(
                    worker, b_after_dxe5, model_path=None
                )
                self.assertIsNotNone(sc)
                self.assertEqual(sc["tempting_capture_san"], "Nxb5")
                self.assertTrue(sc["traps_piece"] or sc["restores_material"])
                self.assertTrue(sc.get("punishment_move_san"))
                self.assertTrue(det_text)

            # Sveshnikov 11. Nxf6+ straight-up hangs the knight on f6 to Qxf6
            b_before_nxf6 = chess.Board("r1bqk2r/5pbp/p1np1p2/1p1Np3/4P3/N7/PPP2PPP/R2QKB1R w KQkq - 2 11")
            mev_nxf6 = build_move_evidence(
                worker,
                b_before_nxf6,
                chess.Move.from_uci("d5f6"),
                ply=20,
                model_path=gen11_bin if os.path.isfile(gen11_bin) else None,
                include_nnue=False,
            )
            self.assertIn(mev_nxf6["played_move"]["classification"], ("mistake", "blunder"))
            self.assertIsNotNone(mev_nxf6["played_move"].get("direct_blunder_summary"))
            self.assertIn("f6", mev_nxf6["played_move"]["direct_blunder_summary"])
            self.assertIn("Qxf6", mev_nxf6["played_move"]["direct_blunder_summary"])
            nxf6_brief = _build_move_brief(mev_nxf6)
            self.assertIn("primary_reason", nxf6_brief)
            self.assertIn("f6", nxf6_brief["primary_reason"])
            self.assertIn("Black", nxf6_brief["position_after_move"])
            self.assertNotIn("assessment_before", nxf6_brief)
            self.assertNotIn("neural_piece_focus", nxf6_brief)
            self.assertNotIn("structural_effects", nxf6_brief)
            self.assertNotIn("opening_knowledge", nxf6_brief)
            nxf6_prose = render_deterministic_move(mev_nxf6)
            self.assertIn("f6", nxf6_prose)
            self.assertIn("Qxf6", nxf6_prose)
            self.assertIn("Black", nxf6_prose)

            # Async GameReviewer on Fool's Mate (4 plies, g2g4 and e7e5 / f2f3 / d8h4#)
            moves_uci = ["f2f3", "e7e5", "g2g4", "d8h4"]
            reviewer.start_review(
                root_fen=chess.STARTING_FEN,
                moves_uci=moves_uci,
                model_path=None,
                preset="fast",
                game_token=12345,
            )
            deadline = time.time() + 12.0
            st = reviewer.get_status(game_token=12345)
            while st["status"] == "running" and time.time() < deadline:
                time.sleep(0.1)
                st = reviewer.get_status(game_token=12345)

            self.assertEqual(st["status"], "completed")
            self.assertEqual(len(st["moves"]), 4)
            # g2g4 allowing Qh4# must be flagged as a blunder
            self.assertEqual(st["moves"][2]["classification"], "blunder")
            self.assertIsNotNone(st["summary"]["white"]["accuracy"])
        finally:
            reviewer.shutdown()
            worker.shutdown()


class TestPlayWebCoachIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mock_server = ThreadingHTTPServer(("127.0.0.1", 0), _MockLLMHandler)
        cls.mock_port = cls.mock_server.server_address[1]
        cls.mock_thread = threading.Thread(target=cls.mock_server.serve_forever, daemon=True)
        cls.mock_thread.start()

        cls.port = play.find_available_port(8995)
        cls.httpd = play.ThreadedChessServer(("127.0.0.1", cls.port), play.ChessWebHandler)
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()
        cls.base_url = f"http://127.0.0.1:{cls.port}"

    @classmethod
    def tearDownClass(cls):
        if play.coach_service is not None:
            play.coach_service.shutdown()
        play.controller.stop_search()
        play.controller.new_game()
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.mock_server.shutdown()
        cls.mock_server.server_close()

    def _get(self, path: str) -> dict:
        with urllib.request.urlopen(f"{self.base_url}{path}") as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _post(self, path: str, payload: dict) -> dict:
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                play.CSRF_HEADER: play.MAHIX_CSRF_TOKEN,
            },
        )
        with urllib.request.urlopen(req) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def test_pgn_import_and_coach_endpoints(self):
        # Verify Bauhaus dark mode toggle & theme CSS present in GET /
        with urllib.request.urlopen(f"{self.base_url}/") as resp:
            html = resp.read().decode("utf-8")
            self.assertIn("btnThemeToggle", html)
            self.assertIn('data-theme="dark"', html)
            self.assertIn("toggleTheme", html)
            self.assertIn("ev.opening_context", html)

        # Coach defaults to opted-out
        st = self._get("/api/state")
        self.assertTrue(st["coach_available"])
        self.assertFalse(st["coach_enabled"])

        # Import PGN via HTTP
        res_pgn = self._post(
            "/api/load_pgn",
            {"pgn": "1. f3 e5 2. g4 Qh4#", "auto_review": False},
        )
        self.assertTrue(res_pgn["success"])
        self.assertEqual(res_pgn["moves_count"], 4)

        # Opt in to Coach and point at mock LLM
        cfg_res = self._post(
            "/api/coach/config",
            {
                "enabled": True,
                "base_url": f"http://127.0.0.1:{self.mock_port}/v1",
                "model": "qwen3:8b",
                "check_llm": True,
            },
        )
        self.assertTrue(cfg_res["config"]["enabled"])
        self.assertTrue(cfg_res["llm_health"]["connected"])

        # Run async game review via HTTP
        rev = self._post("/api/coach/review", {"action": "start", "preset": "fast"})
        deadline = time.time() + 12.0
        while rev.get("status") == "running" and time.time() < deadline:
            time.sleep(0.1)
            rev = self._get("/api/coach/status")["review"]
        self.assertEqual(rev["status"], "completed")
        self.assertEqual(rev["moves"][2]["classification"], "blunder")

        # Explain played move at ply 3 (g4) deterministically and via mock LLM
        exp_det = self._post("/api/coach/explain", {"mode": "move", "ply": 3, "use_llm": False})
        self.assertTrue(exp_det["ok"])
        self.assertEqual(exp_det["source"], "deterministic")
        self.assertIn("g4", exp_det["text"])

        # Game summary with verified Fool's Mate moves (g4 / Qh4#) succeeds via local LLM
        orig_reply = _MockLLMHandler.reply_text
        try:
            _MockLLMHandler.reply_text = "White weakened the kingside with g4 and fell to Qh4#."
            exp_llm = self._post("/api/coach/explain", {"mode": "game", "use_llm": True})
            self.assertTrue(exp_llm["ok"])
            self.assertEqual(exp_llm["source"], "local_llm")
            self.assertTrue(exp_llm["verification"]["verified"])

            # Fail-closed SAN fallback when mock LLM cites an unverified/illegal move (Qh9#)
            _MockLLMHandler.reply_text = "White should play Qh9# immediately."
            exp_hallucinated = self._post("/api/coach/explain", {"mode": "game", "use_llm": True})
            self.assertTrue(exp_hallucinated["ok"])
            self.assertEqual(exp_hallucinated["source"], "deterministic")
            self.assertIn("SAN verification failed", exp_hallucinated.get("llm_error") or "")
        finally:
            _MockLLMHandler.reply_text = orig_reply

        # Streaming SSE endpoint emits meta, delta tokens, and done (view_ply=0 after load_pgn -> Nf3 legal at startpos)
        req_stream = urllib.request.Request(
            f"{self.base_url}/api/coach/explain_stream",
            data=json.dumps({"mode": "position", "use_llm": True}).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                play.CSRF_HEADER: play.MAHIX_CSRF_TOKEN,
            },
        )
        with urllib.request.urlopen(req_stream) as resp:
            self.assertIn("text/event-stream", resp.headers.get("Content-Type", ""))
            raw_sse = resp.read().decode("utf-8")
        sse_events = [
            json.loads(line[5:].strip())
            for line in raw_sse.splitlines()
            if line.startswith("data:") and line[5:].strip()
        ]
        ev_types = [e.get("event") for e in sse_events]
        self.assertIn("meta", ev_types)
        self.assertIn("delta", ev_types)
        self.assertIn("done", ev_types)
        self.assertEqual([e for e in sse_events if e.get("event") == "done"][-1]["source"], "local_llm")

        # Disable coach cleanly again
        off_res = self._post("/api/coach/config", {"enabled": False})
        self.assertFalse(off_res["config"]["enabled"])

        # Folder scan & stop managed runtime endpoints respond cleanly
        with tempfile.TemporaryDirectory() as tmpdir:
            bin_dir = os.path.join(tmpdir, "bin")
            mod_dir = os.path.join(tmpdir, "models")
            os.makedirs(bin_dir)
            os.makedirs(mod_dir)
            open(os.path.join(bin_dir, "llama-server.exe"), "wb").close()
            with open(os.path.join(mod_dir, "mini-q4_k_m.gguf"), "wb") as fp:
                fp.write(b"GGUF")

            scan_res = self._post("/api/coach/llm/folder", {"action": "scan", "folder": tmpdir})
            self.assertTrue(scan_res["scan"]["ok"])
            self.assertEqual(len(scan_res["scan"]["models"]), 1)

            stop_res = self._post("/api/coach/llm/folder", {"action": "stop"})
            self.assertEqual(stop_res["runtime"]["state"], "idle")

        # Security & correctness checks for loopback URLs, UNC blocking, SAN game verification,
        # monotonic game tokens, and UCI-matched review items
        self.assertTrue(is_loopback_base_url("http://127.0.0.1:11434/v1"))
        self.assertTrue(is_loopback_base_url("http://localhost:8081/v1"))
        self.assertTrue(is_loopback_base_url("http://[::1]:8081/v1"))
        self.assertFalse(is_loopback_base_url("https://example.com/v1"))
        self.assertFalse(is_loopback_base_url("http://192.168.1.50:11434/v1"))
        self.assertTrue(is_unc_or_network_path(r"\\server\share\models"))
        self.assertTrue(is_unc_or_network_path("//server/share/models"))
        self.assertFalse(is_safe_local_folder(r"\\server\share\models"))

        svc = CoachService(CoachConfig(enabled=False, base_url="http://127.0.0.1:11434/v1", api_key="secret-k"))
        try:
            bad_url = svc.update_config({"base_url": "https://evil.example/v1"})
            self.assertFalse(bad_url["ok"])
            self.assertEqual(svc.config.base_url, "http://127.0.0.1:11434/v1")
            self.assertEqual(svc.config.api_key, "secret-k")

            switched_url = svc.update_config({"base_url": "http://localhost:8081/v1"})
            self.assertNotIn("error", switched_url)
            self.assertEqual(svc.config.api_key, "")

            bad_unc = svc.update_config({"llm_folder": r"\\server\share"})
            self.assertFalse(bad_unc["ok"])
            self.assertIn("UNC/network", bad_unc["error"])

            bad_unc_scan = scan_llm_folder(r"\\server\share")
            self.assertFalse(bad_unc_scan["ok"])
            self.assertIn("UNC/network", bad_unc_scan["error"])

            with tempfile.TemporaryDirectory() as td1, tempfile.TemporaryDirectory() as td2:
                ext_model = os.path.join(td2, "outside.gguf")
                with open(ext_model, "wb") as fp:
                    fp.write(b"GGUF")
                svc.config.llm_folder = td1
                bad_ext = svc.configure_llm_folder(td1, model_path=ext_model, auto_start=False, persist=False)
                self.assertFalse(bad_ext["ok"])
                self.assertIn("inside the selected LLM folder", bad_ext["error"])

            # Empty-board game SAN check rejects unplayed startpos moves (e.g. e4) in Fool's Mate
            explainer = CoachExplainer(CoachConfig(enabled=False))
            fools_review = {
                "moves": [
                    {"san": "f3", "best_move_san": "e3", "pv_before_san": [], "pv_after_san": []},
                    {"san": "e5", "best_move_san": "e5", "pv_before_san": [], "pv_after_san": []},
                    {"san": "g4", "best_move_san": "Kf2", "pv_before_san": [], "pv_after_san": []},
                    {"san": "Qh4#", "best_move_san": "Qh4#", "pv_before_san": [], "pv_after_san": []},
                ]
            }
            ver_unplayed = explainer._verify_game_text("Opening with e4 would have been safer than g4.", fools_review)
            self.assertFalse(ver_unplayed["verified"])
            self.assertIn("e4", ver_unplayed["unverified_moves"])
        finally:
            svc.shutdown()

        # Controller monotonic _game_token increments on undo & branch; review_item rejects mismatched uci
        ctrl = EngineGameController()
        try:
            ctrl.game_mode = "analysis"
            ctrl.new_game()
            tok0 = ctrl.get_game_snapshot()["game_token"]
            ctrl.make_human_move(chess.Move.from_uci("e2e4"))
            ctrl.make_human_move(chess.Move.from_uci("e7e5"))
            self.assertEqual(ctrl.get_game_snapshot()["game_token"], tok0)
            self.assertTrue(ctrl.undo_move())
            tok1 = ctrl.get_game_snapshot()["game_token"]
            self.assertGreater(tok1, tok0)
            ctrl.goto_start()
            self.assertTrue(ctrl.make_human_move(chess.Move.from_uci("d2d4")))
            tok2 = ctrl.get_game_snapshot()["game_token"]
            self.assertGreater(tok2, tok1)
        finally:
            ctrl.shutdown()

        stale_ev = build_move_evidence(
            _StubWorker(),
            chess.Board(),
            chess.Move.from_uci("e2e4"),
            ply=1,
            review_item={"uci": "d2d4", "classification": "book"},
            include_nnue=False,
        )
        self.assertNotEqual(stale_ev["played_move"]["classification"], "book")


class _StubWorker:
    def analyze(self, board, model_path=None, depth=14, time_sec=0.25):
        legal = list(board.legal_moves)
        mv = legal[0] if legal else None
        return {
            "cp_white": 20,
            "is_mate": False,
            "mate_moves": 0,
            "eval_text": "+0.20",
            "depth": depth,
            "nodes": 1000,
            "pv_uci": [mv.uci()] if mv else [],
            "best_move_uci": mv.uci() if mv else None,
        }


class _MockBookEntry:
    def __init__(self, move, weight):
        self.move = move
        self.weight = weight


class _MockBookReader:
    def __init__(self, entries_by_fen):
        self.entries_by_fen = entries_by_fen

    def find_all(self, board):
        key = " ".join(board.fen().split()[:4])
        return list(self.entries_by_fen.get(key, []))


class _MockBook:
    def __init__(self, entries_by_fen):
        self.reader = _MockBookReader(entries_by_fen)

    def get_book_move(self, board):
        entries = self.reader.find_all(board)
        if not entries:
            return None
        entries.sort(key=lambda e: e.weight, reverse=True)
        return entries[0].move


class TestOpeningKnowledge(unittest.TestCase):
    def test_all_curated_opening_lines_are_legal(self):
        self.assertGreaterEqual(len(OPENING_BOOK_KNOWLEDGE), 50)
        for entry in OPENING_BOOK_KNOWLEDGE:
            b = chess.Board()
            for san in entry["moves_san"]:
                mv = b.parse_san(san)
                self.assertIn(mv, b.legal_moves, f"Illegal SAN {san} in {entry['name']}")
                b.push(mv)
            self.assertTrue(entry["white_plan"].strip())
            self.assertTrue(entry["black_plan"].strip())
            self.assertTrue(entry["themes"])

    def test_identify_opening_direct_and_transpositions(self):
        # Berlin Defense Open Variation (C67)
        b_berlin = chess.Board()
        for san in ["e4", "e5", "Nf3", "Nc6", "Bb5", "Nf6", "O-O", "Nxe4", "d4", "Nd6"]:
            b_berlin.push_san(san)
        m_berlin = identify_opening(b_berlin)
        self.assertIsNotNone(m_berlin)
        self.assertEqual(m_berlin["eco"], "C67")
        self.assertIn("Berlin", m_berlin["name"])

        # Sicilian Najdorf (B90)
        b_najdorf = chess.Board()
        for san in ["e4", "c5", "Nf3", "d6", "d4", "cxd4", "Nxd4", "Nf6", "Nc3", "a6"]:
            b_najdorf.push_san(san)
        m_najdorf = identify_opening(b_najdorf)
        self.assertIsNotNone(m_najdorf)
        self.assertEqual(m_najdorf["eco"], "B90")
        self.assertIn("Najdorf", m_najdorf["name"])

        # QGD reached via Indian move order transposition: 1. d4 Nf6 2. c4 e6 3. Nf3 d5
        b_qgd = chess.Board()
        for san in ["d4", "Nf6", "c4", "e6", "Nf3", "d5"]:
            b_qgd.push_san(san)
        m_qgd = identify_opening(b_qgd)
        self.assertIsNotNone(m_qgd)
        self.assertEqual(m_qgd["eco"], "D37")
        self.assertIn("Queen's Gambit Declined", m_qgd["name"])

    def test_opening_move_purposes(self):
        b1 = chess.Board()
        p_e4 = describe_opening_move_purpose(b1, b1.parse_san("e4"))
        self.assertIn("central", p_e4.lower())

        b2 = chess.Board()
        p_g3 = describe_opening_move_purpose(b2, b2.parse_san("g3"))
        self.assertIn("fianchetto", p_g3.lower())

        b_castle = chess.Board("r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4")
        p_oo = describe_opening_move_purpose(b_castle, b_castle.parse_san("O-O"))
        self.assertIn("king", p_oo.lower())

    def test_multi_entry_book_probe_and_book_prose(self):
        # Position before Black's 1...c5 or 1...e5 after 1. e4
        b_after_e4 = chess.Board()
        b_after_e4.push_san("e4")
        key = " ".join(b_after_e4.fen().split()[:4])
        mv_e5 = b_after_e4.parse_san("e5")
        mv_c5 = b_after_e4.parse_san("c5")
        mock_book = _MockBook(
            {
                key: [
                    _MockBookEntry(mv_e5, 100),
                    _MockBookEntry(mv_c5, 80),
                ]
            }
        )
        # 2nd weighted entry (c5) is recognized as a book move
        probe = probe_book_options(mock_book, b_after_e4, mv_c5)
        self.assertTrue(probe["in_book"])
        self.assertTrue(probe["move_in_book"])
        self.assertEqual(probe["book_top_move"], "e5")
        self.assertEqual(probe["book_alternatives"], ["e5", "c5"])

        # Deterministic book move feedback includes opening name & strategic plans without bullets or cp
        ev = build_move_evidence(
            worker=_StubWorker(),
            board_before=b_after_e4,
            played_move=mv_c5,
            ply=1,
            include_nnue=False,
            root_fen=chess.STARTING_FEN,
            moves_uci=["e2e4", "c7c5"],
            book=mock_book,
        )
        self.assertEqual(ev["played_move"]["classification"], "book")
        self.assertIsNotNone(ev.get("opening_context"))
        self.assertEqual(ev["opening_context"]["eco"], "B20")
        self.assertIn("Sicilian", ev["opening_context"]["name"])

        prose = render_deterministic_move(ev)
        self.assertIn("Sicilian Defense", prose)
        self.assertIn("B20", prose)
        self.assertNotIn("•", prose)
        self.assertNotIn("cp", prose)
        self.assertIn("e5", prose)

    def test_extract_arrows_filters_sound_moves(self):
        base_move = {
            "kind": "move",
            "played_move": {"uci": "f1b5", "from_sq": "f1", "to_sq": "b5", "classification": "book"},
            "best_move": {"uci": "d2d4", "from_sq": "d2", "to_sq": "d4"},
            "refutation": {"top_reply": {"from_sq": "g8", "to_sq": "e7"}},
        }
        self.assertEqual(_extract_arrows(base_move), [])
        best_ev = {
            **base_move,
            "played_move": {"uci": "f1b5", "from_sq": "f1", "to_sq": "b5", "classification": "best"},
        }
        self.assertEqual(_extract_arrows(best_ev), [])

        blunder_ev = {
            **base_move,
            "played_move": {"uci": "g2g4", "from_sq": "g2", "to_sq": "g4", "classification": "blunder"},
        }
        arrows = _extract_arrows(blunder_ev)
        self.assertEqual(len(arrows), 2)
        self.assertEqual(arrows[0]["kind"], "best")
        self.assertEqual(arrows[1]["kind"], "refutation")

    def test_sveshnikov_bg7_motifs_traps_and_zero_prompt_leakage(self):
        b_before = chess.Board("r1bqkb1r/5p1p/p1np1p2/1p1Np3/4P3/N7/PPP2PPP/R2QKB1R b KQkq - 1 10")
        m_bg7 = detect_move_motifs(b_before, b_before.parse_san("Bg7"))
        self.assertIn("prepares kingside castling", m_bg7["tags"])

        # White playing Bxb5 where a6xb5 captures the bishop must NOT falsely report Nc6 as trapped
        b_white_turn = chess.Board("r1bqkb1r/5p1p/p1np1p2/1p1Np3/4P3/N7/PPP2PPP/R2QKB1R w KQkq - 1 10")
        mv_bxb5 = b_white_turn.parse_san("Bxb5")
        b_after_bxb5 = b_white_turn.copy(stack=False)
        b_after_bxb5.push(mv_bxb5)
        self.assertEqual(detect_trapped_pieces(b_white_turn, b_after_bxb5, mv_bxb5), [])

        # Middlegame Best move brief omits opening_knowledge & engine_top_choice, and prompt omits unused fields
        mock_ev = {
            "kind": "move",
            "engine_available": True,
            "side": "Black",
            "phase": "middlegame",
            "played_move": {
                "uci": "f8g7",
                "san": "Bg7",
                "classification": "best",
                "label": "Best",
                "eval_before": "+0.05",
                "eval_after": "+0.04",
                "eval_before_cp_white": 5,
                "eval_after_cp_white": 4,
                "motifs": m_bg7["tags"],
            },
            "best_move": {"uci": "f6f5", "san": "f5", "pv_san": ["f5", "Bd3"], "motifs": []},
            "refutation": {"top_reply": {"san": "Bd3", "motifs": []}, "pv_san": ["Bd3"]},
            "opening_context": {
                "eco": "B33",
                "name": "Sicilian Defense: Sveshnikov Variation",
                "white_plan": "Target d6.",
                "black_plan": "Play f5.",
                "themes": ["f5 counterplay"],
            },
        }
        brief = _build_move_brief(mock_ev)
        self.assertNotIn("opening_knowledge", brief)
        self.assertNotIn("engine_top_choice", brief)
        self.assertNotIn("better_move", brief)
        self.assertNotIn("neural_piece_focus", brief)
        prompt = CoachExplainer(LocalLLMClient(CoachConfig()))._build_move_prompt(mock_ev)
        self.assertNotIn("if_sacrifice_accepted", prompt)
        self.assertNotIn("book_alternatives", prompt)


class TestLocalLLMRuntime(unittest.TestCase):
    def test_scan_llm_folder_finds_binary_and_filters_mmproj(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            bin_dir = os.path.join(tmpdir, "bin")
            mod_dir = os.path.join(tmpdir, "models")
            empty_dir = os.path.join(tmpdir, "empty")
            os.makedirs(bin_dir)
            os.makedirs(mod_dir)
            os.makedirs(empty_dir)

            srv = os.path.join(bin_dir, "llama-server.exe" if os.name == "nt" else "llama-server")
            gguf = os.path.join(mod_dir, "qwen2.5-3b-instruct-q4_k_m.gguf")
            mmproj = os.path.join(mod_dir, "mmproj-model-f16.gguf")
            open(srv, "wb").close()
            open(gguf, "wb").write(b"GGUF")
            open(mmproj, "wb").write(b"MMPROJ")

            res_root = scan_llm_folder(tmpdir)
            self.assertTrue(res_root["ok"])
            self.assertEqual(os.path.abspath(res_root["server_path"]), os.path.abspath(srv))
            self.assertEqual(len(res_root["models"]), 1)
            self.assertEqual(res_root["models"][0]["alias"], "qwen2.5-3b-instruct")

            # Selecting the models/ subfolder still resolves sibling ../bin/llama-server
            res_sub = scan_llm_folder(mod_dir)
            self.assertTrue(res_sub["ok"])
            self.assertEqual(os.path.abspath(res_sub["server_path"]), os.path.abspath(srv))

            # Missing GGUF vs missing folder errors are clear
            res_empty = scan_llm_folder(empty_dir)
            self.assertFalse(res_empty["ok"])
            self.assertIn("No .gguf", res_empty["error"])

    def test_runtime_manager_lifecycle_with_mock_server(self):
        mock_srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockLLMHandler)
        mock_port = mock_srv.server_address[1]
        srv_thread = threading.Thread(target=mock_srv.serve_forever, daemon=True)
        srv_thread.start()

        class _FakeProc:
            def __init__(self):
                self.stderr = None
                self.terminated = False

            def poll(self):
                return 0 if self.terminated else None

            def terminate(self):
                self.terminated = True

            def wait(self, timeout=None):
                return 0

            def kill(self):
                self.terminated = True

        fake_proc = _FakeProc()
        ready_events = []

        with tempfile.TemporaryDirectory() as tmpdir:
            srv = os.path.join(tmpdir, "llama-server.exe" if os.name == "nt" else "llama-server")
            gguf = os.path.join(tmpdir, "qwen2.5-3b-instruct-q4_k_m.gguf")
            open(srv, "wb").close()
            open(gguf, "wb").write(b"GGUF")

            mgr = LocalLLMRuntimeManager()
            try:
                with mock.patch("coach.runtime._find_free_port", return_value=mock_port), mock.patch(
                    "coach.runtime.subprocess.Popen", return_value=fake_proc
                ) as popen_mock:
                    st = mgr.start_from_folder(
                        tmpdir,
                        on_ready=lambda u, a: ready_events.append((u, a)),
                    )
                    self.assertIn(st["state"], ("starting", "running"))
                    self.assertTrue(popen_mock.called)

                    deadline = time.monotonic() + 5.0
                    while time.monotonic() < deadline and not ready_events:
                        time.sleep(0.05)

                    st2 = mgr.get_status()
                    self.assertEqual(st2["state"], "running")
                    self.assertEqual(len(ready_events), 1)
                    self.assertEqual(ready_events[0][0], f"http://127.0.0.1:{mock_port}/v1")
                    self.assertEqual(ready_events[0][1], "qwen2.5-3b-instruct")

                    stopped = mgr.stop()
                    self.assertEqual(stopped["state"], "idle")
                    self.assertTrue(fake_proc.terminated)
            finally:
                mgr.shutdown()
                mock_srv.shutdown()
                mock_srv.server_close()


if __name__ == "__main__":
    unittest.main()
