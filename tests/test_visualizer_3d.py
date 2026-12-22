import ctypes
import json
import os
import sys
import threading
import unittest
import urllib.request

import chess
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from visualizer.nnue_inspector import NNUEInspector
from visualizer.search_tracer import NativeVerdictBridge, SearchTracer
from visualizer.server import create_server


PARITY_POSITIONS = [
    ("Startpos", chess.STARTING_FEN),
    ("Kiwipete", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"),
    ("Sicilian Najdorf", "rnbqkb1r/1p2pppp/p2p1n2/8/3NP3/2N5/PPP2PPP/R1BQKB1R w KQkq - 0 6"),
    ("Tactical Fork", "r1bqkb1r/pppp1ppp/2n5/4p3/2B1n3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 5"),
    ("King Under Attack", "r1b2rk1/pp1p1ppp/2p5/4q3/2B5/5Q2/P1P2PPP/R3R1K1 b - - 1 15"),
    ("Queen vs Rook Endgame", "8/8/5k2/8/8/2K5/4Q3/6r1 w - - 0 1"),
]

TEST_MODELS = [
    ("MNN7", os.path.join(PROJECT_ROOT, "models", "mahix_nnue_scratch_gen10.bin")),
    ("MN11", os.path.join(PROJECT_ROOT, "models", "mahix_nnue_scratch_gen11_mnn11_k512.bin")),
    ("MN10", os.path.join(PROJECT_ROOT, "models", "mahix_nnue_scratch_gen12_mnn10_k768.bin")),
    ("MNN9", os.path.join(PROJECT_ROOT, "models", "mahix_nnue_scratch_gen9_mnn9.bin")),
]


class TestVisualizer3D(unittest.TestCase):
    @staticmethod
    def _load_native_dll():
        dll_path = os.path.join(PROJECT_ROOT, "native", "mahix_m18_core.dll")
        if not os.path.exists(dll_path):
            raise unittest.SkipTest(f"Native DLL not found: {dll_path}")
        dll = ctypes.CDLL(dll_path)
        dll.mahix_load_nnue.argtypes = [ctypes.c_char_p]
        dll.mahix_load_nnue.restype = ctypes.c_int
        dll.mahix_evaluate_nnue.argtypes = [ctypes.c_char_p]
        dll.mahix_evaluate_nnue.restype = ctypes.c_int
        return dll

    def test_nnue_cpp_parity_all_4_architectures(self):
        dll = self._load_native_dll()
        for expected_arch, model_path in TEST_MODELS:
            self.assertTrue(os.path.isfile(model_path), f"Missing model: {model_path}")
            loaded = dll.mahix_load_nnue(model_path.encode("utf-8"))
            self.assertEqual(loaded, 1, f"DLL failed to load {model_path}")

            model = NNUEInspector.get_model(model_path)
            self.assertEqual(model.arch, expected_arch)

            for pos_name, fen in PARITY_POSITIONS:
                with self.subTest(arch=expected_arch, position=pos_name):
                    cpp_cp = int(dll.mahix_evaluate_nnue(fen.encode("utf-8")))
                    snap = NNUEInspector.inspect(fen, model_path)
                    py_cp = int(snap["heads"]["raw_cp"])
                    diff = abs(py_cp - cpp_cp)
                    self.assertLessEqual(
                        diff,
                        1,
                        f"{expected_arch} parity mismatch on {pos_name}: py={py_cp} cpp={cpp_cp}",
                    )

                    # Also verify evaluate_fast matches inspect raw_cp
                    board = chess.Board(fen)
                    acc_w, acc_b, *_ = NNUEInspector.compute_accumulator(model, board)
                    fast_cp = NNUEInspector.evaluate_fast(
                        model, acc_w, acc_b, board.turn == chess.WHITE, len(board.piece_map())
                    )
                    self.assertEqual(fast_cp, py_cp)

    def test_incremental_accumulator_exactness(self):
        scenarios = [
            (
                "normal_move",
                chess.STARTING_FEN,
                "e2e4",
            ),
            (
                "capture",
                "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
                "d5e6",
            ),
            (
                "castle_kingside",
                "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
                "e1g1",
            ),
            (
                "castle_queenside",
                "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
                "e1c1",
            ),
            (
                "en_passant",
                "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
                "e5f6",
            ),
            (
                "queen_promotion",
                "8/3P4/8/8/8/6k1/8/6K1 w - - 0 1",
                "d7d8q",
            ),
            (
                "king_bucket_and_hm_transition",
                "4k3/8/8/8/8/8/P7/4K3 w - - 0 1",
                "e1d1",
            ),
            (
                "king_rank_bucket_transition",
                "4k3/8/8/8/8/8/2K5/8 w - - 0 1",
                "c2c3",
            ),
        ]

        for arch, model_path in TEST_MODELS:
            model = NNUEInspector.get_model(model_path)
            for label, fen, move_uci in scenarios:
                with self.subTest(arch=arch, scenario=label):
                    board_before = chess.Board(fen)
                    move = chess.Move.from_uci(move_uci)
                    self.assertIn(move, board_before.legal_moves)

                    acc_w, acc_b, w_kb, b_kb, w_or, b_or, _ = NNUEInspector.compute_accumulator(model, board_before)
                    board_after = board_before.copy(stack=False)
                    board_after.push(move)

                    (
                        inc_w,
                        inc_b,
                        inc_w_kb,
                        inc_b_kb,
                        inc_w_or,
                        inc_b_or,
                        w_ref,
                        _,
                        ops,
                    ) = NNUEInspector.update_accumulator(
                        model, acc_w, acc_b, w_kb, b_kb, w_or, b_or, board_before, move, board_after=board_after
                    )

                    ref_w, ref_b, ref_w_kb, ref_b_kb, ref_w_or, ref_b_or, _ = NNUEInspector.compute_accumulator(
                        model, board_after
                    )

                    self.assertEqual(inc_w_kb, ref_w_kb)
                    self.assertEqual(inc_b_kb, ref_b_kb)
                    self.assertEqual(inc_w_or, ref_w_or)
                    self.assertEqual(inc_b_or, ref_b_or)
                    self.assertEqual(int(np.max(np.abs(inc_w.astype(np.int32) - ref_w.astype(np.int32)))), 0)
                    self.assertEqual(int(np.max(np.abs(inc_b.astype(np.int32) - ref_b.astype(np.int32)))), 0)
                    if label == "king_bucket_and_hm_transition":
                        self.assertTrue(w_ref, f"{arch} should refresh white king on e1d1")
                    elif label == "king_rank_bucket_transition":
                        if arch in ("MN11", "MN10", "MNN9"):
                            self.assertTrue(w_ref, f"{arch} should refresh white king on c2c3")
                    else:
                        if arch == "MNN9" and label in ("castle_kingside", "castle_queenside"):
                            self.assertTrue(w_ref)
                        elif not w_ref:
                            self.assertGreater(len(ops), 0)

    def test_search_tracer_correctness(self):
        model_path = TEST_MODELS[0][1]  # MNN7
        model = NNUEInspector.get_model(model_path)

        for name, fen in [
            ("Kiwipete", PARITY_POSITIONS[1][1]),
            ("Tactical Fork", PARITY_POSITIONS[3][1]),
        ]:
            with self.subTest(position=name):
                tracer = SearchTracer(model, max_nodes=280)
                res = tracer.run(fen, depth=3)
                search = res["search"]
                root_candidates = res["root_candidates"]

                # Legal PV moves
                pv_uci = search["pv_uci"]
                self.assertGreater(len(pv_uci), 0)
                self.assertEqual(pv_uci[0], search["best_move_uci"])
                board = chess.Board(fen)
                for uci in pv_uci:
                    mv = chess.Move.from_uci(uci)
                    self.assertIn(mv, board.legal_moves, f"Illegal PV move {uci} on {name}")
                    board.push(mv)

                # Valid tree parent/child links & reachability from root 0
                nodes = search["nodes_list"]
                self.assertGreater(len(nodes), 1)
                self.assertEqual(nodes[0]["id"], 0)
                self.assertIsNone(nodes[0]["parent_id"])
                for idx, node in enumerate(nodes):
                    self.assertEqual(node["id"], idx)
                    pid = node["parent_id"]
                    if idx > 0:
                        self.assertIsNotNone(pid)
                        self.assertTrue(0 <= pid < len(nodes))
                        self.assertIn(idx, nodes[pid]["children_ids"])
                    for cid in node["children_ids"]:
                        self.assertTrue(0 <= cid < len(nodes))
                        self.assertEqual(nodes[cid]["parent_id"], idx)

                visited = set()
                stack = [0]
                while stack:
                    cur = stack.pop()
                    self.assertNotIn(cur, visited)
                    visited.add(cur)
                    stack.extend(nodes[cur]["children_ids"])
                self.assertEqual(len(visited), len(nodes))

                # Non-empty timeline events
                self.assertGreater(len(search["events"]), 0)

                # At least 2 distinct pruning gates fired
                telemetry = search["telemetry"]
                pruning_keys = ["razor", "rfp", "nmp", "probcut", "lmp", "hist", "fp", "see", "delta", "tt_cutoffs"]
                fired_gates = {k for k in pruning_keys if telemetry.get(k, 0) > 0}
                node_gates = {n["pruning_gate"] for n in nodes if n.get("pruning_gate")}
                self.assertGreaterEqual(
                    len(fired_gates | node_gates),
                    2,
                    f"Expected >= 2 pruning gates fired on {name}, got telemetry={fired_gates}, nodes={node_gates}",
                )

                # Valid root candidates
                self.assertGreater(len(root_candidates), 0)
                legal_set = {m.uci() for m in chess.Board(fen).legal_moves}
                cand_ucis = {c["uci"] for c in root_candidates}
                self.assertIn(search["best_move_uci"], cand_ucis)
                self.assertTrue(cand_ucis.issubset(legal_set))

                # Native C++ verdict parity
                snap = NNUEInspector.inspect(fen, model_path)
                verdict = NativeVerdictBridge.evaluate_and_search(
                    fen, model_path, nnue_py_cp=snap["heads"]["raw_cp"], max_depth=8, time_limit_ms=100
                )
                self.assertTrue(verdict["available"])
                self.assertLessEqual(verdict["parity_diff_cp"], 1)

    def test_phase13_search_upgrades(self):
        from visualizer.search_tracer import (
            _AccFrame,
            _major_corr_idx,
            _minor_corr_idx,
            _pawn_corr_idx,
        )

        model = NNUEInspector.get_model(TEST_MODELS[0][1])
        kiwipete = PARITY_POSITIONS[1][1]
        tracer = SearchTracer(model, max_nodes=280)
        res = tracer.run(kiwipete, depth=3)
        search = res["search"]

        self.assertEqual(search.get("search_version"), "Phase 13")
        self.assertIn("mdp", search["telemetry"])
        self.assertTrue(hasattr(tracer, "minor_corrhist"))
        self.assertTrue(hasattr(tracer, "major_corrhist"))
        self.assertTrue(hasattr(tracer, "pawn_history"))
        self.assertGreater(len(tracer.pawn_history), 0)

        # Verify 6-table CorrHist applies up to [-256, 256] when 1200 <= |raw| < 3000
        high_mat_fen = "r3k3/8/8/8/8/8/PPPPPPPP/RNBQKBNR w KQ - 0 1"
        hm_board = chess.Board(high_mat_fen)
        hm_tracer = SearchTracer(model, max_nodes=120)
        acc_w, acc_b, w_kb, b_kb, w_or, b_or, _ = NNUEInspector.compute_accumulator(model, hm_board)
        acc = _AccFrame(acc_w, acc_b, w_kb, b_kb, w_or, b_or, False)
        raw0, stat0, _, corr0, _ = hm_tracer._compute_static_eval(hm_board, 0, acc, None, 0, need_summary=False)
        self.assertGreaterEqual(abs(raw0), 1200)
        self.assertLess(abs(raw0), 3000)
        self.assertEqual(corr0, 0)

        us_idx = 0 if hm_board.turn == chess.WHITE else 1
        hm_tracer.minor_corrhist[us_idx][_minor_corr_idx(hm_board)] = 32768
        hm_tracer.major_corrhist[us_idx][_major_corr_idx(hm_board)] = 32768
        hm_tracer.pawn_corrhist[us_idx][_pawn_corr_idx(hm_board)] = 32768
        _, stat1, _, corr1, _ = hm_tracer._compute_static_eval(hm_board, 0, acc, None, 0, need_summary=False)
        self.assertEqual(corr1, 256)
        self.assertEqual(stat1 - stat0, 256)

        # Promotion-guarded QSearch Delta & Mate Distance Pruning on forced mate
        promo_fen = "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8"
        promo_tracer = SearchTracer(model, max_nodes=240)
        promo_res = promo_tracer.run(promo_fen, depth=3)
        self.assertEqual(promo_res["search"]["search_version"], "Phase 13")
        self.assertIsNotNone(promo_res["search"]["best_move_uci"])

        mate_fen = "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1"
        mate_tracer = SearchTracer(model, max_nodes=240)
        mate_res = mate_tracer.run(mate_fen, depth=3)
        self.assertEqual(mate_res["search"]["best_move_uci"], "d1d8")
        self.assertGreaterEqual(mate_res["search"]["score"], 29000)
        self.assertGreater(mate_res["search"]["telemetry"]["mdp"], 0)


class TestVisualizerServerAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.httpd = create_server("127.0.0.1", 0)
        cls.port = cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()
        cls.base_url = f"http://127.0.0.1:{cls.port}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def _get(self, path: str):
        with urllib.request.urlopen(f"{self.base_url}{path}", timeout=10) as resp:
            return resp.status, resp.headers.get("Content-Type", ""), resp.read().decode("utf-8")

    def _post_json(self, path: str, payload: dict):
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))

    def test_static_and_vendor_assets(self):
        status, ctype, html = self._get("/")
        self.assertEqual(status, 200)
        self.assertIn("text/html", ctype)
        self.assertIn("importmap", html)
        self.assertIn('id="viewport"', html)

        status, ctype, three_js = self._get("/static/vendor/three.module.min.js")
        self.assertEqual(status, 200)
        self.assertIn("javascript", ctype)
        self.assertGreater(len(three_js), 100000)

        status, ctype, orbit_js = self._get("/static/vendor/OrbitControls.js")
        self.assertEqual(status, 200)
        self.assertIn("javascript", ctype)
        self.assertIn("'three'", orbit_js)

    def test_api_endpoints_schemas(self):
        # /api/meta
        status, _, meta_raw = self._get("/api/meta")
        self.assertEqual(status, 200)
        meta = json.loads(meta_raw)
        self.assertIn("models", meta)
        self.assertIn("presets", meta)
        self.assertGreater(len(meta["models"]), 0)
        self.assertLessEqual(len(meta["models"]), 3)
        self.assertGreater(len(meta["presets"]), 0)
        self.assertEqual(meta["default_model"], "models/mahix_nnue_scratch_gen12_mnn10_k768.bin")
        self.assertIn("default_fen", meta)

        # /api/analyze
        kiwipete = PARITY_POSITIONS[1][1]
        status, analyze = self._post_json(
            "/api/analyze",
            {"fen": kiwipete, "model_path": meta["default_model"], "depth": 3},
        )
        self.assertEqual(status, 200)
        self.assertTrue(analyze["ok"])
        self.assertIn("nnue", analyze)
        self.assertIn("search", analyze)
        self.assertIn("root_candidates", analyze)
        self.assertIn("native_verdict", analyze)
        self.assertTrue(analyze["native_verdict"]["available"])
        self.assertLessEqual(analyze["native_verdict"]["parity_diff_cp"], 1)
        self.assertEqual(analyze["search"].get("search_version"), "Phase 13")
        self.assertIn("mdp", analyze["search"]["telemetry"])
        self.assertGreater(len(analyze["search"]["nodes_list"]), 0)
        self.assertGreater(len(analyze["search"]["events"]), 0)

        # /api/move
        status, move_res = self._post_json(
            "/api/move",
            {"fen": chess.STARTING_FEN, "from": "e2", "to": "e4"},
        )
        self.assertEqual(status, 200)
        self.assertTrue(move_res["ok"])
        self.assertTrue(move_res["valid"])
        self.assertEqual(move_res["move_uci"], "e2e4")
        self.assertEqual(move_res["move_san"], "e4")
        self.assertGreater(len(move_res["legal_moves"]), 0)

        # /api/nnue_inspect with incremental move delta
        status, inspect_res = self._post_json(
            "/api/nnue_inspect",
            {
                "fen": move_res["fen"],
                "model_path": meta["default_model"],
                "prev_fen": chess.STARTING_FEN,
                "move_uci": "e2e4",
            },
        )
        self.assertEqual(status, 200)
        self.assertTrue(inspect_res["ok"])
        nnue = inspect_res["nnue"]
        self.assertIn("active_features", nnue)
        self.assertIn("accumulators", nnue)
        self.assertIn("dense1", nnue)
        self.assertIn("heads", nnue)
        self.assertGreater(len(nnue["accumulators"]["move_delta_ops"]), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
