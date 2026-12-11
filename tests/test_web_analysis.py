import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import play
from play import ChessWebHandler, ThreadedChessServer, controller


class TestWebAnalysis(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.port = play.find_available_port(8990)
        cls.server_address = ("127.0.0.1", cls.port)
        cls.httpd = ThreadedChessServer(cls.server_address, ChessWebHandler)
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()
        cls.base_url = f"http://127.0.0.1:{cls.port}"
        controller.load_evaluator_async()
        time.sleep(0.6)

    @classmethod
    def tearDownClass(cls):
        controller.shutdown()
        cls.httpd.shutdown()
        cls.httpd.server_close()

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

    def _get_state(self) -> dict:
        with urllib.request.urlopen(f"{self.base_url}/api/state") as resp:
            return json.loads(resp.read().decode("utf-8"))

    def test_full_web_flow(self):
        base_url = self.base_url

        # 1. Test GET / includes Mahix eval bar, Coach card at top of sidebar, and NO Stockfish UI
        with urllib.request.urlopen(f"{base_url}/") as resp:
            html = resp.read().decode("utf-8")
            self.assertIn("Mahix Chess Arena", html)
            self.assertIn("arrowOverlay", html)
            self.assertIn("evalContainer", html)
            self.assertNotIn("sfEvalContainer", html)
            self.assertNotIn("sfEval", html)
            self.assertNotIn("evalDeltaBar", html)
            self.assertNotIn("showSfArrowCheck", html)
            self.assertIn("coachCard", html)
            self.assertIn("coachExplainText", html)
            self.assertIn("coachAutoExplainCheck", html)
            self.assertIn("onEvalGraphClick", html)
            self.assertIn("coachSettingsDetails", html)
            self.assertLess(html.index('id="coachCard"'), html.index('class="card hud-card"'))
            self.assertLess(html.index('id="coachExplainText"'), html.index('id="coachSettingsDetails"'))
            self.assertIn("pillAnalysis", html)
            self.assertIn("nav-bar", html)
            self.assertIn("dragGhost", html)
            self.assertIn("ring-capture", html)
            self.assertIn("dot-dest", html)
            self.assertIn("pointerdown", html)
            self.assertIn("hud-card", html)
            self.assertIn("frontier_nnue", html)
            self.assertIn("engineBadge", html)
            node_bin = shutil.which("node")
            if node_bin:
                scripts = re.findall(r"<script>(.*?)</script>", html, re.S)
                self.assertTrue(scripts)
                with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as tmp:
                    tmp.write(scripts[-1])
                    tmp_path = tmp.name
                try:
                    chk = subprocess.run([node_bin, "--check", tmp_path], capture_output=True, text=True)
                    self.assertEqual(chk.returncode, 0, f"Served inline JS syntax error: {chk.stderr}")
                finally:
                    os.remove(tmp_path)

        # 2. Verify GET /api/state exposes Mahix 2.0 telemetry and NO Stockfish fields
        st = self._get_state()
        self.assertIn("fen", st)
        self.assertEqual(st["game_mode"], "analysis")
        self.assertIn("telemetry", st)
        self.assertNotIn("sf_telemetry", st)
        self.assertNotIn("sf_available", st)
        self.assertNotIn("sf_enabled", st)
        self.assertNotIn("eval_diff", st)
        self.assertIn(f'const CLIENT_UI_VERSION = "{st["ui_version"]}";', html)
        self.assertIn("Gen-", st.get("model_label", ""))

        # Wait up to 3.5s for Mahix 2.0 to reach depth >= 1
        mahix_ready = False
        start_wait = time.time()
        while time.time() - start_wait < 3.5:
            st = self._get_state()
            m_ok = (
                st["telemetry"].get("fen") == st["fen"]
                and st["telemetry"].get("depth", 0) >= 1
                and bool(st["telemetry"].get("best_move_uci"))
            )
            if m_ok:
                mahix_ready = True
                break
            time.sleep(0.15)
        self.assertTrue(mahix_ready, f"Expected Mahix to analyze startpos; got telemetry={st.get('telemetry')}")
        self.assertEqual(st["telemetry"].get("continuation_uci"), "")

        # 4. Test POST /api/move (e2e4 in Analysis mode)
        res = self._post("/api/move", {"from": "e2", "to": "e4"})
        self.assertTrue(res["success"])

        st = self._get_state()
        self.assertEqual(len(st["history"]), 1)
        self.assertEqual(st["history"][0]["san"], "e4")

        # 5. Test History Navigation: prev & next
        res = self._post("/api/nav", {"action": "prev"})
        self.assertTrue(res["success"])
        st = self._get_state()
        self.assertEqual(st["view_ply"], 0)

        res = self._post("/api/nav", {"action": "next"})
        self.assertTrue(res["success"])
        st = self._get_state()
        self.assertTrue(st["view_ply"] is None or st["view_ply"] == 1)

        # 6. Test Toggle Analysis
        res = self._post("/api/toggle_analysis", {})
        self.assertTrue(res["success"])

        # 7. Test Mode Switch to Play vs Mahix & NNUE search reply (out of book)
        res = self._post("/api/set_mode", {"mode": "human_vs_engine"})
        self.assertTrue(res["success"])

        res = self._post("/api/settings", {"use_book": False, "time_limit": 0.2})
        self.assertTrue(res["success"])

        res = self._post("/api/new_game", {})
        self.assertTrue(res["success"])

        # Human plays e2e4; Mahix searches via native UCI and replies
        res = self._post("/api/move", {"from": "e2", "to": "e4"})
        self.assertTrue(res["success"])

        start_wait = time.time()
        engine_replied = False
        while time.time() - start_wait < 5.0:
            time.sleep(0.2)
            st = self._get_state()
            if len(st["history"]) >= 2:
                engine_replied = True
                break
        self.assertTrue(engine_replied, "Engine should reply cleanly without hanging")
        self.assertEqual(st["telemetry"].get("continuation_uci"), "")

        # 8. Test Takeback (undo)
        res = self._post("/api/undo", {})
        self.assertTrue(res["success"])

        # 9. Test Switching Evaluator Preset (Gen-9 MNN9 then back to Frontier NNUE)
        res = self._post("/api/settings", {"evaluator": "gen9_mnn9"})
        self.assertTrue(res["success"])
        time.sleep(0.2)
        res = self._post("/api/settings", {"evaluator": "frontier_nnue"})
        self.assertTrue(res["success"])
        time.sleep(0.3)
        st = self._get_state()
        self.assertEqual(st.get("evaluator"), "frontier_nnue")

    def test_localhost_csrf_host_origin_and_content_type_guards(self):
        # 1. POST without CSRF token -> HTTP 403
        req_no_csrf = urllib.request.Request(
            f"{self.base_url}/api/new_game",
            data=b"{}",
            headers={"Content-Type": "application/json"},
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx1:
            urllib.request.urlopen(req_no_csrf)
        self.assertEqual(ctx1.exception.code, 403)
        ctx1.exception.close()

        # 2. POST with cross-origin Origin -> HTTP 403
        req_bad_origin = urllib.request.Request(
            f"{self.base_url}/api/new_game",
            data=b"{}",
            headers={
                "Content-Type": "application/json",
                play.CSRF_HEADER: play.MAHIX_CSRF_TOKEN,
                "Origin": "https://evil.example",
            },
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx2:
            urllib.request.urlopen(req_bad_origin)
        self.assertEqual(ctx2.exception.code, 403)
        ctx2.exception.close()

        # 3. GET with spoofed Host and malformed IPv6 bracket Host -> HTTP 403
        for bad_host in ("evil.example", "[::1]evil"):
            req_bad_host = urllib.request.Request(
                f"{self.base_url}/api/state",
                headers={"Host": bad_host},
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx_h:
                urllib.request.urlopen(req_bad_host)
            self.assertEqual(ctx_h.exception.code, 403)
            ctx_h.exception.close()

        # 4. POST with non-JSON Content-Type (even with valid CSRF) -> HTTP 415
        req_bad_ct = urllib.request.Request(
            f"{self.base_url}/api/new_game",
            data=b"plain-text",
            headers={
                "Content-Type": "text/plain",
                play.CSRF_HEADER: play.MAHIX_CSRF_TOKEN,
            },
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx4:
            urllib.request.urlopen(req_bad_ct)
        self.assertEqual(ctx4.exception.code, 415)
        ctx4.exception.close()


if __name__ == "__main__":
    unittest.main()
