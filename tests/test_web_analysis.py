import json
import os
import sys
import threading
import time
import unittest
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
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _get_state(self) -> dict:
        with urllib.request.urlopen(f"{self.base_url}/api/state") as resp:
            return json.loads(resp.read().decode("utf-8"))

    def test_full_web_flow(self):
        base_url = self.base_url

        # 1. Test GET / includes dual SF + Mahix eval bars & controls
        with urllib.request.urlopen(f"{base_url}/") as resp:
            html = resp.read().decode("utf-8")
            self.assertIn("Mahix Chess Arena", html)
            self.assertIn("arrowOverlay", html)
            self.assertIn("evalContainer", html)
            self.assertIn("sfEvalContainer", html)
            self.assertIn("sfEval", html)
            self.assertIn("evalDeltaBar", html)
            self.assertIn("showSfArrowCheck", html)
            self.assertIn("pillAnalysis", html)
            self.assertIn("nav-bar", html)
            self.assertIn("dragGhost", html)
            self.assertIn("ring-capture", html)
            self.assertIn("dot-dest", html)
            self.assertIn("pointerdown", html)
            self.assertIn("hud-card", html)
            self.assertIn("frontier_nnue", html)
            self.assertIn("engineBadge", html)

        # 2. Verify GET /api/state exposes both Mahix 2.0 and Stockfish 19 telemetry
        st = self._get_state()
        self.assertIn("fen", st)
        self.assertEqual(st["game_mode"], "analysis")
        self.assertIn("telemetry", st)
        self.assertIn("sf_telemetry", st)
        self.assertTrue(st["sf_available"])
        self.assertTrue(st["sf_enabled"])
        self.assertIn("Gen-", st.get("model_label", ""))

        # Wait up to 3.0s for BOTH Mahix 2.0 and Stockfish 19 to reach depth >= 1
        both_ready = False
        start_wait = time.time()
        while time.time() - start_wait < 3.5:
            st = self._get_state()
            m_ok = (
                st["telemetry"].get("fen") == st["fen"]
                and st["telemetry"].get("depth", 0) >= 1
                and bool(st["telemetry"].get("best_move_uci"))
            )
            s_ok = (
                st["sf_telemetry"].get("fen") == st["fen"]
                and st["sf_telemetry"].get("depth", 0) >= 1
                and bool(st["sf_telemetry"].get("best_move_uci"))
            )
            if m_ok and s_ok:
                both_ready = True
                break
            time.sleep(0.15)
        self.assertTrue(both_ready, f"Expected both engines to analyze startpos; got telemetry={st.get('telemetry')}, sf={st.get('sf_telemetry')}")
        self.assertEqual(st["telemetry"].get("continuation_uci"), "")
        self.assertEqual(st["sf_telemetry"].get("continuation_uci"), "")

        # 3. Test POST /api/toggle_sf off and back on
        res = self._post("/api/toggle_sf", {})
        self.assertTrue(res["success"])
        self.assertFalse(res["sf_enabled"])
        res = self._post("/api/toggle_sf", {"enabled": True})
        self.assertTrue(res["success"])
        self.assertTrue(res["sf_enabled"])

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


if __name__ == "__main__":
    unittest.main()
