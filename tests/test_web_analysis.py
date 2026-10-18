import os
import sys
import time
import json
import urllib.request
import threading
from http.server import HTTPServer
import unittest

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
        time.sleep(0.5)

    @classmethod
    def tearDownClass(cls):
        controller.stop_search()
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def test_full_web_flow(self):
        base_url = self.base_url

        # 1. Test GET /
        with urllib.request.urlopen(f"{base_url}/") as resp:
            html = resp.read().decode("utf-8")
            self.assertIn("Mahix Chess Arena", html)
            self.assertIn("arrowOverlay", html)
            self.assertIn("evalContainer", html)
            self.assertIn("pillAnalysis", html)
            self.assertIn("nav-bar", html)
            self.assertIn("dragGhost", html)
            self.assertIn("ring-capture", html)
            self.assertIn("dot-dest", html)
            self.assertIn("pointerdown", html)
            self.assertIn("hud-card", html)
            self.assertIn("frontier_nnue", html)
            self.assertIn("engineBadge", html)

        # 2. Test GET /api/state
        with urllib.request.urlopen(f"{base_url}/api/state") as resp:
            st = json.loads(resp.read().decode("utf-8"))
            self.assertIn("fen", st)
            self.assertEqual(st["game_mode"], "analysis")
            self.assertIn("telemetry", st)

        # 3. Test POST /api/move (e2e4 in Analysis mode)
        req = urllib.request.Request(
            f"{base_url}/api/move",
            data=json.dumps({"from": "e2", "to": "e4"}).encode("utf-8"),
            headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req) as resp:
            res = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(res["success"])

        # 4. Verify state after move
        with urllib.request.urlopen(f"{base_url}/api/state") as resp:
            st = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(len(st["history"]), 1)
            self.assertEqual(st["history"][0]["san"], "e4")

        # 5. Test History Navigation: prev
        req = urllib.request.Request(
            f"{base_url}/api/nav",
            data=json.dumps({"action": "prev"}).encode("utf-8"),
            headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req) as resp:
            res = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(res["success"])

        with urllib.request.urlopen(f"{base_url}/api/state") as resp:
            st = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(st["view_ply"], 0)

        # 6. Test History Navigation: next
        req = urllib.request.Request(
            f"{base_url}/api/nav",
            data=json.dumps({"action": "next"}).encode("utf-8"),
            headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req) as resp:
            res = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(res["success"])

        with urllib.request.urlopen(f"{base_url}/api/state") as resp:
            st = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(st["view_ply"] is None or st["view_ply"] == 1)

        # 7. Test Toggle Analysis
        req = urllib.request.Request(
            f"{base_url}/api/toggle_analysis",
            data=json.dumps({}).encode("utf-8"),
            headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req) as resp:
            res = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(res["success"])

        # 8. Test Mode Switch to Play vs Mahix
        req = urllib.request.Request(
            f"{base_url}/api/set_mode",
            data=json.dumps({"mode": "human_vs_engine"}).encode("utf-8"),
            headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req) as resp:
            res = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(res["success"])

        # Start fresh game in play mode
        req = urllib.request.Request(
            f"{base_url}/api/new_game",
            data=json.dumps({}).encode("utf-8"),
            headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req) as resp:
            res = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(res["success"])

        # Human plays e2e4
        req = urllib.request.Request(
            f"{base_url}/api/move",
            data=json.dumps({"from": "e2", "to": "e4"}).encode("utf-8"),
            headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req) as resp:
            res = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(res["success"])

        # Wait for engine reply in play mode (should be quick and non-blocking)
        start_wait = time.time()
        engine_replied = False
        while time.time() - start_wait < 5.0:
            time.sleep(0.3)
            with urllib.request.urlopen(f"{base_url}/api/state") as resp:
                st = json.loads(resp.read().decode("utf-8"))
                if len(st["history"]) >= 2:
                    engine_replied = True
                    break

        self.assertTrue(engine_replied, "Engine should reply without hanging")

        # 9. Test Takeback (undo)
        req = urllib.request.Request(
            f"{base_url}/api/undo",
            data=json.dumps({}).encode("utf-8"),
            headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req) as resp:
            res = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(res["success"])

        # 10. Test Switching Evaluator to Frontier NNUE
        req = urllib.request.Request(
            f"{base_url}/api/settings",
            data=json.dumps({"evaluator": "frontier_nnue"}).encode("utf-8"),
            headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req) as resp:
            res = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(res["success"])

        time.sleep(0.4)
        with urllib.request.urlopen(f"{base_url}/api/state") as resp:
            st = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(st.get("evaluator"), "frontier_nnue")


if __name__ == "__main__":
    unittest.main()
