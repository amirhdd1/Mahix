import ctypes
import os
import queue
import subprocess
import time
import sys
import threading
import unittest
import chess


def _start_uci():
    p = subprocess.Popen(
        [sys.executable, "mahix_uci.py"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    q: queue.Queue[str | None] = queue.Queue()

    def _reader():
        assert p.stdout is not None
        for line in p.stdout:
            q.put(line.rstrip("\r\n"))
        q.put(None)

    t = threading.Thread(target=_reader, daemon=True)
    t.start()
    return p, q


def _send(p, cmd: str) -> None:
    assert p.stdin is not None
    p.stdin.write(cmd + "\n")
    p.stdin.flush()


def _read_until(q: queue.Queue, prefix: str, timeout: float = 8.0) -> list[str]:
    deadline = time.perf_counter() + timeout
    lines: list[str] = []
    while True:
        rem = deadline - time.perf_counter()
        if rem <= 0:
            raise TimeoutError(f"Timed out waiting for '{prefix}'; got: {lines}")
        ln = q.get(timeout=rem)
        if ln is None:
            raise RuntimeError(f"Engine EOF before '{prefix}'; got: {lines}")
        lines.append(ln)
        if ln.startswith(prefix):
            return lines


def test_uci():
    p = subprocess.Popen(
        [sys.executable, "mahix_uci.py"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    p.stdin.write("uci\n")
    p.stdin.flush()
    time.sleep(0.1)

    p.stdin.write("isready\n")
    p.stdin.flush()
    time.sleep(0.2)

    p.stdin.write("position startpos moves e2e4 e7e5\n")
    p.stdin.write("go movetime 150\n")
    p.stdin.flush()
    time.sleep(0.4)

    p.stdin.write("quit\n")
    p.stdin.flush()

    stdout, stderr = p.communicate(timeout=8)
    assert "id name Mahix" in stdout, "Missing id name in UCI response"
    assert "option name Ponder type check default false" in stdout, "Missing Ponder option"
    assert "uciok" in stdout, "Missing uciok"
    assert "readyok" in stdout, "Missing readyok"
    assert "bestmove" in stdout, "Missing bestmove"


class TestUCIProtocol(unittest.TestCase):
    def test_uci_handshake_and_movetime(self):
        test_uci()

    def test_ponder_hit_stop_and_multithread_nodes(self):
        p, q = _start_uci()
        try:
            _send(p, "uci")
            uci_lines = _read_until(q, "uciok", timeout=5.0)
            joined = "\n".join(uci_lines)
            self.assertIn("option name Ponder type check default false", joined)
            self.assertIn("option name MoveOverhead type spin default 15 min 0 max 2000", joined)

            _send(p, "setoption name Ponder value true")
            _send(p, "setoption name Threads value 2")
            _send(p, "isready")
            _read_until(q, "readyok", timeout=5.0)

            # 1. Multi-thread search emits legal bestmove (+ legal ponder move if present) and live node telemetry
            _send(p, "position startpos moves e2e4 e7e5 g1f3")
            _send(p, "go movetime 150")
            mt_lines = _read_until(q, "bestmove ", timeout=5.0)
            bm_parts = mt_lines[-1].split()
            board = chess.Board()
            for u in ("e2e4", "e7e5", "g1f3"):
                board.push_uci(u)
            best_mv = chess.Move.from_uci(bm_parts[1])
            self.assertIn(best_mv, board.legal_moves)
            if len(bm_parts) >= 4 and bm_parts[2] == "ponder":
                board.push(best_mv)
                self.assertIn(chess.Move.from_uci(bm_parts[3]), board.legal_moves)

            info_lines = [ln for ln in mt_lines if ln.startswith("info depth ")]
            self.assertTrue(info_lines)
            self.assertIn(" nodes ", info_lines[-1])
            self.assertIn(" nps ", info_lines[-1])

            # 2. go ponder must hold bestmove while pondering, then complete after ponderhit
            _send(p, "position startpos moves e2e4 e7e5")
            _send(p, "go ponder wtime 30000 btime 30000")
            time.sleep(0.25)
            # Drain any info lines queued so far and assert bestmove was NOT emitted yet
            pre_hit = []
            while not q.empty():
                item = q.get_nowait()
                if item is not None:
                    pre_hit.append(item)
            self.assertFalse(any(ln.startswith("bestmove ") for ln in pre_hit))

            _send(p, "ponderhit")
            hit_lines = _read_until(q, "bestmove ", timeout=5.0)
            self.assertTrue(hit_lines[-1].startswith("bestmove "))

            # 3. go ponder followed by stop (ponder miss) must emit bestmove promptly
            _send(p, "position startpos moves d2d4 d7d5")
            _send(p, "go ponder wtime 30000 btime 30000")
            time.sleep(0.2)
            _send(p, "stop")
            stop_lines = _read_until(q, "bestmove ", timeout=5.0)
            self.assertTrue(stop_lines[-1].startswith("bestmove "))

            _send(p, "quit")
            p.wait(timeout=5.0)
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()
            for pipe in (p.stdin, p.stdout, p.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except Exception:
                        pass

    def test_low_clock_scramble_ponderhit_discount_and_clean_nps(self):
        p, q = _start_uci()
        try:
            _send(p, "uci")
            _read_until(q, "uciok", timeout=5.0)

            _send(p, "setoption name Threads value 2")
            _send(p, "setoption name MoveOverhead value 80")
            _send(p, "setoption name Ponder value true")
            _send(p, "isready")
            _read_until(q, "readyok", timeout=5.0)

            # 1. Warm up helper threads with a 150ms search, then verify sudden-death 500ms scramble
            # returns cleanly without stale helper node-count inflation.
            _send(p, "position startpos moves e2e4 e7e5 g1f3 b8c6")
            _send(p, "go movetime 150")
            _read_until(q, "bestmove ", timeout=5.0)

            _send(p, "position startpos moves d2d4 d7d5 c2c4 e7e6")
            t0 = time.perf_counter()
            _send(p, "go wtime 500 btime 500 winc 0 binc 0")
            sd_lines = _read_until(q, "bestmove ", timeout=5.0)
            sd_wall = time.perf_counter() - t0
            self.assertLess(sd_wall, 0.35, f"500ms sudden-death scramble took too long: {sd_wall:.3f}s")
            for ln in sd_lines:
                if " nps " in ln:
                    parts = ln.split()
                    nps_idx = parts.index("nps")
                    nps_val = int(parts[nps_idx + 1])
                    self.assertLess(nps_val, 100_000_000, f"Stale inflated NPS detected: {ln}")

            # 2. Verify +1s increment 1000ms scramble caps hard budget tightly (< 0.40s wall).
            _send(p, "position startpos moves d2d4 d7d5 c2c4 c7c6 b1c3 g8f6")
            t0 = time.perf_counter()
            _send(p, "go wtime 1000 btime 1000 winc 1000 binc 1000")
            inc_lines = _read_until(q, "bestmove ", timeout=5.0)
            self.assertTrue(inc_lines[-1].startswith("bestmove "))
            inc_wall = time.perf_counter() - t0
            self.assertLess(inc_wall, 0.40, f"1000ms +1s scramble took too long: {inc_wall:.3f}s")

            # 3. Verify ponderhit discounts ponder time so post-hit search exits promptly.
            _send(p, "position startpos moves e2e4 c7c5 g1f3 d7d6")
            _send(p, "go ponder wtime 3000 btime 3000 winc 1000 binc 1000")
            time.sleep(0.60)
            t0 = time.perf_counter()
            _send(p, "ponderhit")
            hit_lines = _read_until(q, "bestmove ", timeout=5.0)
            self.assertTrue(hit_lines[-1].startswith("bestmove "))
            hit_wall = time.perf_counter() - t0
            self.assertLess(hit_wall, 0.65, f"Post-ponderhit search took too long: {hit_wall:.3f}s")

            _send(p, "quit")
            p.wait(timeout=5.0)
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()
            for pipe in (p.stdin, p.stdout, p.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except Exception:
                        pass

    def test_native_c_api_rejects_malformed_and_kingless_fens(self):
        lib_name = "mahix_m18_core.dll" if sys.platform == "win32" else "mahix_m18_core.so"
        lib_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "native", lib_name))
        if not os.path.isfile(lib_path):
            self.skipTest(f"Native library not built: {lib_path}")

        lib = ctypes.CDLL(lib_path)
        lib.mahix_evaluate_nnue.argtypes = [ctypes.c_char_p]
        lib.mahix_evaluate_nnue.restype = ctypes.c_int
        lib.mahix_perft.argtypes = [ctypes.c_char_p, ctypes.c_int]
        lib.mahix_perft.restype = ctypes.c_uint64
        lib.mahix_get_legal_moves.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
        lib.mahix_get_legal_moves.restype = ctypes.c_int

        bad_fens = [
            b"8/8/8/8/8/8/8/8 w - - 0 1",                      # kingless
            b"4k3/8/8/8/8/8/8/8 w - - 0 1",                     # missing white king
            b"9/8/8/8/8/8/8/4K2k w - - 0 1",                    # rank file overflow (9 > 8)
            b"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP w KQkq - 0 1", # only 7 ranks
            b"4k3/8/8/8/8/8/8/4K3 w - e4 0 1",                  # invalid EP rank (must be 3 or 6)
            b"not_a_fen",
        ]
        buf = ctypes.create_string_buffer(512)
        for bad in bad_fens:
            self.assertEqual(lib.mahix_evaluate_nnue(bad), 0)
            self.assertEqual(lib.mahix_perft(bad, 1), 0)
            self.assertEqual(lib.mahix_get_legal_moves(bad, buf, 512), -1)

    def test_sudden_death_endgame_scramble_tight_caps(self):
        p, q = _start_uci()
        try:
            _send(p, "uci")
            _read_until(q, "uciok", timeout=5.0)
            _send(p, "setoption name MoveOverhead value 100")
            _send(p, "setoption name OwnBook value false")
            _send(p, "isready")
            _read_until(q, "readyok", timeout=5.0)

            fen = "4k3/8/8/3p4/3P4/4K3/8/8 w - - 0 60"
            board = chess.Board(fen)

            _send(p, f"position fen {fen}")
            t0 = time.perf_counter()
            _send(p, "go wtime 1500 btime 1500 winc 0 binc 0")
            lines_1500 = _read_until(q, "bestmove ", timeout=5.0)
            wall_1500 = time.perf_counter() - t0
            bm_1500 = chess.Move.from_uci(lines_1500[-1].split()[1])
            self.assertIn(bm_1500, board.legal_moves)
            self.assertLess(wall_1500, 0.30, f"1500ms SD scramble took too long: {wall_1500:.3f}s")

            _send(p, f"position fen {fen}")
            t0 = time.perf_counter()
            _send(p, "go wtime 400 btime 400 winc 0 binc 0")
            lines_400 = _read_until(q, "bestmove ", timeout=5.0)
            wall_400 = time.perf_counter() - t0
            bm_400 = chess.Move.from_uci(lines_400[-1].split()[1])
            self.assertIn(bm_400, board.legal_moves)
            self.assertLess(wall_400, 0.15, f"400ms SD scramble took too long: {wall_400:.3f}s")

            _send(p, "quit")
            p.wait(timeout=5.0)
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()
            for pipe in (p.stdin, p.stdout, p.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except Exception:
                        pass

    def test_ownbook_weighted_variety_and_deterministic_best_move(self):
        p, q = _start_uci()
        try:
            _send(p, "uci")
            uci_lines = _read_until(q, "uciok", timeout=5.0)
            self.assertIn("option name BookBestMove type check default false", "\n".join(uci_lines))

            _send(p, "setoption name OwnBook value true")
            _send(p, "setoption name BookBestMove value true")
            _send(p, "isready")
            _read_until(q, "readyok", timeout=5.0)

            _send(p, "position startpos")
            _send(p, "go movetime 100")
            lines_sp_det = _read_until(q, "bestmove ", timeout=5.0)
            self.assertEqual(lines_sp_det[-1].split()[1], "e2e4")

            _send(p, "position startpos moves e2e4")
            _send(p, "go movetime 100")
            lines_e4_det = _read_until(q, "bestmove ", timeout=5.0)
            self.assertEqual(lines_e4_det[-1].split()[1], "e7e5")

            _send(p, "setoption name BookBestMove value false")
            _send(p, "isready")
            _read_until(q, "readyok", timeout=5.0)

            sp_moves = []
            for _ in range(30):
                _send(p, "position startpos")
                _send(p, "go movetime 100")
                lines = _read_until(q, "bestmove ", timeout=5.0)
                sp_moves.append(lines[-1].split()[1])

            e4_moves = []
            for _ in range(30):
                _send(p, "position startpos moves e2e4")
                _send(p, "go movetime 100")
                lines = _read_until(q, "bestmove ", timeout=5.0)
                e4_moves.append(lines[-1].split()[1])

            self.assertTrue(set(sp_moves).issubset({"e2e4", "d2d4"}), f"Unexpected startpos book moves: {set(sp_moves)}")
            self.assertGreaterEqual(len(set(sp_moves)), 2, f"Expected variety at startpos, got: {sp_moves}")

            self.assertTrue(
                set(e4_moves).issubset({"e7e5", "c7c5", "e7e6", "c7c6"}),
                f"Unexpected 1.e4 book moves: {set(e4_moves)}",
            )
            self.assertGreaterEqual(len(set(e4_moves)), 2, f"Expected variety after 1.e4, got: {e4_moves}")

            _send(p, "quit")
            p.wait(timeout=5.0)
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()
            for pipe in (p.stdin, p.stdout, p.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except Exception:
                        pass


if __name__ == "__main__":
    unittest.main()
