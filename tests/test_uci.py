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


if __name__ == "__main__":
    unittest.main()
