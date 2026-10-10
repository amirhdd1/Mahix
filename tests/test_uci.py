import subprocess
import time
import sys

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
    time.sleep(0.5)

    p.stdin.write("position startpos moves e2e4 e7e5\n")
    p.stdin.write("go movetime 300\n")
    p.stdin.flush()
    time.sleep(1.0)

    p.stdin.write("quit\n")
    p.stdin.flush()
    p.stdin.close()

    stdout, stderr = p.communicate(timeout=8)
    print("=== UCI STDOUT ===")
    print(stdout)
    if stderr:
        print("=== UCI STDERR ===")
        print(stderr)

    assert "id name Mahix" in stdout, "Missing id name in UCI response"
    assert "uciok" in stdout, "Missing uciok"
    assert "readyok" in stdout, "Missing readyok"
    assert "bestmove" in stdout, "Missing bestmove"
    print(">>> ALL UCI PROTOCOL TESTS PASSED! <<<")

if __name__ == "__main__":
    test_uci()
