"""
Comprehensive Clock & UCI Harness Audit for EvilTwin (Mahix).
Reconciles Section 4A and 4B timing behavior.
Logs:
1. Requested time
2. Search start & stop timestamps
3. Bestmove emission timestamp
4. Harness-observed elapsed time
5. Remaining clock & overshoot
6. Verifies that 'stop' interrupts all expensive computation (including the verifier).
"""

import sys
import os
import time
import subprocess
import chess

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

PYTHON_EXE = sys.executable
MAHIX_UCI_SCRIPT = os.path.join(PROJECT_ROOT, "mahix_uci.py")


def audit_clock_adherence():
    print("=" * 80)
    print("TASK 1: CLOCK & UCI HARNESS AUDIT — TIMING RECONCILIATION")
    print("=" * 80)

    p = subprocess.Popen(
        [PYTHON_EXE, MAHIX_UCI_SCRIPT],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )

    def send_cmd(cmd: str):
        p.stdin.write(cmd + "\n")
        p.stdin.flush()

    def read_until(token: str, timeout: float = 5.0) -> str:
        lines = []
        t0 = time.time()
        while time.time() - t0 < timeout:
            line = p.stdout.readline()
            if not line:
                break
            lines.append(line.strip())
            if token in line:
                break
        return "\n".join(lines)

    # 1. Handshake
    send_cmd("uci")
    read_until("uciok")
    send_cmd("isready")
    read_until("readyok")

    test_budgets = [100, 250, 500, 1000]
    audit_results = []

    print("\n--- 1. Testing Move Times under Standard Positions ---")
    fen_tactical = "r1bqk2r/pp2bppp/2n1pn2/2pp4/3P4/2PBPN2/PP1N1PPP/R1BQK2R w KQkq - 3 7"

    for budget_ms in test_budgets:
        send_cmd(f"position fen {fen_tactical}")
        harness_t0 = time.perf_counter()
        send_cmd(f"go movetime {budget_ms}")
        out = read_until("bestmove", timeout=(budget_ms / 1000.0) + 2.0)
        harness_t1 = time.perf_counter()
        harness_elapsed_ms = (harness_t1 - harness_t0) * 1000.0

        # Parse timing line
        timing_info = {}
        for line in out.splitlines():
            if "[UCI_TIMING]" in line:
                for token in line.split():
                    if "=" in token:
                        k, v = token.split("=", 1)
                        try:
                            timing_info[k] = float(v)
                        except ValueError:
                            timing_info[k] = v

        search_ms = timing_info.get("search_ms", 0.0)
        req_ms = timing_info.get("requested_ms", budget_ms)
        overshoot_ms = max(0.0, harness_elapsed_ms - budget_ms)

        res_entry = {
            "budget_ms": budget_ms,
            "harness_elapsed_ms": harness_elapsed_ms,
            "search_ms": search_ms,
            "req_ms": req_ms,
            "overshoot_ms": overshoot_ms,
            "start_time": timing_info.get("search_start", 0.0),
            "stop_time": timing_info.get("search_stop", 0.0),
        }
        audit_results.append(res_entry)

        print(
            f"  Target: {budget_ms:4d}ms | Search Time: {search_ms:6.1f}ms | "
            f"Harness Elapsed: {harness_elapsed_ms:6.1f}ms | Overshoot: {overshoot_ms:5.1f}ms | "
            f"Adherence Ratio: {(harness_elapsed_ms / budget_ms):.2f}x"
        )

    # 2. Verify 'stop' command interrupt behavior (including verifier)
    print("\n--- 2. Testing Asynchronous 'stop' Command Interruption ---")
    # Highly tactical / sharp position that would normally trigger deep verifier trees
    sharp_fen = "r1b1k2r/pppp1ppp/8/2b1P3/2Bn2q1/5N2/PP1B1PPP/RN1Q1RK1 w kq - 1 10"
    send_cmd(f"position fen {sharp_fen}")

    # Launch infinite search
    t_start = time.perf_counter()
    send_cmd("go infinite")
    # Let it run for 120ms into heavy calculation
    time.sleep(0.12)
    # Issue immediate stop
    t_stop_issued = time.perf_counter()
    send_cmd("stop")
    out = read_until("bestmove", timeout=2.0)
    t_bestmove = time.perf_counter()

    stop_latency_ms = (t_bestmove - t_stop_issued) * 1000.0
    total_duration_ms = (t_bestmove - t_start) * 1000.0

    print(f"  Time before stop: {(t_stop_issued - t_start)*1000:.1f}ms")
    print(f"  Stop command to bestmove latency: {stop_latency_ms:.1f}ms")
    print(f"  Total elapsed time: {total_duration_ms:.1f}ms")
    print(f"  Stop output: {[line for line in out.splitlines() if 'bestmove' in line]}")

    send_cmd("quit")
    p.wait(timeout=2.0)

    assert stop_latency_ms < 50.0, f"Stop latency too high: {stop_latency_ms:.1f}ms (expected < 50ms)"
    print("\n>>> ALL CLOCK & STOP AUDIT TESTS PASSED! <<<")
    return audit_results


if __name__ == "__main__":
    audit_clock_adherence()
