"""
Auditable Clock & UCI Interruption Distribution Test for EvilTwin (Mahix).
Measures exact distributions, percentiles, maximum overruns, and deadline exceedances across:
- 100 ms, 250 ms, 500 ms, 1,000 ms movetime budgets (N = 10 each)
- Asynchronous stop interruption latency across N = 10 repeated aborts
Uses strictly monotonic timing (time.perf_counter).
"""

import os
import sys
import time
import json
import subprocess
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PYTHON_EXE = sys.executable
MAHIX_UCI_SCRIPT = os.path.join(PROJECT_ROOT, "mahix_uci.py")


def run_full_distribution_audit(samples_per_budget: int = 10, stop_samples: int = 10):
    print("=" * 80)
    print("AUDITING CLOCK LATENCY DISTRIBUTION & DEADLINE COMPLIANCE")
    print(f"Samples per budget: {samples_per_budget}, Stop samples: {stop_samples}")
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

    def read_until(token: str, timeout: float = 10.0) -> str:
        lines = []
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < timeout:
            line = p.stdout.readline()
            if not line:
                break
            lines.append(line.strip())
            if token in line:
                break
        return "\n".join(lines)

    # Initialize UCI
    send_cmd("uci")
    read_until("uciok")
    send_cmd("isready")
    read_until("readyok")

    budgets_ms = [100, 250, 500, 1000]
    results = {
        "clock_type": "time.perf_counter (strictly monotonic)",
        "budgets": {},
        "stop_interruption": {},
    }

    test_fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

    for b_ms in budgets_ms:
        print(f"\n--- Testing Budget: {b_ms} ms ({samples_per_budget} moves) ---", flush=True)
        harness_times = []
        search_times = []
        overruns = []

        for s in range(samples_per_budget):
            send_cmd(f"position fen {test_fen}")
            t_req_start = time.perf_counter()
            send_cmd(f"go movetime {b_ms}")
            out = read_until("bestmove", timeout=max(5.0, b_ms / 1000.0 * 3.0))
            t_bestmove = time.perf_counter()

            harness_elapsed = (t_bestmove - t_req_start) * 1000.0
            harness_times.append(harness_elapsed)

            # Parse search time from UCI_TIMING log
            search_ms = harness_elapsed
            for line in out.splitlines():
                if "[UCI_TIMING]" in line:
                    for part in line.split():
                        if part.startswith("search_ms="):
                            search_ms = float(part.split("=")[1])
            search_times.append(search_ms)

            overrun = max(0.0, harness_elapsed - b_ms)
            overruns.append(overrun)

        harness_times = np.array(harness_times)
        search_times = np.array(search_times)
        overruns = np.array(overruns)

        budget_summary = {
            "budget_ms": b_ms,
            "sample_count": samples_per_budget,
            "mean_search_ms": float(np.mean(search_times)),
            "std_search_ms": float(np.std(search_times)),
            "mean_harness_ms": float(np.mean(harness_times)),
            "std_harness_ms": float(np.std(harness_times)),
            "median_harness_ms": float(np.median(harness_times)),
            "p95_harness_ms": float(np.percentile(harness_times, 95)),
            "max_harness_ms": float(np.max(harness_times)),
            "max_overrun_ms": float(np.max(overruns)),
            "mean_overrun_ms": float(np.mean(overruns)),
            "deadline_exceedance_count": int(np.sum(harness_times > b_ms)),
            "deadline_exceedance_rate_pct": float(100.0 * np.sum(harness_times > b_ms) / samples_per_budget),
        }
        results["budgets"][f"{b_ms}ms"] = budget_summary
        print(
            f"  Mean Search: {budget_summary['mean_search_ms']:.1f}ms | "
            f"Mean Harness: {budget_summary['mean_harness_ms']:.1f}ms (±{budget_summary['std_harness_ms']:.1f}ms) | "
            f"Median: {budget_summary['median_harness_ms']:.1f}ms | p95: {budget_summary['p95_harness_ms']:.1f}ms | "
            f"Max: {budget_summary['max_harness_ms']:.1f}ms | Max Overrun: {budget_summary['max_overrun_ms']:.1f}ms | "
            f"Exceedances: {budget_summary['deadline_exceedance_count']}/{samples_per_budget}"
        )

    # Test Asynchronous Stop Interruption Latency
    print(f"\n--- Testing Asynchronous Stop Interruption ({stop_samples} repetitions) ---", flush=True)
    sharp_fen = "r1b1k2r/pppp1ppp/8/2b1P3/2Bn2q1/5N2/PP1B1PPP/RN1Q1RK1 w kq - 1 10"
    stop_latencies = []

    for i in range(stop_samples):
        send_cmd(f"position fen {sharp_fen}")
        send_cmd("go infinite")
        time.sleep(0.08)  # Allow search to spin into deep verifier calculation

        t_stop_issued = time.perf_counter()
        send_cmd("stop")
        read_until("bestmove", timeout=3.0)
        t_bestmove = time.perf_counter()

        stop_lat = (t_bestmove - t_stop_issued) * 1000.0
        stop_latencies.append(stop_lat)

    stop_latencies = np.array(stop_latencies)
    stop_summary = {
        "sample_count": stop_samples,
        "mean_latency_ms": float(np.mean(stop_latencies)),
        "std_latency_ms": float(np.std(stop_latencies)),
        "min_latency_ms": float(np.min(stop_latencies)),
        "median_latency_ms": float(np.median(stop_latencies)),
        "p95_latency_ms": float(np.percentile(stop_latencies, 95)),
        "max_latency_ms": float(np.max(stop_latencies)),
    }
    results["stop_interruption"] = stop_summary
    print(
        f"  Stop Latency: Mean = {stop_summary['mean_latency_ms']:.2f}ms (±{stop_summary['std_latency_ms']:.2f}ms) | "
        f"Median = {stop_summary['median_latency_ms']:.2f}ms | Min = {stop_summary['min_latency_ms']:.2f}ms | "
        f"p95 = {stop_summary['p95_latency_ms']:.2f}ms | Max = {stop_summary['max_latency_ms']:.2f}ms"
    )

    send_cmd("quit")
    try:
        p.wait(timeout=2.0)
    except Exception:
        p.kill()

    out_file = os.path.join(PROJECT_ROOT, "experiments", "E008_rigorous_fixed_time_audit", "clock_distribution_audit.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nClock audit distribution saved to: {out_file}")
    return results


if __name__ == "__main__":
    run_full_distribution_audit(samples_per_budget=10, stop_samples=10)
