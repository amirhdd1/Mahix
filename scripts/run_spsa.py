#!/usr/bin/env python3
"""
scripts/run_spsa.py — OpenBench/Fishtest-style SPSA Tuner over Fastchess for Mahix Search Parameters.

Simultaneously perturbs all 14 UCI search-margin parameters (theta+ vs theta-), plays paired
games via fastchess.exe from UHO.epd, and updates theta along the SPSA gradient estimate.

Example usage:
  python scripts/run_spsa.py --iterations 150 --games-per-iter 12 --tc 4+0.04 --concurrency 3
"""

import os
import re
import sys
import json
import math
import time
import random
import argparse
import subprocess
from typing import Dict, List, Any

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FASTCHESS_EXE = os.path.join(PROJECT_ROOT, "tools", "fastchess", "fastchess.exe")
DEFAULT_ENGINE = os.path.join(PROJECT_ROOT, "mahix_uci.exe")
DEFAULT_BOOK = os.path.join(PROJECT_ROOT, "data", "openings", "UHO.epd")
DEFAULT_OUT_JSON = os.path.join(PROJECT_ROOT, "logs", "spsa_search_tuning.json")

# Parameter table: (uci_name, cpp_field, default_val, min_val, max_val, c_end)
SPSA_PARAMS = [
    ("RFPImproving", "rfp_improving", 70.0, 25.0, 150.0, 6.0),
    ("RFPNonImproving", "rfp_non_improving", 95.0, 35.0, 200.0, 8.0),
    ("RazorMargin", "razor_margin", 300.0, 100.0, 500.0, 20.0),
    ("NMPDivisor", "nmp_divisor", 200.0, 80.0, 400.0, 15.0),
    ("LMPBase", "lmp_base", 3.0, 1.0, 8.0, 1.0),
    ("HistoryPruningMargin", "hist_pruning_margin", 6000.0, 1500.0, 12000.0, 450.0),
    ("FutilityBase", "futility_base", 80.0, 20.0, 180.0, 8.0),
    ("FutilitySlope", "futility_slope", 80.0, 25.0, 180.0, 8.0),
    ("FutilityImprovingSlope", "futility_improving_slope", 105.0, 35.0, 220.0, 9.0),
    ("SEEQuietMargin", "see_quiet_margin", 65.0, 20.0, 140.0, 6.0),
    ("SEECaptureMargin", "see_capture_margin", 35.0, 10.0, 90.0, 4.0),
    ("SingularMargin", "singular_margin", 2.0, 1.0, 5.0, 1.0),
    ("LMRDivisor", "lmr_divisor", 225.0, 125.0, 350.0, 12.0),
    ("AspirationDelta", "aspiration_delta", 25.0, 8.0, 65.0, 3.0),
]


def run_spsa_pair_batch(
    engine_path: str,
    plus_opts: Dict[str, int],
    minus_opts: Dict[str, int],
    rounds: int,
    tc: str,
    concurrency: int,
    move_overhead: int,
    book_path: str,
    seed: int,
) -> float:
    """
    Runs `rounds` opening pairs (`2 * rounds` games) between Theta+ and Theta- using fastchess.exe.
    Returns normalized net score in [-1.0, +1.0]: (plus_points - minus_points) / total_games.
    """
    plus_cmd = [
        "-engine",
        f"cmd={engine_path}",
        "name=Mahix_ThetaPlus",
    ] + [f"option.{k}={v}" for k, v in plus_opts.items()]

    minus_cmd = [
        "-engine",
        f"cmd={engine_path}",
        "name=Mahix_ThetaMinus",
    ] + [f"option.{k}={v}" for k, v in minus_opts.items()]

    cmd = (
        [FASTCHESS_EXE]
        + plus_cmd
        + minus_cmd
        + [
            "-each",
            f"tc={tc}",
            "option.Hash=16",
            "option.Threads=1",
            f"option.MoveOverhead={move_overhead}",
            "-openings",
            f"file={book_path}",
            "format=epd",
            "order=random",
            f"srand={seed}",
            "-games",
            "2",
            "-rounds",
            str(rounds),
            "-repeat",
            "-recover",
            "-concurrency",
            str(concurrency),
        ]
    )

    proc = subprocess.run(cmd, cwd=PROJECT_ROOT, text=True, capture_output=True)
    out = proc.stdout

    # Parse last `Games: G, Wins: W, Losses: L, Draws: D` block for Mahix_ThetaPlus
    wins, losses, draws, games = 0, 0, 0, 0
    for line in out.splitlines():
        m = re.search(r"Games:\s*(\d+),\s*Wins:\s*(\d+),\s*Losses:\s*(\d+),\s*Draws:\s*(\d+)", line)
        if m:
            games = int(m.group(1))
            wins = int(m.group(2))
            losses = int(m.group(3))
            draws = int(m.group(4))

    if games <= 0:
        return 0.0
    return float(wins - losses) / float(games)


def format_cpp_struct(theta: Dict[str, float]) -> str:
    lines = ["struct SearchTuningParams {"]
    for uci_name, cpp_field, _, lo, hi, _ in SPSA_PARAMS:
        val = int(round(max(lo, min(hi, theta[uci_name]))))
        lines.append(f"    int {cpp_field} = {val};")
    lines.append("};")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Run OpenBench-style SPSA search tuning for Mahix.")
    parser.add_argument("--engine", default=DEFAULT_ENGINE, help="Path to mahix_uci.exe")
    parser.add_argument("--book", default=DEFAULT_BOOK, help="Path to opening book EPD")
    parser.add_argument("--iterations", type=int, default=150, help="Total SPSA iterations (default: 150)")
    parser.add_argument("--games-per-iter", type=int, default=12, help="Games per iteration (must be even, default: 12)")
    parser.add_argument("--tc", default="4+0.04", help="Time control for SPSA games (default: 4+0.04)")
    parser.add_argument("--concurrency", type=int, default=3, help="Concurrent games (default: 3)")
    parser.add_argument("--move-overhead", type=int, default=40, help="UCI MoveOverhead in ms (default: 40)")
    parser.add_argument("--r-end", type=float, default=0.002, help="Final SPSA normalized step size r_end (default: 0.002)")
    parser.add_argument("--out", default=DEFAULT_OUT_JSON, help="Output JSON checkpoint path")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    random.seed(args.seed)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    alpha_spsa = 0.602
    gamma_spsa = 0.101
    big_a = max(1.0, 0.10 * args.iterations)
    rounds = max(1, args.games_per_iter // 2)

    theta: Dict[str, float] = {name: default_val for name, _, default_val, _, _, _ in SPSA_PARAMS}
    history: List[Dict[str, Any]] = []

    print(f"=== Mahix SPSA Search Tuner ({args.iterations} iters x {rounds * 2} games @ {args.tc}, concurrency={args.concurrency}) ===", flush=True)
    t0 = time.perf_counter()

    for k in range(1, args.iterations + 1):
        iter_t0 = time.perf_counter()
        deltas: Dict[str, int] = {}
        c_k_map: Dict[str, float] = {}
        a_k_map: Dict[str, float] = {}
        plus_opts: Dict[str, int] = {}
        minus_opts: Dict[str, int] = {}

        for name, _, _, lo, hi, c_end in SPSA_PARAMS:
            c_0 = c_end * (args.iterations ** gamma_spsa)
            c_k = c_0 / (k ** gamma_spsa)
            a_end = args.r_end * (c_end ** 2)
            a_0 = a_end * ((big_a + args.iterations) ** alpha_spsa)
            a_k = a_0 / ((big_a + k) ** alpha_spsa)

            d = 1 if random.random() < 0.5 else -1
            deltas[name] = d
            c_k_map[name] = c_k
            a_k_map[name] = a_k

            p_val = int(round(max(lo, min(hi, theta[name] + c_k * d))))
            m_val = int(round(max(lo, min(hi, theta[name] - c_k * d))))
            if p_val == m_val:
                if d > 0 and p_val < int(hi):
                    p_val += 1
                elif d < 0 and p_val > int(lo):
                    p_val -= 1
            plus_opts[name] = p_val
            minus_opts[name] = m_val

        net_score = run_spsa_pair_batch(
            engine_path=os.path.abspath(args.engine),
            plus_opts=plus_opts,
            minus_opts=minus_opts,
            rounds=rounds,
            tc=args.tc,
            concurrency=args.concurrency,
            move_overhead=args.move_overhead,
            book_path=os.path.abspath(args.book),
            seed=args.seed + k * 997,
        )

        # Update theta along SPSA gradient estimate
        for name, _, _, lo, hi, _ in SPSA_PARAMS:
            grad_est = (net_score * float(rounds * 2)) / (2.0 * c_k_map[name] * deltas[name])
            theta[name] = max(lo, min(hi, theta[name] + a_k_map[name] * grad_est))

        dt = time.perf_counter() - iter_t0
        rounded = {name: int(round(theta[name])) for name, _, _, _, _, _ in SPSA_PARAMS}
        history.append({"iter": k, "net_score": net_score, "theta": dict(theta), "rounded": rounded})

        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "iterations_completed": k,
                    "total_iterations": args.iterations,
                    "games_per_iter": rounds * 2,
                    "tc": args.tc,
                    "theta_float": theta,
                    "theta_int": rounded,
                    "cpp_struct": format_cpp_struct(theta),
                    "history": history,
                },
                f,
                indent=2,
            )

        summary_str = " ".join(f"{name}={rounded[name]}" for name in ["RFPImproving", "RFPNonImproving", "FutilityBase", "FutilitySlope", "LMRDivisor", "AspirationDelta"])
        print(
            f"[SPSA {k:03d}/{args.iterations:03d}] net={net_score:+.3f} ({dt:.1f}s) | {summary_str}",
            flush=True,
        )

    total_dt = time.perf_counter() - t0
    print(f"\n=== SPSA Complete in {total_dt / 60.0:.1f} min ===", flush=True)
    print(format_cpp_struct(theta), flush=True)


if __name__ == "__main__":
    main()
