#!/usr/bin/env python3
# Copyright (C) 2026 Amirhossein Haddadi
# SPDX-License-Identifier: GPL-3.0-only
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
from typing import Dict, List, Any, Tuple

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FASTCHESS_EXE = os.path.join(PROJECT_ROOT, "tools", "fastchess", "fastchess.exe")
DEFAULT_ENGINE = os.path.join(PROJECT_ROOT, "mahix_uci.exe")
DEFAULT_BOOK = os.path.join(PROJECT_ROOT, "data", "openings", "UHO.epd")
DEFAULT_EVAL = os.path.join(PROJECT_ROOT, "models", "mahix_nnue_scratch_gen11_mnn11_k512.bin")
DEFAULT_OUT_JSON = os.path.join(PROJECT_ROOT, "logs", "spsa_search_tuning.json")

# Parameter table: (uci_name, cpp_field, default_val, min_val, max_val, c_end)
SPSA_PARAMS = [
    ("RFPImproving", "rfp_improving", 57.0, 25.0, 150.0, 6.0),
    ("RFPNonImproving", "rfp_non_improving", 80.0, 35.0, 200.0, 8.0),
    ("RazorMargin", "razor_margin", 256.0, 100.0, 500.0, 20.0),
    ("NMPDivisor", "nmp_divisor", 161.0, 80.0, 400.0, 15.0),
    ("LMPBase", "lmp_base", 2.0, 1.0, 8.0, 1.0),
    ("HistoryPruningMargin", "hist_pruning_margin", 6175.0, 1500.0, 12000.0, 450.0),
    ("FutilityBase", "futility_base", 72.0, 20.0, 180.0, 8.0),
    ("FutilitySlope", "futility_slope", 76.0, 25.0, 180.0, 8.0),
    ("FutilityImprovingSlope", "futility_improving_slope", 93.0, 35.0, 220.0, 9.0),
    ("SEEQuietMargin", "see_quiet_margin", 72.0, 20.0, 140.0, 6.0),
    ("SEECaptureMargin", "see_capture_margin", 33.0, 10.0, 90.0, 4.0),
    ("SingularMargin", "singular_margin", 1.0, 1.0, 5.0, 1.0),
    ("LMRDivisor", "lmr_divisor", 226.0, 125.0, 350.0, 12.0),
    ("AspirationDelta", "aspiration_delta", 14.0, 8.0, 65.0, 3.0),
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
    eval_path: str = "",
) -> Tuple[float, int, int, int, int]:
    """
    Runs `rounds` opening pairs (`2 * rounds` games) between Theta+ and Theta- using fastchess.exe.
    Returns `(net_score, wins, losses, draws, games)` where net_score in [-1.0, +1.0].
    """
    eval_opts = [f"option.EvalFile={os.path.abspath(eval_path)}"] if eval_path else []

    plus_cmd = [
        "-engine",
        f"cmd={engine_path}",
        "name=Mahix_ThetaPlus",
    ] + eval_opts + [f"option.{k}={v}" for k, v in plus_opts.items()]

    minus_cmd = [
        "-engine",
        f"cmd={engine_path}",
        "name=Mahix_ThetaMinus",
    ] + eval_opts + [f"option.{k}={v}" for k, v in minus_opts.items()]

    cmd = (
        [FASTCHESS_EXE, "-srand", str(seed)]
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
            "-games",
            "2",
            "-rounds",
            str(rounds),
            "-repeat",
            "-resign",
            "movecount=5",
            "score=900",
            "-draw",
            "movenumber=40",
            "movecount=8",
            "score=15",
            "-recover",
            "-concurrency",
            str(concurrency),
        ]
    )

    proc = subprocess.run(cmd, cwd=PROJECT_ROOT, text=True, capture_output=True)
    out = proc.stdout or ""
    err = proc.stderr or ""

    # Parse last `Games: G, Wins: W, Losses: L, Draws: D` block for Mahix_ThetaPlus
    wins, losses, draws, games = 0, 0, 0, 0
    for line in out.splitlines():
        m = re.search(r"Games:\s*(\d+),\s*Wins:\s*(\d+),\s*Losses:\s*(\d+),\s*Draws:\s*(\d+)", line)
        if m:
            games = int(m.group(1))
            wins = int(m.group(2))
            losses = int(m.group(3))
            draws = int(m.group(4))

    if proc.returncode != 0 or games <= 0:
        out_snip = out[-1200:] if out else ""
        err_snip = err[-1200:] if err else ""
        raise RuntimeError(
            f"fastchess failed (rc={proc.returncode}, games={games}).\nSTDOUT:\n{out_snip}\nSTDERR:\n{err_snip}"
        )

    net_score = float(wins - losses) / float(games)
    return net_score, wins, losses, draws, games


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
    parser.add_argument("--r-end", type=float, default=0.025, help="Final SPSA normalized step size r_end (default: 0.025)")
    parser.add_argument("--eval", default=DEFAULT_EVAL, help="Path to .bin NNUE weights (empty string to use engine default)")
    parser.add_argument("--out", default=DEFAULT_OUT_JSON, help="Output JSON checkpoint path")
    parser.add_argument("--resume", action="store_true", help="Resume from existing checkpoint JSON at --out")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    if not os.path.exists(FASTCHESS_EXE):
        raise FileNotFoundError(f"fastchess.exe not found: {FASTCHESS_EXE}")
    if not os.path.exists(args.engine):
        raise FileNotFoundError(f"Engine binary not found: {args.engine}")
    if not os.path.exists(args.book):
        raise FileNotFoundError(f"Opening book not found: {args.book}")
    if args.eval and not os.path.exists(args.eval):
        raise FileNotFoundError(f"EvalFile not found: {args.eval}")

    random.seed(args.seed)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    alpha_spsa = 0.602
    gamma_spsa = 0.101
    big_a = max(1.0, 0.10 * args.iterations)
    rounds = max(1, args.games_per_iter // 2)

    theta: Dict[str, float] = {name: default_val for name, _, default_val, _, _, _ in SPSA_PARAMS}
    history: List[Dict[str, Any]] = []
    start_iter = 1

    if args.resume and os.path.exists(args.out):
        with open(args.out, "r", encoding="utf-8") as f:
            ckpt = json.load(f)
        start_iter = int(ckpt.get("iterations_completed", 0)) + 1
        loaded_theta = ckpt.get("theta_float")
        if isinstance(loaded_theta, dict):
            for name, _, _, lo, hi, _ in SPSA_PARAMS:
                if name in loaded_theta:
                    theta[name] = max(lo, min(hi, float(loaded_theta[name])))
        loaded_hist = ckpt.get("history")
        if isinstance(loaded_hist, list):
            history = loaded_hist
        print(f"[SPSA Resume] Loaded {args.out}: resuming at iter {start_iter}/{args.iterations}", flush=True)

    eval_desc = os.path.abspath(args.eval) if args.eval else "<engine default>"
    print(f"=== Mahix SPSA Search Tuner ({args.iterations} iters x {rounds * 2} games @ {args.tc}, concurrency={args.concurrency}, eval={eval_desc}) ===", flush=True)
    t0 = time.perf_counter()

    for k in range(start_iter, args.iterations + 1):
        iter_t0 = time.perf_counter()
        iter_rng = random.Random(args.seed + k * 7919)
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

            d = 1 if iter_rng.random() < 0.5 else -1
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

        net_score, wins, losses, draws, games = run_spsa_pair_batch(
            engine_path=os.path.abspath(args.engine),
            plus_opts=plus_opts,
            minus_opts=minus_opts,
            rounds=rounds,
            tc=args.tc,
            concurrency=args.concurrency,
            move_overhead=args.move_overhead,
            book_path=os.path.abspath(args.book),
            seed=args.seed + k * 997,
            eval_path=args.eval,
        )

        # Update theta along SPSA gradient estimate
        for name, _, _, lo, hi, _ in SPSA_PARAMS:
            grad_est = (net_score * float(rounds * 2)) / (2.0 * c_k_map[name] * deltas[name])
            theta[name] = max(lo, min(hi, theta[name] + a_k_map[name] * grad_est))

        dt = time.perf_counter() - iter_t0
        rounded = {name: int(round(theta[name])) for name, _, _, _, _, _ in SPSA_PARAMS}
        history.append(
            {
                "iter": k,
                "net_score": net_score,
                "wins": wins,
                "losses": losses,
                "draws": draws,
                "games": games,
                "theta": dict(theta),
                "rounded": rounded,
            }
        )

        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "iterations_completed": k,
                    "total_iterations": args.iterations,
                    "games_per_iter": rounds * 2,
                    "tc": args.tc,
                    "eval_file": os.path.abspath(args.eval) if args.eval else "",
                    "r_end": args.r_end,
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
            f"[SPSA {k:03d}/{args.iterations:03d}] +{wins} ={draws} -{losses} net={net_score:+.3f} ({dt:.1f}s) | {summary_str}",
            flush=True,
        )

    total_dt = time.perf_counter() - t0
    print(f"\n=== SPSA Complete in {total_dt / 60.0:.1f} min ===", flush=True)
    print(format_cpp_struct(theta), flush=True)


if __name__ == "__main__":
    main()
