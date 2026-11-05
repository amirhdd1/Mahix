#!/usr/bin/env python3
"""
scripts/run_sprt.py — Official fastchess SPRT Testing Harness for Mahix.

Usage examples:
  1. Test v19 net vs v18 net on identical search:
     python scripts/run_sprt.py --dev mahix_uci.exe --base mahix_uci.exe \
       --dev-eval models/mahix_nnue_v19_mnn7_step3_candidate.bin \
       --base-eval models/mahix_nnue_v18_mnn7_frozen_backbone.bin

  2. Test dev binary (with search changes) vs base binary:
     python scripts/run_sprt.py --dev mahix_uci.exe --base tools/fastchess/base_v4_certified.exe
"""

import argparse
import os
import subprocess
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FASTCHESS_EXE = os.path.join(PROJECT_ROOT, "tools", "fastchess", "fastchess.exe")
DEFAULT_BOOK = os.path.join(PROJECT_ROOT, "data", "openings", "UHO.epd")


def main():
    parser = argparse.ArgumentParser(description="Run fastchess SPRT match between dev and base engines.")
    parser.add_argument("--dev", default=os.path.join(PROJECT_ROOT, "mahix_uci.exe"), help="Path to dev engine executable")
    parser.add_argument("--base", default=os.path.join(PROJECT_ROOT, "tools", "fastchess", "base_v4_certified.exe"), help="Path to base engine executable")
    parser.add_argument("--dev-name", default="dev", help="Display name for dev engine")
    parser.add_argument("--base-name", default="base", help="Display name for base engine")
    parser.add_argument("--dev-eval", default="", help="Optional EvalFile UCI option for dev engine")
    parser.add_argument("--base-eval", default="", help="Optional EvalFile UCI option for base engine")
    parser.add_argument("--tc", default="8+0.08", help="Time control (default: 8+0.08)")
    parser.add_argument("--hash", type=int, default=16, help="Hash size in MB per engine (default: 16)")
    parser.add_argument("--move-overhead", type=int, default=40, help="MoveOverhead in ms per engine for SPRT stability (default: 40)")
    parser.add_argument("--book", default=DEFAULT_BOOK, help="Path to EPD opening book")
    parser.add_argument("--rounds", type=int, default=20000, help="Number of 2-game rounds (default: 20000)")
    parser.add_argument("--concurrency", type=int, default=3, help="Number of concurrent games (default: 3)")
    parser.add_argument("--elo0", type=float, default=0.0, help="SPRT elo0 bound (default: 0.0)")
    parser.add_argument("--elo1", type=float, default=10.0, help="SPRT elo1 bound (default: 10.0)")
    parser.add_argument("--alpha", type=float, default=0.05, help="SPRT alpha (default: 0.05)")
    parser.add_argument("--beta", type=float, default=0.05, help="SPRT beta (default: 0.05)")
    parser.add_argument("--no-sprt", action="store_true", help="Disable SPRT early stopping (fixed game count)")
    parser.add_argument("--pgnout", default=os.path.join(PROJECT_ROOT, "logs", "sprt_games.pgn"), help="Output PGN path")
    args = parser.parse_args()

    if not os.path.exists(FASTCHESS_EXE):
        print(f"Error: fastchess binary not found at {FASTCHESS_EXE}", file=sys.stderr)
        sys.exit(1)

    os.makedirs(os.path.dirname(os.path.abspath(args.pgnout)), exist_ok=True)

    dev_args = ["-engine", f"cmd={os.path.abspath(args.dev)}", f"name={args.dev_name}"]
    if args.dev_eval:
        dev_args.append(f"option.EvalFile={os.path.abspath(args.dev_eval)}")

    base_args = ["-engine", f"cmd={os.path.abspath(args.base)}", f"name={args.base_name}"]
    if args.base_eval:
        base_args.append(f"option.EvalFile={os.path.abspath(args.base_eval)}")

    cmd = (
        [FASTCHESS_EXE]
        + dev_args
        + base_args
        + [
            "-each",
            f"tc={args.tc}",
            f"option.Hash={args.hash}",
            "option.Threads=1",
            f"option.MoveOverhead={args.move_overhead}",
            "-openings",
            f"file={os.path.abspath(args.book)}",
            "format=epd",
            "order=random",
            "-games",
            "2",
            "-rounds",
            str(args.rounds),
            "-repeat",
            "-recover",
            "-concurrency",
            str(args.concurrency),
            "-pgnout",
            f"file={os.path.abspath(args.pgnout)}",
        ]
    )

    if not args.no_sprt:
        cmd += [
            "-sprt",
            f"elo0={args.elo0}",
            f"elo1={args.elo1}",
            f"alpha={args.alpha}",
            f"beta={args.beta}",
        ]

    print("Running command:\n  " + " ".join(cmd) + "\n", flush=True)
    res = subprocess.run(cmd, cwd=PROJECT_ROOT)
    sys.exit(res.returncode)


if __name__ == "__main__":
    main()
