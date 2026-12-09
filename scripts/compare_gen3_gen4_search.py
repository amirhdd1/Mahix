#!/usr/bin/env python3
# Copyright (C) 2026 Amirhossein Haddadi
# SPDX-License-Identifier: GPL-3.0-only
"""Compare Gen-3 vs Gen-4 (scale=1.0 and scale=0.6204) search depth, eval scale, and validation accuracy."""
import math
import os
import re
import subprocess
import sys
import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def run_uci_bench_nodes(bin_path: str, fens: list[str], nodes: int = 15000, extra_options: list[str] | None = None):
    exe = os.path.join(PROJECT_ROOT, "mahix_uci.exe")
    proc = subprocess.Popen(
        [exe],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    assert proc.stdin is not None and proc.stdout is not None
    opt_str = "".join(f"{o}\n" for o in (extra_options or []))
    proc.stdin.write(f"uci\nsetoption name EvalFile value {bin_path}\n{opt_str}isready\n")
    proc.stdin.flush()
    while True:
        ln = proc.stdout.readline()
        if not ln or ln.strip() == "readyok":
            break

    depths = []
    scores = []
    for fen in fens:
        parts = fen.split()
        full_fen = f"{parts[0]} {parts[1]} {parts[2]} {parts[3]} 0 1" if len(parts) < 6 else " ".join(parts[:6])
        proc.stdin.write(f"position fen {full_fen}\ngo nodes {nodes}\n")
        proc.stdin.flush()
        last_d = 0
        last_s = 0
        while True:
            line = proc.stdout.readline()
            if not line:
                break
            line = line.strip()
            if line.startswith("info depth "):
                m_d = re.search(r"depth (\d+)", line)
                m_s = re.search(r"score cp (-?\d+)", line)
                if m_d:
                    last_d = int(m_d.group(1))
                if m_s:
                    last_s = int(m_s.group(1))
            elif line.startswith("bestmove "):
                depths.append(last_d)
                scores.append(last_s)
                break
    proc.stdin.write("quit\n")
    proc.stdin.flush()
    proc.wait(timeout=5)
    return depths, scores


def run_uci_bench_11(bin_path: str, extra_options: list[str] | None = None) -> tuple[int, int]:
    exe = os.path.join(PROJECT_ROOT, "mahix_uci.exe")
    proc = subprocess.Popen(
        [exe],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    assert proc.stdin is not None and proc.stdout is not None
    opt_str = "".join(f"{o}\n" for o in (extra_options or []))
    proc.stdin.write(f"uci\nsetoption name EvalFile value {bin_path}\n{opt_str}isready\nbench 11\nquit\n")
    proc.stdin.flush()
    out, _ = proc.communicate(timeout=30)
    m = re.search(r"Nodes searched\s*:\s*(\d+)", out)
    m_nps = re.search(r"Nodes/second\s*:\s*(\d+)", out)
    return (int(m.group(1)) if m else 0), (int(m_nps.group(1)) if m_nps else 0)


def main():
    uho_path = os.path.join(PROJECT_ROOT, "data", "openings", "UHO.epd")
    fens = []
    with open(uho_path, "r", encoding="utf-8") as f:
        for i, ln in enumerate(f):
            if i >= 40:
                break
            fens.append(ln.strip().split(";")[0].strip())

    gen5_path = os.path.join(PROJECT_ROOT, "models", "mahix_nnue_scratch_gen5.bin")
    k256_ep5 = os.path.join(PROJECT_ROOT, "models", "mahix_nnue_scratch_gen5_k256.bin")
    k256_ep6 = os.path.join(PROJECT_ROOT, "models", "mahix_nnue_scratch_gen5_k256_ep6.bin")
    models = [
        ("Gen-4 Tactical (k=128)", os.path.join(PROJECT_ROOT, "models", "mahix_gen4_tactical.bin"), []),
        ("Gen-5 Base (k=128, Search_v1)", gen5_path, []),
        ("Gen-5 MNN7-256 Ep5 EMA (k=256, Best L^2.8)", k256_ep5, []),
        ("Gen-5 MNN7-256 Ep6 EMA (k=256, Best MSE)", k256_ep6, []),
    ]
    for label, mp, opts in models:
        depths, scores = run_uci_bench_nodes(mp, fens, nodes=15000, extra_options=opts)
        b11, nps = run_uci_bench_11(mp, extra_options=opts)
        print(
            f"{label:44s} | Avg Depth @15k: {np.mean(depths):.2f} "
            f"(min={min(depths)}, max={max(depths)}) | "
            f"Mean |cp|: {np.mean(np.abs(scores)):5.1f} | Std cp: {np.std(scores):5.1f} | "
            f"bench 11: {b11:,} ({nps:,} nps)"
        )


if __name__ == "__main__":
    main()
