#!/usr/bin/env python3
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


def run_uci_bench_nodes(bin_path: str, fens: list[str], nodes: int = 15000):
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
    proc.stdin.write(f"uci\nsetoption name EvalFile value {bin_path}\nisready\n")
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


def main():
    uho_path = os.path.join(PROJECT_ROOT, "data", "openings", "UHO.epd")
    fens = []
    with open(uho_path, "r", encoding="utf-8") as f:
        for i, ln in enumerate(f):
            if i >= 40:
                break
            fens.append(ln.strip().split(";")[0].strip())

    models = [
        ("Gen-3 (MNN7)", os.path.join(PROJECT_ROOT, "models", "mahix_nnue_scratch_gen3.bin")),
        ("Gen-4 Tactical (MNN7)", os.path.join(PROJECT_ROOT, "models", "mahix_nnue_scratch_gen4.bin")),
        ("Gen-5 Ep5 EMA (MNN7)", os.path.join(PROJECT_ROOT, "models", "mahix_nnue_scratch_gen5.bin")),
        ("Gen-5 Ep6 EMA (MNN7)", os.path.join(PROJECT_ROOT, "models", "mahix_nnue_scratch_gen5_ep6.bin")),
    ]
    for label, mp in models:
        depths, scores = run_uci_bench_nodes(mp, fens, nodes=15000)
        print(
            f"{label:28s} | Avg Depth @15k nodes: {np.mean(depths):.2f} "
            f"(min={min(depths)}, max={max(depths)}) | "
            f"Mean |cp|: {np.mean(np.abs(scores)):6.1f} | Std cp: {np.std(scores):6.1f}"
        )


if __name__ == "__main__":
    main()
