#!/usr/bin/env python3
# Copyright (C) 2026 Amirhossein Haddadi
# SPDX-License-Identifier: GPL-3.0-only
"""
scripts/run_local_gen10_datagen.py — Continuous local BelowNormal Gen-10 self-play datagen.

Generates fixed-game `.jsonl.tmp` chunks via `mahix_uci.exe datagen`, validates every
line, atomically appends valid positions into `data/selfplay/gen10_local.jsonl`,
and removes each merged chunk file immediately so disk usage stays flat.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_EXE = PROJECT_ROOT / "mahix_uci.exe"
DEFAULT_BOOK = PROJECT_ROOT / "data" / "openings" / "datagen_gen10_mixed.epd"
DEFAULT_OUT = PROJECT_ROOT / "data" / "selfplay" / "gen10_local.jsonl"
TMP_DIR = PROJECT_ROOT / "data" / "selfplay" / "gen10_local_chunks"


def count_lines(path: Path) -> int:
    if not path.exists():
        return 0
    with open(path, "rb") as f:
        return sum(buf.count(b"\n") for buf in iter(lambda: f.read(1 << 20), b""))


def merge_valid_chunk(tmp_path: Path, out_path: Path) -> int:
    valid_lines: list[bytes] = []
    for raw_ln in tmp_path.read_bytes().splitlines(keepends=True):
        try:
            obj = json.loads(raw_ln.decode("utf-8"))
            if {"fen", "cp", "wdl"}.issubset(obj.keys()):
                valid_lines.append(raw_ln if raw_ln.endswith(b"\n") else raw_ln + b"\n")
        except Exception:
            pass
    if not valid_lines:
        return 0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "ab") as dst:
        dst.writelines(valid_lines)
    return len(valid_lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Continuous local Gen-10 datagen runner.")
    parser.add_argument("--threads", type=int, default=4, help="Datagen worker threads (default: 4)")
    parser.add_argument("--nodes", type=int, default=5000, help="Soft nodes per move (default: 5000)")
    parser.add_argument("--games-per-chunk", type=int, default=500, help="Games per chunk (default: 500)")
    parser.add_argument("--book", default=str(DEFAULT_BOOK), help="Opening EPD book path")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="Output archive JSONL path")
    parser.add_argument("--exe", default=str(DEFAULT_EXE), help="Path to mahix_uci executable")
    args = parser.parse_args()

    exe_path = Path(args.exe).resolve()
    book_path = Path(args.book).resolve()
    out_path = Path(args.out).resolve()
    if not exe_path.exists():
        raise FileNotFoundError(f"Engine executable not found: {exe_path}")
    if not book_path.exists():
        raise FileNotFoundError(f"Opening book not found: {book_path}")

    TMP_DIR.mkdir(parents=True, exist_ok=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Salvage any leftover .tmp files from an interrupted run before starting fresh
    for leftover in sorted(TMP_DIR.glob("gen10_local_*.jsonl.tmp")):
        if leftover.stat().st_size > 0:
            added = merge_valid_chunk(leftover, out_path)
            print(f"[Local Gen-10] Salvaged leftover {leftover.name}: +{added:,d} pos -> {out_path.name}", flush=True)
        leftover.unlink(missing_ok=True)

    creationflags = subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 0
    chunk_num = 0
    cum_pos = count_lines(out_path)
    print(
        f"=== Local Gen-10 Datagen Started (threads={args.threads}, nodes={args.nodes}, "
        f"games/chunk={args.games_per_chunk}, book={book_path.name}, existing={cum_pos:,d} pos) ===",
        flush=True,
    )

    while True:
        chunk_num += 1
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        tmp_path = TMP_DIR / f"gen10_local_{ts}.jsonl.tmp"
        cmd = [
            str(exe_path),
            "datagen",
            str(args.games_per_chunk),
            str(args.nodes),
            str(args.threads),
            str(tmp_path),
            str(book_path),
        ]
        print(f"\n[Local Gen-10 #{chunk_num}] Starting {tmp_path.name}...", flush=True)
        proc = subprocess.Popen(
            cmd,
            cwd=str(PROJECT_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=creationflags,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
        rc = proc.wait()

        if rc == 0 and tmp_path.exists() and tmp_path.stat().st_size > 0:
            added = merge_valid_chunk(tmp_path, out_path)
            cum_pos += added
            tmp_path.unlink(missing_ok=True)
            print(
                f"[Local Gen-10 #{chunk_num}] Merged +{added:,d} pos into {out_path.name} "
                f"(total={cum_pos:,d} pos)",
                flush=True,
            )
        else:
            print(f"[Local Gen-10 #{chunk_num}] Warning: chunk exited rc={rc}; retrying in 5s.", flush=True)
            if tmp_path.exists() and tmp_path.stat().st_size > 0:
                added = merge_valid_chunk(tmp_path, out_path)
                cum_pos += added
                print(f"[Local Gen-10 #{chunk_num}] Salvaged +{added:,d} partial pos.", flush=True)
            tmp_path.unlink(missing_ok=True)
            time.sleep(5)


if __name__ == "__main__":
    main()
