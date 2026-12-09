#!/usr/bin/env python3
# Copyright (C) 2026 Amirhossein Haddadi
# SPDX-License-Identifier: GPL-3.0-only
"""
Split `data/selfplay/gen5_vps.jsonl` into `data/selfplay/gen5_vps_tactical.jsonl` (w=1.00)
and `data/selfplay/gen5_vps_diversity.jsonl` (w=0.75) by matching exact chunk boundaries
(unique `chunk_start_ms` prefix in the `"game":"<ms>-<id>"` field) against the sync logs.
"""
import argparse
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def parse_appended_chunks(log_paths: list[Path]) -> list[tuple[str, str, float]]:
    appended = []
    current_pull = None
    for lp in log_paths:
        if not lp.exists():
            continue
        for line in lp.read_text(encoding="utf-8", errors="replace").splitlines():
            m_pull = re.search(r"Pulling completed chunk (gen5_vps_(tactical|main|solid|endgame)_[\d_]+\.jsonl)", line)
            if m_pull:
                current_pull = (m_pull.group(1), m_pull.group(2))
                continue
            m_merge = re.search(
                r"Merged (gen5_vps_(tactical|main|solid|endgame)_[\d_]+\.jsonl) \(([\d.]+) KB\)",
                line,
            )
            if m_merge:
                appended.append((m_merge.group(1), m_merge.group(2), float(m_merge.group(3))))
                current_pull = None
                continue
            if current_pull and "rm -f /root/mahix_vps_worker/chunks/" in line and "timed out" in line:
                appended.append((current_pull[0], current_pull[1], -1.0))
                current_pull = None
    return appended


def main() -> None:
    parser = argparse.ArgumentParser(description="Split gen5_vps.jsonl into tactical and diversity subsets using sync logs.")
    parser.add_argument(
        "--logs",
        nargs="+",
        type=Path,
        required=True,
        help="Paths to sync task log files containing chunk pull/merge records",
    )
    args = parser.parse_args()
    appended = parse_appended_chunks(args.logs)
    print(f"Parsed {len(appended)} appended chunks from sync logs.")

    src_path = PROJECT_ROOT / "data" / "selfplay" / "gen5_vps.jsonl"
    raw_chunks: list[list[bytes]] = []
    cur_chunk: list[bytes] = []
    last_prefix = None

    with open(src_path, "rb") as f:
        for ln in f:
            idx = ln.find(b'"game":"')
            if idx < 0:
                continue
            prefix = ln[idx + 8 : ln.find(b"-", idx + 8)]
            if last_prefix is not None and prefix != last_prefix:
                raw_chunks.append(cur_chunk)
                cur_chunk = []
            cur_chunk.append(ln)
            last_prefix = prefix
    if cur_chunk:
        raw_chunks.append(cur_chunk)

    print(f"Detected {len(raw_chunks)} exact chunks in {src_path.name}.")
    if len(raw_chunks) != len(appended):
        raise RuntimeError(f"Chunk count mismatch: {len(raw_chunks)} in file vs {len(appended)} in logs")

    max_diff_kb = 0.0
    for idx, (lines_list, (fname, prof, logged_kb)) in enumerate(zip(raw_chunks, appended)):
        actual_kb = sum(len(x) for x in lines_list) / 1024.0
        if logged_kb > 0:
            diff = abs(actual_kb - logged_kb)
            max_diff_kb = max(max_diff_kb, diff)
            if diff > 1.0:
                raise RuntimeError(f"Chunk {idx} ({fname}) size mismatch: actual={actual_kb:.1f} KB vs logged={logged_kb:.1f} KB")

    print(f"Verified 100% 1-to-1 chunk alignment across all {len(raw_chunks)} chunks (max byte diff: {max_diff_kb:.3f} KB)!")

    tac_path = PROJECT_ROOT / "data" / "selfplay" / "gen5_vps_tactical.jsonl"
    div_path = PROJECT_ROOT / "data" / "selfplay" / "gen5_vps_diversity.jsonl"
    tac_lines = 0
    div_lines = 0
    prof_counts = {"tactical": 0, "main": 0, "solid": 0, "endgame": 0}

    with open(tac_path, "wb") as ft, open(div_path, "wb") as fd:
        for lines_list, (fname, prof, _) in zip(raw_chunks, appended):
            prof_counts[prof] += len(lines_list)
            if prof == "tactical":
                ft.writelines(lines_list)
                tac_lines += len(lines_list)
            else:
                fd.writelines(lines_list)
                div_lines += len(lines_list)

    print("Split complete:")
    print(f"  -> {tac_path.name}: {tac_lines:,} positions (w = 1.00)")
    print(f"  -> {div_path.name}: {div_lines:,} positions (w = 0.75) [main={prof_counts['main']:,}, solid={prof_counts['solid']:,}, endgame={prof_counts['endgame']:,}]")
    print(f"  -> Total: {tac_lines + div_lines:,} positions")


if __name__ == "__main__":
    main()
