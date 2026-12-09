#!/usr/bin/env python3
# Copyright (C) 2026 Amirhossein Haddadi
# SPDX-License-Identifier: GPL-3.0-only
"""
drain_gen9_all.py — Unified daily drain for all Gen-9 self-play workers:
  1. Primary VPS -> data/selfplay/gen9_vps.jsonl
  2. Secondary LAN worker (UX305) -> data/selfplay/gen9_ux305.jsonl
  3. Google Drive folder -> data/selfplay/gen9_remote.jsonl
"""
from __future__ import annotations

import base64
import glob
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SELFPLAY_DIR = PROJECT_ROOT / "data" / "selfplay"

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from infra_config import get_gdrive_folder_id, get_primary_vps, get_ux305_config  # noqa: E402

VPS1_HOST = get_primary_vps()
UX305_USER, UX305_HOST = get_ux305_config()
GDRIVE_CHUNKS_ID = get_gdrive_folder_id("gen9")
GDRIVE_CMD = Path.home() / ".gemini" / "config" / "plugins" / "gdrive" / "skills" / "gdrive" / "scripts" / "gdrive.cmd"


def count_lines(path: Path) -> int:
    if not path.exists():
        return 0
    with open(path, "rb") as f:
        return sum(buf.count(b"\n") for buf in iter(lambda: f.read(1 << 20), b""))


def drain_vps1() -> None:
    if not VPS1_HOST:
        print("\n=== [1/3] Skipping VPS 1 (configure vps_primary in configs/local_infra.json) ===", flush=True)
        return
    print(f"\n=== [1/3] Draining VPS 1 ({VPS1_HOST}) ===", flush=True)
    res = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "deploy_and_sync_vps.py"),
            "--host",
            VPS1_HOST,
            "--drain-all",
            "--out",
            str(SELFPLAY_DIR / "gen9_vps.jsonl"),
        ],
        cwd=str(PROJECT_ROOT),
        check=False,
    )
    if res.returncode != 0:
        print(f"[VPS 1] Warning: drain exited with code {res.returncode}", flush=True)


def _ssh_ux305_ps(ps_code: str) -> subprocess.CompletedProcess[str]:
    enc = base64.b64encode(ps_code.encode("utf-16le")).decode("ascii")
    return subprocess.run(
        [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=10",
            "-l",
            UX305_USER,
            UX305_HOST,
            f"powershell -NoProfile -EncodedCommand {enc}",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
    )


def drain_ux305() -> None:
    if not UX305_USER or not UX305_HOST:
        print("\n=== [2/3] Skipping UX305 (configure ux305_user/ux305_host in configs/local_infra.json) ===", flush=True)
        return
    print(f"\n=== [2/3] Draining UX305 ({UX305_HOST}) ===", flush=True)
    local_dir = SELFPLAY_DIR / "ux305_chunks"
    local_dir.mkdir(parents=True, exist_ok=True)
    existing = {p.name for p in local_dir.glob("gen9_ux305_*.jsonl")}

    try:
        r1 = _ssh_ux305_ps(
            r"Get-ChildItem C:\mahix_worker\chunks -Filter 'gen9_ux305_*.jsonl' -ErrorAction SilentlyContinue | "
            r"Where-Object { $_.Length -gt 0 } | Sort-Object Name | ForEach-Object { $_.Name }"
        )
    except Exception as e:
        print(f"[UX305] SSH error: {e}", flush=True)
        return
    if r1.returncode != 0:
        print(f"[UX305] Warning: SSH returned {r1.returncode}: {r1.stderr.strip()}", flush=True)
        return

    remote_files = [
        ln.strip() for ln in r1.stdout.splitlines() if ln.strip().startswith("gen9_ux305_") and ln.strip().endswith(".jsonl")
    ]
    new_files = sorted(f for f in remote_files if f not in existing)
    print(f"[UX305] Remote completed: {len(remote_files)} | New to pull: {len(new_files)}", flush=True)
    if not new_files:
        return

    with tempfile.TemporaryDirectory() as tmpdir:
        pull_txt = Path(tmpdir) / "pull_gen9.txt"
        pull_txt.write_text("\n".join(new_files) + "\n", encoding="utf-8", newline="\n")
        r_up = subprocess.run(
            ["scp", "-o", "BatchMode=yes", str(pull_txt), f"{UX305_USER}@{UX305_HOST}:C:/mahix_worker/pull_gen9.txt"],
            capture_output=True,
            text=True,
        )
        if r_up.returncode != 0:
            print(f"[UX305] scp upload list failed: {r_up.stderr.strip()}", flush=True)
            return

        r_tar = _ssh_ux305_ps(
            r"Remove-Item 'C:\mahix_worker\new_gen9_chunks.tar.gz' -ErrorAction SilentlyContinue; "
            r"tar -czf C:\mahix_worker\new_gen9_chunks.tar.gz -C C:\mahix_worker\chunks -T C:\mahix_worker\pull_gen9.txt; "
            r"if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }"
        )
        if r_tar.returncode != 0:
            print(f"[UX305] remote tar failed: {r_tar.stderr.strip()}", flush=True)
            return

        local_tar = Path(tmpdir) / "new_gen9_chunks.tar.gz"
        r_dl = subprocess.run(
            ["scp", "-o", "BatchMode=yes", f"{UX305_USER}@{UX305_HOST}:C:/mahix_worker/new_gen9_chunks.tar.gz", str(local_tar)],
            capture_output=True,
            text=True,
        )
        if r_dl.returncode != 0:
            print(f"[UX305] scp download failed: {r_dl.stderr.strip()}", flush=True)
            return

        extracted: list[str] = []
        with tarfile.open(local_tar, "r:gz") as tf:
            for m in tf.getmembers():
                if m.isfile():
                    bn = Path(m.name).name
                    out_p = local_dir / bn
                    src_f = tf.extractfile(m)
                    assert src_f is not None
                    out_p.write_bytes(src_f.read())
                    extracted.append(bn)
        extracted.sort()

        added = 0
        out_jsonl = SELFPLAY_DIR / "gen9_ux305.jsonl"
        with open(out_jsonl, "ab") as dst:
            for bn in extracted:
                data = (local_dir / bn).read_bytes()
                dst.write(data)
                added += data.count(b"\n")
        print(f"[UX305] Merged {len(extracted)} chunks (+{added:,d} pos) into {out_jsonl.name}", flush=True)

        _ssh_ux305_ps(
            r"Get-Content C:\mahix_worker\pull_gen9.txt | ForEach-Object { "
            r"if ($_) { Remove-Item (Join-Path C:\mahix_worker\chunks $_) -Force -ErrorAction SilentlyContinue } }; "
            r"Remove-Item C:\mahix_worker\new_gen9_chunks.tar.gz, C:\mahix_worker\pull_gen9.txt -Force -ErrorAction SilentlyContinue"
        )


def _ensure_gdrive() -> str:
    exe = shutil.which("gdrive")
    if exe:
        return exe
    if GDRIVE_CMD.exists():
        subprocess.run([str(GDRIVE_CMD), "--version"], check=True, capture_output=True)
        exe = shutil.which("gdrive")
        if exe:
            return exe
    raise RuntimeError("gdrive CLI not found on PATH")


def drain_gdrive() -> None:
    if not GDRIVE_CHUNKS_ID:
        print("\n=== [3/3] Skipping Google Drive (configure gdrive_folders.gen9 in configs/local_infra.json) ===", flush=True)
        return
    print(f"\n=== [3/3] Draining Google Drive ({GDRIVE_CHUNKS_ID}) ===", flush=True)
    try:
        gdrive = _ensure_gdrive()
    except Exception as e:
        print(f"[GDrive] Error: {e}", flush=True)
        return

    r_ls = subprocess.run(
        [gdrive, "readonly", "ls", GDRIVE_CHUNKS_ID, "--max", "1000"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if r_ls.returncode != 0:
        print(f"[GDrive] ls failed: {r_ls.stderr.strip()}", flush=True)
        return

    items: list[tuple[str, str]] = []
    for line in r_ls.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[1].startswith("gen9_remote_") and parts[1].endswith(".jsonl"):
            items.append((parts[0], parts[1]))
    items.sort(key=lambda x: x[1])

    local_dir = SELFPLAY_DIR / "remote_chunks"
    local_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = SELFPLAY_DIR / "gen9_remote.jsonl"

    downloaded = 0
    added = 0
    for fid, fname in items:
        dst_chunk = local_dir / fname
        if dst_chunk.exists() and dst_chunk.stat().st_size > 0:
            subprocess.run([gdrive, "mutate", "trash", fid], capture_output=True)
            continue
        r_dl = subprocess.run(
            [gdrive, "readonly", "download", fid, "--out", str(dst_chunk)],
            capture_output=True,
            text=True,
        )
        if r_dl.returncode != 0 or not dst_chunk.exists() or dst_chunk.stat().st_size == 0:
            print(f"[GDrive] Failed to download {fname} ({fid}): {r_dl.stderr.strip()}", flush=True)
            continue

        valid_lines: list[bytes] = []
        for raw_ln in dst_chunk.read_bytes().splitlines(keepends=True):
            try:
                obj = json.loads(raw_ln.decode("utf-8"))
                if {"fen", "cp", "wdl"}.issubset(obj.keys()):
                    valid_lines.append(raw_ln if raw_ln.endswith(b"\n") else raw_ln + b"\n")
            except Exception:
                pass
        if not valid_lines:
            print(f"[GDrive] Warning: {fname} had 0 valid JSONL lines; skipping trash.", flush=True)
            continue

        with open(out_jsonl, "ab") as dst:
            dst.writelines(valid_lines)
        downloaded += 1
        added += len(valid_lines)
        subprocess.run([gdrive, "mutate", "trash", fid], capture_output=True)

    print(f"[GDrive] Downloaded & merged {downloaded} new chunks (+{added:,d} pos) into {out_jsonl.name}", flush=True)


def main() -> None:
    drain_vps1()
    drain_ux305()
    drain_gdrive()

    print("\n=== Gen-9 Corpus Totals ===", flush=True)
    total = 0
    for p_str in sorted(glob.glob(str(SELFPLAY_DIR / "gen9*.jsonl"))):
        p = Path(p_str)
        n = count_lines(p)
        total += n
        print(f"  {p.name:32s} | {p.stat().st_size / 1e6:7.2f} MB | {n:10,d} pos", flush=True)
    print(f"TOTAL GEN-9 ON DISK: {total:,d} positions", flush=True)


if __name__ == "__main__":
    main()
