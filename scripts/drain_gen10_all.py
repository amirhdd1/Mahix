#!/usr/bin/env python3
# Copyright (C) 2026 Amirhossein Haddadi
# SPDX-License-Identifier: GPL-3.0-only
"""
drain_gen10_all.py — Unified daily drain for all Gen-10 self-play workers:
  1. Primary VPS -> data/selfplay/gen10_vps.jsonl
  2. Secondary LAN worker (UX305) -> data/selfplay/gen10_ux305.jsonl
  3. Google Drive folder ->
       gen10_remote_*  -> data/selfplay/gen10_remote.jsonl
       gen10_amireda_* -> data/selfplay/gen10_amireda.jsonl
       gen10_remote2_* -> data/selfplay/gen10_remote2.jsonl
"""
from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import glob
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SELFPLAY_DIR = PROJECT_ROOT / "data" / "selfplay"

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from infra_config import get_gdrive_folder_id, get_primary_vps, get_ux305_config  # noqa: E402

VPS1_HOST = get_primary_vps()
UX305_USER, UX305_HOST = get_ux305_config()
GDRIVE_CHUNKS_ID = get_gdrive_folder_id("gen10")
GDRIVE_CMD = Path.home() / ".gemini" / "config" / "plugins" / "gdrive" / "skills" / "gdrive" / "scripts" / "gdrive.cmd"

DRIVE_PREFIX_ROUTES = (
    ("gen10_amireda_", "gen10_amireda_chunks", "gen10_amireda.jsonl"),
    ("gen10_remote2_", "gen10_remote2_chunks", "gen10_remote2.jsonl"),
    ("gen10_remote_", "gen10_remote_chunks", "gen10_remote.jsonl"),
)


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
            str(SELFPLAY_DIR / "gen10_vps.jsonl"),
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
            "ConnectTimeout=4",
            "-l",
            UX305_USER,
            UX305_HOST,
            f"powershell -NoProfile -EncodedCommand {enc}",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
    )


def drain_ux305() -> None:
    if not UX305_USER or not UX305_HOST:
        print("\n=== [2/3] Skipping UX305 (configure ux305_user/ux305_host in configs/local_infra.json) ===", flush=True)
        return
    print(f"\n=== [2/3] Draining UX305 ({UX305_HOST}) ===", flush=True)
    local_dir = SELFPLAY_DIR / "gen10_ux305_chunks"
    local_dir.mkdir(parents=True, exist_ok=True)
    existing = {p.name for p in local_dir.glob("gen10_ux305_*.jsonl")}

    try:
        r1 = _ssh_ux305_ps(
            r"Get-ChildItem C:\mahix_worker\chunks -Filter 'gen10_ux305_*.jsonl' -ErrorAction SilentlyContinue | "
            r"Where-Object { $_.Length -gt 0 } | Sort-Object Name | ForEach-Object { $_.Name }"
        )
    except Exception as e:
        print(f"[UX305] Unreachable ({e}); skipping.", flush=True)
        return
    if r1.returncode != 0:
        err = r1.stderr.strip() or f"exit {r1.returncode}"
        print(f"[UX305] Unreachable ({err}); skipping.", flush=True)
        return

    remote_files = [
        ln.strip() for ln in r1.stdout.splitlines() if ln.strip().startswith("gen10_ux305_") and ln.strip().endswith(".jsonl")
    ]
    new_files = sorted(f for f in remote_files if f not in existing)
    print(f"[UX305] Remote completed: {len(remote_files)} | New to pull: {len(new_files)}", flush=True)
    if not new_files:
        return

    with tempfile.TemporaryDirectory() as tmpdir:
        pull_txt = Path(tmpdir) / "pull_gen10.txt"
        pull_txt.write_text("\n".join(new_files) + "\n", encoding="utf-8", newline="\n")
        r_up = subprocess.run(
            ["scp", "-o", "BatchMode=yes", "-o", "ConnectTimeout=4", str(pull_txt), f"{UX305_USER}@{UX305_HOST}:C:/mahix_worker/pull_gen10.txt"],
            capture_output=True,
            text=True,
        )
        if r_up.returncode != 0:
            print(f"[UX305] scp upload list failed: {r_up.stderr.strip()}", flush=True)
            return

        r_tar = _ssh_ux305_ps(
            r"Remove-Item 'C:\mahix_worker\new_gen10_chunks.tar.gz' -ErrorAction SilentlyContinue; "
            r"tar -czf C:\mahix_worker\new_gen10_chunks.tar.gz -C C:\mahix_worker\chunks -T C:\mahix_worker\pull_gen10.txt; "
            r"if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }"
        )
        if r_tar.returncode != 0:
            print(f"[UX305] remote tar failed: {r_tar.stderr.strip()}", flush=True)
            return

        local_tar = Path(tmpdir) / "new_gen10_chunks.tar.gz"
        r_dl = subprocess.run(
            ["scp", "-o", "BatchMode=yes", "-o", "ConnectTimeout=4", f"{UX305_USER}@{UX305_HOST}:C:/mahix_worker/new_gen10_chunks.tar.gz", str(local_tar)],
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
        out_jsonl = SELFPLAY_DIR / "gen10_ux305.jsonl"
        with open(out_jsonl, "ab") as dst:
            for bn in extracted:
                data = (local_dir / bn).read_bytes()
                dst.write(data if data.endswith(b"\n") else data + b"\n")
                added += data.count(b"\n")
        print(f"[UX305] Merged {len(extracted)} chunks (+{added:,d} pos) into {out_jsonl.name}", flush=True)

        _ssh_ux305_ps(
            r"Get-Content C:\mahix_worker\pull_gen10.txt | ForEach-Object { "
            r"if ($_) { Remove-Item (Join-Path C:\mahix_worker\chunks $_) -Force -ErrorAction SilentlyContinue } }; "
            r"Remove-Item C:\mahix_worker\new_gen10_chunks.tar.gz, C:\mahix_worker\pull_gen10.txt -Force -ErrorAction SilentlyContinue"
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


def _route_drive_filename(fname: str) -> tuple[str, str] | None:
    for prefix, cache_sub, target_name in DRIVE_PREFIX_ROUTES:
        if fname.startswith(prefix) and fname.endswith(".jsonl"):
            return cache_sub, target_name
    return None


def _is_retryable_drive_err(err: str) -> bool:
    return any(
        tok in err
        for tok in (
            "rateLimitExceeded",
            "403",
            "500",
            "502",
            "503",
            "504",
            "EOF",
            "reset by peer",
            "timed out",
        )
    )


def _trash_drive_file(gdrive: str, fid: str, fname: str) -> bool:
    for attempt in range(3):
        r_tr = subprocess.run([gdrive, "mutate", "trash", fid], capture_output=True, text=True)
        if r_tr.returncode == 0:
            time.sleep(0.15)
            return True
        err = r_tr.stderr.strip()
        if attempt < 2 and _is_retryable_drive_err(err):
            time.sleep(8.0 * (attempt + 1))
            continue
        print(f"[GDrive] Warning: failed to trash {fname} (id={fid}): {err}", flush=True)
        return False
    return False


def drain_gdrive() -> None:
    if not GDRIVE_CHUNKS_ID:
        print("\n=== [3/3] Skipping Google Drive (configure gdrive_folders.gen10 in configs/local_infra.json) ===", flush=True)
        return
    print(f"\n=== [3/3] Draining Google Drive ({GDRIVE_CHUNKS_ID}) ===", flush=True)
    try:
        gdrive = _ensure_gdrive()
    except Exception as e:
        print(f"[GDrive] Error: {e}", flush=True)
        return

    r_ls = subprocess.run(
        [gdrive, "readonly", "ls", GDRIVE_CHUNKS_ID, "--max", "0", "--json"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if r_ls.returncode != 0:
        print(f"[GDrive] ls failed: {r_ls.stderr.strip()}", flush=True)
        return

    raw_items = json.loads(r_ls.stdout)
    routed_items: list[tuple[str, str, Path, Path]] = []
    for it in raw_items:
        fname = it.get("name", "")
        fid = it.get("id", "")
        route = _route_drive_filename(fname)
        if not fid or route is None:
            continue
        cache_dir = SELFPLAY_DIR / route[0]
        out_jsonl = SELFPLAY_DIR / route[1]
        cache_dir.mkdir(parents=True, exist_ok=True)
        routed_items.append((fid, fname, cache_dir / fname, out_jsonl))

    routed_items.sort(key=lambda x: x[1])
    print(f"[GDrive] Found {len(routed_items)} Gen-10 chunks in Drive folder.", flush=True)

    already_cached: list[tuple[str, str, Path, Path]] = []
    to_download: list[tuple[str, str, Path, Path]] = []
    extra_fids_by_chunk: dict[Path, list[str]] = {}
    seen_targets: set[Path] = set()
    for item in routed_items:
        fid, _, dst_chunk, _ = item
        if dst_chunk.exists() and dst_chunk.stat().st_size > 0:
            already_cached.append(item)
        elif dst_chunk not in seen_targets:
            seen_targets.add(dst_chunk)
            to_download.append(item)
        else:
            extra_fids_by_chunk.setdefault(dst_chunk, []).append(fid)

    extra_dup_count = sum(len(v) for v in extra_fids_by_chunk.values())
    if extra_dup_count:
        print(
            f"[GDrive] Deduplicated {extra_dup_count} duplicate Drive filename(s); "
            f"queued {len(to_download)} unique download(s).",
            flush=True,
        )

    trashed_cached = 0
    for fid, fname, _, _ in already_cached:
        if _trash_drive_file(gdrive, fid, fname):
            trashed_cached += 1
    if already_cached:
        print(f"[GDrive] Cleaned up {trashed_cached}/{len(already_cached)} already-cached Drive chunks.", flush=True)

    def _download_one(item: tuple[str, str, Path, Path]):
        fid, fname, dst_chunk, out_jsonl = item
        tmp_part = dst_chunk.with_name(dst_chunk.name + ".part")
        last_err = ""
        for attempt in range(3):
            tmp_part.unlink(missing_ok=True)
            r_dl = subprocess.run(
                [gdrive, "readonly", "download", fid, "--out", str(tmp_part)],
                capture_output=True,
                text=True,
            )
            ok = r_dl.returncode == 0 and tmp_part.exists() and tmp_part.stat().st_size > 0
            if ok:
                time.sleep(0.15)
                return fid, fname, tmp_part, dst_chunk, out_jsonl, True, ""
            tmp_part.unlink(missing_ok=True)
            last_err = r_dl.stderr.strip()
            if attempt < 2 and _is_retryable_drive_err(last_err):
                time.sleep(8.0 * (attempt + 1))
                continue
            break
        return fid, fname, tmp_part, dst_chunk, out_jsonl, False, last_err

    stats: dict[str, list[int]] = {}
    if to_download:
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(_download_one, item) for item in to_download]
            for fut in as_completed(futures):
                fid, fname, tmp_part, dst_chunk, out_jsonl, ok, err = fut.result()
                if not ok:
                    print(f"[GDrive] Failed to download {fname} ({fid}): {err}", flush=True)
                    continue

                valid_lines: list[bytes] = []
                for raw_ln in tmp_part.read_bytes().splitlines(keepends=True):
                    try:
                        obj = json.loads(raw_ln.decode("utf-8"))
                        if {"fen", "cp", "wdl"}.issubset(obj.keys()):
                            valid_lines.append(raw_ln if raw_ln.endswith(b"\n") else raw_ln + b"\n")
                    except Exception:
                        pass
                if not valid_lines:
                    print(f"[GDrive] Warning: {fname} had 0 valid JSONL lines; removing corrupt local copy and skipping trash.", flush=True)
                    tmp_part.unlink(missing_ok=True)
                    continue

                with open(out_jsonl, "ab") as dst:
                    dst.writelines(valid_lines)
                tmp_part.replace(dst_chunk)
                st = stats.setdefault(out_jsonl.name, [0, 0])
                st[0] += 1
                st[1] += len(valid_lines)

                _trash_drive_file(gdrive, fid, fname)
                for dup_fid in extra_fids_by_chunk.get(dst_chunk, ()):
                    _trash_drive_file(gdrive, dup_fid, fname)

    for target_name, (cnt, pos) in sorted(stats.items()):
        print(f"[GDrive] Merged {cnt} new chunks (+{pos:,d} pos) into {target_name}", flush=True)
    if not stats:
        print("[GDrive] No new chunks merged.", flush=True)


def main() -> None:
    drain_vps1()
    drain_ux305()
    drain_gdrive()

    print("\n=== Gen-10 Corpus Totals ===", flush=True)
    gen10_total = 0
    for p_str in sorted(glob.glob(str(SELFPLAY_DIR / "gen10*.jsonl"))):
        p = Path(p_str)
        n = count_lines(p)
        gen10_total += n
        print(f"  {p.name:32s} | {p.stat().st_size / 1e6:7.2f} MB | {n:10,d} pos", flush=True)
    print(f"TOTAL GEN-10 ON DISK: {gen10_total:,d} positions", flush=True)

    gen9_total = 0
    for p_str in sorted(glob.glob(str(SELFPLAY_DIR / "gen9*.jsonl"))):
        gen9_total += count_lines(Path(p_str))
    print(f"TOTAL GEN-9 ON DISK : {gen9_total:,d} positions", flush=True)
    print(f"COMBINED GEN-10+9   : {gen10_total + gen9_total:,d} positions", flush=True)


if __name__ == "__main__":
    main()
