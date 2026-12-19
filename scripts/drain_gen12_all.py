#!/usr/bin/env python3
# Copyright (C) 2026 Amirhossein Haddadi
# SPDX-License-Identifier: GPL-3.0-only
"""
drain_gen12_all.py — Unified drain for all Gen-12 self-play workers:
  1. Primary VPS -> data/selfplay/gen12_vps.jsonl
  2. Secondary LAN worker (UX305) -> data/selfplay/gen12_ux305.jsonl
  3. LAN worker (Surface Pro 4) -> data/selfplay/gen12_sp4.jsonl
  4. Google Drive gen12 chunks folder ->
       gen12_sp11_*    -> data/selfplay/gen12_sp11.jsonl
       gen12_amireda_* -> data/selfplay/gen12_amireda.jsonl
       gen12_remote_*  -> data/selfplay/gen12_remote.jsonl
       gen12_remote2_* -> data/selfplay/gen12_remote2.jsonl
       gen12_remote3_* -> data/selfplay/gen12_remote3.jsonl
       gen12_offline_* -> data/selfplay/gen12_offline.jsonl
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
GEN12_TARGET = 200_000_000

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from infra_config import (  # noqa: E402
    get_gdrive_folder_id,
    get_primary_vps,
    get_surface_pro4_config,
    get_ux305_config,
)

VPS1_HOST = get_primary_vps()
UX305_USER, UX305_HOST = get_ux305_config()
SP4_USER, SP4_HOST = get_surface_pro4_config()
GDRIVE_CHUNKS_ID = get_gdrive_folder_id("gen12")
GDRIVE_CMD = Path.home() / ".gemini" / "config" / "plugins" / "gdrive" / "skills" / "gdrive" / "scripts" / "gdrive.cmd"

DRIVE_PREFIX_ROUTES = (
    ("gen12_sp11_", "gen12_sp11_chunks", "gen12_sp11.jsonl"),
    ("gen12_surfacepro11_", "gen12_sp11_chunks", "gen12_sp11.jsonl"),
    ("gen12_amireda_", "gen12_amireda_chunks", "gen12_amireda.jsonl"),
    ("gen12_remote3_", "gen12_remote3_chunks", "gen12_remote3.jsonl"),
    ("gen12_remote2_", "gen12_remote2_chunks", "gen12_remote2.jsonl"),
    ("gen12_remote_", "gen12_remote_chunks", "gen12_remote.jsonl"),
    ("gen12_offline_", "gen12_offline_chunks", "gen12_offline.jsonl"),
    ("gen10_remote2_run_", "gen12_offline_chunks", "gen12_offline.jsonl"),
)

CONTENT_DEDUP_PREFIXES = ("gen12_remote_", "gen12_remote2_", "gen12_remote3_", "gen12_offline_", "gen10_remote2_run_")


def count_lines(path: Path) -> int:
    if not path.exists():
        return 0
    with open(path, "rb") as f:
        return sum(buf.count(b"\n") for buf in iter(lambda: f.read(1 << 20), b""))


def drain_vps1() -> None:
    if not VPS1_HOST:
        print("\n=== [1/4] Skipping VPS 1 (configure vps_primary in configs/local_infra.json) ===", flush=True)
        return
    print(f"\n=== [1/4] Draining VPS 1 ({VPS1_HOST}) ===", flush=True)
    res = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "deploy_and_sync_vps.py"),
            "--host",
            VPS1_HOST,
            "--drain-all",
            "--out",
            str(SELFPLAY_DIR / "gen12_vps.jsonl"),
        ],
        cwd=str(PROJECT_ROOT),
        check=False,
    )
    if res.returncode != 0:
        print(f"[VPS 1] Warning: drain exited with code {res.returncode}", flush=True)


def _ssh_win_ps(user: str, host: str, ps_code: str) -> subprocess.CompletedProcess[str]:
    enc = base64.b64encode(ps_code.encode("utf-16le")).decode("ascii")
    return subprocess.run(
        [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=4",
            "-l",
            user,
            host,
            f"powershell -NoProfile -EncodedCommand {enc}",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
    )


def _drain_lan_windows_worker(
    step_header: str,
    label: str,
    user: str,
    host: str,
    prefix: str,
    cache_sub: str,
    out_name: str,
) -> None:
    """Pull completed JSONL chunks from a LAN Windows worker over SSH + tar/scp."""
    if not user or not host:
        print(f"\n=== [{step_header}] Skipping {label} (not configured in configs/local_infra.json) ===", flush=True)
        return
    print(f"\n=== [{step_header}] Draining {label} ({host}) ===", flush=True)
    local_dir = SELFPLAY_DIR / cache_sub
    local_dir.mkdir(parents=True, exist_ok=True)
    existing = {p.name for p in local_dir.glob(f"{prefix}*.jsonl")}

    try:
        r1 = _ssh_win_ps(
            user,
            host,
            rf"Get-ChildItem C:\mahix_worker\chunks -Filter '{prefix}*.jsonl' -ErrorAction SilentlyContinue | "
            r"Where-Object { $_.Length -gt 0 } | Sort-Object Name | ForEach-Object { $_.Name }",
        )
    except Exception as e:
        print(f"[{label}] Unreachable ({e}); skipping.", flush=True)
        return
    if r1.returncode != 0:
        err = r1.stderr.strip() or f"exit {r1.returncode}"
        print(f"[{label}] Unreachable ({err}); skipping.", flush=True)
        return

    remote_files = [
        ln.strip() for ln in r1.stdout.splitlines() if ln.strip().startswith(prefix) and ln.strip().endswith(".jsonl")
    ]
    new_files = sorted(f for f in remote_files if f not in existing)
    print(f"[{label}] Remote completed: {len(remote_files)} | New to pull: {len(new_files)}", flush=True)
    if not new_files:
        return

    with tempfile.TemporaryDirectory() as tmpdir:
        pull_txt = Path(tmpdir) / "pull_gen12.txt"
        pull_txt.write_text("\n".join(new_files) + "\n", encoding="utf-8", newline="\n")
        r_up = subprocess.run(
            ["scp", "-o", "BatchMode=yes", "-o", "ConnectTimeout=4", str(pull_txt), f"{user}@{host}:C:/mahix_worker/pull_gen12.txt"],
            capture_output=True,
            text=True,
        )
        if r_up.returncode != 0:
            print(f"[{label}] scp upload list failed: {r_up.stderr.strip()}", flush=True)
            return

        r_tar = _ssh_win_ps(
            user,
            host,
            r"Remove-Item 'C:\mahix_worker\new_gen12_chunks.tar.gz' -ErrorAction SilentlyContinue; "
            r"tar -czf C:\mahix_worker\new_gen12_chunks.tar.gz -C C:\mahix_worker\chunks -T C:\mahix_worker\pull_gen12.txt; "
            r"if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }",
        )
        if r_tar.returncode != 0:
            print(f"[{label}] remote tar failed: {r_tar.stderr.strip()}", flush=True)
            return

        local_tar = Path(tmpdir) / "new_gen12_chunks.tar.gz"
        r_dl = subprocess.run(
            ["scp", "-o", "BatchMode=yes", "-o", "ConnectTimeout=4", f"{user}@{host}:C:/mahix_worker/new_gen12_chunks.tar.gz", str(local_tar)],
            capture_output=True,
            text=True,
        )
        if r_dl.returncode != 0:
            print(f"[{label}] scp download failed: {r_dl.stderr.strip()}", flush=True)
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
        out_jsonl = SELFPLAY_DIR / out_name
        with open(out_jsonl, "ab") as dst:
            for bn in extracted:
                data = (local_dir / bn).read_bytes()
                dst.write(data if data.endswith(b"\n") else data + b"\n")
                added += data.count(b"\n")
        print(f"[{label}] Merged {len(extracted)} chunks (+{added:,d} pos) into {out_jsonl.name}", flush=True)

        _ssh_win_ps(
            user,
            host,
            r"Get-Content C:\mahix_worker\pull_gen12.txt | ForEach-Object { "
            r"if ($_) { Remove-Item (Join-Path C:\mahix_worker\chunks $_) -Force -ErrorAction SilentlyContinue } }; "
            r"Remove-Item C:\mahix_worker\new_gen12_chunks.tar.gz, C:\mahix_worker\pull_gen12.txt -Force -ErrorAction SilentlyContinue",
        )


def drain_ux305() -> None:
    _drain_lan_windows_worker("2/4", "UX305", UX305_USER, UX305_HOST, "gen12_ux305_", "gen12_ux305_chunks", "gen12_ux305.jsonl")


def drain_surface_pro4() -> None:
    _drain_lan_windows_worker("3/4", "Surface Pro 4", SP4_USER, SP4_HOST, "gen12_sp4_", "gen12_sp4_chunks", "gen12_sp4.jsonl")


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


def _is_content_dedup(fname: str) -> bool:
    return fname.startswith(CONTENT_DEDUP_PREFIXES)


def _extract_chunk_sig(raw_line: bytes) -> tuple[str, str, str] | None:
    try:
        obj = json.loads(raw_line.decode("utf-8"))
    except Exception:
        return None
    fen = obj.get("fen")
    if not isinstance(fen, str) or not fen:
        return None
    game = str(obj.get("game") or "")
    prefix = game.split("-", 1)[0] if "-" in game else ""
    run_ms = prefix if prefix.isdigit() else ""
    return run_ms, game, fen


def _load_content_dedup_sigs(cache_dir: Path) -> set[tuple[str, str, str]]:
    sigs: set[tuple[str, str, str]] = set()
    if not cache_dir.exists():
        return sigs
    for p in cache_dir.glob("*.jsonl"):
        try:
            with open(p, "rb") as f:
                for raw_ln in f:
                    if raw_ln.strip():
                        sig = _extract_chunk_sig(raw_ln)
                        if sig is not None:
                            sigs.add(sig)
                        break
        except Exception:
            pass
    return sigs


def drain_gdrive() -> None:
    if not GDRIVE_CHUNKS_ID:
        print("\n=== [4/4] Skipping Google Drive (configure gdrive_folders.gen12 in configs/local_infra.json) ===", flush=True)
        return
    print(f"\n=== [4/4] Draining Google Drive ({GDRIVE_CHUNKS_ID}) ===", flush=True)
    try:
        gdrive = _ensure_gdrive()
    except Exception as e:
        print(f"[GDrive] Error: {e}", flush=True)
        return

    r_ls = None
    for attempt in range(3):
        r_ls = subprocess.run(
            [gdrive, "readonly", "ls", GDRIVE_CHUNKS_ID, "--max", "0", "--json"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if r_ls.returncode == 0:
            break
        err = r_ls.stderr.strip()
        if attempt < 2 and _is_retryable_drive_err(err):
            time.sleep(8.0 * (attempt + 1))
            continue
        print(f"[GDrive] ls failed: {err}", flush=True)
        return
    assert r_ls is not None and r_ls.returncode == 0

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
    print(f"[GDrive] Found {len(routed_items)} Gen-12 chunks in Drive folder.", flush=True)

    already_cached: list[tuple[str, str, Path, Path]] = []
    to_download: list[tuple[str, str, Path, Path]] = []
    extra_fids_by_chunk: dict[Path, list[str]] = {}
    seen_targets: set[Path] = set()
    seen_content_sigs: dict[Path, set[tuple[str, str, str]]] = {}
    for item in routed_items:
        fid, fname, dst_chunk, _ = item
        if _is_content_dedup(fname):
            if dst_chunk.parent not in seen_content_sigs:
                seen_content_sigs[dst_chunk.parent] = _load_content_dedup_sigs(dst_chunk.parent)
            to_download.append(item)
            continue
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
        tmp_part = dst_chunk.with_name(f"{fname}.{fid}.part")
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
    skipped_content_dups = 0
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

                final_chunk = dst_chunk
                if _is_content_dedup(fname):
                    sig = _extract_chunk_sig(valid_lines[0])
                    sigs = seen_content_sigs[dst_chunk.parent]
                    if sig is not None and sig in sigs:
                        tmp_part.unlink(missing_ok=True)
                        _trash_drive_file(gdrive, fid, fname)
                        skipped_content_dups += 1
                        continue
                    run_tag = sig[0] if (sig and sig[0]) else fid[:12]
                    final_chunk = dst_chunk.parent / f"r{run_tag}_{fname}"
                    if final_chunk.exists():
                        final_chunk = dst_chunk.parent / f"r{run_tag}_{fid[:8]}_{fname}"
                    if sig is not None:
                        sigs.add(sig)

                with open(out_jsonl, "ab") as dst:
                    dst.writelines(valid_lines)
                tmp_part.replace(final_chunk)
                st = stats.setdefault(out_jsonl.name, [0, 0])
                st[0] += 1
                st[1] += len(valid_lines)

                _trash_drive_file(gdrive, fid, fname)
                for dup_fid in extra_fids_by_chunk.get(dst_chunk, ()):
                    _trash_drive_file(gdrive, dup_fid, fname)

    if skipped_content_dups:
        print(f"[GDrive] Skipped {skipped_content_dups} content-duplicate chunk(s) (trashed from Drive).", flush=True)
    for target_name, (cnt, pos) in sorted(stats.items()):
        print(f"[GDrive] Merged {cnt} new chunks (+{pos:,d} pos) into {target_name}", flush=True)
    if not stats:
        print("[GDrive] No new chunks merged.", flush=True)


def main() -> None:
    drain_vps1()
    drain_ux305()
    drain_surface_pro4()
    drain_gdrive()

    print("\n=== Gen-12 Corpus Totals ===", flush=True)
    gen12_paths = sorted(Path(p) for p in glob.glob(str(SELFPLAY_DIR / "gen12*.jsonl")))
    gen12_total = 0
    for p in gen12_paths:
        n = count_lines(p)
        gen12_total += n
        print(f"  {p.name:32s} | {p.stat().st_size / 1e6:7.2f} MB | {n:10,d} pos", flush=True)
    pct = 100.0 * gen12_total / GEN12_TARGET
    print(f"TOTAL GEN-12 ON DISK: {gen12_total:,d} / {GEN12_TARGET:,d} positions ({pct:.2f}%)", flush=True)

    gen11_total = 0
    for p_str in sorted(glob.glob(str(SELFPLAY_DIR / "gen11*.jsonl"))):
        gen11_total += count_lines(Path(p_str))
    xbox_p = SELFPLAY_DIR / "gen10_xbox.jsonl"
    if xbox_p.exists():
        gen11_total += count_lines(xbox_p)
    print(f"TOTAL GEN-11 ON DISK: {gen11_total:,d} positions", flush=True)
    print(f"COMBINED GEN-12+11  : {gen12_total + gen11_total:,d} positions", flush=True)


if __name__ == "__main__":
    main()
