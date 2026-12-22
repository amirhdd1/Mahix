#!/usr/bin/env python3
# Copyright (C) 2026 Amirhossein Haddadi
# SPDX-License-Identifier: GPL-3.0-only
"""
drain_gen12_all.py — Google-Drive-only drain for Gen-12 self-play chunks:
  Google Drive gen12 chunks folder ->
       gen12_sp11_*    -> data/selfplay/gen12_sp11.jsonl
       gen12_amireda_* -> data/selfplay/gen12_amireda.jsonl
       gen12_remote_*  -> data/selfplay/gen12_remote.jsonl
       gen12_remote2_* -> data/selfplay/gen12_remote2.jsonl
       gen12_remote3_* -> data/selfplay/gen12_remote3.jsonl
       gen12_offline_* -> data/selfplay/gen12_offline.jsonl

VPS, UX305, and Surface Pro 4 workers have been retired from the active pipeline.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import glob
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SELFPLAY_DIR = PROJECT_ROOT / "data" / "selfplay"
GEN12_TARGET = 200_000_000
DRIVE_RETRY_BACKOFFS = (10.0, 20.0, 30.0, 45.0)

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from infra_config import get_gdrive_folder_id  # noqa: E402

GDRIVE_CHUNKS_ID = get_gdrive_folder_id("gen12")
_GDRIVE_SCRIPT_DIR = Path.home() / ".gemini" / "config" / "plugins" / "gdrive" / "skills" / "gdrive" / "scripts"
GDRIVE_CMD = _GDRIVE_SCRIPT_DIR / ("gdrive.cmd" if os.name == "nt" else "gdrive")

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


def _ensure_gdrive() -> str:
    exe = shutil.which("gdrive")
    if exe:
        return exe
    for candidate in (_GDRIVE_SCRIPT_DIR / "gdrive.cmd", _GDRIVE_SCRIPT_DIR / "gdrive"):
        if candidate.exists():
            subprocess.run([str(candidate), "--version"], check=True, capture_output=True)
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
    err_low = err.lower()
    return any(
        tok in err_low
        for tok in (
            "ratelimitexceeded",
            "rate_limit_exceeded",
            "403",
            "500",
            "502",
            "503",
            "504",
            "eof",
            "reset by peer",
            "timed out",
        )
    )


def _trash_drive_file(gdrive: str, fid: str, fname: str) -> bool:
    max_attempts = len(DRIVE_RETRY_BACKOFFS) + 1
    for attempt in range(max_attempts):
        r_tr = subprocess.run([gdrive, "mutate", "trash", fid], capture_output=True, text=True)
        if r_tr.returncode == 0:
            time.sleep(0.15)
            return True
        err = r_tr.stderr.strip()
        if attempt < len(DRIVE_RETRY_BACKOFFS) and _is_retryable_drive_err(err):
            time.sleep(DRIVE_RETRY_BACKOFFS[attempt])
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
        print("\n=== [1/1] Skipping Google Drive (configure gdrive_folders.gen12 in configs/local_infra.json) ===", flush=True)
        return
    print(f"\n=== [1/1] Draining Google Drive ({GDRIVE_CHUNKS_ID}) ===", flush=True)
    try:
        gdrive = _ensure_gdrive()
    except Exception as e:
        print(f"[GDrive] Error: {e}", flush=True)
        return

    r_ls = None
    max_attempts = len(DRIVE_RETRY_BACKOFFS) + 1
    for attempt in range(max_attempts):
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
        if attempt < len(DRIVE_RETRY_BACKOFFS) and _is_retryable_drive_err(err):
            time.sleep(DRIVE_RETRY_BACKOFFS[attempt])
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
        for attempt in range(len(DRIVE_RETRY_BACKOFFS) + 1):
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
            if attempt < len(DRIVE_RETRY_BACKOFFS) and _is_retryable_drive_err(last_err):
                time.sleep(DRIVE_RETRY_BACKOFFS[attempt])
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
