#!/usr/bin/env python3
# Copyright (C) 2026 Amirhossein Haddadi
# SPDX-License-Identifier: GPL-3.0-only
"""
drain_gen13_all.py — Pure Gen-13, Google-Drive-only drain script (PG2 hub).

Pulls completed `gen13_*.jsonl` chunks from Google Drive (via `gdrive` CLI or
optional `rclone`), validates every JSONL line, deduplicates by filename and
first-line content signature using a compact `.gen13_drain_state.json` index
(zero 2x disk duplication in `*_chunks/`), appends valid lines into per-worker
`gen13_<worker>.jsonl` archives, and trashes verified remote chunks.

Retired workers (VPS, UX305, Surface Pro 4) are intentionally excluded.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SELFPLAY_DIR = PROJECT_ROOT / "data" / "selfplay"
DEFAULT_GEN13_TARGET = 200_000_000
STATE_FILENAME = ".gen13_drain_state.json"
TMP_DIRNAME = ".gen13_tmp"
DRIVE_RETRY_BACKOFFS = (10.0, 20.0, 30.0, 45.0)

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from infra_config import get_gdrive_folder_id, get_rclone_remote  # noqa: E402

_GDRIVE_SCRIPT_DIR = Path.home() / ".gemini" / "config" / "plugins" / "gdrive" / "skills" / "gdrive" / "scripts"

EXPLICIT_PREFIX_ROUTES = (
    ("gen13_pg2_", "gen13_pg2.jsonl"),
    ("gen13_laptop_", "gen13_laptop.jsonl"),
    ("gen13_local_", "gen13_laptop.jsonl"),
    ("gen13_sp11_", "gen13_sp11.jsonl"),
    ("gen13_surfacepro11_", "gen13_sp11.jsonl"),
    ("gen13_amireda_", "gen13_amireda.jsonl"),
    ("gen13_remote3_", "gen13_remote3.jsonl"),
    ("gen13_remote2_", "gen13_remote2.jsonl"),
    ("gen13_remote_", "gen13_remote.jsonl"),
    ("gen13_offline_", "gen13_offline.jsonl"),
)

_DYNAMIC_WORKER_RE = re.compile(r"^gen13_([a-zA-Z0-9-]+)_.*\.jsonl$")


def route_drive_filename(fname: str) -> str | None:
    """Map a remote Gen-13 chunk filename to its local archive name, or None."""
    if not fname.startswith("gen13_") or not fname.endswith(".jsonl"):
        return None
    for prefix, target_name in EXPLICIT_PREFIX_ROUTES:
        if fname.startswith(prefix):
            return target_name
    m = _DYNAMIC_WORKER_RE.match(fname)
    if m:
        worker = m.group(1).lower()
        return f"gen13_{worker}.jsonl"
    return None


def count_lines(path: Path) -> int:
    if not path.exists():
        return 0
    with open(path, "rb") as f:
        return sum(buf.count(b"\n") for buf in iter(lambda: f.read(1 << 20), b""))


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


def validate_jsonl_bytes(raw_bytes: bytes) -> list[bytes]:
    valid_lines: list[bytes] = []
    for raw_ln in raw_bytes.splitlines(keepends=True):
        try:
            obj = json.loads(raw_ln.decode("utf-8"))
            if {"fen", "cp", "wdl"}.issubset(obj.keys()):
                valid_lines.append(raw_ln if raw_ln.endswith(b"\n") else raw_ln + b"\n")
        except Exception:
            pass
    return valid_lines


def load_drain_state(state_path: Path) -> dict[str, Any]:
    if not state_path.exists():
        return {"version": 1, "routes": {}}
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("routes"), dict):
            return data
    except Exception as exc:
        print(f"[Gen-13 Drain] Warning: failed to read {state_path.name} ({exc}); starting fresh state.", flush=True)
    return {"version": 1, "routes": {}}


def save_drain_state(state_path: Path, state: dict[str, Any]) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".gen13_state_", suffix=".tmp", dir=str(state_path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            json.dump(state, f, indent=2, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, state_path)
    finally:
        if os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


def _get_route_sets(state: dict[str, Any], target_name: str) -> tuple[set[str], set[tuple[str, str, str]]]:
    routes = state.setdefault("routes", {})
    entry = routes.setdefault(target_name, {"filenames": [], "content_sigs": []})
    fnames = set(str(x) for x in entry.get("filenames", []))
    sigs: set[tuple[str, str, str]] = set()
    for raw_sig in entry.get("content_sigs", []):
        if isinstance(raw_sig, (list, tuple)) and len(raw_sig) == 3:
            sigs.add((str(raw_sig[0]), str(raw_sig[1]), str(raw_sig[2])))
    return fnames, sigs


def _store_route_sets(
    state: dict[str, Any],
    target_name: str,
    fnames: set[str],
    sigs: set[tuple[str, str, str]],
) -> None:
    state.setdefault("routes", {})[target_name] = {
        "filenames": sorted(fnames),
        "content_sigs": sorted([list(s) for s in sigs]),
    }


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


def _select_backend(backend: str, gdrive_folder_id: str, rclone_remote: str) -> str:
    if backend == "rclone":
        if not rclone_remote:
            raise RuntimeError("rclone backend requested but no rclone remote is configured.")
        if not shutil.which("rclone"):
            raise RuntimeError("rclone CLI not found on PATH.")
        return "rclone"
    if backend == "gdrive":
        if not gdrive_folder_id:
            raise RuntimeError("gdrive backend requested but gdrive_folders.gen13 is not configured.")
        return "gdrive"
    # auto
    if rclone_remote and shutil.which("rclone"):
        return "rclone"
    if gdrive_folder_id:
        return "gdrive"
    return "none"


def _run_with_backoff(cmd: list[str], *, check_stdout: bool = False) -> subprocess.CompletedProcess[str]:
    last: subprocess.CompletedProcess[str] | None = None
    max_attempts = len(DRIVE_RETRY_BACKOFFS) + 1
    for attempt in range(max_attempts):
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        last = res
        if res.returncode == 0 and (not check_stdout or res.stdout is not None):
            return res
        err = (res.stderr or "").strip()
        if attempt < len(DRIVE_RETRY_BACKOFFS) and _is_retryable_drive_err(err):
            delay = DRIVE_RETRY_BACKOFFS[attempt]
            print(f"[Gen-13 Drain] Retryable remote error (attempt {attempt + 1}/{max_attempts}): {err}; sleeping {delay:.0f}s...", flush=True)
            time.sleep(delay)
            continue
        return res
    assert last is not None
    return last


def _list_remote_items(backend: str, cli: str, target: str) -> list[dict[str, str]]:
    if backend == "rclone":
        res = _run_with_backoff([cli, "lsjson", "--files-only", target], check_stdout=True)
        if res.returncode != 0:
            raise RuntimeError(f"rclone lsjson failed: {res.stderr.strip()}")
        raw = json.loads(res.stdout or "[]")
        return [{"id": str(it.get("Path") or it.get("Name") or ""), "name": str(it.get("Name") or "")} for it in raw]
    res = _run_with_backoff([cli, "readonly", "ls", target, "--max", "0", "--json"], check_stdout=True)
    if res.returncode != 0:
        raise RuntimeError(f"gdrive ls failed: {res.stderr.strip()}")
    raw = json.loads(res.stdout or "[]")
    return [{"id": str(it.get("id") or ""), "name": str(it.get("name") or "")} for it in raw]


def _download_remote_item(backend: str, cli: str, target: str, fid: str, dst_part: Path) -> tuple[bool, str]:
    max_attempts = len(DRIVE_RETRY_BACKOFFS) + 1
    last_err = ""
    for attempt in range(max_attempts):
        dst_part.unlink(missing_ok=True)
        if backend == "rclone":
            remote_obj = f"{target.rstrip('/')}/{fid}"
            cmd = [cli, "copyto", remote_obj, str(dst_part)]
        else:
            cmd = [cli, "readonly", "download", fid, "--out", str(dst_part)]
        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if res.returncode == 0 and dst_part.exists() and dst_part.stat().st_size > 0:
            time.sleep(0.15)
            return True, ""
        dst_part.unlink(missing_ok=True)
        last_err = (res.stderr or "").strip()
        if attempt < len(DRIVE_RETRY_BACKOFFS) and _is_retryable_drive_err(last_err):
            time.sleep(DRIVE_RETRY_BACKOFFS[attempt])
            continue
        break
    return False, last_err


def _delete_remote_item(backend: str, cli: str, target: str, fid: str, fname: str) -> bool:
    if backend == "rclone":
        remote_obj = f"{target.rstrip('/')}/{fid}"
        cmd = [cli, "deletefile", remote_obj]
    else:
        cmd = [cli, "mutate", "trash", fid]
    res = _run_with_backoff(cmd)
    if res.returncode == 0:
        time.sleep(0.15)
        return True
    print(f"[Gen-13 Drain] Warning: failed to remove remote {fname} (id={fid}): {res.stderr.strip()}", flush=True)
    return False


def drain_remote(
    *,
    selfplay_dir: Path,
    gdrive_folder_id: str,
    rclone_remote: str,
    backend: str = "auto",
    max_workers: int = 2,
    # Testable hooks (default to real CLI implementations)
    list_fn=None,
    download_fn=None,
    delete_fn=None,
) -> dict[str, tuple[int, int]]:
    """Drain all new Gen-13 chunks from Drive/rclone into `selfplay_dir`.

    Returns `{target_jsonl_name: (chunks_merged, positions_added)}`.
    """
    if list_fn is None or download_fn is None or delete_fn is None:
        chosen = _select_backend(backend, gdrive_folder_id, rclone_remote)
        if chosen == "none":
            print(
                "\n=== Gen-13 Remote Drain Skipped "
                "(configure gdrive_folders.gen13 or rclone_remotes.gen13 in configs/local_infra.json) ===",
                flush=True,
            )
            return {}
        if chosen == "rclone":
            cli = shutil.which("rclone")
            assert cli is not None
            target = rclone_remote
            print(f"\n=== Draining Gen-13 via rclone ({target}) ===", flush=True)
        else:
            cli = _ensure_gdrive()
            target = gdrive_folder_id
            print(f"\n=== Draining Gen-13 via Google Drive ({target}) ===", flush=True)
        list_fn = list_fn or (lambda: _list_remote_items(chosen, cli, target))
        download_fn = download_fn or (lambda fid, dst: _download_remote_item(chosen, cli, target, fid, dst))
        delete_fn = delete_fn or (lambda fid, fname: _delete_remote_item(chosen, cli, target, fid, fname))

    selfplay_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = selfplay_dir / TMP_DIRNAME
    tmp_dir.mkdir(parents=True, exist_ok=True)
    state_path = selfplay_dir / STATE_FILENAME
    state = load_drain_state(state_path)
    state_lock = threading.Lock()

    try:
        raw_items = list_fn()
    except Exception as exc:
        print(f"[Gen-13 Drain] Listing failed: {exc}", flush=True)
        return {}

    routed: list[tuple[str, str, str]] = []
    for it in raw_items:
        fid = str(it.get("id") or "")
        fname = str(it.get("name") or "")
        target_name = route_drive_filename(fname)
        if fid and target_name is not None:
            routed.append((fid, fname, target_name))
    routed.sort(key=lambda x: x[1])
    print(f"[Gen-13 Drain] Found {len(routed)} Gen-13 chunk(s) in remote folder.", flush=True)

    route_cache: dict[str, tuple[set[str], set[tuple[str, str, str]]]] = {}
    for _, _, target_name in routed:
        if target_name not in route_cache:
            route_cache[target_name] = _get_route_sets(state, target_name)

    already_seen: list[tuple[str, str]] = []
    to_download: list[tuple[str, str, str]] = []
    extra_fids_by_name: dict[tuple[str, str], list[str]] = {}
    queued_keys: set[tuple[str, str]] = set()

    for fid, fname, target_name in routed:
        seen_fnames, _ = route_cache[target_name]
        key = (target_name, fname)
        if fname in seen_fnames:
            already_seen.append((fid, fname))
        elif key not in queued_keys:
            queued_keys.add(key)
            to_download.append((fid, fname, target_name))
        else:
            extra_fids_by_name.setdefault(key, []).append(fid)

    dup_name_cnt = sum(len(v) for v in extra_fids_by_name.values())
    if dup_name_cnt:
        print(
            f"[Gen-13 Drain] Deduplicated {dup_name_cnt} duplicate remote filename(s); "
            f"queued {len(to_download)} unique download(s).",
            flush=True,
        )

    cleaned_seen = 0
    for fid, fname in already_seen:
        if delete_fn(fid, fname):
            cleaned_seen += 1
    if already_seen:
        print(f"[Gen-13 Drain] Cleaned up {cleaned_seen}/{len(already_seen)} already-indexed remote chunk(s).", flush=True)

    stats: dict[str, list[int]] = {}
    skipped_content_dups = 0

    def _download_one(item: tuple[str, str, str]):
        fid, fname, target_name = item
        safe_fid = re.sub(r"[^a-zA-Z0-9._-]", "_", fid)[:24]
        tmp_part = tmp_dir / f"{fname}.{safe_fid}.part"
        ok, err = download_fn(fid, tmp_part)
        return fid, fname, target_name, tmp_part, ok, err

    if to_download:
        with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
            futures = [pool.submit(_download_one, item) for item in to_download]
            for fut in as_completed(futures):
                fid, fname, target_name, tmp_part, ok, err = fut.result()
                if not ok:
                    print(f"[Gen-13 Drain] Failed to download {fname} ({fid}): {err}", flush=True)
                    tmp_part.unlink(missing_ok=True)
                    continue

                try:
                    raw_bytes = tmp_part.read_bytes()
                    valid_lines = validate_jsonl_bytes(raw_bytes)
                finally:
                    tmp_part.unlink(missing_ok=True)

                if not valid_lines:
                    print(
                        f"[Gen-13 Drain] Warning: {fname} had 0 valid JSONL lines; skipping merge and remote delete.",
                        flush=True,
                    )
                    continue

                sig = _extract_chunk_sig(valid_lines[0])
                key = (target_name, fname)
                with state_lock:
                    seen_fnames, seen_sigs = route_cache[target_name]
                    if sig is not None and sig in seen_sigs:
                        seen_fnames.add(fname)
                        _store_route_sets(state, target_name, seen_fnames, seen_sigs)
                        save_drain_state(state_path, state)
                        skipped_content_dups += 1
                        is_dup = True
                    else:
                        out_jsonl = selfplay_dir / target_name
                        with open(out_jsonl, "ab") as dst:
                            dst.writelines(valid_lines)
                            dst.flush()
                        seen_fnames.add(fname)
                        if sig is not None:
                            seen_sigs.add(sig)
                        _store_route_sets(state, target_name, seen_fnames, seen_sigs)
                        save_drain_state(state_path, state)
                        st = stats.setdefault(target_name, [0, 0])
                        st[0] += 1
                        st[1] += len(valid_lines)
                        is_dup = False

                delete_fn(fid, fname)
                for dup_fid in extra_fids_by_name.get(key, ()):
                    delete_fn(dup_fid, fname)
                if is_dup:
                    print(f"[Gen-13 Drain] Skipped content-duplicate {fname} (removed remote copy).", flush=True)

    # Clean up empty temp directory
    try:
        if tmp_dir.exists() and not any(tmp_dir.iterdir()):
            tmp_dir.rmdir()
    except OSError:
        pass

    if skipped_content_dups:
        print(f"[Gen-13 Drain] Skipped {skipped_content_dups} content-duplicate chunk(s).", flush=True)
    for target_name, (cnt, pos) in sorted(stats.items()):
        print(f"[Gen-13 Drain] Merged {cnt} new chunk(s) (+{pos:,d} pos) into {target_name}", flush=True)
    if not stats:
        print("[Gen-13 Drain] No new chunks merged.", flush=True)
    return {k: (v[0], v[1]) for k, v in stats.items()}


def print_gen13_totals(selfplay_dir: Path, target: int) -> int:
    print("\n=== Pure Gen-13 Corpus Totals ===", flush=True)
    gen13_paths = sorted(p for p in selfplay_dir.glob("gen13*.jsonl") if p.is_file())
    total_pos = 0
    total_bytes = 0
    if not gen13_paths:
        print(f"  (No gen13*.jsonl files in {selfplay_dir})", flush=True)
    for p in gen13_paths:
        sz = p.stat().st_size
        n = count_lines(p)
        total_bytes += sz
        total_pos += n
        print(f"  {p.name:32s} | {sz / 1e9:7.3f} GB | {n:11,d} pos", flush=True)
    pct = (100.0 * total_pos / target) if target > 0 else 0.0
    print(
        f"TOTAL GEN-13 ON DISK: {total_pos:,d} / {target:,d} positions "
        f"({pct:.2f}%, {total_bytes / 1e9:.3f} GB)",
        flush=True,
    )
    return total_pos


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pure Gen-13 Google-Drive/rclone drain script (no VPS/UX305/SP4)."
    )
    parser.add_argument(
        "--gdrive-folder-id",
        default=get_gdrive_folder_id("gen13"),
        help="Google Drive folder ID for Gen-13 chunks (defaults to gdrive_folders.gen13)",
    )
    parser.add_argument(
        "--rclone-remote",
        default=get_rclone_remote("gen13"),
        help="Optional rclone remote path (defaults to rclone_remotes.gen13)",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "gdrive", "rclone"),
        default="auto",
        help="Remote backend to use (default: auto)",
    )
    parser.add_argument(
        "--selfplay-dir",
        default=str(DEFAULT_SELFPLAY_DIR),
        help="Local selfplay directory (default: data/selfplay)",
    )
    parser.add_argument(
        "--target",
        type=int,
        default=DEFAULT_GEN13_TARGET,
        help=f"Target Gen-13 position count (default: {DEFAULT_GEN13_TARGET:,d})",
    )
    parser.add_argument(
        "--stats-only",
        action="store_true",
        help="Skip remote drain and only print local gen13*.jsonl totals",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=2,
        help="Concurrent chunk download workers (default: 2)",
    )
    args = parser.parse_args()

    selfplay_dir = Path(args.selfplay_dir).resolve()
    if not args.stats_only:
        drain_remote(
            selfplay_dir=selfplay_dir,
            gdrive_folder_id=args.gdrive_folder_id.strip(),
            rclone_remote=args.rclone_remote.strip(),
            backend=args.backend,
            max_workers=args.max_workers,
        )
    print_gen13_totals(selfplay_dir, args.target)


if __name__ == "__main__":
    main()
