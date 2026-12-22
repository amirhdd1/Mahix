#!/usr/bin/env python3
# Copyright (C) 2026 Amirhossein Haddadi
# SPDX-License-Identifier: GPL-3.0-only
"""
scripts/run_local_gen13_datagen.py — Continuous Gen-13 self-play datagen runner.

Supports two modes:
  1. Hub mode (default, for PG2): validates each `.jsonl.tmp` chunk and appends
     valid positions directly into `data/selfplay/gen13_<worker>.jsonl`.
  2. Satellite mode (`--upload-gdrive`): stages validated chunks in
     `data/selfplay/gen13_<worker>_chunks/pending_upload/`, uploads them to the
     configured Gen-13 Google Drive folder (or rclone remote), and deletes each
     local copy only after upload succeeds.

Includes a startup UCI `EvalFile` probe + optional `--expected-nnue-substr`
guard so stale weights cannot accidentally pollute Gen-13 data.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_EXE_NAME = "mahix_uci.exe" if os.name == "nt" else "mahix_uci"
DEFAULT_EXE = PROJECT_ROOT / DEFAULT_EXE_NAME
DEFAULT_BOOK = PROJECT_ROOT / "data" / "openings" / "datagen_gen10_mixed.epd"
SELFPLAY_DIR = PROJECT_ROOT / "data" / "selfplay"
UPLOAD_RETRY_BACKOFFS = (10.0, 20.0, 30.0, 45.0)

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from infra_config import get_gdrive_folder_id, get_rclone_remote  # noqa: E402

_GDRIVE_SCRIPT_DIR = Path.home() / ".gemini" / "config" / "plugins" / "gdrive" / "skills" / "gdrive" / "scripts"
_EVAL_FILE_RE = re.compile(r"^option name EvalFile type string default (.+)$")


def sanitize_worker_name(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9-]+", "-", (name or "").strip().lower()).strip("-")
    if not cleaned:
        raise ValueError(f"Invalid --worker-name: {name!r}")
    return cleaned


def count_lines(path: Path) -> int:
    if not path.exists():
        return 0
    with open(path, "rb") as f:
        return sum(buf.count(b"\n") for buf in iter(lambda: f.read(1 << 20), b""))


def extract_valid_lines(raw_bytes: bytes) -> list[bytes]:
    valid_lines: list[bytes] = []
    for raw_ln in raw_bytes.splitlines(keepends=True):
        try:
            obj = json.loads(raw_ln.decode("utf-8"))
            if {"fen", "cp", "wdl"}.issubset(obj.keys()):
                valid_lines.append(raw_ln if raw_ln.endswith(b"\n") else raw_ln + b"\n")
        except Exception:
            pass
    return valid_lines


def merge_valid_chunk(tmp_path: Path, out_path: Path) -> int:
    valid_lines = extract_valid_lines(tmp_path.read_bytes())
    if not valid_lines:
        return 0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "ab") as dst:
        dst.writelines(valid_lines)
        dst.flush()
    return len(valid_lines)


def stage_valid_chunk_for_upload(tmp_path: Path, pending_path: Path) -> int:
    valid_lines = extract_valid_lines(tmp_path.read_bytes())
    if not valid_lines:
        return 0
    pending_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = pending_path.with_suffix(pending_path.suffix + ".staging")
    with open(part_path, "wb") as dst:
        dst.writelines(valid_lines)
        dst.flush()
    part_path.replace(pending_path)
    return len(valid_lines)


def salvage_leftovers(tmp_dir: Path, worker: str, out_path: Path, pending_dir: Path, upload_mode: bool) -> int:
    salvaged_total = 0
    if not tmp_dir.exists():
        return 0
    prefix = f"gen13_{worker}_"
    for leftover in sorted(tmp_dir.glob(f"{prefix}*.jsonl.tmp")):
        if leftover.stat().st_size > 0:
            if upload_mode:
                final_name = leftover.name[:-4]  # strip ".tmp"
                added = stage_valid_chunk_for_upload(leftover, pending_dir / final_name)
                print(
                    f"[Gen-13 {worker}] Salvaged leftover {leftover.name}: "
                    f"+{added:,d} pos -> pending_upload/{final_name}",
                    flush=True,
                )
            else:
                added = merge_valid_chunk(leftover, out_path)
                print(
                    f"[Gen-13 {worker}] Salvaged leftover {leftover.name}: "
                    f"+{added:,d} pos -> {out_path.name}",
                    flush=True,
                )
            salvaged_total += added
        leftover.unlink(missing_ok=True)
    return salvaged_total


def _sha256_prefix(path: Path, length: int = 12) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:length]


def probe_engine_nnue(exe_path: Path) -> tuple[str, int | None, str]:
    """Query `exe_path` via UCI and return `(eval_file, size_bytes, sha256_prefix12)`."""
    proc = subprocess.run(
        [str(exe_path)],
        input="uci\nquit\n",
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        cwd=str(exe_path.parent),
        timeout=15,
    )
    output = (proc.stdout or "") + "\n" + (proc.stderr or "")
    if "WARNING: Failed to load NNUE weights" in output:
        raise RuntimeError(f"Engine reported NNUE load failure:\n{output.strip()}")
    eval_file = ""
    for line in output.splitlines():
        m = _EVAL_FILE_RE.match(line.strip())
        if m:
            eval_file = m.group(1).strip()
            break
    if not eval_file:
        raise RuntimeError("Could not parse `EvalFile` default option from `uci` output.")
    ef_path = Path(eval_file)
    if not ef_path.is_absolute():
        ef_path = (exe_path.parent / ef_path).resolve()
    if ef_path.exists() and ef_path.is_file():
        return str(eval_file), ef_path.stat().st_size, _sha256_prefix(ef_path, 12)
    return str(eval_file), None, ""


def validate_expected_nnue(eval_file: str, expected_substr: str) -> None:
    if not expected_substr:
        return
    if expected_substr.lower() not in eval_file.lower():
        raise ValueError(
            f"Refusing to start Gen-13 datagen: engine EvalFile {eval_file!r} "
            f"does not match --expected-nnue-substr {expected_substr!r}."
        )


def _is_retryable_err(err: str) -> bool:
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


def upload_file(file_path: Path, gdrive_folder_id: str, rclone_remote: str) -> bool:
    if rclone_remote and shutil.which("rclone"):
        remote_dst = f"{rclone_remote.rstrip('/')}/{file_path.name}"
        cmd = [shutil.which("rclone") or "rclone", "copyto", str(file_path), remote_dst]
    else:
        if not gdrive_folder_id:
            raise RuntimeError(
                "Upload requested (--upload-gdrive), but neither gdrive_folders.gen13 "
                "nor rclone_remotes.gen13 is configured."
            )
        gdrive = _ensure_gdrive()
        cmd = [gdrive, "mutate", "upload", str(file_path), "--parent", gdrive_folder_id]

    max_attempts = len(UPLOAD_RETRY_BACKOFFS) + 1
    for attempt in range(max_attempts):
        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if res.returncode == 0:
            return True
        err = (res.stderr or "").strip()
        if attempt < len(UPLOAD_RETRY_BACKOFFS) and _is_retryable_err(err):
            delay = UPLOAD_RETRY_BACKOFFS[attempt]
            print(
                f"[Gen-13 Upload] Retryable error uploading {file_path.name} "
                f"(attempt {attempt + 1}/{max_attempts}): {err}; sleeping {delay:.0f}s...",
                flush=True,
            )
            time.sleep(delay)
            continue
        print(f"[Gen-13 Upload] Failed to upload {file_path.name}: {err}", flush=True)
        return False
    return False


def flush_pending_uploads(pending_dir: Path, gdrive_folder_id: str, rclone_remote: str) -> int:
    if not pending_dir.exists():
        return 0
    uploaded = 0
    for chunk_file in sorted(pending_dir.glob("*.jsonl")):
        if chunk_file.stat().st_size == 0:
            chunk_file.unlink(missing_ok=True)
            continue
        print(
            f"[Gen-13 Upload] Uploading {chunk_file.name} ({chunk_file.stat().st_size / 1e6:.2f} MB)...",
            flush=True,
        )
        if upload_file(chunk_file, gdrive_folder_id, rclone_remote):
            chunk_file.unlink(missing_ok=True)
            uploaded += 1
            print(f"[Gen-13 Upload] Uploaded and removed {chunk_file.name}.", flush=True)
        else:
            break
    return uploaded


def _windows_creationflags(priority: str) -> int:
    if os.name != "nt":
        return 0
    if priority == "idle":
        return getattr(subprocess, "IDLE_PRIORITY_CLASS", 0x40)
    if priority == "normal":
        return getattr(subprocess, "NORMAL_PRIORITY_CLASS", 0x20)
    return getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0x4000)


def main() -> None:
    parser = argparse.ArgumentParser(description="Continuous Gen-13 self-play datagen runner (hub or Drive satellite).")
    parser.add_argument("--worker-name", default="pg2", help="Worker identifier used in chunk filenames (default: pg2)")
    parser.add_argument("--threads", type=int, default=4, help="Datagen worker threads (default: 4)")
    parser.add_argument("--nodes", type=int, default=5000, help="Soft nodes per move (default: 5000)")
    parser.add_argument("--games-per-chunk", type=int, default=500, help="Games per chunk (default: 500)")
    parser.add_argument("--book", default=str(DEFAULT_BOOK), help="Opening EPD book path")
    parser.add_argument("--exe", default=str(DEFAULT_EXE), help="Path to mahix_uci executable")
    parser.add_argument(
        "--out",
        default="",
        help="Output archive JSONL path in hub mode (default: data/selfplay/gen13_<worker>.jsonl)",
    )
    parser.add_argument(
        "--priority",
        choices=("belownormal", "idle", "normal"),
        default="belownormal",
        help="Process priority on Windows (default: belownormal)",
    )
    parser.add_argument(
        "--expected-nnue-substr",
        default="",
        help="Refuse startup unless engine default EvalFile path contains this substring (case-insensitive)",
    )
    parser.add_argument(
        "--upload-gdrive",
        action="store_true",
        help="Satellite mode: upload each completed chunk to Google Drive/rclone instead of appending locally",
    )
    parser.add_argument(
        "--gdrive-folder-id",
        default=get_gdrive_folder_id("gen13"),
        help="Gen-13 Google Drive folder ID (defaults to gdrive_folders.gen13)",
    )
    parser.add_argument(
        "--rclone-remote",
        default=get_rclone_remote("gen13"),
        help="Optional Gen-13 rclone remote (defaults to rclone_remotes.gen13)",
    )
    parser.add_argument(
        "--max-chunks",
        type=int,
        default=0,
        help="Stop after N chunks (0 = run continuously, default: 0)",
    )
    args = parser.parse_args()

    worker = sanitize_worker_name(args.worker_name)
    exe_path = Path(args.exe).resolve()
    book_path = Path(args.book).resolve()
    out_path = Path(args.out).resolve() if args.out else (SELFPLAY_DIR / f"gen13_{worker}.jsonl").resolve()
    tmp_dir = (SELFPLAY_DIR / f"gen13_{worker}_chunks").resolve()
    pending_dir = tmp_dir / "pending_upload"

    if not exe_path.exists():
        raise FileNotFoundError(f"Engine executable not found: {exe_path}")
    if not book_path.exists():
        raise FileNotFoundError(f"Opening book not found: {book_path}")
    if args.upload_gdrive and not (args.gdrive_folder_id.strip() or (args.rclone_remote.strip() and shutil.which("rclone"))):
        raise RuntimeError(
            "Satellite --upload-gdrive mode requires gdrive_folders.gen13 or rclone_remotes.gen13 "
            "(via configs/local_infra.json or CLI flag)."
        )

    eval_file, ef_size, ef_sha12 = probe_engine_nnue(exe_path)
    validate_expected_nnue(eval_file, args.expected_nnue_substr)
    size_str = f"{ef_size:,d} bytes" if ef_size is not None else "size unknown"
    sha_str = ef_sha12 or "n/a"
    print(f"[Gen-13 {worker}] Verified NNUE EvalFile: {eval_file} ({size_str}, sha256={sha_str}...)", flush=True)

    tmp_dir.mkdir(parents=True, exist_ok=True)
    if args.upload_gdrive:
        pending_dir.mkdir(parents=True, exist_ok=True)
    else:
        out_path.parent.mkdir(parents=True, exist_ok=True)

    salvage_leftovers(tmp_dir, worker, out_path, pending_dir, args.upload_gdrive)
    if args.upload_gdrive:
        flush_pending_uploads(pending_dir, args.gdrive_folder_id.strip(), args.rclone_remote.strip())

    creationflags = _windows_creationflags(args.priority)
    chunk_num = 0
    cum_pos = 0 if args.upload_gdrive else count_lines(out_path)
    mode_label = "satellite-upload" if args.upload_gdrive else f"hub -> {out_path.name}"
    print(
        f"=== Gen-13 Datagen Started (worker={worker}, mode={mode_label}, "
        f"threads={args.threads}, nodes={args.nodes}, games/chunk={args.games_per_chunk}, "
        f"book={book_path.name}, priority={args.priority}, existing={cum_pos:,d} pos) ===",
        flush=True,
    )

    while True:
        if args.max_chunks > 0 and chunk_num >= args.max_chunks:
            print(f"[Gen-13 {worker}] Reached --max-chunks={args.max_chunks}; exiting cleanly.", flush=True)
            break
        chunk_num += 1
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        tmp_path = tmp_dir / f"gen13_{worker}_{ts}.jsonl.tmp"
        final_name = f"gen13_{worker}_{ts}.jsonl"
        cmd = [
            str(exe_path),
            "datagen",
            str(args.games_per_chunk),
            str(args.nodes),
            str(args.threads),
            str(tmp_path),
            str(book_path),
        ]
        print(f"\n[Gen-13 {worker} #{chunk_num}] Starting {tmp_path.name}...", flush=True)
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
            if args.upload_gdrive:
                added = stage_valid_chunk_for_upload(tmp_path, pending_dir / final_name)
                cum_pos += added
                tmp_path.unlink(missing_ok=True)
                print(
                    f"[Gen-13 {worker} #{chunk_num}] Staged +{added:,d} pos into pending_upload/{final_name} "
                    f"(session={cum_pos:,d} pos)",
                    flush=True,
                )
                flush_pending_uploads(pending_dir, args.gdrive_folder_id.strip(), args.rclone_remote.strip())
            else:
                added = merge_valid_chunk(tmp_path, out_path)
                cum_pos += added
                tmp_path.unlink(missing_ok=True)
                print(
                    f"[Gen-13 {worker} #{chunk_num}] Merged +{added:,d} pos into {out_path.name} "
                    f"(total={cum_pos:,d} pos)",
                    flush=True,
                )
        else:
            print(f"[Gen-13 {worker} #{chunk_num}] Warning: chunk exited rc={rc}; retrying in 5s.", flush=True)
            if tmp_path.exists() and tmp_path.stat().st_size > 0:
                if args.upload_gdrive:
                    added = stage_valid_chunk_for_upload(tmp_path, pending_dir / final_name)
                    cum_pos += added
                    flush_pending_uploads(pending_dir, args.gdrive_folder_id.strip(), args.rclone_remote.strip())
                else:
                    added = merge_valid_chunk(tmp_path, out_path)
                    cum_pos += added
                print(f"[Gen-13 {worker} #{chunk_num}] Salvaged +{added:,d} partial pos.", flush=True)
            tmp_path.unlink(missing_ok=True)
            time.sleep(5)


if __name__ == "__main__":
    main()
