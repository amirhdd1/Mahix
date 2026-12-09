#!/usr/bin/env python3
# Copyright (C) 2026 Amirhossein Haddadi
# SPDX-License-Identifier: GPL-3.0-only
"""
package_release.py — Build and package standalone Mahix UCI release artifacts
(binary + NNUE weights zip + QUICKSTART.txt + SHA256SUMS.txt).
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_quickstart(net_name: str | None) -> str:
    net_line = (
        f"  models/{net_name}  (loaded automatically if kept next to the binary)\n"
        if net_name
        else "  (No NNUE weight file bundled; download a .bin network or use classical eval)\n"
    )
    exe_name = "mahix_uci.exe" if sys.platform == "win32" else "mahix_uci"
    prefix = ".\\" if sys.platform == "win32" else "./"
    return (
        "Mahix UCI Chess Engine — Quick Start\n"
        "====================================\n\n"
        "Included files:\n"
        f"  {exe_name}\n"
        f"{net_line}\n"
        "1. Use in a Chess GUI (En Croissant, Arena, BanksiaGUI, CuteChess):\n"
        f"   - Add `{exe_name}` as a UCI engine.\n"
        "   - Keep the `models/` folder in the same directory as the binary, OR set\n"
        "     the UCI option `EvalFile` to the full path of your `.bin` network.\n\n"
        "2. Useful UCI Options:\n"
        "   - Hash     (default: 64 MB, range 1-4096)\n"
        "   - Threads  (default: 1, range 1-16)\n"
        "   - EvalFile (path to NNUE .bin weights)\n"
        "   - OwnBook / BookFile (Polyglot opening book)\n"
        "   - SyzygyPath (path to Syzygy .rtbw/.rtbz tablebases)\n\n"
        "3. Command-line quick checks:\n"
        f"   {prefix}{exe_name} bench 11\n"
        f"   {prefix}{exe_name} perft\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and package Mahix UCI release artifacts.")
    parser.add_argument(
        "--net",
        default="models/mahix_nnue_scratch_gen11_mnn11_k512.bin",
        help="Path to NNUE .bin weight file to bundle (default: models/mahix_nnue_scratch_gen11_mnn11_k512.bin)",
    )
    parser.add_argument("--tag", default="gen11", help="Release tag/label used in artifact filenames (default: gen11)")
    parser.add_argument(
        "--arch",
        choices=["x86-64-v3", "native"],
        default="x86-64-v3",
        help="CPU target architecture passed to build_m18_native.py (default: x86-64-v3)",
    )
    parser.add_argument("--no-pgo", action="store_true", help="Disable PGO for faster builds")
    parser.add_argument("--skip-build", action="store_true", help="Package existing binary without rebuilding")
    parser.add_argument("--out-dir", default="releases", help="Output directory (default: releases)")
    args = parser.parse_args()

    is_win = sys.platform == "win32"
    exe_name = "mahix_uci.exe" if is_win else "mahix_uci"
    platform_slug = "windows" if is_win else "linux"
    arch_slug = "x86_64-avx2" if args.arch == "x86-64-v3" else "x86_64-native"

    if not args.skip_build:
        build_cmd = [
            sys.executable,
            str(PROJECT_ROOT / "native" / "build_m18_native.py"),
            "--arch",
            args.arch,
        ]
        if args.no_pgo:
            build_cmd.append("--no-pgo")
        print(f"Running build: {' '.join(build_cmd)}")
        res = subprocess.run(build_cmd, cwd=str(PROJECT_ROOT), check=False)
        if res.returncode != 0:
            raise SystemExit(f"Build failed with exit code {res.returncode}")

    src_exe = PROJECT_ROOT / exe_name
    if not src_exe.exists():
        raise SystemExit(f"Missing compiled binary: {src_exe}")

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    ext = ".exe" if is_win else ""
    stem = f"mahix-{args.tag}-{platform_slug}-{arch_slug}"
    standalone_path = out_dir / f"{stem}{ext}"
    zip_path = out_dir / f"{stem}.zip"

    shutil.copy2(src_exe, standalone_path)
    print(f"Copied standalone binary -> {standalone_path}")

    net_path = Path(args.net)
    if not net_path.is_absolute():
        net_path = PROJECT_ROOT / net_path
    has_net = net_path.exists() and net_path.is_file()
    if not has_net:
        print(f"Warning: NNUE weight file not found at {net_path}; packaging binary without network.")

    license_path = PROJECT_ROOT / "LICENSE"
    quickstart_text = build_quickstart(net_path.name if has_net else None)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        zf.write(src_exe, arcname=exe_name)
        if has_net:
            zf.write(net_path, arcname=f"models/{net_path.name}")
        if license_path.exists() and license_path.is_file():
            zf.write(license_path, arcname="LICENSE")
        zf.writestr("QUICKSTART.txt", quickstart_text)
    print(f"Created release archive  -> {zip_path}")

    checksum_lines: list[str] = []
    checksum_targets = [standalone_path, zip_path]
    if has_net:
        checksum_targets.append(net_path)
    for target in checksum_targets:
        digest = sha256_file(target)
        checksum_lines.append(f"{digest}  {target.name}")

    sums_path = out_dir / "SHA256SUMS.txt"
    sums_path.write_text("\n".join(checksum_lines) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote checksums          -> {sums_path}")


if __name__ == "__main__":
    main()
