#!/usr/bin/env python3
# Copyright (C) 2026 Amirhossein Haddadi
# SPDX-License-Identifier: GPL-3.0-only
"""Download and verify the default Mahix NNUE weights from GitHub Releases."""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import urllib.error
import urllib.request

DEFAULT_FILENAME = "mahix_nnue_scratch_gen11_mnn11_k512.bin"
DEFAULT_SHA256 = "311bbe82ee5f6edfcc9731ac523dadc923c14e8ca3764b9a980252a0ef2146af"
DEFAULT_REPO = "amirhdd1/Mahix"

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_OUT = os.path.join(PROJECT_ROOT, "models", DEFAULT_FILENAME)


def sha256_file(path: str) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of a local file."""
    digest = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().lower()


def build_release_url(repo: str, filename: str, tag: str | None) -> str:
    """Construct the GitHub Releases asset download URL."""
    if tag:
        return f"https://github.com/{repo}/releases/download/{tag}/{filename}"
    return f"https://github.com/{repo}/releases/latest/download/{filename}"


def download_weights(
    url: str,
    out_path: str,
    expected_sha256: str | None = DEFAULT_SHA256,
    force: bool = False,
) -> int:
    """Download NNUE weight binary atomically and verify SHA-256."""
    out_abs = os.path.abspath(out_path)
    if os.path.isfile(out_abs) and not force:
        if not expected_sha256:
            print(f"Weights already present at {out_abs} (skipping download; use --force to overwrite).")
            return 0
        actual = sha256_file(out_abs)
        if actual == expected_sha256.lower():
            print(f"Verified existing NNUE weights at {out_abs} (SHA-256: {actual}).")
            return 0
        print(
            f"Existing file at {out_abs} has SHA-256 {actual} (expected {expected_sha256}); re-downloading...",
            file=sys.stderr,
        )

    os.makedirs(os.path.dirname(out_abs), exist_ok=True)
    part_path = out_abs + ".part"
    print(f"Downloading NNUE weights from:\n  {url}\nto:\n  {out_abs}")

    req = urllib.request.Request(url, headers={"User-Agent": "Mahix-Weight-Downloader/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            total = resp.headers.get("Content-Length")
            total_bytes = int(total) if total and total.isdigit() else 0
            downloaded = 0
            with open(part_path, "wb") as fp:
                while True:
                    chunk = resp.read(256 * 1024)
                    if not chunk:
                        break
                    fp.write(chunk)
                    downloaded += len(chunk)
                    if total_bytes > 0:
                        pct = (downloaded * 100.0) / total_bytes
                        mb_done = downloaded / (1024 * 1024)
                        mb_total = total_bytes / (1024 * 1024)
                        print(f"\r  Progress: {mb_done:.2f} / {mb_total:.2f} MB ({pct:.1f}%)", end="", flush=True)
                    else:
                        mb_done = downloaded / (1024 * 1024)
                        print(f"\r  Downloaded: {mb_done:.2f} MB", end="", flush=True)
            print()
    except urllib.error.HTTPError as exc:
        if os.path.exists(part_path):
            os.remove(part_path)
        print(f"ERROR: HTTP {exc.code} while downloading {url}: {exc.reason}", file=sys.stderr)
        return 1
    except urllib.error.URLError as exc:
        if os.path.exists(part_path):
            os.remove(part_path)
        print(f"ERROR: Network failure while downloading {url}: {exc.reason}", file=sys.stderr)
        return 1
    except Exception as exc:
        if os.path.exists(part_path):
            os.remove(part_path)
        print(f"ERROR: Download failed: {exc}", file=sys.stderr)
        return 1

    if expected_sha256:
        actual = sha256_file(part_path)
        if actual != expected_sha256.lower():
            os.remove(part_path)
            print(
                f"ERROR: SHA-256 mismatch for downloaded weights!\n"
                f"  Expected: {expected_sha256.lower()}\n"
                f"  Actual  : {actual}",
                file=sys.stderr,
            )
            return 1
        print(f"SHA-256 verified: {actual}")

    os.replace(part_path, out_abs)
    print(f"Successfully installed NNUE weights to {out_abs}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download and verify pre-trained Mahix NNUE weights from GitHub Releases."
    )
    parser.add_argument(
        "--out",
        default=DEFAULT_OUT,
        help=f"Destination path (default: {os.path.relpath(DEFAULT_OUT, PROJECT_ROOT)})",
    )
    parser.add_argument(
        "--tag",
        default=None,
        help="Specific GitHub Release tag (e.g. v2.4.0); defaults to releases/latest",
    )
    parser.add_argument(
        "--url",
        default=None,
        help="Explicit asset URL overriding GitHub Releases URL construction",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if a verified file already exists",
    )
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip SHA-256 verification (useful when downloading a custom --url/--tag weight file)",
    )
    args = parser.parse_args()

    url = args.url or build_release_url(DEFAULT_REPO, DEFAULT_FILENAME, args.tag)
    expected = None if (args.no_verify or args.url or args.tag) else DEFAULT_SHA256
    return download_weights(url=url, out_path=args.out, expected_sha256=expected, force=args.force)


if __name__ == "__main__":
    sys.exit(main())
