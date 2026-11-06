#!/usr/bin/env python3
"""
deploy_and_sync_vps.py — Deploy resource-capped Gen-3 worker to Linux VPS (YOUR_VPS_IP)
and automatically pull + delete completed self-play chunks so VPS disk usage stays ~0 MB.

Usage:
  python scripts/deploy_and_sync_vps.py --host root@YOUR_VPS_IP --deploy
  python scripts/deploy_and_sync_vps.py --host root@YOUR_VPS_IP --sync-loop
"""

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def run_ssh(host: str, cmd: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host, cmd],
        capture_output=True,
        text=True,
        check=check,
    )


def deploy_worker(host: str, gdrive_remote: str = "") -> None:
    print(f"[VPS Deploy] Preparing remote directory on {host}...")
    run_ssh(
        host,
        "mkdir -p ~/mahix_vps_worker/native/mahix_m18_core/pyrrhic "
        "~/mahix_vps_worker/models ~/mahix_vps_worker/data/openings ~/mahix_vps_worker/chunks",
    )

    print("[VPS Deploy] Uploading C++20 engine core, Gen-2 NNUE weights, and opening book...")
    subprocess.run(
        [
            "scp",
            "-r",
            str(PROJECT_ROOT / "native" / "mahix_m18_core"),
            f"{host}:~/mahix_vps_worker/native/",
        ],
        check=True,
    )
    subprocess.run(
        [
            "scp",
            str(PROJECT_ROOT / "models" / "mahix_nnue_scratch_gen2.bin"),
            f"{host}:~/mahix_vps_worker/models/mahix_nnue_scratch_gen2.bin",
        ],
        check=True,
    )
    subprocess.run(
        [
            "scp",
            str(PROJECT_ROOT / "data" / "openings" / "datagen_balanced.epd"),
            f"{host}:~/mahix_vps_worker/data/openings/datagen_balanced.epd",
        ],
        check=True,
    )
    subprocess.run(
        [
            "scp",
            str(PROJECT_ROOT / "scripts" / "vps_datagen_worker.sh"),
            f"{host}:~/mahix_vps_worker/vps_datagen_worker.sh",
        ],
        check=True,
    )

    env_prefix = f"GDRIVE_REMOTE='{gdrive_remote}' " if gdrive_remote else ""
    start_cmd = (
        "cd ~/mahix_vps_worker && "
        "sed -i 's/\\r$//' vps_datagen_worker.sh && "
        "chmod +x vps_datagen_worker.sh && "
        "pkill -f vps_datagen_worker.sh || true; "
        "pkill -f './mahix_uci datagen' || true; "
        f"nohup env {env_prefix}./vps_datagen_worker.sh > worker.log 2>&1 < /dev/null & "
        "sleep 2 && ps aux | grep -E 'vps_datagen|mahix_uci' | grep -v grep"
    )
    res = run_ssh(host, start_cmd, check=False)
    print("[VPS Deploy] Worker launched:\n" + (res.stdout or res.stderr))


def sync_once(host: str, local_out: Path, gdrive_dir: Path | None = None) -> int:
    res = run_ssh(
        host,
        "ls -1 ~/mahix_vps_worker/chunks/gen3_vps_*.jsonl 2>/dev/null || true",
        check=False,
    )
    files = [line.strip() for line in res.stdout.splitlines() if line.strip().endswith(".jsonl")]
    if not files:
        return 0

    local_out.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = local_out.parent / ".vps_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    pulled = 0
    for remote_path in files:
        fname = os.path.basename(remote_path)
        local_chunk = tmp_dir / fname
        print(f"[VPS Sync] Pulling completed chunk {fname}...")
        scp_res = subprocess.run(
            ["scp", "-q", f"{host}:{remote_path}", str(local_chunk)],
            capture_output=True,
            text=True,
        )
        if scp_res.returncode != 0 or not local_chunk.exists():
            print(f"[VPS Sync] Warning: failed to pull {fname}: {scp_res.stderr}")
            continue

        # Append to local master VPS jsonl file
        with open(local_chunk, "rb") as src, open(local_out, "ab") as dst:
            shutil.copyfileobj(src, dst)

        # Optional copy to local Google Drive folder if specified
        if gdrive_dir is not None:
            gdrive_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(local_chunk, gdrive_dir / fname)

        local_chunk.unlink(missing_ok=True)

        # Delete chunk on VPS immediately so 30 GB disk never fills up
        run_ssh(host, f"rm -f {remote_path}", check=False)
        pulled += 1
        print(f"[VPS Sync] Merged {fname} into {local_out.name} and deleted remote copy on VPS.")

    return pulled


def main() -> None:
    parser = argparse.ArgumentParser(description="Deploy and sync resource-capped Mahix VPS datagen worker.")
    parser.add_argument("--host", default="root@YOUR_VPS_IP", help="SSH user@host for the VPS")
    parser.add_argument("--deploy", action="store_true", help="Deploy C++ source, compile, and start worker on VPS")
    parser.add_argument("--sync-loop", action="store_true", help="Continuously pull completed chunks and delete on VPS")
    parser.add_argument("--interval", type=int, default=60, help="Seconds between chunk polls in --sync-loop")
    parser.add_argument(
        "--out",
        default=str(PROJECT_ROOT / "data" / "selfplay" / "gen3_vps.jsonl"),
        help="Local JSONL file to append pulled VPS chunks into",
    )
    parser.add_argument("--gdrive-remote", default="", help="Optional rclone remote on VPS (e.g. gdrive:mahix_gen3)")
    parser.add_argument("--gdrive-local-dir", default="", help="Optional local Google Drive folder path")
    args = parser.parse_args()

    if args.deploy:
        deploy_worker(args.host, args.gdrive_remote)

    local_out = Path(args.out)
    gdrive_dir = Path(args.gdrive_local_dir) if args.gdrive_local_dir else None

    if args.sync_loop:
        print(f"[VPS Sync] Watching {args.host}:~/mahix_vps_worker/chunks/ every {args.interval}s -> {local_out}")
        while True:
            try:
                sync_once(args.host, local_out, gdrive_dir)
            except Exception as e:
                print(f"[VPS Sync] Error during sync poll: {e}")
            time.sleep(args.interval)
    elif not args.deploy:
        sync_once(args.host, local_out, gdrive_dir)


if __name__ == "__main__":
    main()
