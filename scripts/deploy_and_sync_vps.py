#!/usr/bin/env python3
"""
deploy_and_sync_vps.py — Deploy resource-capped Gen-3 worker to Linux VPS (YOUR_VPS_IP)
and automatically pull + delete completed self-play chunks so VPS disk usage stays ~0 MB.

Uses MTU-safe paced tar/gzip streaming over SSH (instead of scp/sftp) so transfers never stall
over VPN/tunnel links with smaller Path MTU.

Usage:
  python scripts/deploy_and_sync_vps.py --host root@YOUR_VPS_IP --deploy
  python scripts/deploy_and_sync_vps.py --host root@YOUR_VPS_IP --sync-loop
"""

import argparse
import gzip
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def run_ssh(host: str, cmd: str, check: bool = True, timeout: int = 30) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=5", host, cmd],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=check,
    )


def upload_tar_paced(host: str, tar_gz_path: Path, remote_dir: str = "~/mahix_vps_worker") -> None:
    data = tar_gz_path.read_bytes()
    total = len(data)
    print(f"[VPS Deploy] Streaming {tar_gz_path.name} ({total / 1024:.1f} KB) via MTU-safe paced SSH...")
    proc = subprocess.Popen(
        [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=10",
            host,
            f"mkdir -p {remote_dir}/chunks && tar -xzf - -C {remote_dir}",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None
    chunk_size = 768
    sent = 0
    last_print = 0
    for i in range(0, total, chunk_size):
        proc.stdin.write(data[i : i + chunk_size])
        proc.stdin.flush()
        sent += len(data[i : i + chunk_size])
        if sent - last_print >= 262144 or sent == total:
            print(f"  -> {sent / 1024:.1f} / {total / 1024:.1f} KB ({100.0 * sent / total:.1f}%)", flush=True)
            last_print = sent
        time.sleep(0.003)
    proc.stdin.close()
    out, err = proc.communicate(timeout=60)
    if proc.returncode != 0:
        raise RuntimeError(f"Upload failed (exit {proc.returncode}): {err.decode(errors='replace')}")
    print("[VPS Deploy] Bundle extracted successfully on VPS!")


def deploy_worker(host: str, gdrive_remote: str = "", code_only: bool = False) -> None:
    bundle_path = PROJECT_ROOT / "dist" / ("vps_code.tar.gz" if code_only else "vps_bundle.tar.gz")
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[VPS Deploy] Packing {'C++20 engine core only' if code_only else 'full bundle'}...")
    sh_path = PROJECT_ROOT / "scripts" / "vps_datagen_worker.sh"
    sh_path.write_bytes(sh_path.read_bytes().replace(b"\r\n", b"\n"))
    with tarfile.open(bundle_path, "w:gz") as tar:
        tar.add(PROJECT_ROOT / "native" / "mahix_m18_core", arcname="native/mahix_m18_core")
        if not code_only:
            tar.add(
                PROJECT_ROOT / "models" / "mahix_nnue_scratch_gen2.bin",
                arcname="models/mahix_nnue_scratch_gen2.bin",
            )
            tar.add(
                PROJECT_ROOT / "data" / "openings" / "datagen_balanced.epd",
                arcname="data/openings/datagen_balanced.epd",
            )
        tar.add(sh_path, arcname="vps_datagen_worker.sh")

    upload_tar_paced(host, bundle_path)

    env_prefix = f"GDRIVE_REMOTE='{gdrive_remote}' " if gdrive_remote else ""
    start_cmd = (
        "cd /root/mahix_vps_worker && "
        "systemctl stop mahix-datagen.service 2>/dev/null || true && "
        "systemctl reset-failed mahix-datagen.service 2>/dev/null || true && "
        "killall -q mahix_uci 2>/dev/null || true && "
        "chmod +x vps_datagen_worker.sh && "
        "rm -f mahix_uci && "
        f"systemd-run --unit=mahix-datagen --working-directory=/root/mahix_vps_worker --setenv=HOME=/root /bin/bash -c '{env_prefix}./vps_datagen_worker.sh > /root/mahix_vps_worker/worker.log 2>&1' && "
        "sleep 3 && systemctl status mahix-datagen.service --no-pager | head -n 12 && cat /root/mahix_vps_worker/worker.log"
    )
    res = run_ssh(host, start_cmd, check=False)
    print("[VPS Deploy] Worker launched:\n" + (res.stdout or res.stderr))


def stage_sprt_assets(host: str, model_paths: list[str], include_uho: bool = False) -> None:
    bundle_path = PROJECT_ROOT / "dist" / "vps_sprt_assets.tar.gz"
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(bundle_path, "w:gz") as tar:
        if include_uho:
            uho = PROJECT_ROOT / "data" / "openings" / "UHO.epd"
            if uho.exists():
                tar.add(uho, arcname="data/openings/UHO.epd")
        for mp in model_paths:
            p = Path(mp)
            if not p.is_absolute():
                p = PROJECT_ROOT / p
            if p.exists():
                tar.add(p, arcname=f"models/{p.name}")
    upload_tar_paced(host, bundle_path)

    # Install persistent /etc/systemd/system/mahix-sprt.service template with MoveOverhead=50 hardcoded
    is_single_core = "YOUR_SINGLE_CORE_VPS_IP" in host
    cpu_affinity = "0" if is_single_core else "2 3"
    concurrency = 1 if is_single_core else 2
    tc_arg = "inf nodes=15000" if is_single_core else "8+0.08"
    dev_name = Path(model_paths[0]).name if len(model_paths) >= 1 else "mahix_nnue_scratch_gen3.bin"
    base_name = Path(model_paths[1]).name if len(model_paths) >= 2 else "mahix_nnue_scratch_gen2.bin"

    unit_cmd = (
        "cat > /etc/systemd/system/mahix-sprt.service << 'EOF'\n"
        "[Unit]\n"
        "Description=Mahix Fastchess SPRT Worker (Resource-Capped, MoveOverhead=50ms)\n"
        "After=network.target\n\n"
        "[Service]\n"
        "Type=simple\n"
        "WorkingDirectory=/root/mahix_vps_worker\n"
        "Nice=19\n"
        f"CPUAffinity={cpu_affinity}\n"
        "ExecStart=/root/mahix_vps_worker/fastchess \\\n"
        f"  -engine cmd=/root/mahix_vps_worker/mahix_uci name=Mahix_Dev option.EvalFile=/root/mahix_vps_worker/models/{dev_name} \\\n"
        f"  -engine cmd=/root/mahix_vps_worker/mahix_uci name=Mahix_Base option.EvalFile=/root/mahix_vps_worker/models/{base_name} \\\n"
        f"  -each tc={tc_arg} option.Hash=64 option.Threads=1 option.MoveOverhead=50 \\\n"
        "  -openings file=/root/mahix_vps_worker/data/openings/UHO.epd format=epd order=random \\\n"
        f"  -games 2 -rounds 2000 -repeat -recover -concurrency {concurrency} \\\n"
        "  -resign movecount=5 score=900 -draw movenumber=40 movecount=8 score=15 \\\n"
        "  -sprt elo0=0.0 elo1=10.0 alpha=0.05 beta=0.05 \\\n"
        "  -pgnout file=/root/mahix_vps_worker/sprt_games.pgn\n"
        "StandardOutput=truncate:/root/mahix_vps_worker/sprt_gen3_vs_gen2.log\n"
        "StandardError=inherit\n\n"
        "[Install]\n"
        "WantedBy=multi-user.target\n"
        "EOF\n"
        "systemctl daemon-reload"
    )
    run_ssh(host, unit_cmd, check=False)
    print(f"[VPS Deploy] Installed /etc/systemd/system/mahix-sprt.service (MoveOverhead=50) on {host}")


def stop_and_finalize(host: str) -> None:
    print(f"[VPS Stop] Stopping mahix-datagen.service and finalizing .tmp chunks on {host}...", flush=True)
    cmd = (
        "systemctl stop mahix-datagen.service 2>/dev/null || true; "
        "killall -q mahix_uci 2>/dev/null || true; "
        "for f in /root/mahix_vps_worker/chunks/*.tmp; do "
        "  if [ -e \"$f\" ]; then "
        "    grep -E '\\}$' \"$f\" > \"${f%.tmp}\" && rm -f \"$f\"; "
        "  fi; "
        "done; "
        "ls -lh /root/mahix_vps_worker/chunks"
    )
    res = run_ssh(host, cmd, check=False)
    print(res.stdout or res.stderr, flush=True)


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
        print(f"[VPS Sync] Pulling completed chunk {fname} (MTU-safe gzipped over SSH)...", flush=True)
        remote_py = (
            "import sys, time, gzip; "
            f"d = gzip.compress(open({remote_path!r}, 'rb').read(), compresslevel=9); "
            "[(sys.stdout.buffer.write(d[i:i+768]), sys.stdout.buffer.flush(), time.sleep(0.0025)) "
            "for i in range(0, len(d), 768)]"
        )
        dl_proc = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", host, f"python3 -c \"{remote_py}\""],
            capture_output=True,
            timeout=120,
        )
        if dl_proc.returncode != 0 or not dl_proc.stdout:
            print(f"[VPS Sync] Warning: failed to pull {fname}: {dl_proc.stderr.decode(errors='replace')}")
            continue

        try:
            raw_jsonl = gzip.decompress(dl_proc.stdout)
        except Exception as e:
            print(f"[VPS Sync] Warning: gzip decompress failed for {fname}: {e}")
            continue

        local_chunk.write_bytes(raw_jsonl)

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
        print(
            f"[VPS Sync] Merged {fname} ({len(raw_jsonl) / 1024:.1f} KB) into {local_out.name} "
            "and deleted remote copy on VPS.",
            flush=True,
        )

    return pulled


def main() -> None:
    parser = argparse.ArgumentParser(description="Deploy and sync resource-capped Mahix VPS datagen worker.")
    parser.add_argument(
        "--host",
        default="root@YOUR_VPS_IP,root@YOUR_SINGLE_CORE_VPS_IP",
        help="Comma-separated SSH user@host list for VPS nodes",
    )
    parser.add_argument("--deploy", action="store_true", help="Deploy C++ source, compile, and start worker on VPS")
    parser.add_argument("--code-only", action="store_true", help="Only upload C++ code & worker script (weights/book already on VPS)")
    parser.add_argument("--stop", action="store_true", help="Stop VPS workers and finalize active .tmp chunks before draining")
    parser.add_argument("--stage-sprt", nargs="*", default=None, help="Upload UHO.epd and optional model .bin paths to VPS nodes")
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

    hosts = [h.strip() for h in args.host.split(",") if h.strip()]

    if args.deploy:
        for h in hosts:
            deploy_worker(h, args.gdrive_remote, code_only=args.code_only)

    if args.stop:
        for h in hosts:
            stop_and_finalize(h)

    if args.stage_sprt is not None:
        for h in hosts:
            stage_sprt_assets(h, args.stage_sprt)
        return

    local_out = Path(args.out)
    gdrive_dir = Path(args.gdrive_local_dir) if args.gdrive_local_dir else None

    if args.sync_loop:
        print(f"[VPS Sync] Watching {hosts} every {args.interval}s -> {local_out}", flush=True)
        while True:
            for h in hosts:
                try:
                    sync_once(h, local_out, gdrive_dir)
                except Exception as e:
                    print(f"[VPS Sync] Error during sync poll on {h}: {e}", flush=True)
            time.sleep(args.interval)
    elif not args.deploy:
        for h in hosts:
            sync_once(h, local_out, gdrive_dir)


if __name__ == "__main__":
    main()
