#!/usr/bin/env python3
"""
deploy_and_sync_vps.py — Deploy resource-capped Gen-4 worker (`mahix_nnue_scratch_gen3.bin` + MNN8/rescore)
to Linux VPS nodes (`YOUR_VPS_IP` and `YOUR_SINGLE_CORE_VPS_IP`), coordinate distributed depth-7 re-scoring
of `data/selfplay/gen2.jsonl` -> `data/selfplay/gen2_rescored_by_gen3.jsonl`, and continuously pull + delete
completed `gen4_vps_*.jsonl` self-play chunks so VPS disk usage stays ~0 MB.

Uses MTU-safe paced tar/gzip streaming over SSH (instead of scp/sftp) so transfers never stall
over links with smaller Path MTU.

Usage:
  python scripts/deploy_and_sync_vps.py --deploy
  python scripts/deploy_and_sync_vps.py --sync-loop
"""

import argparse
import gzip
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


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
    print(f"[VPS Deploy] Streaming {tar_gz_path.name} ({total / 1024:.1f} KB) to {host} via MTU-safe paced SSH...")
    proc = subprocess.Popen(
        [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=10",
            host,
            f"mkdir -p {remote_dir}/chunks {remote_dir}/rescore_in {remote_dir}/rescore_out && tar -xzf - -C {remote_dir}",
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
    print(f"[VPS Deploy] Bundle extracted successfully on {host}!")


def upload_gzip_bytes_paced(host: str, raw_bytes: bytes, remote_final_path: str) -> None:
    comp = gzip.compress(raw_bytes, compresslevel=9)
    total = len(comp)
    remote_tmp = f"{remote_final_path}.uploading"
    proc = subprocess.Popen(
        [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=15",
            host,
            f"mkdir -p $(dirname {remote_final_path}) /root/mahix_vps_worker/rescore_out && gzip -d > {remote_tmp} && mv {remote_tmp} {remote_final_path}",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None
    chunk_size = 768
    for i in range(0, total, chunk_size):
        proc.stdin.write(comp[i : i + chunk_size])
        proc.stdin.flush()
        time.sleep(0.0025)
    proc.stdin.close()
    _, err = proc.communicate(timeout=90)
    if proc.returncode != 0:
        raise RuntimeError(f"Gzip upload to {host}:{remote_final_path} failed: {err.decode(errors='replace')}")


def download_gzip_bytes_paced(host: str, remote_path: str) -> bytes | None:
    remote_py = (
        "import sys, time, gzip; "
        f"d = gzip.compress(open({remote_path!r}, 'rb').read(), compresslevel=9); "
        "[(sys.stdout.buffer.write(d[i:i+1024]), sys.stdout.buffer.flush(), time.sleep(0.001)) "
        "for i in range(0, len(d), 1024)]"
    )
    dl_proc = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", host, f"python3 -c \"{remote_py}\""],
        capture_output=True,
        timeout=360,
    )
    if dl_proc.returncode != 0 or not dl_proc.stdout:
        print(f"[VPS Sync] Warning: failed to pull {host}:{remote_path}: {dl_proc.stderr.decode(errors='replace')}")
        return None
    try:
        return gzip.decompress(dl_proc.stdout)
    except Exception as e:
        print(f"[VPS Sync] Warning: gzip decompress failed for {host}:{remote_path}: {e}")
        return None


def deploy_worker(host: str, gdrive_remote: str = "", code_only: bool = False) -> None:
    bundle_path = PROJECT_ROOT / "dist" / ("vps_code.tar.gz" if code_only else "vps_bundle.tar.gz")
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[VPS Deploy] Packing {'C++20 engine core only' if code_only else 'full Gen-4 worker bundle'}...")
    sh_path = PROJECT_ROOT / "scripts" / "vps_datagen_worker.sh"
    sh_path.write_bytes(sh_path.read_bytes().replace(b"\r\n", b"\n"))
    with tarfile.open(bundle_path, "w:gz") as tar:
        tar.add(PROJECT_ROOT / "native" / "mahix_m18_core", arcname="native/mahix_m18_core")
        if not code_only:
            tar.add(
                PROJECT_ROOT / "models" / "mahix_nnue_scratch_gen3.bin",
                arcname="models/mahix_nnue_scratch_gen3.bin",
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
        "systemctl stop mahix-sprt.service 2>/dev/null || true && "
        "systemctl stop mahix-datagen.service 2>/dev/null || true && "
        "systemctl reset-failed mahix-datagen.service 2>/dev/null || true && "
        "killall -q fastchess mahix_uci 2>/dev/null || true && "
        "chmod +x vps_datagen_worker.sh && "
        f"systemd-run --unit=mahix-datagen --working-directory=/root/mahix_vps_worker --setenv=HOME=/root /bin/bash -c '{env_prefix}./vps_datagen_worker.sh > /root/mahix_vps_worker/worker.log 2>&1' && "
        "sleep 4 && systemctl status mahix-datagen.service --no-pager | head -n 10 && tail -n 10 /root/mahix_vps_worker/worker.log"
    )
    res = run_ssh(host, start_cmd, check=False, timeout=45)
    print(f"[VPS Deploy] Worker launched on {host}:\n" + (res.stdout or res.stderr))


def stage_sprt_assets(
    host: str,
    model_paths: list[str],
    include_uho: bool = False,
    tc_override: str = "",
    rounds: int = 2000,
    upload_dev_only: bool = False,
    dev_uci_opts: str = "",
) -> None:
    if model_paths or include_uho:
        bundle_path = PROJECT_ROOT / "dist" / "vps_sprt_assets.tar.gz"
        bundle_path.parent.mkdir(parents=True, exist_ok=True)
        paths_to_upload = model_paths[:1] if upload_dev_only else model_paths
        with tarfile.open(bundle_path, "w:gz") as tar:
            if include_uho:
                uho = PROJECT_ROOT / "data" / "openings" / "UHO.epd"
                if uho.exists():
                    tar.add(uho, arcname="data/openings/UHO.epd")
            for mp in paths_to_upload:
                p = Path(mp)
                if not p.is_absolute():
                    p = PROJECT_ROOT / p
                if p.exists():
                    tar.add(p, arcname=f"models/{p.name}")
        upload_tar_paced(host, bundle_path)

    is_single_core = "YOUR_SINGLE_CORE_VPS_IP" in host
    cpu_affinity = "0" if is_single_core else "1 2 3"
    concurrency = 1 if is_single_core else 2
    tc_arg = tc_override if tc_override else ("inf nodes=15000" if is_single_core else "8+0.08")
    dev_name = Path(model_paths[0]).name if len(model_paths) >= 1 else "mahix_nnue_scratch_gen5.bin"
    base_name = Path(model_paths[1]).name if len(model_paths) >= 2 else dev_name
    sprt_line = "  -sprt elo0=0.0 elo1=10.0 alpha=0.05 beta=0.05 \\\n" if rounds >= 500 else ""
    extra_dev = f" {dev_uci_opts.strip()}" if dev_uci_opts.strip() else ""

    unit_cmd = (
        "systemctl stop mahix-datagen.service 2>/dev/null || true && "
        "systemctl stop mahix-sprt.service 2>/dev/null || true && "
        "killall -q fastchess mahix_uci 2>/dev/null || true && "
        "cp -f /root/mahix_vps_worker/models/mahix_gen5_master.bin /root/mahix_vps_worker/models/mahix_nnue_scratch_gen5.bin 2>/dev/null || true && "
        "mv -f /root/mahix_vps_worker/sprt_games.pgn /root/mahix_vps_worker/archive_sprt_prev.pgn 2>/dev/null || true && "
        "cat > /etc/systemd/system/mahix-sprt.service << 'EOF'\n"
        "[Unit]\n"
        "Description=Mahix Fastchess SPRT Worker (Resource-Capped, MoveOverhead=150ms)\n"
        "After=network.target\n\n"
        "[Service]\n"
        "Type=simple\n"
        "WorkingDirectory=/root/mahix_vps_worker\n"
        "Nice=19\n"
        f"CPUAffinity={cpu_affinity}\n"
        "ExecStart=/root/mahix_vps_worker/fastchess \\\n"
        f"  -engine cmd=/root/mahix_vps_worker/mahix_uci name=Mahix_Dev option.EvalFile=/root/mahix_vps_worker/models/{dev_name}{extra_dev} \\\n"
        f"  -engine cmd=/root/mahix_vps_worker/mahix_uci name=Mahix_Base option.EvalFile=/root/mahix_vps_worker/models/{base_name} \\\n"
        f"  -each tc={tc_arg} option.Hash=64 option.Threads=1 option.MoveOverhead=150 option.RFPImproving=62 option.RFPNonImproving=84 option.AspirationDelta=14 option.FutilityBase=72 option.FutilitySlope=72 option.FutilityImprovingSlope=94 option.RazorMargin=270 option.NMPDivisor=180 \\\n"
        "  -openings file=/root/mahix_vps_worker/data/openings/UHO.epd format=epd order=random \\\n"
        f"  -games 2 -rounds {rounds} -repeat -recover -concurrency {concurrency} \\\n"
        "  -resign movecount=5 score=900 -draw movenumber=40 movecount=8 score=15 \\\n"
        f"{sprt_line}"
        "  -pgnout file=/root/mahix_vps_worker/sprt_games.pgn\n"
        "StandardOutput=truncate:/root/mahix_vps_worker/sprt_gen4_vs_gen3.log\n"
        "StandardError=inherit\n\n"
        "[Install]\n"
        "WantedBy=multi-user.target\n"
        "EOF\n"
        "systemctl daemon-reload && systemctl restart mahix-sprt.service && sleep 2 && systemctl is-active mahix-sprt.service"
    )
    res = run_ssh(host, unit_cmd, check=False)
    print(f"[VPS Deploy] Installed and started mahix-sprt.service (tc={tc_arg}, rounds={rounds}, concurrency={concurrency}) on {host}: {(res.stdout or '').strip()}")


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
        "ls -1 ~/mahix_vps_worker/chunks/gen*_vps_*.jsonl 2>/dev/null | head -n 8 || true",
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
        print(f"[VPS Sync] Pulling completed chunk {fname} from {host} (MTU-safe gzipped over SSH)...", flush=True)
        raw_jsonl = download_gzip_bytes_paced(host, remote_path)
        if raw_jsonl is None:
            continue

        # Validate full JSONL integrity on every non-empty line BEFORE merging or deleting the remote chunk
        try:
            decoded_lines = [ln for ln in raw_jsonl.decode("utf-8").splitlines() if ln.strip()]
            if not decoded_lines:
                print(f"[VPS Sync] Warning: empty chunk {fname} on {host}; skipping remote delete.", flush=True)
                continue
            for ln in decoded_lines:
                obj = json.loads(ln)
                if "fen" not in obj or "cp" not in obj or "wdl" not in obj:
                    raise ValueError("Missing required fen/cp/wdl keys")
        except Exception as e:
            print(f"[VPS Sync] Warning: JSONL validation failed for {fname} from {host} ({e}); keeping remote file intact.", flush=True)
            continue

        local_chunk.write_bytes(raw_jsonl)

        with open(local_chunk, "rb") as src, open(local_out, "ab") as dst:
            shutil.copyfileobj(src, dst)

        if gdrive_dir is not None:
            gdrive_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(local_chunk, gdrive_dir / fname)

        local_chunk.unlink(missing_ok=True)
        run_ssh(host, f"rm -f {remote_path}", check=False)
        pulled += 1
        print(
            f"[VPS Sync] Merged {fname} ({len(raw_jsonl) / 1024:.1f} KB) into {local_out.name} "
            f"and deleted remote copy on {host}.",
            flush=True,
        )

    return pulled


class DistributedRescoreCoordinator:
    """
    Coordinates Phase 1.1 across VPS 1 & VPS 2 with zero local compute:
      - Streams `50,000`-line slices of `data/selfplay/gen2.jsonl` to `~/mahix_vps_worker/rescore_in/chunk_XXXX.jsonl`
      - Collects completed depth-7 re-scored chunks from `~/mahix_vps_worker/rescore_out/chunk_XXXX.jsonl`
      - Merges completed chunks in strict sequential order into `data/selfplay/gen2_rescored_by_gen3.jsonl`
    """

    def __init__(self, src_jsonl: Path, out_jsonl: Path, chunk_lines: int = 50000):
        self.src_jsonl = src_jsonl
        self.out_jsonl = out_jsonl
        self.chunk_lines = chunk_lines
        self.state_dir = out_jsonl.parent / ".rescore_state"
        self.done_dir = self.state_dir / "done"
        self.state_file = self.state_dir / "state.json"
        self.done_dir.mkdir(parents=True, exist_ok=True)
        self.state = self._load_state()

    def _load_state(self) -> dict:
        if self.state_file.exists():
            try:
                return json.loads(self.state_file.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {
            "next_chunk_id": 0,
            "next_byte_offset": 0,
            "next_merge_id": 0,
            "eof_reached": False,
            "in_flight": {},  # chunk_name -> host
        }

    def _save_state(self) -> None:
        self.state_file.write_text(json.dumps(self.state, indent=2), encoding="utf-8")

    def _read_next_chunk_bytes(self) -> tuple[str, bytes] | None:
        if self.state["eof_reached"] or not self.src_jsonl.exists():
            return None
        cid = self.state["next_chunk_id"]
        offset = self.state["next_byte_offset"]
        lines = []
        with open(self.src_jsonl, "rb") as f:
            f.seek(offset)
            for _ in range(self.chunk_lines):
                line = f.readline()
                if not line:
                    self.state["eof_reached"] = True
                    break
                lines.append(line)
            new_offset = f.tell()
        if not lines:
            self.state["eof_reached"] = True
            self._save_state()
            return None
        self.state["next_chunk_id"] = cid + 1
        self.state["next_byte_offset"] = new_offset
        self._save_state()
        cname = f"chunk_{cid:04d}.jsonl"
        raw = b"".join(lines)
        (self.state_dir / cname).write_bytes(raw)
        return cname, raw

    def _merge_ready_chunks(self) -> None:
        while True:
            mid = self.state["next_merge_id"]
            cname = f"chunk_{mid:04d}.jsonl"
            done_path = self.done_dir / cname
            if not done_path.exists():
                break
            with open(done_path, "rb") as src, open(self.out_jsonl, "ab") as dst:
                shutil.copyfileobj(src, dst)
            done_path.unlink(missing_ok=True)
            (self.state_dir / cname).unlink(missing_ok=True)
            self.state["next_merge_id"] = mid + 1
            self._save_state()
            print(
                f"[VPS Rescore] Appended {cname} into {self.out_jsonl.name} "
                f"(merged {self.state['next_merge_id']} chunks = ~{self.state['next_merge_id'] * self.chunk_lines:,d} positions)",
                flush=True,
            )

    def step(self, hosts: list[str]) -> None:
        if not self.src_jsonl.exists():
            return
        if self.state["eof_reached"] and not self.state["in_flight"] and not list(self.done_dir.glob("chunk_*.jsonl")):
            return

        for host in hosts:
            try:
                res = run_ssh(
                    host,
                    "ls -1 /root/mahix_vps_worker/rescore_out/chunk_*.jsonl 2>/dev/null || true",
                    check=False,
                )
                ready_files = [l.strip() for l in res.stdout.splitlines() if l.strip().endswith(".jsonl")]
                for rpath in ready_files:
                    cname = os.path.basename(rpath)
                    print(f"[VPS Rescore] Pulling completed re-scored {cname} from {host}...", flush=True)
                    raw = download_gzip_bytes_paced(host, rpath)
                    if raw is not None and len(raw) > 0:
                        (self.done_dir / cname).write_bytes(raw)
                        self.state["in_flight"].pop(cname, None)
                        self._save_state()
                        print(f"[VPS Rescore] Downloaded {cname} ({len(raw) / 1024:.1f} KB) from {host}.", flush=True)
                        run_ssh(host, f"rm -f {rpath}", check=False)
            except Exception as e:
                print(f"[VPS Rescore] Poll error on {host}: {e}", flush=True)

        self._merge_ready_chunks()

        # Prune any already-merged chunks from in_flight
        for cname in list(self.state["in_flight"].keys()):
            try:
                cid = int(cname.replace("chunk_", "").replace(".jsonl", ""))
                if cid < self.state["next_merge_id"]:
                    self.state["in_flight"].pop(cname, None)
                    (self.state_dir / cname).unlink(missing_ok=True)
                    (self.done_dir / cname).unlink(missing_ok=True)
            except Exception:
                pass
        self._save_state()

        # Check queue depth per host and feed new chunks if needed
        for host in hosts:
            max_q = 4 if "YOUR_SINGLE_CORE_VPS_IP" in host else 12
            try:
                res = run_ssh(
                    host,
                    "ls -1 /root/mahix_vps_worker/rescore_in/chunk_*.jsonl /root/mahix_vps_worker/rescore_out/chunk_* 2>/dev/null || true",
                    check=False,
                )
                active_on_host = list(
                    {
                        os.path.basename(l.strip()).replace(".tmp", "")
                        for l in res.stdout.splitlines()
                        if l.strip() and "chunk_" in l
                    }
                )

                # Re-upload any chunk that was marked in_flight for this host but is missing remotely and not done locally
                for cname, assigned_host in list(self.state["in_flight"].items()):
                    cid = int(cname.replace("chunk_", "").replace(".jsonl", ""))
                    if (
                        cid >= self.state["next_merge_id"]
                        and assigned_host == host
                        and cname not in active_on_host
                        and not (self.done_dir / cname).exists()
                    ):
                        cached = self.state_dir / cname
                        if cached.exists():
                            print(f"[VPS Rescore] Re-uploading missing in-flight {cname} to {host}...", flush=True)
                            upload_gzip_bytes_paced(host, cached.read_bytes(), f"/root/mahix_vps_worker/rescore_in/{cname}")
                            active_on_host.append(cname)

                while len(active_on_host) < max_q:
                    nxt = self._read_next_chunk_bytes()
                    if nxt is None:
                        break
                    cname, raw = nxt
                    print(
                        f"[VPS Rescore] Uploading {cname} ({len(raw) / 1024:.1f} KB raw) to {host} for depth-7 re-scoring...",
                        flush=True,
                    )
                    upload_gzip_bytes_paced(host, raw, f"/root/mahix_vps_worker/rescore_in/{cname}")
                    self.state["in_flight"][cname] = host
                    self._save_state()
                    active_on_host.append(cname)
                    print(f"[VPS Rescore] Queued {cname} on {host}.", flush=True)
            except Exception as e:
                print(f"[VPS Rescore] Feed error on {host}: {e}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Deploy and sync resource-capped Mahix Gen-4 & Rescore VPS workers.")
    parser.add_argument(
        "--host",
        default="root@YOUR_VPS_IP,root@YOUR_SINGLE_CORE_VPS_IP",
        help="Comma-separated SSH user@host list for VPS nodes",
    )
    parser.add_argument("--deploy", action="store_true", help="Deploy C++ source, Gen-3 weights, compile, and start worker on VPS")
    parser.add_argument("--code-only", action="store_true", help="Only upload C++ code & worker script (weights/book already on VPS)")
    parser.add_argument("--stop", action="store_true", help="Stop VPS workers and finalize active .tmp chunks before draining")
    parser.add_argument("--stage-sprt", nargs="*", default=None, help="Upload UHO.epd and optional model .bin paths to VPS nodes")
    parser.add_argument("--sprt-tc", default="", help="Override fastchess tc= argument for --stage-sprt")
    parser.add_argument("--sprt-rounds", type=int, default=2000, help="Number of 2-game rounds for --stage-sprt")
    parser.add_argument("--upload-dev-only", action="store_true", help="Only upload the first model in --stage-sprt")
    parser.add_argument("--dev-uci-opts", default="", help="Extra UCI option.X=Y flags for Mahix_Dev in --stage-sprt")
    parser.add_argument("--sync-loop", action="store_true", help="Continuously coordinate depth-7 rescore and pull Gen-4 chunks")
    parser.add_argument("--no-rescore", action="store_true", help="Skip gen2.jsonl depth-7 re-scoring feeder")
    parser.add_argument("--interval", type=int, default=60, help="Seconds between chunk polls in --sync-loop")
    parser.add_argument(
        "--out",
        default=str(PROJECT_ROOT / "data" / "selfplay" / "gen4_vps.jsonl"),
        help="Local JSONL file to append pulled Gen-4 VPS chunks into",
    )
    parser.add_argument(
        "--rescore-src",
        default=str(PROJECT_ROOT / "data" / "selfplay" / "gen2.jsonl"),
        help="Local JSONL file of Gen-1 FENs to re-score with Gen-3 on VPS nodes",
    )
    parser.add_argument(
        "--rescore-out",
        default=str(PROJECT_ROOT / "data" / "selfplay" / "gen2_rescored_by_gen3.jsonl"),
        help="Local output JSONL path for Gen-3 re-scored FENs",
    )
    parser.add_argument("--gdrive-remote", default="", help="Optional rclone remote on VPS (e.g. gdrive:mahix_gen4)")
    parser.add_argument("--gdrive-local-dir", default="", help="Optional local Google Drive folder path")
    args = parser.parse_args()

    hosts = [h.strip() for h in args.host.split(",") if h.strip()]
    local_out = Path(args.out)
    gdrive_dir = Path(args.gdrive_local_dir) if args.gdrive_local_dir else None
    rescorer = (
        None
        if (args.no_rescore or args.stop or args.stage_sprt is not None)
        else DistributedRescoreCoordinator(Path(args.rescore_src), Path(args.rescore_out), chunk_lines=50000)
    )

    if args.deploy:
        if rescorer is not None:
            rescorer.step(hosts)
        for h in hosts:
            deploy_worker(h, args.gdrive_remote, code_only=args.code_only)

    if args.stop:
        for h in hosts:
            stop_and_finalize(h)

    if args.stage_sprt is not None:
        for h in hosts:
            stage_sprt_assets(
                h,
                args.stage_sprt,
                tc_override=args.sprt_tc,
                rounds=args.sprt_rounds,
                upload_dev_only=args.upload_dev_only,
                dev_uci_opts=args.dev_uci_opts,
            )
        return

    if args.sync_loop:
        print(f"[VPS Sync] Watching {hosts} every {args.interval}s -> {local_out}", flush=True)
        while True:
            if rescorer is not None:
                rescorer.step(hosts)
            for h in hosts:
                try:
                    sync_once(h, local_out, gdrive_dir)
                except Exception as e:
                    print(f"[VPS Sync] Error during sync poll on {h}: {e}", flush=True)
            time.sleep(args.interval)
    elif not args.deploy:
        if rescorer is not None:
            rescorer.step(hosts)
        for h in hosts:
            sync_once(h, local_out, gdrive_dir)


if __name__ == "__main__":
    main()
