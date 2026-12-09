#!/usr/bin/env python3
# Copyright (C) 2026 Amirhossein Haddadi
# SPDX-License-Identifier: GPL-3.0-only
"""Deploy, monitor, and archive the 4-engine Gen-4 Specialist Round-Robin on VPS 1 and VPS 2."""
import argparse
import base64
import gzip
import math
import re
import subprocess
import sys
import tarfile
from collections import defaultdict
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
from deploy_and_sync_vps import run_ssh, upload_tar_paced  # noqa: E402
from infra_config import get_primary_vps, is_single_core_host  # noqa: E402

ENGINES = [
    ("Mahix_Main", "mahix_nnue_scratch_gen4.bin"),
    ("Mahix_Tactical", "mahix_gen4_tactical.bin"),
    ("Mahix_Solid", "mahix_gen4_solid.bin"),
    ("Mahix_Endgame", "mahix_gen4_endgame.bin"),
]

_PRIMARY_VPS = get_primary_vps()
HOSTS = [("VPS 1 (tc=8+0.08, c=2)", _PRIMARY_VPS)] if _PRIMARY_VPS else []


def archive_and_pull_pgns(host: str, tag: str) -> None:
    out_dir = PROJECT_ROOT / "data" / "selfplay" / "vps_pgns"
    out_dir.mkdir(parents=True, exist_ok=True)
    host_slug = host.split("@")[-1].replace(".", "_")
    cmd = (
        "cd /root/mahix_vps_worker && "
        "if [ -s sprt_games.pgn ]; then cat sprt_games.pgn >> archive_sprt_games.pgn; fi && "
        "cat sprt_games.pgn rr_gen4_4way.pgn 2>/dev/null | gzip -c | base64 -w0"
    )
    res = run_ssh(host, cmd, check=False, timeout=60)
    b64 = (res.stdout or "").strip()
    if b64:
        try:
            raw = gzip.decompress(base64.b64decode(b64))
            dest = out_dir / f"{tag}_{host_slug}.pgn"
            dest.write_bytes(raw)
            print(f"[PGN Archive] Saved {len(raw)/1024:.1f} KB of games from {host} -> {dest}")
        except Exception as e:
            print(f"[PGN Archive] Warning on {host}: {e}")


def deploy_4way_rr(rounds: int = 100) -> None:
    if not HOSTS:
        raise SystemExit("No VPS host configured. Set vps_primary in configs/local_infra.json.")
    for label, host in HOSTS:
        archive_and_pull_pgns(host, "pre_rr_sprt")
        is_vps2 = is_single_core_host(host)
        # Only upload models not yet present on each host to minimize SSH transfer time
        needed = (
            ["models/mahix_gen4_tactical.bin", "models/mahix_gen4_endgame.bin"]
            if is_vps2
            else ["models/mahix_gen4_solid.bin", "models/mahix_gen4_endgame.bin"]
        )
        bundle_path = PROJECT_ROOT / "dist" / f"vps_rr_models_{'vps2' if is_vps2 else 'vps1'}.tar.gz"
        bundle_path.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(bundle_path, "w:gz") as tar:
            for mp in needed:
                p = PROJECT_ROOT / mp
                if not p.exists():
                    raise FileNotFoundError(f"Missing model file: {p}")
                tar.add(p, arcname=f"models/{p.name}")
        upload_tar_paced(host, bundle_path)

        cpu_affinity = "0" if is_vps2 else "1 2 3"
        concurrency = 1 if is_vps2 else 2
        tc_arg = "inf nodes=15000" if is_vps2 else "8+0.08"

        engine_lines = " \\\n".join(
            f"  -engine cmd=/root/mahix_vps_worker/mahix_uci name={ename} option.EvalFile=/root/mahix_vps_worker/models/{mfile}"
            for ename, mfile in ENGINES
        )
        unit_cmd = (
            "cat > /etc/systemd/system/mahix-sprt.service << 'EOF'\n"
            "[Unit]\n"
            "Description=Mahix 4-Way Gen-4 Specialist Round-Robin (Resource-Capped, MoveOverhead=50ms)\n"
            "After=network.target\n\n"
            "[Service]\n"
            "Type=simple\n"
            "WorkingDirectory=/root/mahix_vps_worker\n"
            "Nice=19\n"
            f"CPUAffinity={cpu_affinity}\n"
            "ExecStart=/root/mahix_vps_worker/fastchess \\\n"
            f"{engine_lines} \\\n"
            f"  -each tc={tc_arg} option.Hash=64 option.Threads=1 option.MoveOverhead=50 \\\n"
            "  -openings file=/root/mahix_vps_worker/data/openings/UHO.epd format=epd order=random \\\n"
            f"  -tournament roundrobin -games 2 -rounds {rounds} -repeat -recover -concurrency {concurrency} \\\n"
            "  -resign movecount=5 score=900 -draw movenumber=40 movecount=8 score=15 \\\n"
            "  -pgnout file=/root/mahix_vps_worker/rr_gen4_4way.pgn\n"
            "StandardOutput=truncate:/root/mahix_vps_worker/rr_gen4_4way.log\n"
            "StandardError=inherit\n\n"
            "[Install]\n"
            "WantedBy=multi-user.target\n"
            "EOF\n"
            "rm -f /root/mahix_vps_worker/rr_gen4_4way.pgn && "
            "systemctl daemon-reload && systemctl restart mahix-sprt.service && sleep 2 && systemctl is-active mahix-sprt.service"
        )
        res = run_ssh(host, unit_cmd, check=False, timeout=45)
        print(f"[RR Deploy] {label} ({host}): {(res.stdout or res.stderr).strip()}")


def score_to_elo(pct: float) -> float:
    p = max(1e-4, min(1.0 - 1e-4, pct))
    return -400.0 * math.log10(1.0 / p - 1.0)


def parse_rr_lines(lines: list[str]):
    stats = {name: {"w": 0, "d": 0, "l": 0, "to": 0} for name, _ in ENGINES}
    h2h = defaultdict(lambda: [0, 0, 0])  # (e1, e2) -> [w1, d, l1]
    total_games = 0
    for ln in lines:
        m = re.search(
            r"Finished game (\d+) \((Mahix_\w+) vs (Mahix_\w+)\): (1-0|0-1|1/2-1/2)(.*)",
            ln,
        )
        if not m:
            continue
        p1, p2, res, tail = m.group(2), m.group(3), m.group(4), m.group(5)
        if p1 not in stats or p2 not in stats:
            continue
        total_games += 1
        if "loses on time" in tail:
            if res == "1-0":
                stats[p2]["to"] += 1
            elif res == "0-1":
                stats[p1]["to"] += 1
        if res == "1/2-1/2":
            stats[p1]["d"] += 1
            stats[p2]["d"] += 1
            h2h[(p1, p2)][1] += 1
            h2h[(p2, p1)][1] += 1
        elif res == "1-0":
            stats[p1]["w"] += 1
            stats[p2]["l"] += 1
            h2h[(p1, p2)][0] += 1
            h2h[(p2, p1)][2] += 1
        else:
            stats[p2]["w"] += 1
            stats[p1]["l"] += 1
            h2h[(p2, p1)][0] += 1
            h2h[(p1, p2)][2] += 1
    return total_games, stats, h2h


def print_table(title: str, total_games: int, stats: dict, h2h: dict) -> None:
    print(f"\n=== {title} ({total_games} games played) ===")
    rows = []
    for name, _ in ENGINES:
        s = stats[name]
        g = s["w"] + s["d"] + s["l"]
        pts = s["w"] + 0.5 * s["d"]
        pct = pts / max(1, g)
        elo = score_to_elo(pct) if g > 0 else 0.0
        rows.append((pts, pct, elo, name, g, s["w"], s["d"], s["l"], s["to"]))
    rows.sort(key=lambda x: (x[1], x[0]), reverse=True)
    for rank, (pts, pct, elo, name, g, w, d, l, to) in enumerate(rows, 1):
        # Head-to-head vs Mahix_Main
        mw, md, ml = h2h[(name, "Mahix_Main")]
        mg = mw + md + ml
        m_str = f"{mw + 0.5*md:.1f}/{mg} ({score_to_elo((mw + 0.5*md)/mg):+.1f} Elo)" if (mg > 0 and name != "Mahix_Main") else "---"
        print(
            f"  #{rank} {name:<15} | {pts:5.1f}/{g:<3} ({pct*100:5.1f}%) | "
            f"+{w:<3} ={d:<3} -{l:<3} | Field Elo: {elo:+6.1f} | vs Main: {m_str} | TO: {to}"
        )


def check_status(pull_pgn: bool = False) -> None:
    if not HOSTS:
        print("No VPS host configured. Set vps_primary in configs/local_infra.json.")
        return
    all_lines = []
    for label, host in HOSTS:
        cmd = [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=20",
            host,
            "grep 'Finished game' /root/mahix_vps_worker/rr_gen4_4way.log 2>/dev/null | gzip -c | base64 -w0",
        ]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=45)
            b64 = (r.stdout or "").strip()
            lines = gzip.decompress(base64.b64decode(b64)).decode("utf-8", "replace").splitlines() if b64 else []
        except Exception as e:
            print(f"{label}: SSH error: {e}")
            continue
        tot, stats, h2h = parse_rr_lines(lines)
        print_table(label, tot, stats, h2h)
        all_lines.extend(lines)
        if pull_pgn:
            archive_and_pull_pgns(host, "rr_gen4_4way")

    tot_all, stats_all, h2h_all = parse_rr_lines(all_lines)
    print_table("COMBINED 4-WAY CROSSTABLE (VPS 1 + VPS 2)", tot_all, stats_all, h2h_all)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--deploy", action="store_true", help="Archive prior PGNs, upload missing models, and start 4-way RR")
    parser.add_argument("--rounds", type=int, default=100, help="Rounds per pairing (default 100 = 1200 games)")
    parser.add_argument("--pull-pgn", action="store_true", help="Pull PGN files locally to data/selfplay/vps_pgns/")
    args = parser.parse_args()
    if args.deploy:
        deploy_4way_rr(rounds=args.rounds)
    else:
        check_status(pull_pgn=args.pull_pgn)


if __name__ == "__main__":
    main()
