#!/usr/bin/env python3
# Copyright (C) 2026 Amirhossein Haddadi
# SPDX-License-Identifier: GPL-3.0-only
"""
scripts/run_sprt.py — Official fastchess SPRT Testing Harness for Mahix
with Multi-Node (Local + VPS) Pentanomial Aggregation & Statistical Early Stopping.

Features:
  1. Single-node or Multi-node (`--remote-hosts root@<vps-host>`) execution with `option.MoveOverhead=50` hardcoded on VPS workers.
  2. Streams local `fastchess` output and polls remote VPS `mahix-sprt.service` logs to
     aggregate Pentanomial `[LL, LD, DD+WL, WD, WW]`, W/L/D, and LLR across all nodes in real time.
  3. Automatically breaks and stops all local + remote workers strictly when combined Pentanomial
     SPRT LLR crosses `[-2.94, +2.94]` (`H0` or `H1` accepted, `elo0=0, elo1=10, alpha=0.05, beta=0.05`),
     avoiding repeated-significance peeking bias from fixed-LOS stopping.
"""

import argparse
import math
import os
import re
import subprocess
import sys
import threading
import time
from typing import Dict, List, Optional, Tuple

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if os.path.dirname(os.path.abspath(__file__)) not in sys.path:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from infra_config import is_single_core_host  # noqa: E402

FASTCHESS_EXE = os.path.join(PROJECT_ROOT, "tools", "fastchess", "fastchess.exe")
DEFAULT_BOOK = os.path.join(PROJECT_ROOT, "data", "openings", "UHO.epd")

PTNML_RE = re.compile(r"Ptnml\(0-2\):\s*\[(\d+),\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\]")
GAMES_RE = re.compile(r"Games:\s*(\d+),\s*Wins:\s*(\d+),\s*Losses:\s*(\d+),\s*Draws:\s*(\d+)")
LLR_RE = re.compile(r"LLR:\s*([+-]?\d+(?:\.\d+)?)")


def compute_pentanomial_stats(ptnml: List[int], elo0: float = 0.0) -> Tuple[int, float, float, float, float]:
    """
    Given pentanomial pair counts [LL, LD, DD+WL, WD, WW], returns:
      (total_games, score_pct, elo_diff, elo_95ci, los_pct)
    """
    n_pairs = sum(ptnml)
    if n_pairs <= 0:
        return 0, 50.0, 0.0, 0.0, 50.0

    weights = [0.0, 0.25, 0.5, 0.75, 1.0]
    mean_pair = sum(c * w for c, w in zip(ptnml, weights)) / n_pairs
    var_pair = sum(c * ((w - mean_pair) ** 2) for c, w in zip(ptnml, weights)) / n_pairs
    se_mean = math.sqrt(max(1e-12, var_pair / n_pairs))

    clamped_mu = max(1e-4, min(1.0 - 1e-4, mean_pair))
    elo = -400.0 * math.log10(1.0 / clamped_mu - 1.0)

    # Delta-method 95% CI in Elo
    deriv = 400.0 / (math.log(10.0) * clamped_mu * (1.0 - clamped_mu))
    elo_95ci = 1.95996 * se_mean * deriv

    # Line of Superiority (LOS) relative to elo0
    mu0 = 1.0 / (1.0 + 10.0 ** (-elo0 / 400.0))
    z = (mean_pair - mu0) / se_mean
    los_pct = 50.0 * (1.0 + math.erf(z / math.sqrt(2.0)))

    return n_pairs * 2, mean_pair * 100.0, elo, elo_95ci, los_pct


def compute_pentanomial_llr(
    ptnml: List[int],
    elo0: float = 0.0,
    elo1: float = 10.0,
    model: str = "normalized",
) -> float:
    """
    Computes Fishtest / fastchess exact constrained-MLE Pentanomial LLR from [LL, LD, DD+WL, WD, WW].
    Defaults to `model="normalized"` (nElo, matching fastchess `-sprt` default), with `model="logistic"` also supported.
    """
    n_pairs = sum(ptnml)
    if n_pairs <= 0:
        return 0.0

    # Regularize zero counts slightly (Fishtest Laplace smoothing 1e-3 / 5) so boundary support stays well-defined
    eps = 1e-6
    tot = float(n_pairs) + 5.0 * eps
    p = [(float(c) + eps) / tot for c in ptnml]
    xs = [0.0, 0.25, 0.5, 0.75, 1.0]

    def _mle_fixed_mean(p_emp: List[float], mu_target: float) -> List[float]:
        # Solve sum_i p_i * (x_i - mu) / (1 + lam * (x_i - mu)) = 0
        diffs = [x - mu_target for x in xs]
        min_d = min(diffs)
        max_d = max(diffs)
        lo = (-1.0 / max_d) + 1e-9
        hi = (-1.0 / min_d) - 1e-9
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            g = sum(pi * di / (1.0 + mid * di) for pi, di in zip(p_emp, diffs))
            if g > 0.0:
                lo = mid
            else:
                hi = mid
        lam = 0.5 * (lo + hi)
        q = [pi / (1.0 + lam * di) for pi, di in zip(p_emp, diffs)]
        s = sum(q)
        return [qi / s for qi in q]

    def _mle_normalized(p_emp: List[float], nelo: float) -> List[float]:
        # t = (mu_q - 0.5) / sigma_q where nElo = (800 / (ln(10) * sqrt(2))) * t
        nelo_scale = 800.0 / (math.log(10.0) * math.sqrt(2.0))
        t = nelo / nelo_scale
        mu_q = sum(pi * xi for pi, xi in zip(p_emp, xs))
        var_q = max(1e-9, sum(pi * ((xi - mu_q) ** 2) for pi, xi in zip(p_emp, xs)))
        sig_q = math.sqrt(var_q)
        q = list(p_emp)
        for _ in range(12):
            # Gradient of constraint F(q) = (mu_q - 0.5) - t * sigma_q on simplex tangent space:
            psi = [
                (xi - mu_q) - (0.5 * t / sig_q) * (((xi - mu_q) ** 2) - var_q)
                for xi in xs
            ]
            # Shift psi so sum_i q_i * psi_i == 0, then solve F(q(lam)) == 0
            mean_psi = sum(qi * ps for qi, ps in zip(q, psi))
            psi = [ps - mean_psi for ps in psi]
            min_ps = min(psi)
            max_ps = max(psi)
            if max_ps <= 1e-12 or min_ps >= -1e-12:
                break
            lo = (-1.0 / max_ps) * 0.999999
            hi = (-1.0 / min_ps) * 0.999999
            for _ in range(50):
                mid = 0.5 * (lo + hi)
                q_try = [pi / (1.0 + mid * ps) for pi, ps in zip(p_emp, psi)]
                z_sum = sum(q_try)
                q_try = [qt / z_sum for qt in q_try]
                m_try = sum(qt * xi for qt, xi in zip(q_try, xs))
                v_try = max(1e-12, sum(qt * ((xi - m_try) ** 2) for qt, xi in zip(q_try, xs)))
                f_val = (m_try - 0.5) - t * math.sqrt(v_try)
                if f_val > 0.0:
                    lo = mid
                else:
                    hi = mid
            lam = 0.5 * (lo + hi)
            q = [pi / (1.0 + lam * ps) for pi, ps in zip(p_emp, psi)]
            z_sum = sum(q)
            q = [qi / z_sum for qi in q]
            mu_q = sum(qi * xi for qi, xi in zip(q, xs))
            var_q = max(1e-9, sum(qi * ((xi - mu_q) ** 2) for qi, xi in zip(q, xs)))
            sig_q = math.sqrt(var_q)
        return q

    if model == "logistic":
        mu0 = 1.0 / (1.0 + 10.0 ** (-elo0 / 400.0))
        mu1 = 1.0 / (1.0 + 10.0 ** (-elo1 / 400.0))
        q0 = _mle_fixed_mean(p, mu0)
        q1 = _mle_fixed_mean(p, mu1)
    else:
        q0 = _mle_normalized(p, elo0)
        q1 = _mle_normalized(p, elo1)

    return float(n_pairs) * sum(
        pi * math.log(max(1e-15, q1i) / max(1e-15, q0i))
        for pi, q0i, q1i in zip(p, q0, q1)
    )


def parse_fastchess_text(text: str) -> Tuple[List[int], List[int], float]:
    """Returns latest (wld=[games, W, L, D], ptnml=[LL,LD,DD,WD,WW], llr) found in text."""
    wld = [0, 0, 0, 0]
    ptnml = [0, 0, 0, 0, 0]
    llr = 0.0
    for m in GAMES_RE.finditer(text):
        wld = [int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))]
    for m in PTNML_RE.finditer(text):
        ptnml = [int(m.group(i)) for i in range(1, 6)]
    for m in LLR_RE.finditer(text):
        llr = float(m.group(1))
    return wld, ptnml, llr


VPS_SPRT_SYSTEMD_TEMPLATE = """[Unit]
Description=Mahix Fastchess SPRT Worker (Resource-Capped, MoveOverhead=50ms)
After=network.target

[Service]
Type=simple
WorkingDirectory=/root/mahix_vps_worker
Nice=19
CPUAffinity={cpu_affinity}
ExecStart=/root/mahix_vps_worker/fastchess \\
  -engine cmd=/root/mahix_vps_worker/mahix_uci name={dev_name} option.EvalFile=/root/mahix_vps_worker/{dev_eval} \\
  -engine cmd=/root/mahix_vps_worker/mahix_uci name={base_name} option.EvalFile=/root/mahix_vps_worker/{base_eval} \\
  -each tc={tc} option.Hash=64 option.Threads=1 option.MoveOverhead=50 \\
  -openings file=/root/mahix_vps_worker/data/openings/UHO.epd format=epd order=random \\
  -games 2 -rounds 2000 -repeat -recover -concurrency {concurrency} \\
  -resign movecount=5 score=900 -draw movenumber=40 movecount=8 score=15 \\
  -sprt elo0={elo0} elo1={elo1} alpha={alpha} beta={beta} \\
  -pgnout file=/root/mahix_vps_worker/sprt_games.pgn
StandardOutput=truncate:{remote_log}
StandardError=inherit

[Install]
WantedBy=multi-user.target
"""


def start_remote_sprt(
    host: str,
    dev_eval: str,
    base_eval: str,
    tc: str = "8+0.08",
    nodes: Optional[int] = None,
    elo0: float = 0.0,
    elo1: float = 10.0,
    alpha: float = 0.05,
    beta: float = 0.05,
    remote_log: str = "/root/mahix_vps_worker/sprt_gen3_vs_gen2.log",
) -> None:
    """Writes /etc/systemd/system/mahix-sprt.service with MoveOverhead=50 hardcoded and starts it."""
    is_single_core = is_single_core_host(host)
    cpu_affinity = "0" if is_single_core else "2 3"
    concurrency = 1 if is_single_core else 2
    tc_arg = f"inf nodes={nodes}" if (nodes is not None and nodes > 0) else tc
    dev_rel = f"models/{os.path.basename(dev_eval)}" if dev_eval else "models/mahix_nnue_scratch_gen3.bin"
    base_rel = f"models/{os.path.basename(base_eval)}" if base_eval else "models/mahix_nnue_scratch_gen2.bin"

    unit_text = VPS_SPRT_SYSTEMD_TEMPLATE.format(
        cpu_affinity=cpu_affinity,
        dev_name="Mahix_Dev",
        base_name="Mahix_Base",
        dev_eval=dev_rel,
        base_eval=base_rel,
        tc=tc_arg,
        concurrency=concurrency,
        elo0=elo0,
        elo1=elo1,
        alpha=alpha,
        beta=beta,
        remote_log=remote_log,
    )
    remote_cmd = (
        "systemctl stop mahix-sprt.service 2>/dev/null || true; "
        "systemctl reset-failed mahix-sprt.service 2>/dev/null || true; "
        "cat > /etc/systemd/system/mahix-sprt.service << 'EOF'\n"
        + unit_text
        + "EOF\n"
        "systemctl daemon-reload && systemctl start mahix-sprt.service"
    )
    subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host, remote_cmd],
        capture_output=True,
        timeout=20,
    )


def stop_remote_sprt(host: str) -> None:
    subprocess.run(
        [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=8",
            host,
            "systemctl stop mahix-sprt.service 2>/dev/null || true; killall -q fastchess mahix_uci 2>/dev/null || true",
        ],
        capture_output=True,
        timeout=15,
    )


def poll_remote_sprt(host: str, remote_log: str = "/root/mahix_vps_worker/sprt_gen3_vs_gen2.log") -> Tuple[List[int], List[int], float]:
    try:
        res = subprocess.run(
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=8",
                "-o",
                "ServerAliveInterval=5",
                host,
                f"grep -E 'Games:|Ptnml|LLR:' {remote_log} | tail -n 9",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
        )
        if res.returncode == 0 and res.stdout:
            return parse_fastchess_text(res.stdout)
    except Exception:
        pass
    return [0, 0, 0, 0], [0, 0, 0, 0, 0], 0.0


def main():
    parser = argparse.ArgumentParser(description="Run fastchess SPRT match with multi-node aggregation & statistical early stopping.")
    parser.add_argument("--dev", default=os.path.join(PROJECT_ROOT, "mahix_uci.exe"), help="Path to dev engine executable")
    parser.add_argument("--base", default=os.path.join(PROJECT_ROOT, "tools", "fastchess", "base_v4_certified.exe"), help="Path to base engine executable")
    parser.add_argument("--dev-name", default="dev", help="Display name for dev engine")
    parser.add_argument("--base-name", default="base", help="Display name for base engine")
    parser.add_argument("--dev-eval", default="", help="Optional EvalFile UCI option for dev engine")
    parser.add_argument("--base-eval", default="", help="Optional EvalFile UCI option for base engine")
    parser.add_argument("--tc", default="8+0.08", help="Time control (default: 8+0.08)")
    parser.add_argument("--nodes", type=int, default=None, help="Fixed node limit per move (sets tc=inf nodes=<N>; default: None)")
    parser.add_argument("--hash", type=int, default=16, help="Hash size in MB per engine (default: 16)")
    parser.add_argument("--move-overhead", type=int, default=50, help="MoveOverhead in ms per engine for SPRT stability (default: 50)")
    parser.add_argument("--book", default=DEFAULT_BOOK, help="Path to EPD opening book")
    parser.add_argument("--rounds", type=int, default=20000, help="Number of 2-game rounds (default: 20000)")
    parser.add_argument("--concurrency", type=int, default=3, help="Number of concurrent games (default: 3)")
    parser.add_argument("--elo0", type=float, default=0.0, help="SPRT elo0 bound (default: 0.0)")
    parser.add_argument("--elo1", type=float, default=10.0, help="SPRT elo1 bound (default: 10.0)")
    parser.add_argument("--alpha", type=float, default=0.05, help="SPRT alpha (default: 0.05)")
    parser.add_argument("--beta", type=float, default=0.05, help="SPRT beta (default: 0.05)")
    parser.add_argument("--no-sprt", action="store_true", help="Disable SPRT early stopping (fixed game count)")
    parser.add_argument("--remote-hosts", default="", help="Optional comma-separated SSH hosts running parallel fastchess SPRT to aggregate with")
    parser.add_argument("--launch-remote", action="store_true", help="Automatically install and start mahix-sprt.service (MoveOverhead=50) on --remote-hosts")
    parser.add_argument("--remote-log", default="/root/mahix_vps_worker/sprt_gen3_vs_gen2.log", help="Remote fastchess log path on VPS hosts")
    parser.add_argument("--pgnout", default=os.path.join(PROJECT_ROOT, "logs", "sprt_games.pgn"), help="Output PGN path")
    args = parser.parse_args()

    if not os.path.exists(FASTCHESS_EXE):
        print(f"Error: fastchess binary not found at {FASTCHESS_EXE}", file=sys.stderr)
        sys.exit(1)

    os.makedirs(os.path.dirname(os.path.abspath(args.pgnout)), exist_ok=True)

    dev_args = ["-engine", f"cmd={os.path.abspath(args.dev)}", f"name={args.dev_name}"]
    if args.dev_eval:
        dev_args.append(f"option.EvalFile={os.path.abspath(args.dev_eval)}")

    base_args = ["-engine", f"cmd={os.path.abspath(args.base)}", f"name={args.base_name}"]
    if args.base_eval:
        base_args.append(f"option.EvalFile={os.path.abspath(args.base_eval)}")

    each_tc_args = (
        ["tc=inf", f"nodes={args.nodes}"]
        if (args.nodes is not None and args.nodes > 0)
        else [f"tc={args.tc}"]
    )
    cmd = (
        [FASTCHESS_EXE]
        + dev_args
        + base_args
        + ["-each"]
        + each_tc_args
        + [
            f"option.Hash={args.hash}",
            "option.Threads=1",
            f"option.MoveOverhead={args.move_overhead}",
            "-openings",
            f"file={os.path.abspath(args.book)}",
            "format=epd",
            "order=random",
            "-games",
            "2",
            "-rounds",
            str(args.rounds),
            "-repeat",
            "-recover",
            "-concurrency",
            str(args.concurrency),
            "-resign",
            "movecount=5",
            "score=900",
            "-draw",
            "movenumber=40",
            "movecount=8",
            "score=15",
            "-pgnout",
            f"file={os.path.abspath(args.pgnout)}",
        ]
    )

    if not args.no_sprt:
        cmd += [
            "-sprt",
            f"elo0={args.elo0}",
            f"elo1={args.elo1}",
            f"alpha={args.alpha}",
            f"beta={args.beta}",
        ]

    upper_bound = math.log((1.0 - args.beta) / args.alpha)
    lower_bound = math.log(args.beta / (1.0 - args.alpha))
    remote_hosts = [h.strip() for h in args.remote_hosts.split(",") if h.strip()]

    print("Running command:\n  " + " ".join(cmd) + "\n", flush=True)
    proc = subprocess.Popen(
        cmd,
        cwd=PROJECT_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )

    remote_state: Dict[str, Tuple[List[int], List[int], float]] = {
        h: ([0, 0, 0, 0], [0, 0, 0, 0, 0], 0.0) for h in remote_hosts
    }
    stop_event = threading.Event()

    def remote_poller():
        while not stop_event.is_set():
            for h in remote_hosts:
                if stop_event.is_set():
                    break
                remote_state[h] = poll_remote_sprt(h, args.remote_log)
            stop_event.wait(20.0)

    if remote_hosts:
        if args.launch_remote:
            for h in remote_hosts:
                print(f"[CLUSTER SPRT] Installing & launching mahix-sprt.service (MoveOverhead=50ms) on {h}...", flush=True)
                start_remote_sprt(
                    h,
                    dev_eval=args.dev_eval,
                    base_eval=args.base_eval,
                    tc=args.tc,
                    nodes=args.nodes,
                    elo0=args.elo0,
                    elo1=args.elo1,
                    alpha=args.alpha,
                    beta=args.beta,
                    remote_log=args.remote_log,
                )
        t = threading.Thread(target=remote_poller, daemon=True)
        t.start()

    local_wld = [0, 0, 0, 0]
    local_ptnml = [0, 0, 0, 0, 0]
    local_llr = 0.0

    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()

            m_g = GAMES_RE.search(line)
            if m_g:
                local_wld = [int(m_g.group(1)), int(m_g.group(2)), int(m_g.group(3)), int(m_g.group(4))]
            m_p = PTNML_RE.search(line)
            if m_p:
                local_ptnml = [int(m_p.group(i)) for i in range(1, 6)]
            m_l = LLR_RE.search(line)
            if m_l and not args.no_sprt:
                local_llr = float(m_l.group(1))

                # Aggregate local + remote nodes
                comb_wld = list(local_wld)
                comb_ptnml = list(local_ptnml)
                for h in remote_hosts:
                    rw, rp, _ = remote_state.get(h, ([0, 0, 0, 0], [0, 0, 0, 0, 0], 0.0))
                    comb_wld = [a + b for a, b in zip(comb_wld, rw)]
                    comb_ptnml = [a + b for a, b in zip(comb_ptnml, rp)]

                comb_llr = (
                    compute_pentanomial_llr(comb_ptnml, args.elo0, args.elo1)
                    if remote_hosts
                    else local_llr
                )

                tot_games, score_pct, elo, elo_ci, los = compute_pentanomial_stats(comb_ptnml, args.elo0)
                if remote_hosts and tot_games > local_wld[0]:
                    print(
                        f"  [CLUSTER SPRT] Total Games: {tot_games} (W:{comb_wld[1]} L:{comb_wld[2]} D:{comb_wld[3]}, {score_pct:.2f}%) | "
                        f"Elo: {elo:+.2f} +/- {elo_ci:.2f} | LOS: {los:.2f}% | Ptnml: {comb_ptnml} | Combined LLR: {comb_llr:+.2f} [{lower_bound:.2f}, {upper_bound:.2f}]",
                        flush=True,
                    )

                reason = None
                if comb_llr >= upper_bound:
                    reason = f"H1 ACCEPTED (Combined LLR {comb_llr:+.2f} >= {upper_bound:+.2f})"
                elif comb_llr <= lower_bound:
                    reason = f"H0 ACCEPTED (Combined LLR {comb_llr:+.2f} <= {lower_bound:+.2f})"

                if reason is not None:
                    print("\n" + "=" * 88, flush=True)
                    print(f"[SPRT EARLY BREAK] {reason}", flush=True)
                    print(
                        f"  Final Combined: {tot_games} games (+{comb_wld[1]} -{comb_wld[2]} ={comb_wld[3]}, {score_pct:.2f}%) | "
                        f"Elo: {elo:+.2f} +/- {elo_ci:.2f} | LOS: {los:.2f}% | Ptnml: {comb_ptnml} | LLR: {comb_llr:+.2f}",
                        flush=True,
                    )
                    print("=" * 88 + "\n", flush=True)
                    break
    finally:
        stop_event.set()
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except Exception:
                proc.kill()
        for h in remote_hosts:
            stop_remote_sprt(h)

    sys.exit(0)


if __name__ == "__main__":
    main()
