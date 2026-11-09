#!/usr/bin/env python3
"""Fetch and summarize live Fastchess SPRT logs from VPS 1 and VPS 2."""
import base64
import gzip
import math
import re
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HOSTS = [
    ("VPS 1 (8+0.08, SearchV1 vs Gen5-Base)", "root@YOUR_VPS_IP"),
    ("VPS 2 (nodes=15000, SearchV1 vs Gen5-Base)", "root@YOUR_SINGLE_CORE_VPS_IP"),
]


def compute_los(ptn: list[int]) -> float:
    n_pairs = sum(ptn)
    if n_pairs < 2:
        return 0.5
    scores = [0.0, 0.25, 0.5, 0.75, 1.0]
    mu = sum(c * s for c, s in zip(ptn, scores)) / n_pairs
    var = sum(c * ((s - mu) ** 2) for c, s in zip(ptn, scores)) / n_pairs
    if var <= 1e-9:
        return 1.0 if mu > 0.5 else 0.5
    z = (mu - 0.5) / math.sqrt(var / n_pairs)
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def compute_pentanomial_llr(ptn: list[int], elo0: float = 0.0, elo1: float = 10.0) -> float:
    n_pairs = sum(ptn)
    if n_pairs < 2:
        return 0.0
    scores = [0.0, 0.25, 0.5, 0.75, 1.0]
    mu = sum(c * s for c, s in zip(ptn, scores)) / n_pairs
    var = sum(c * ((s - mu) ** 2) for c, s in zip(ptn, scores)) / n_pairs
    if var <= 1e-9:
        return 0.0
    s0 = 1.0 / (1.0 + 10.0 ** (-elo0 / 400.0))
    s1 = 1.0 / (1.0 + 10.0 ** (-elo1 / 400.0))
    return 0.5 * n_pairs * (((mu - s0) ** 2 - (mu - s1) ** 2) / var)


def parse_lines(lines: list[str]):
    w = d = l = timeouts = 0
    games = {}
    for ln in lines:
        m = re.search(
            r"Finished game (\d+) \((Mahix_Dev|Mahix_Base) vs (Mahix_Dev|Mahix_Base)\): (1-0|0-1|1/2-1/2)(.*)",
            ln,
        )
        if not m:
            continue
        gid = int(m.group(1))
        p1, p2, res, tail = m.group(2), m.group(3), m.group(4), m.group(5)
        if "loses on time" in tail:
            timeouts += 1
        if res == "1/2-1/2":
            sc = 0.5
        elif res == "1-0":
            sc = 1.0 if p1 == "Mahix_Dev" else 0.0
        else:
            sc = 1.0 if p2 == "Mahix_Dev" else 0.0
        if sc == 1.0:
            w += 1
        elif sc == 0.5:
            d += 1
        else:
            l += 1
        games[gid] = sc

    ptn = [0, 0, 0, 0, 0]
    max_gid = max(games.keys(), default=0)
    for g1 in range(1, max_gid + 1, 2):
        if g1 in games and (g1 + 1) in games:
            idx = int(round((games[g1] + games[g1 + 1]) * 2.0))
            ptn[max(0, min(4, idx))] += 1
    return w, d, l, timeouts, ptn


REMOTE_PY = r"""python3 -c '
import re
w=d=l=to=0; g={}
try:
    lines=open("/root/mahix_vps_worker/sprt_gen4_vs_gen3.log",errors="replace")
except Exception:
    lines=[]
for ln in lines:
    if "Finished game" not in ln: continue
    m=re.search(r"Finished game (\d+) \((Mahix_Dev|Mahix_Base) vs (Mahix_Dev|Mahix_Base)\): (1-0|0-1|1/2-1/2)(.*)",ln)
    if not m: continue
    gid=int(m.group(1)); p1,p2,res,tail=m.group(2),m.group(3),m.group(4),m.group(5)
    if "loses on time" in tail: to+=1
    sc=0.5 if res=="1/2-1/2" else ((1.0 if p1=="Mahix_Dev" else 0.0) if res=="1-0" else (1.0 if p2=="Mahix_Dev" else 0.0))
    if sc==1.0: w+=1
    elif sc==0.5: d+=1
    else: l+=1
    g[gid]=sc
ptn=[0,0,0,0,0]
for g1 in range(1,max(g.keys(),default=0)+1,2):
    if g1 in g and (g1+1) in g:
        ptn[max(0,min(4,int(round((g[g1]+g[g1+1])*2.0))))]+=1
print(w,d,l,to,*ptn)
'"""


def main() -> None:
    tot_w = tot_d = tot_l = tot_to = 0
    tot_ptn = [0, 0, 0, 0, 0]
    for label, host in HOSTS:
        cmd = [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=20",
            host,
            REMOTE_PY,
        ]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            parts = [int(x) for x in (r.stdout or "").strip().split()]
            if len(parts) != 9:
                raise RuntimeError(f"unexpected output: {r.stdout!r} {r.stderr!r}")
            w, d, l, to = parts[:4]
            ptn = parts[4:9]
        except Exception as e:
            print(f"{label}: SSH error: {e}")
            continue
        tot = w + d + l
        pts = w + 0.5 * d
        pct = pts / max(1, tot)
        elo = -400.0 * math.log10(1.0 / max(1e-4, min(1.0 - 1e-4, pct)) - 1.0) if tot > 0 else 0.0
        llr = compute_pentanomial_llr(ptn, 0.0, 10.0)
        llr5 = compute_pentanomial_llr(ptn, 0.0, 5.0)
        los = compute_los(ptn) * 100.0
        print(
            f"{label}: {tot} games | +{w} ={d} -{l} ({pts:.1f}/{tot}, {pct*100:.1f}%) | "
            f"Elo: {elo:+.1f} | LOS: {los:.1f}% | Ptnml: {ptn} | LLR[0,10]: {llr:+.2f} | LLR[0,5]: {llr5:+.2f}"
        )
        tot_w += w
        tot_d += d
        tot_l += l
        tot_to += to
        for i in range(5):
            tot_ptn[i] += ptn[i]

    tot = tot_w + tot_d + tot_l
    pts = tot_w + 0.5 * tot_d
    pct = pts / max(1, tot)
    elo = -400.0 * math.log10(1.0 / max(1e-4, min(1.0 - 1e-4, pct)) - 1.0) if tot > 0 else 0.0
    llr = compute_pentanomial_llr(tot_ptn, 0.0, 10.0)
    llr5 = compute_pentanomial_llr(tot_ptn, 0.0, 5.0)
    los = compute_los(tot_ptn) * 100.0
    print("-" * 110)
    print(
        f"COMBINED: {tot} games | +{tot_w} ={tot_d} -{tot_l} ({pts:.1f}/{tot}, {pct*100:.1f}%) | "
        f"Elo: {elo:+.1f} | LOS: {los:.1f}% | Ptnml: {tot_ptn} | LLR[0,10]: {llr:+.2f} | LLR[0,5]: {llr5:+.2f}"
    )


if __name__ == "__main__":
    main()
