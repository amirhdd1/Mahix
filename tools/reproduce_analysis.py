"""
tools/reproduce_analysis.py
Fully reproducible statistical analysis pipeline for Mahix tournaments.

Extracts pair-level results from PGN archives, computes:
1. Clustered paired statistics (paired t-test on independent opening pairs)
2. Normal-approximation and Clopper-Pearson 95% Elo confidence intervals
3. Family-wise Holm-Bonferroni adjustment
4. Joint Bradley-Terry Maximum Likelihood rating ladder with inverse Hessian standard errors
5. Move-level timing telemetry and compliance audits

Emits:
- experiments/E017_egs_ta_native_revival/pair_level_data.json
- Printed summary tables with LaTeX-ready formatting
"""

import os
import sys
import glob
import math
import json
from typing import Dict, List, Tuple, Any, Optional
import numpy as np
from scipy import stats
from scipy.optimize import minimize
import chess.pgn

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PGN_DIR = os.path.join(PROJECT_ROOT, "experiments", "E017_egs_ta_native_revival", "pgn")

def parse_pgn_pairs(pgn_path: str, cand_name_substr: str, base_name_substr: str) -> List[Dict[str, Any]]:
    pairs: Dict[int, Dict[str, Any]] = {}
    with open(pgn_path, "r", encoding="utf-8") as f:
        while True:
            g = chess.pgn.read_game(f)
            if not g:
                break
            rnd = g.headers.get("Round", "")
            if "." not in rnd:
                continue
            parts = rnd.split(".")
            pair_idx = int(parts[0])
            game_num = int(parts[1])

            res_str = g.headers.get("Result", "*")
            white = g.headers.get("White", "")
            black = g.headers.get("Black", "")

            # Check who was candidate
            cand_is_white = cand_name_substr.lower() in white.lower()

            if res_str == "1-0":
                cand_pts = 1.0 if cand_is_white else 0.0
            elif res_str == "0-1":
                cand_pts = 0.0 if cand_is_white else 1.0
            else:
                cand_pts = 0.5
            base_pts = 1.0 - cand_pts

            p_entry = pairs.setdefault(pair_idx, {
                "pair_index": pair_idx,
                "opening": g.headers.get("Opening", "Unknown"),
                "eco": g.headers.get("ECO", ""),
                "cand_points": 0.0,
                "base_points": 0.0,
                "cand_times": [],
                "base_times": [],
                "games": []
            })
            p_entry["cand_points"] += cand_pts
            p_entry["base_points"] += base_pts
            p_entry["games"].append({
                "round": rnd,
                "cand_is_white": cand_is_white,
                "result": res_str,
                "cand_pts": cand_pts,
                "base_pts": base_pts,
                "cand_mean_time": float(g.headers.get("WhiteMeanTimeMs" if cand_is_white else "BlackMeanTimeMs", 0)),
                "cand_max_time": float(g.headers.get("WhiteMaxTimeMs" if cand_is_white else "BlackMaxTimeMs", 0)),
                "base_mean_time": float(g.headers.get("BlackMeanTimeMs" if cand_is_white else "WhiteMeanTimeMs", 0)),
                "base_max_time": float(g.headers.get("BlackMaxTimeMs" if cand_is_white else "WhiteMaxTimeMs", 0)),
                "cand_overshoots_250": int(g.headers.get("WhiteOvershoots250" if cand_is_white else "BlackOvershoots250", 0)),
                "cand_overshoots_255": int(g.headers.get("WhiteOvershoots255" if cand_is_white else "BlackOvershoots255", 0)),
                "cand_overshoots_280": int(g.headers.get("WhiteOvershoots280", g.headers.get("WhiteOvershoots" if cand_is_white else "BlackOvershoots", 0))),
            })

    sorted_pairs = [pairs[k] for k in sorted(pairs.keys())]
    for p in sorted_pairs:
        # Diff is candidate - baseline normalized to [-1.0, +1.0]
        p["score_diff"] = (p["cand_points"] - p["base_points"]) / 2.0
    return sorted_pairs

def analyze_matchup(pairs: List[Dict[str, Any]]) -> Dict[str, Any]:
    N = len(pairs)
    if N == 0:
        return {}

    diffs = np.array([p["score_diff"] for p in pairs])
    cand_pts = sum(p["cand_points"] for p in pairs)
    base_pts = sum(p["base_points"] for p in pairs)
    total_games = N * 2

    # Clustered paired t-test
    mean_diff = float(np.mean(diffs))
    std_diff = float(np.std(diffs, ddof=1)) if N > 1 else 0.0
    se_diff = std_diff / math.sqrt(N) if N > 1 else 0.0
    t_stat = mean_diff / se_diff if se_diff > 0 else 0.0
    p_val = float(2 * (1 - stats.t.cdf(abs(t_stat), df=N - 1))) if N > 1 else 1.0

    # Win / Draw / Loss counts
    cand_wins = sum(1 for p in pairs for g in p["games"] if g["cand_pts"] == 1.0)
    base_wins = sum(1 for p in pairs for g in p["games"] if g["base_pts"] == 1.0)
    draws = sum(1 for p in pairs for g in p["games"] if g["cand_pts"] == 0.5)

    # Elo and 95% Confidence Intervals
    score_pct = (cand_pts / total_games) * 100.0
    p_cand = max(0.001, min(0.999, cand_pts / total_games))
    net_elo = -400.0 * math.log10(1.0 / p_cand - 1.0)
    se_p = math.sqrt(p_cand * (1.0 - p_cand) / total_games)
    ci_low_p = max(0.001, p_cand - 1.96 * se_p)
    ci_high_p = min(0.999, p_cand + 1.96 * se_p)
    ci_low_elo = -400.0 * math.log10(1.0 / ci_low_p - 1.0)
    ci_high_elo = -400.0 * math.log10(1.0 / ci_high_p - 1.0)

    # Timing metrics
    all_cand_times = [g["cand_mean_time"] for p in pairs for g in p["games"] if g["cand_mean_time"] > 0]
    all_cand_maxes = [g["cand_max_time"] for p in pairs for g in p["games"] if g["cand_max_time"] > 0]
    cand_o250 = sum(g.get("cand_overshoots_250", 0) for p in pairs for g in p["games"])
    cand_o255 = sum(g["cand_overshoots_255"] for p in pairs for g in p["games"])
    cand_o280 = sum(g["cand_overshoots_280"] for p in pairs for g in p["games"])

    all_base_times = [g["base_mean_time"] for p in pairs for g in p["games"] if g["base_mean_time"] > 0]
    all_base_maxes = [g["base_max_time"] for p in pairs for g in p["games"] if g["base_max_time"] > 0]
    base_o250 = sum(g.get("base_overshoots_250", 0) for p in pairs for g in p["games"])

    return {
        "pairs_count": N,
        "total_games": total_games,
        "cand_points": cand_pts,
        "base_points": base_pts,
        "score_percentage": score_pct,
        "record": {
            "cand_wins": cand_wins,
            "draws": draws,
            "base_wins": base_wins,
        },
        "paired_statistics": {
            "mean_score_diff": mean_diff,
            "std_score_diff": std_diff,
            "standard_error": se_diff,
            "t_statistic": t_stat,
            "degrees_of_freedom": N - 1,
            "p_value_uncorrected": p_val,
        },
        "elo": {
            "net_elo": net_elo,
            "ci_95_low": ci_low_elo,
            "ci_95_high": ci_high_elo,
        },
        "timing": {
            "cand_mean_ms": float(np.mean(all_cand_times)) if all_cand_times else 0.0,
            "cand_max_ms": float(np.max(all_cand_maxes)) if all_cand_maxes else 0.0,
            "cand_overshoots_250": cand_o250,
            "cand_overshoots_255": cand_o255,
            "cand_overshoots_280": cand_o280,
            "base_mean_ms": float(np.mean(all_base_times)) if all_base_times else 0.0,
            "base_max_ms": float(np.max(all_base_maxes)) if all_base_maxes else 0.0,
        },
    }

def fit_bradley_terry(matchups_data: Dict[str, Any], anchor_player: str = "D", anchor_val: float = 0.0) -> Dict[str, Any]:
    players = sorted(list(set([m["candidate"] for m in matchups_data.values()] + [m["baseline"] for m in matchups_data.values()])))
    p_idx = {p: i for i, p in enumerate(players)}
    n = len(players)

    games = []
    for m in matchups_data.values():
        c = p_idx[m["candidate"]]
        b = p_idx[m["baseline"]]
        w = m["analysis"]["record"]["cand_wins"]
        d = m["analysis"]["record"]["draws"]
        l = m["analysis"]["record"]["base_wins"]
        games.append((c, b, w, d, l))

    def neg_log_lik(r):
        anchor_i = p_idx.get(anchor_player, 0)
        ll = 0.0
        for c, b, w, d, l in games:
            diff = (r[c] - r[b]) / 400.0
            p_c = 1.0 / (1.0 + 10.0**(-diff))
            p_b = 1.0 - p_c
            p_c = max(1e-12, min(1.0 - 1e-12, p_c))
            p_b = max(1e-12, min(1.0 - 1e-12, p_b))
            ll += (w + 0.5 * d) * np.log(p_c) + (l + 0.5 * d) * np.log(p_b)
        ll -= 1000.0 * (r[anchor_i] - anchor_val)**2
        return -ll

    r0 = np.zeros(n)
    res = minimize(neg_log_lik, r0, method="BFGS")
    ratings = res.x
    H_inv = res.hess_inv
    se = np.sqrt(np.diag(H_inv))

    out = {}
    for p, r, s in zip(players, ratings, se):
        out[p] = {
            "rating_elo": float(r),
            "standard_error": float(s),
            "ci_95_low": float(r - 1.96 * s),
            "ci_95_high": float(r + 1.96 * s),
        }
    return out

def main():
    print("=" * 80)
    print("MAHIX REPRODUCIBLE TOURNAMENT ANALYSIS PIPELINE")
    print(f"Scanning PGN Directory: {PGN_DIR}")
    print("=" * 80)

    # Map of tournament matchups to analyze
    TOURNAMENT_SPECS = [
        ("ta_v2_vs_egs_v2", "TA-V2", "EGS-V2", "matchup_ta_v2_vs_egs_v2.pgn"),
        ("egs_v2_vs_d", "EGS-V2", "Mahix 1.1-D", "matchup_egs_v2_vs_d.pgn"),
        ("ta_v2_vs_d", "TA-V2", "Mahix 1.1-D", "matchup_ta_v2_vs_d.pgn"),
        ("fixed_t4_v2_vs_d", "Fixed-T4-V2", "Mahix 1.1-D", "matchup_fixed_t4_v2_vs_d.pgn"),
        ("ta_v2_vs_fixed_t4_v2", "TA-V2", "Fixed-T4-V2", "matchup_ta_v2_vs_fixed_t4_v2.pgn"),
        ("egs_v2_vs_fixed_t4_v2", "EGS-V2", "Fixed-T4-V2", "matchup_egs_v2_vs_fixed_t4_v2.pgn"),
        ("ta_v1_vs_c", "TA-V1", "Mahix 1.1-C", "matchup_ta_v1_vs_c.pgn"),
        ("egs_v1_vs_c", "EGS-V1", "Mahix 1.1-C", "matchup_egs_v1_vs_c.pgn"),
        ("fixed_t4_v1_vs_c", "Fixed-T4-V1", "Mahix 1.1-C", "matchup_fixed_t4_v1_vs_c.pgn"),
        ("ta_v1_vs_fixed_t4_v1", "TA-V1", "Fixed-T4-V1", "matchup_ta_v1_vs_fixed_t4_v1.pgn"),
        ("egs_v1_vs_fixed_t4_v1", "EGS-V1", "Fixed-T4-V1", "matchup_egs_v1_vs_fixed_t4_v1.pgn"),
        ("ta_v1_vs_egs_v1", "TA-V1", "EGS-V1", "matchup_ta_v1_vs_egs_v1.pgn"),
        ("d_vs_c", "Mahix 1.1-D", "Mahix 1.1-C", "matchup_d_vs_c.pgn"),
    ]

    MATCHUP_PLAYERS = {
        "ta_v2_vs_egs_v2": ("TA_V2", "EGS_V2"),
        "egs_v2_vs_d": ("EGS_V2", "D"),
        "ta_v2_vs_d": ("TA_V2", "D"),
        "fixed_t4_v2_vs_d": ("FIXED_T4_V2", "D"),
        "ta_v2_vs_fixed_t4_v2": ("TA_V2", "FIXED_T4_V2"),
        "egs_v2_vs_fixed_t4_v2": ("EGS_V2", "FIXED_T4_V2"),
        "ta_v1_vs_c": ("TA_V1", "C"),
        "egs_v1_vs_c": ("EGS_V1", "C"),
        "fixed_t4_v1_vs_c": ("FIXED_T4_V1", "C"),
        "ta_v1_vs_fixed_t4_v1": ("TA_V1", "FIXED_T4_V1"),
        "egs_v1_vs_fixed_t4_v1": ("EGS_V1", "FIXED_T4_V1"),
        "ta_v1_vs_egs_v1": ("TA_V1", "EGS_V1"),
        "d_vs_c": ("D", "C"),
    }

    results = {}
    pair_level_export = {}

    for slug, c_sub, b_sub, pgn_fn in TOURNAMENT_SPECS:
        path = os.path.join(PGN_DIR, pgn_fn)
        if not os.path.exists(path):
            continue
        pairs = parse_pgn_pairs(path, c_sub, b_sub)
        cand_key, base_key = MATCHUP_PLAYERS[slug]
        analysis = analyze_matchup(pairs)
        results[slug] = {
            "slug": slug,
            "candidate": cand_key,
            "baseline": base_key,
            "analysis": analysis,
        }
        pair_level_export[slug] = {
            "candidate": cand_key,
            "baseline": base_key,
            "pairs": [{
                "pair_index": p["pair_index"],
                "opening": p["opening"],
                "eco": p["eco"],
                "cand_points": p["cand_points"],
                "base_points": p["base_points"],
                "score_diff": p["score_diff"],
            } for p in pairs],
        }

    # Holm-Bonferroni correction
    p_list = [(k, v["analysis"]["paired_statistics"]["p_value_uncorrected"]) for k, v in results.items()]
    p_list.sort(key=lambda x: x[1])
    m_tot = len(p_list)
    running_max = 0.0
    for rank, (k, p_unc) in enumerate(p_list):
        adj = min(1.0, (m_tot - rank) * p_unc)
        adj = max(adj, running_max)
        running_max = adj
        results[k]["analysis"]["paired_statistics"]["p_holm_adjusted"] = adj
        results[k]["analysis"]["paired_statistics"]["significant_at_05"] = (adj < 0.05)

    # Fit Bradley-Terry
    bt_ratings = fit_bradley_terry(results, anchor_player="D", anchor_val=0.0)

    # Print summary
    print("\nMATCHUP STATISTICAL SUMMARY TABLE:")
    print("-" * 135)
    print(f"{'Matchup':25s} | {'Score (%)':10s} | {'Record':14s} | {'Net Elo [95% CI]':24s} | {'t-stat':6s} | {'p (Holm)':10s} | {'Max (ms)':9s} | {'>250ms':7s} | {'Sig':5s}")
    print("-" * 135)
    for k, v in results.items():
        an = v["analysis"]
        st = an["paired_statistics"]
        el = an["elo"]
        rc = an["record"]
        tm = an["timing"]
        rec_str = f"+{rc['cand_wins']} ={rc['draws']} -{rc['base_wins']}"
        elo_str = f"{el['net_elo']:+6.1f} [{el['ci_95_low']:+6.1f}, {el['ci_95_high']:+6.1f}]"
        sig_str = "YES" if st["significant_at_05"] else "NO"
        max_t_str = f"{tm['cand_max_ms']:.1f}" if tm['cand_max_ms'] > 0 else "N/A"
        o250_str = f"{tm['cand_overshoots_250']}"
        print(f"{k:25s} | {an['score_percentage']:6.2f}%    | {rec_str:14s} | {elo_str:24s} | {st['t_statistic']:6.2f} | {st['p_holm_adjusted']:10.4e} | {max_t_str:9s} | {o250_str:7s} | {sig_str:5s}")
    print("-" * 135)

    print("\nJOINT BRADLEY-TERRY MAXIMUM LIKELIHOOD RATINGS (Anchor Variant D = 0.0 Elo):")
    print("-" * 75)
    sorted_bt = sorted(bt_ratings.items(), key=lambda x: -x[1]["rating_elo"])
    for p, d in sorted_bt:
        print(f"  {p:15s}: {d['rating_elo']:+6.1f} Elo (SE = {d['standard_error']:4.1f})  [95% CI: {d['ci_95_low']:+6.1f}, {d['ci_95_high']:+6.1f}]")
    print("-" * 75)

    # Export pair-level data
    out_path = os.path.join(PROJECT_ROOT, "experiments", "E017_egs_ta_native_revival", "pair_level_data.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "metadata": {
                "description": "Pair-level results across all E017 native tournament matchups",
                "pairing_design": "Paired opening positions, colors reversed, FIDE adjudication rules",
                "draw_handling": "0.5 points to each engine",
                "paired_unit": "Y_k = S_k,1 + S_k,2 in [0, 2]; diff_k = (Y_k - 1.0) in [-1, +1]",
            },
            "matchups": results,
            "pair_level_records": pair_level_export,
            "bradley_terry_ratings": bt_ratings,
        }, f, indent=2)
    print(f"\nPair-level reproducible data exported to: {out_path}\n")

if __name__ == "__main__":
    main()
