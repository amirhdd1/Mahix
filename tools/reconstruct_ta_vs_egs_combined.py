"""
tools/reconstruct_ta_vs_egs_combined.py
Reconstruct the TA-versus-EGS combined analysis directly from PGNs and pair-level data.
"""

import os
import sys
import math
import json
import chess.pgn
import numpy as np
from scipy import stats

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MATCHUPS = [
    {
        "name": "E017 Original Tournament (TOURNAMENT_OPENINGS_50)",
        "pgn": os.path.join(PROJECT_ROOT, "experiments", "E017_egs_ta_native_revival", "pgn", "matchup_ta_v2_vs_egs_v2.pgn"),
        "suite_type": "Exploratory / Initial"
    },
    {
        "name": "E017 Fresh Opening Replication (FRESH_OPENINGS_50)",
        "pgn": os.path.join(PROJECT_ROOT, "experiments", "E017_egs_ta_native_revival", "pgn", "matchup_ta_v2_vs_egs_v2_fresh50.pgn"),
        "suite_type": "Confirmatory Replication 1"
    },
    {
        "name": "E018 Gate C Post-Freeze Certification (CERTIFICATION_OPENINGS_50)",
        "pgn": os.path.join(PROJECT_ROOT, "experiments", "E018_release_candidate_certification", "pgn", "matchup_ta_v2_vs_egs_v2_gate_c_50p.pgn"),
        "suite_type": "Confirmatory Replication 2"
    },
]

def parse_pairs_from_pgn(pgn_path: str):
    pairs = {}
    with open(pgn_path, "r", encoding="utf-8") as f:
        game_num = 0
        while True:
            g = chess.pgn.read_game(f)
            if not g:
                break
            game_num += 1
            rnd = g.headers.get("Round", "")
            if "." in rnd:
                p_idx = int(rnd.split(".")[0])
            else:
                p_idx = (game_num + 1) // 2

            white = g.headers.get("White", "")
            black = g.headers.get("Black", "")
            res = g.headers.get("Result", "*")
            ta_is_white = "ta" in white.lower()

            if res == "1-0":
                ta_pts = 1.0 if ta_is_white else 0.0
                egs_pts = 0.0 if ta_is_white else 1.0
                outcome = "TA_WIN" if ta_is_white else "EGS_WIN"
            elif res == "0-1":
                ta_pts = 0.0 if ta_is_white else 1.0
                egs_pts = 1.0 if ta_is_white else 0.0
                outcome = "EGS_WIN" if ta_is_white else "TA_WIN"
            else:
                ta_pts = 0.5
                egs_pts = 0.5
                outcome = "DRAW"

            p = pairs.setdefault(p_idx, {
                "pair_index": p_idx,
                "opening": g.headers.get("Opening", "Unknown"),
                "eco": g.headers.get("ECO", "N/A"),
                "ta_pts": 0.0,
                "egs_pts": 0.0,
                "games": 0,
                "outcomes": []
            })
            p["ta_pts"] += ta_pts
            p["egs_pts"] += egs_pts
            p["games"] += 1
            p["outcomes"].append(outcome)

    sorted_pairs = [pairs[k] for k in sorted(pairs.keys())]
    for p in sorted_pairs:
        p["score_diff"] = p["ta_pts"] - p["egs_pts"]
    return sorted_pairs

def analyze_dataset(name: str, pairs_list: list):
    n_pairs = len(pairs_list)
    total_games = sum(p["games"] for p in pairs_list)
    ta_wins = sum(p["outcomes"].count("TA_WIN") for p in pairs_list)
    egs_wins = sum(p["outcomes"].count("EGS_WIN") for p in pairs_list)
    draws = sum(p["outcomes"].count("DRAW") for p in pairs_list)
    ta_total = sum(p["ta_pts"] for p in pairs_list)
    egs_total = sum(p["egs_pts"] for p in pairs_list)
    pct = (ta_total / total_games) * 100.0

    diffs = np.array([p["score_diff"] for p in pairs_list])
    mean_d = float(np.mean(diffs))
    std_d = float(np.std(diffs, ddof=1)) if n_pairs > 1 else 0.0
    se_d = std_d / math.sqrt(n_pairs) if n_pairs > 1 else 0.0
    t_stat = mean_d / se_d if se_d > 0 else 0.0
    df = n_pairs - 1
    p_val = float(2 * (1 - stats.t.cdf(abs(t_stat), df=df))) if df > 0 else 1.0

    p_hat = max(0.001, min(0.999, ta_total / total_games))
    net_elo = -400.0 * math.log10(1.0 / p_hat - 1.0)
    se_p = math.sqrt(p_hat * (1.0 - p_hat) / total_games)
    ci_low_p = max(0.001, p_hat - 1.96 * se_p)
    ci_high_p = min(0.999, p_hat + 1.96 * se_p)
    ci_low_elo = -400.0 * math.log10(1.0 / ci_low_p - 1.0)
    ci_high_elo = -400.0 * math.log10(1.0 / ci_high_p - 1.0)

    return {
        "dataset_name": name,
        "n_pairs": n_pairs,
        "total_games": total_games,
        "record": f"+{ta_wins} ={draws} -{egs_wins}",
        "ta_wins": ta_wins,
        "draws": draws,
        "egs_wins": egs_wins,
        "ta_points": ta_total,
        "egs_points": egs_total,
        "score_pct": pct,
        "mean_diff_per_pair": mean_d,
        "std_diff": std_d,
        "se_diff": se_d,
        "df": df,
        "t_statistic": t_stat,
        "p_value": p_val,
        "net_elo": net_elo,
        "ci_95_low": ci_low_elo,
        "ci_95_high": ci_high_elo,
        "significant_05": p_val < 0.05,
        "significant_01": p_val < 0.01,
    }

def main():
    print("=" * 80)
    print("DIRECT PGN RECONSTRUCTION: TA-V2 vs EGS-V2 HEAD-TO-HEAD EVIDENCE")
    print("=" * 80)

    datasets = {}
    for m in MATCHUPS:
        p_list = parse_pairs_from_pgn(m["pgn"])
        stats_doc = analyze_dataset(m["name"], p_list)
        stats_doc["pairs"] = p_list
        datasets[m["name"]] = stats_doc

    # Combined Fresh Suites (Confirmatory only: Fresh50 + Gate C)
    fresh_combined_pairs = datasets[MATCHUPS[1]["name"]]["pairs"] + datasets[MATCHUPS[2]["name"]]["pairs"]
    fresh_combined_stats = analyze_dataset("Combined Fresh Suites (Fresh-50 + Gate-C)", fresh_combined_pairs)
    datasets["Combined Fresh"] = fresh_combined_stats

    # Combined All 3 Suites (150 pairs = 300 games)
    all_combined_pairs = (
        datasets[MATCHUPS[0]["name"]]["pairs"] +
        datasets[MATCHUPS[1]["name"]]["pairs"] +
        datasets[MATCHUPS[2]["name"]]["pairs"]
    )
    all_combined_stats = analyze_dataset("Grand Total Across All Tournaments (All 3 Suites)", all_combined_pairs)
    datasets["Grand Total"] = all_combined_stats

    # Print markdown table
    print(f"\n{'Tournament Dataset':45s} | {'Pairs':5s} | {'Games':5s} | {'Score (%)':10s} | {'Record':14s} | {'Net Elo [95% CI]':24s} | {'t-stat':6s} | {'df':3s} | {'p-value':11s} | {'Sig':5s}")
    print("-" * 135)
    for k in [MATCHUPS[0]["name"], MATCHUPS[1]["name"], MATCHUPS[2]["name"], "Combined Fresh", "Grand Total"]:
        d = datasets[k]
        elo_str = f"{d['net_elo']:+6.1f} [{d['ci_95_low']:+6.1f}, {d['ci_95_high']:+6.1f}]"
        sig_str = "YES**" if d["significant_01"] else ("YES*" if d["significant_05"] else "NO")
        print(f"{d['dataset_name'][:45]:45s} | {d['n_pairs']:5d} | {d['total_games']:5d} | {d['score_pct']:6.2f}%    | {d['record']:14s} | {elo_str:24s} | {d['t_statistic']:6.2f} | {d['df']:3d} | {d['p_value']:11.4e} | {sig_str:5s}")
    print("-" * 135)

    # Save to json
    out_path = os.path.join(PROJECT_ROOT, "experiments", "E018_release_candidate_certification", "ta_vs_egs_combined_reconstruction.json")
    export_doc = {
        "metadata": {
            "title": "Direct PGN Reconstruction of TA-V2 vs EGS-V2 Tournament Matches",
            "methodology": "Paired difference t-test on matched opening pairs (each pair = 2 games with colors reversed)",
            "unit_score_diff": "diff_k = points_TA - points_EGS in [-2.0, +2.0]",
            "null_hypothesis": "H_0: E[diff_k] = 0.0 (no playing strength difference)",
        },
        "individual_tournaments": [
            {k: v for k, v in datasets[m["name"]].items() if k != "pairs"}
            for m in MATCHUPS
        ],
        "combined_fresh": {k: v for k, v in fresh_combined_stats.items() if k != "pairs"},
        "grand_total": {k: v for k, v in all_combined_stats.items() if k != "pairs"},
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(export_doc, f, indent=2)
    print(f"\nSaved reconstructed telemetry to: {out_path}\n")

if __name__ == "__main__":
    main()
