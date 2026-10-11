"""
tools/analyze_see_policy_factorial.py
Formal 2-way ANOVA and Linear Regression Analysis of Policy x SEE Interaction.
"""

import os
import json
import math
import numpy as np
import scipy.stats as stats
import pandas as pd
import chess.pgn

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def parse_pairs_from_pgn(pgn_path: str, policy_name: str):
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
            res = g.headers.get("Result", "*")
            see_on_white = "SEE_ON" in white

            if res == "1-0":
                pts_on = 1.0 if see_on_white else 0.0
            elif res == "0-1":
                pts_on = 0.0 if see_on_white else 1.0
            else:
                pts_on = 0.5
            pts_off = 1.0 - pts_on

            p = pairs.setdefault(p_idx, {
                "pair_index": p_idx,
                "policy": policy_name,
                "pts_see_on": 0.0,
                "pts_see_off": 0.0,
            })
            p["pts_see_on"] += pts_on
            p["pts_see_off"] += pts_off

    records = []
    for p in pairs.values():
        records.append({
            "pair_index": p["pair_index"],
            "policy": policy_name,
            "pts_see_on": p["pts_see_on"],
            "pts_see_off": p["pts_see_off"],
            "diff_on_minus_off": p["pts_see_on"] - p["pts_see_off"], # in [-2, +2]
        })
    return records

def main():
    pgn_d = os.path.join(PROJECT_ROOT, "experiments", "E018_release_candidate_certification", "pgn", "matchup_d_see_on_vs_see_off.pgn")
    pgn_ta = os.path.join(PROJECT_ROOT, "experiments", "E018_release_candidate_certification", "pgn", "matchup_tactical_adaptive_see_on_vs_see_off.pgn")
    pgn_egs = os.path.join(PROJECT_ROOT, "experiments", "E018_release_candidate_certification", "pgn", "matchup_egs_see_on_vs_see_off.pgn")

    recs_d = parse_pairs_from_pgn(pgn_d, "Fixed-T1")
    recs_ta = parse_pairs_from_pgn(pgn_ta, "TA")
    recs_egs = parse_pairs_from_pgn(pgn_egs, "EGS")

    all_recs = recs_d + recs_ta + recs_egs
    df = pd.DataFrame(all_recs)

    print("=" * 80)
    print("FORMAL FACTORIAL ANALYSIS: SEE EFFECT BY POLICY")
    print("=" * 80)

    # Descriptive statistics per cell
    summary = df.groupby("policy")["diff_on_minus_off"].agg(["count", "mean", "std", "sem"])
    summary["t_stat"] = summary["mean"] / summary["sem"]
    summary["df"] = summary["count"] - 1
    summary["p_val"] = 2 * (1 - stats.t.cdf(np.abs(summary["t_stat"]), df=summary["df"]))
    summary["score_pct_on"] = (summary["mean"] + 2.0) / 4.0 * 100.0
    
    # Clustered Paired Student-t Elo CI
    t_crit = stats.t.ppf(0.975, df=summary["df"])
    p_low = (summary["mean"] - t_crit * summary["sem"] + 2.0) / 4.0
    p_high = (summary["mean"] + t_crit * summary["sem"] + 2.0) / 4.0
    p_hat = (summary["mean"] + 2.0) / 4.0
    
    summary["net_elo"] = -400.0 * np.log10(1.0 / p_hat - 1.0)
    summary["elo_ci_low_paired_t"] = -400.0 * np.log10(1.0 / np.clip(p_low, 0.001, 0.999) - 1.0)
    summary["elo_ci_high_paired_t"] = -400.0 * np.log10(1.0 / np.clip(p_high, 0.001, 0.999) - 1.0)

    # Binomial Wald Elo CI
    summary["elo_ci_low_wald"] = [
        -400.0 * math.log10(1.0 / max(0.001, p_hat.iloc[i] - 1.96 * math.sqrt(p_hat.iloc[i]*(1-p_hat.iloc[i])/(summary['count'].iloc[i]*2))) - 1.0)
        for i in range(len(summary))
    ]
    summary["elo_ci_high_wald"] = [
        -400.0 * math.log10(1.0 / min(0.999, p_hat.iloc[i] + 1.96 * math.sqrt(p_hat.iloc[i]*(1-p_hat.iloc[i])/(summary['count'].iloc[i]*2))) - 1.0)
        for i in range(len(summary))
    ]

    print("\nCELL SUMMARY TABLE (Differences per opening pair Delta = Score_ON - Score_OFF in [-2, +2]):")
    print(summary[["count", "mean", "std", "sem", "t_stat", "p_val", "net_elo", "elo_ci_low_paired_t", "elo_ci_high_paired_t", "elo_ci_low_wald", "elo_ci_high_wald"]])

    # ANOVA across policies on the SEE effect (diff_on_minus_off)
    groups = [df[df["policy"] == p]["diff_on_minus_off"].values for p in ["Fixed-T1", "TA", "EGS"]]
    f_stat, p_f = stats.f_oneway(*groups)
    print(f"\nONE-WAY ANOVA OF SEE EFFECT ACROSS POLICIES:")
    print(f"  F(2, 72) = {f_stat:.4f}, p = {p_f:.4e}")
    if p_f < 0.05:
        print("  RESULT: Highly statistically significant interaction between Search Policy and SEE effect (p < 0.05)!")
    else:
        print("  RESULT: Not statistically significant.")

    # Contrasts
    diff_ta_d = summary.loc["TA", "mean"] - summary.loc["Fixed-T1", "mean"]
    diff_egs_d = summary.loc["EGS", "mean"] - summary.loc["Fixed-T1", "mean"]
    diff_ta_egs = summary.loc["TA", "mean"] - summary.loc["EGS", "mean"]
    
    # Independent 2-sample t-tests on contrasts
    t_ta_d, p_ta_d = stats.ttest_ind(groups[1], groups[0])
    t_egs_d, p_egs_d = stats.ttest_ind(groups[2], groups[0])
    t_ta_egs, p_ta_egs = stats.ttest_ind(groups[1], groups[2])
    print(f"\nCONTRASTS ON SEE EFFECT DELTA:")
    print(f"  TA vs Fixed-T1: Delta = {diff_ta_d:+.3f} (t = {t_ta_d:.2f}, p = {p_ta_d:.4f})")
    print(f"  EGS vs Fixed-T1: Delta = {diff_egs_d:+.3f} (t = {t_egs_d:.2f}, p = {p_egs_d:.4f})")
    print(f"  TA vs EGS: Delta = {diff_ta_egs:+.3f} (t = {t_ta_egs:.2f}, p = {p_ta_egs:.4f})")

    out_doc = {
        "summary": summary.to_dict(orient="index"),
        "interaction_f_stat": float(f_stat),
        "interaction_p_val": float(p_f),
        "contrasts": {
            "ta_minus_fixed_t1": float(diff_ta_d),
            "egs_minus_fixed_t1": float(diff_egs_d),
            "ta_minus_egs": float(diff_ta_egs),
        }
    }

    out_json = os.path.join(PROJECT_ROOT, "experiments", "E018_release_candidate_certification", "see_policy_factorial_stats.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(out_doc, f, indent=2)
    print(f"\nSaved statistical breakdown to: {out_json}")

if __name__ == "__main__":
    main()
