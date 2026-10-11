"""
tools/factorial_policy_model_analysis.py
Formal 2-Way Factorial Analysis of Search Policy and Model Architecture in Mahix.

Decomposes tournament variance into:
1. Main Effect of Search Policy (Tactical-Adaptive vs EGS vs Fixed-T4 vs Fixed-T1)
2. Main Effect of Model Architecture (Model V1 vs Model V2)
3. Interaction Effect (Search Policy x Model Architecture)
4. Repeated-Measures Blocked Factorial ANOVA across matched opening pairs
5. Planned orthogonal contrasts and effect size estimation (partial eta^2, Cohen's f)

Consumes:
- experiments/E017_egs_ta_native_revival/pair_level_data.json

Emits:
- experiments/E017_egs_ta_native_revival/factorial_analysis.json
- Formatted statistical tables and decision rule verification
"""

import os
import sys
import json
import math
from typing import Dict, List, Tuple, Any
import numpy as np
from scipy import stats

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAIR_DATA_PATH = os.path.join(PROJECT_ROOT, "experiments", "E017_egs_ta_native_revival", "pair_level_data.json")
OUT_JSON_PATH = os.path.join(PROJECT_ROOT, "experiments", "E017_egs_ta_native_revival", "factorial_analysis.json")


def load_pair_data() -> Dict[str, Any]:
    if not os.path.exists(PAIR_DATA_PATH):
        raise FileNotFoundError(f"Missing {PAIR_DATA_PATH}. Run tools/reproduce_analysis.py first.")
    with open(PAIR_DATA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def run_factorial_analysis():
    data = load_pair_data()
    records = data["pair_level_records"]
    matchups = data["matchups"]

    # The 3x2 grid of Candidate vs Control (Fixed-T1) matchups
    # Policies: TA, EGS, FIXED_T4
    # Models: V1 (control = C), V2 (control = D)
    grid_keys = {
        ("TA", "V1"): "ta_v1_vs_c",
        ("TA", "V2"): "ta_v2_vs_d",
        ("EGS", "V1"): "egs_v1_vs_c",
        ("EGS", "V2"): "egs_v2_vs_d",
        ("FIXED_T4", "V1"): "fixed_t4_v1_vs_c",
        ("FIXED_T4", "V2"): "fixed_t4_v2_vs_d",
    }

    policies = ["TA", "EGS", "FIXED_T4"]
    models = ["V1", "V2"]
    a = len(policies)  # 3
    b = len(models)    # 2
    n = 50             # 50 opening pairs

    # Y[i, j, k] = score_diff of policy i, model j on opening pair k
    Y = np.zeros((a, b, n))

    for i, pol in enumerate(policies):
        for j, mod in enumerate(models):
            key = grid_keys[(pol, mod)]
            pair_list = records[key]["pairs"]
            # Ensure pairs are sorted by pair_index
            pair_list_sorted = sorted(pair_list, key=lambda x: x["pair_index"])
            if len(pair_list_sorted) != n:
                raise ValueError(f"Expected {n} pairs in {key}, got {len(pair_list_sorted)}")
            for k, p_entry in enumerate(pair_list_sorted):
                Y[i, j, k] = p_entry["score_diff"]

    # 1. Descriptive Cell Statistics
    cell_stats = {}
    for i, pol in enumerate(policies):
        for j, mod in enumerate(models):
            vals = Y[i, j, :]
            m = float(np.mean(vals))
            s = float(np.std(vals, ddof=1))
            se = s / math.sqrt(n)
            # Corresponding Elo from score percentage
            cand_pts = (m * 2.0 + 2.0) / 2.0 * n  # back-calculate points
            pct = (m + 1.0) / 2.0 * 100.0
            p_cand = max(0.001, min(0.999, (m + 1.0) / 2.0))
            elo = -400.0 * math.log10(1.0 / p_cand - 1.0)
            cell_stats[f"{pol}_{mod}"] = {
                "policy": pol,
                "model": mod,
                "mean_diff": m,
                "std_diff": s,
                "se_diff": se,
                "score_pct": pct,
                "net_elo": elo,
                "ci_95_low": m - 1.96 * se,
                "ci_95_high": m + 1.96 * se,
            }

    # 2. Classical Two-Way ANOVA (Between-Units Model)
    # Total observations N = a * b * n = 300
    N = a * b * n
    grand_mean = np.mean(Y)
    SS_total = np.sum((Y - grand_mean)**2)
    df_total = N - 1

    # Main Effect of Policy (Factor A)
    mean_pol = np.mean(Y, axis=(1, 2))  # shape (a,)
    SS_pol = b * n * np.sum((mean_pol - grand_mean)**2)
    df_pol = a - 1
    MS_pol = SS_pol / df_pol

    # Main Effect of Model (Factor B)
    mean_mod = np.mean(Y, axis=(0, 2))  # shape (b,)
    SS_mod = a * n * np.sum((mean_mod - grand_mean)**2)
    df_mod = b - 1
    MS_mod = SS_mod / df_mod

    # Interaction Policy x Model (A x B)
    mean_cell = np.mean(Y, axis=2)      # shape (a, b)
    SS_cell = n * np.sum((mean_cell - grand_mean)**2)
    SS_inter = SS_cell - SS_pol - SS_mod
    df_inter = (a - 1) * (b - 1)
    MS_inter = SS_inter / df_inter

    # Within-Cell Error (Residual)
    SS_error = np.sum((Y - mean_cell[:, :, np.newaxis])**2)
    df_error = a * b * (n - 1)
    MS_error = SS_error / df_error

    # F-statistics and p-values (Standard Between-Units)
    F_pol = MS_pol / MS_error
    p_pol = float(1.0 - stats.f.cdf(F_pol, df_pol, df_error))
    eta_p2_pol = SS_pol / (SS_pol + SS_error)

    F_mod = MS_mod / MS_error
    p_mod = float(1.0 - stats.f.cdf(F_mod, df_mod, df_error))
    eta_p2_mod = SS_mod / (SS_mod + SS_error)

    F_inter = MS_inter / MS_error
    p_inter = float(1.0 - stats.f.cdf(F_inter, df_inter, df_error))
    eta_p2_inter = SS_inter / (SS_inter + SS_error)

    # 3. Repeated-Measures Two-Way ANOVA (Opening Pair as Block Factor)
    # Opening Pair is crossed with Policy and Model!
    mean_pair = np.mean(Y, axis=(0, 1))  # shape (n,)
    SS_block = a * b * np.sum((mean_pair - grand_mean)**2)
    df_block = n - 1
    MS_block = SS_block / df_block

    # Interaction Policy x Block
    mean_pol_block = np.mean(Y, axis=1)  # shape (a, n)
    SS_pol_block = b * np.sum((mean_pol_block - mean_pol[:, np.newaxis] - mean_pair[np.newaxis, :] + grand_mean)**2)
    df_pol_block = (a - 1) * (n - 1)
    MS_pol_block = SS_pol_block / df_pol_block

    # Interaction Model x Block
    mean_mod_block = np.mean(Y, axis=0)  # shape (b, n)
    SS_mod_block = a * np.sum((mean_mod_block - mean_mod[:, np.newaxis] - mean_pair[np.newaxis, :] + grand_mean)**2)
    df_mod_block = (b - 1) * (n - 1)
    MS_mod_block = SS_mod_block / df_mod_block

    # 3-way Interaction: Policy x Model x Block (Error term in repeated measures)
    SS_res = SS_error - SS_block - SS_pol_block - SS_mod_block
    df_res = (a - 1) * (b - 1) * (n - 1)
    MS_res = SS_res / df_res

    # Repeated-Measures F-statistics
    F_pol_rm = MS_pol / MS_pol_block
    p_pol_rm = float(1.0 - stats.f.cdf(F_pol_rm, df_pol, df_pol_block))
    eta_p2_pol_rm = SS_pol / (SS_pol + SS_pol_block)

    F_mod_rm = MS_mod / MS_mod_block
    p_mod_rm = float(1.0 - stats.f.cdf(F_mod_rm, df_mod, df_mod_block))
    eta_p2_mod_rm = SS_mod / (SS_mod + SS_mod_block)

    F_inter_rm = MS_inter / MS_res
    p_inter_rm = float(1.0 - stats.f.cdf(F_inter_rm, df_inter, df_res))
    eta_p2_inter_rm = SS_inter / (SS_inter + SS_res)

    # 4. Planned Orthogonal Contrasts on Policy
    # Contrast 1: Routing Policies (TA + EGS) vs Fixed Expansion (Fixed-T4)
    # Weights: c1 = [+1, +1, -2]
    c1 = np.array([1.0, 1.0, -2.0])
    L1 = np.sum(c1 * mean_pol)
    SS_c1 = (b * n * L1**2) / np.sum(c1**2)
    F_c1_rm = (SS_c1 / 1.0) / MS_pol_block
    p_c1_rm = float(1.0 - stats.f.cdf(F_c1_rm, 1, df_pol_block))

    # Contrast 2: Tactical-Adaptive vs Selective Verification (EGS)
    # Weights: c2 = [+1, -1, 0]
    c2 = np.array([1.0, -1.0, 0.0])
    L2 = np.sum(c2 * mean_pol)
    SS_c2 = (b * n * L2**2) / np.sum(c2**2)
    F_c2_rm = (SS_c2 / 1.0) / MS_pol_block
    p_c2_rm = float(1.0 - stats.f.cdf(F_c2_rm, 1, df_pol_block))

    # 5. Direct Head-to-Head Replications across Models
    # Compare TA vs EGS directly on V1 vs V2
    h2h_v1 = records["ta_v1_vs_egs_v1"]["pairs"]
    h2h_v2 = records["ta_v2_vs_egs_v2"]["pairs"]
    diffs_v1 = np.array([p["score_diff"] for p in h2h_v1])
    diffs_v2 = np.array([p["score_diff"] for p in h2h_v2])

    t_h2h_v1 = float(np.mean(diffs_v1) / (np.std(diffs_v1, ddof=1) / math.sqrt(n)))
    p_h2h_v1 = float(2 * (1 - stats.t.cdf(abs(t_h2h_v1), df=n - 1)))

    t_h2h_v2 = float(np.mean(diffs_v2) / (np.std(diffs_v2, ddof=1) / math.sqrt(n)))
    p_h2h_v2 = float(2 * (1 - stats.t.cdf(abs(t_h2h_v2), df=n - 1)))

    # Cross-Model Bridge: D vs C
    d_vs_c = records["d_vs_c"]["pairs"]
    diffs_d_vs_c = np.array([p["score_diff"] for p in d_vs_c])
    t_d_vs_c = float(np.mean(diffs_d_vs_c) / (np.std(diffs_d_vs_c, ddof=1) / math.sqrt(n)))
    p_d_vs_c = float(2 * (1 - stats.t.cdf(abs(t_d_vs_c), df=n - 1)))

    # 6. Assemble Comprehensive Result Document
    output_doc = {
        "analysis_name": "Mahix Factorial Search Policy and Model Architecture Analysis",
        "design": {
            "factors": {
                "Factor_A_Search_Policy": ["Tactical-Adaptive (TA)", "Enhanced-Game-Search (EGS)", "Fixed-Tree-4 (Fixed-T4)"],
                "Factor_B_Model_Architecture": ["Model V1 (Pre-trained)", "Model V2 (Distilled/Fine-tuned)"],
                "Factor_Block_Openings": "50 independent opening pairs (100 games per cell, colors reversed)",
            },
            "sample_size": {
                "n_pairs_per_cell": n,
                "n_games_per_cell": n * 2,
                "total_observations": N,
                "total_games": N * 2,
            },
            "response_variable": "Paired score difference relative to Fixed-T1 baseline: Y_ijk = (S_cand - S_base) / 2 in [-1.0, +1.0]",
        },
        "cell_statistics": cell_stats,
        "standard_anova": {
            "policy_main_effect": {
                "SS": float(SS_pol), "df": int(df_pol), "MS": float(MS_pol),
                "F": float(F_pol), "p_value": p_pol, "partial_eta_squared": float(eta_p2_pol),
            },
            "model_main_effect": {
                "SS": float(SS_mod), "df": int(df_mod), "MS": float(MS_mod),
                "F": float(F_mod), "p_value": p_mod, "partial_eta_squared": float(eta_p2_mod),
            },
            "interaction_effect": {
                "SS": float(SS_inter), "df": int(df_inter), "MS": float(MS_inter),
                "F": float(F_inter), "p_value": p_inter, "partial_eta_squared": float(eta_p2_inter),
            },
            "residual_error": {
                "SS": float(SS_error), "df": int(df_error), "MS": float(MS_error),
            },
            "total": {
                "SS": float(SS_total), "df": int(df_total),
            },
        },
        "repeated_measures_anova": {
            "policy_main_effect": {
                "SS": float(SS_pol), "df": int(df_pol), "MS": float(MS_pol),
                "error_term": "Policy x OpeningBlock",
                "SS_error": float(SS_pol_block), "df_error": int(df_pol_block), "MS_error": float(MS_pol_block),
                "F": float(F_pol_rm), "p_value": p_pol_rm, "partial_eta_squared": float(eta_p2_pol_rm),
            },
            "model_main_effect": {
                "SS": float(SS_mod), "df": int(df_mod), "MS": float(MS_mod),
                "error_term": "Model x OpeningBlock",
                "SS_error": float(SS_mod_block), "df_error": int(df_mod_block), "MS_error": float(MS_mod_block),
                "F": float(F_mod_rm), "p_value": p_mod_rm, "partial_eta_squared": float(eta_p2_mod_rm),
            },
            "interaction_effect": {
                "SS": float(SS_inter), "df": int(df_inter), "MS": float(MS_inter),
                "error_term": "Policy x Model x OpeningBlock",
                "SS_error": float(SS_res), "df_error": int(df_res), "MS_error": float(MS_res),
                "F": float(F_inter_rm), "p_value": p_inter_rm, "partial_eta_squared": float(eta_p2_inter_rm),
            },
            "block_main_effect": {
                "SS": float(SS_block), "df": int(df_block), "MS": float(MS_block),
            },
        },
        "orthogonal_contrasts": {
            "routing_vs_fixed_expansion": {
                "description": "(TA + EGS) vs (2 * Fixed-T4)",
                "contrast_estimate": float(L1),
                "SS": float(SS_c1),
                "F": float(F_c1_rm),
                "p_value": p_c1_rm,
                "significant": p_c1_rm < 0.05,
            },
            "ta_vs_egs": {
                "description": "TA vs EGS",
                "contrast_estimate": float(L2),
                "SS": float(SS_c2),
                "F": float(F_c2_rm),
                "p_value": p_c2_rm,
                "significant": p_c2_rm < 0.05,
            },
        },
        "head_to_head_co_parity": {
            "v1": {
                "matchup": "TA_V1 vs EGS_V1",
                "score_pct": matchups["ta_v1_vs_egs_v1"]["analysis"]["score_percentage"],
                "net_elo": matchups["ta_v1_vs_egs_v1"]["analysis"]["elo"]["net_elo"],
                "t_stat": t_h2h_v1,
                "p_value": p_h2h_v1,
                "p_holm": matchups["ta_v1_vs_egs_v1"]["analysis"]["paired_statistics"]["p_holm_adjusted"],
                "significant_at_05": matchups["ta_v1_vs_egs_v1"]["analysis"]["paired_statistics"]["significant_at_05"],
            },
            "v2": {
                "matchup": "TA_V2 vs EGS_V2",
                "score_pct": matchups["ta_v2_vs_egs_v2"]["analysis"]["score_percentage"],
                "net_elo": matchups["ta_v2_vs_egs_v2"]["analysis"]["elo"]["net_elo"],
                "t_stat": t_h2h_v2,
                "p_value": p_h2h_v2,
                "p_holm": matchups["ta_v2_vs_egs_v2"]["analysis"]["paired_statistics"]["p_holm_adjusted"],
                "significant_at_05": matchups["ta_v2_vs_egs_v2"]["analysis"]["paired_statistics"]["significant_at_05"],
            },
        },
        "cross_model_bridge": {
            "matchup": "Variant D (Fixed-T1 V2) vs Variant C (Fixed-T1 V1)",
            "score_pct": matchups["d_vs_c"]["analysis"]["score_percentage"],
            "net_elo": matchups["d_vs_c"]["analysis"]["elo"]["net_elo"],
            "t_stat": t_d_vs_c,
            "p_value": p_d_vs_c,
        },
    }

    with open(OUT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(output_doc, f, indent=2)

    # 7. Print Formatted Synthesis Tables
    print("=" * 95)
    print("MAHIX FORMAL 2-WAY FACTORIAL POLICY & MODEL DECOMPOSITION")
    print("=" * 95)

    print("\n1. CELL DESCRIPTIVE STATISTICS (Advantage over Matched Fixed-T1 Control):")
    print("-" * 95)
    print(f"{'Cell (Policy x Model)':25s} | {'Mean Diff':10s} | {'Std Dev':10s} | {'Score (%)':10s} | {'Net Elo':10s} | {'95% CI':18s}")
    print("-" * 95)
    for k, v in cell_stats.items():
        ci_str = f"[{v['ci_95_low']:+.3f}, {v['ci_95_high']:+.3f}]"
        print(f"{k:25s} | {v['mean_diff']:+10.3f} | {v['std_diff']:10.3f} | {v['score_pct']:9.1f}% | {v['net_elo']:+9.1f} | {ci_str:18s}")
    print("-" * 95)

    print("\n2. REPEATED-MEASURES TWO-WAY FACTORIAL ANOVA TABLE:")
    print("-" * 95)
    print(f"{'Source of Variation':25s} | {'SS':10s} | {'df':4s} | {'MS':10s} | {'F':8s} | {'p-value':12s} | {'Partial eta^2':14s}")
    print("-" * 95)
    rm = output_doc["repeated_measures_anova"]
    print(f"{'Search Policy (Factor A)':25s} | {rm['policy_main_effect']['SS']:10.3f} | {rm['policy_main_effect']['df']:4d} | {rm['policy_main_effect']['MS']:10.3f} | {rm['policy_main_effect']['F']:8.2f} | {rm['policy_main_effect']['p_value']:12.4e} | {rm['policy_main_effect']['partial_eta_squared']:14.4f}")
    print(f"{'  Error (Policy x Block)':25s} | {rm['policy_main_effect']['SS_error']:10.3f} | {rm['policy_main_effect']['df_error']:4d} | {rm['policy_main_effect']['MS_error']:10.3f} | {'':8s} | {'':12s} | {'':14s}")
    print(f"{'Model Arch (Factor B)':25s} | {rm['model_main_effect']['SS']:10.3f} | {rm['model_main_effect']['df']:4d} | {rm['model_main_effect']['MS']:10.3f} | {rm['model_main_effect']['F']:8.2f} | {rm['model_main_effect']['p_value']:12.4e} | {rm['model_main_effect']['partial_eta_squared']:14.4f}")
    print(f"{'  Error (Model x Block)':25s} | {rm['model_main_effect']['SS_error']:10.3f} | {rm['model_main_effect']['df_error']:4d} | {rm['model_main_effect']['MS_error']:10.3f} | {'':8s} | {'':12s} | {'':14s}")
    print(f"{'Policy x Model Interaction':25s} | {rm['interaction_effect']['SS']:10.3f} | {rm['interaction_effect']['df']:4d} | {rm['interaction_effect']['MS']:10.3f} | {rm['interaction_effect']['F']:8.2f} | {rm['interaction_effect']['p_value']:12.4e} | {rm['interaction_effect']['partial_eta_squared']:14.4f}")
    print(f"{'  Error (Residual/3-way)':25s} | {rm['interaction_effect']['SS_error']:10.3f} | {rm['interaction_effect']['df_error']:4d} | {rm['interaction_effect']['MS_error']:10.3f} | {'':8s} | {'':12s} | {'':14s}")
    print(f"{'Opening Block Main Effect':25s} | {rm['block_main_effect']['SS']:10.3f} | {rm['block_main_effect']['df']:4d} | {rm['block_main_effect']['MS']:10.3f} | {'':8s} | {'':12s} | {'':14s}")
    print("-" * 95)

    print("\n3. PLANNED ORTHOGONAL CONTRASTS:")
    print("-" * 95)
    for c_k, c_v in output_doc["orthogonal_contrasts"].items():
        print(f"  {c_v['description']:30s} -> F(1, 98) = {c_v['F']:8.2f}, p = {c_v['p_value']:10.4e}, Sig = {c_v['significant']}")
    print("-" * 95)

    print("\n4. DIRECT CO-PARITY VERIFICATION ACROSS MODEL GENERATIONS:")
    print("-" * 95)
    v1_h = output_doc["head_to_head_co_parity"]["v1"]
    v2_h = output_doc["head_to_head_co_parity"]["v2"]
    print(f"  On Model V1 (TA-V1 vs EGS-V1): Score = {v1_h['score_pct']:.1f}% ({v1_h['net_elo']:+.1f} Elo) | t(49) = {v1_h['t_stat']:.2f}, p(Holm) = {v1_h['p_holm']:.4f} (Sig = {v1_h['significant_at_05']})")
    print(f"  On Model V2 (TA-V2 vs EGS-V2): Score = {v2_h['score_pct']:.1f}% ({v2_h['net_elo']:+.1f} Elo) | t(49) = {v2_h['t_stat']:.2f}, p(Holm) = {v2_h['p_holm']:.4f} (Sig = {v2_h['significant_at_05']})")
    print(f"  Cross-Model Bridge (D vs C)  : Score = {output_doc['cross_model_bridge']['score_pct']:.1f}% ({output_doc['cross_model_bridge']['net_elo']:+.1f} Elo) | t(49) = {output_doc['cross_model_bridge']['t_stat']:.2f}, p = {output_doc['cross_model_bridge']['p_value']:.4e}")
    print("-" * 95)
    print(f"\nFactorial analysis exported to: {OUT_JSON_PATH}\n")


if __name__ == "__main__":
    run_factorial_analysis()
