import os
import sys
import json
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

e013_path = os.path.join(PROJECT_ROOT, "experiments", "E013_natural_rules_tournament", "natural_rules_egs_vs_tactical_results.json")
e014_path = os.path.join(PROJECT_ROOT, "experiments", "E014_syzygy_natural_conversion_tournament", "syzygy_natural_conversion_results.json")

with open(e013_path, "r", encoding="utf-8") as f:
    e013 = json.load(f)

with open(e014_path, "r", encoding="utf-8") as f:
    e014 = json.load(f)

print("=" * 90)
print("SIDE-BY-SIDE COMPARISON: E013 (BASELINE NATURAL) VS E014 (SYZYGY + MOP-UP CONVERSION)")
print("=" * 90)

def extract_record(d, eng_name):
    w, d_cnt, l = 0, 0, 0
    for p in d["pair_results"]:
        for g in [p["game1"], p["game2"]]:
            res = g["result"]
            is_white = (g["white"] == eng_name)
            if res == "1-0":
                if is_white: w += 1
                else: l += 1
            elif res == "0-1":
                if is_white: l += 1
                else: w += 1
            else:
                d_cnt += 1
    return w, d_cnt, l

w13, d13, l13 = extract_record(e013, e013["engine_a"])
w14, d14, l14 = extract_record(e014, e014["engine_a"])

print(f"{'Metric':35s} | {'E013 (No Syzygy/Mopup)':25s} | {'E014 (Syzygy + Mopup)':25s}")
print("-" * 90)
print(f"{'Total Games':35s} | {e013['statistics']['total_games']:<25d} | {e014['statistics']['total_games']:<25d}")
print(f"{'Wall-Clock Elapsed':35s} | {e013['elapsed_seconds']:<25.1f}s | {e014['elapsed_seconds']:<25.1f}s")
print(f"{'Score Rate Engine A':35s} | {e013['statistics']['score_rate_a']*100:<24.2f}% | {e014['statistics']['score_rate_a']*100:<24.2f}%")
print(f"{'Record (W - D - L)':35s} | +{w13} ={d13} -{l13:<17d} | +{w14} ={d14} -{l14:<17d}")
print(f"{'Point Elo Advantage':35s} | {e013['statistics']['elo_point']:<+24.1f} Elo | {e014['statistics']['elo_point']:<+24.1f} Elo")
print(f"{'Paired Student t':35s} | t(49) = {e013['statistics']['paired_t_statistic']:<+18.4f} | t(49) = {e014['statistics']['paired_t_statistic']:<+18.4f}")
print(f"{'p-value':35s} | p = {e013['statistics']['p_value']:<21.4f} | p = {e014['statistics']['p_value']:<21.4f}")
print("-" * 90)
print("TERMINATIONS:")
for k in ["checkmate", "threefold_repetition", "move_200_cap", "50_move_rule", "insufficient_material"]:
    c13 = e013["terminations"].get(k, 0)
    c14 = e014["terminations"].get(k, 0)
    print(f"  {k:33s} | {c13:<25d} | {c14:<25d}")
print("-" * 90)
print("CONVERSION TELEMETRY:")
tel13_a = e013["conversion_telemetry"]["engine_a"]
tel14_a = e014["conversion_telemetry"]["engine_a"]
tel13_b = e013["conversion_telemetry"]["engine_b"]
tel14_b = e014["conversion_telemetry"]["engine_b"]

print(f"  EGS Decisive Leads (>=7 pawns):    | {tel13_a['achieved']:<25d} | {tel14_a['achieved']:<25d}")
print(f"  EGS Leads Converted to Checkmate:  | {tel13_a['converted']:<25d} | {tel14_a['converted']:<25d}")
print(f"  EGS Natural Conversion Rate:       | {tel13_a['conversion_rate']*100:<24.1f}% | {tel14_a['conversion_rate']*100:<24.1f}%")
print(f"  Tactical Decisive Leads:           | {tel13_b['achieved']:<25d} | {tel14_b['achieved']:<25d}")
print(f"  Tactical Converted to Checkmate:   | {tel13_b['converted']:<25d} | {tel14_b['converted']:<25d}")
print(f"  Tactical Natural Conversion Rate:  | {tel13_b['conversion_rate']*100:<24.1f}% | {tel14_b['conversion_rate']*100:<24.1f}%")
