import os
import sys
import json
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
json_path = os.path.join(PROJECT_ROOT, "experiments", "E015_milestone10_fixed_t1_vs_egs_full", "fixed_t1_vs_egs_full_results.json")

with open(json_path, "r", encoding="utf-8") as f:
    d = json.load(f)

eng_a = d["engine_a"]
eng_b = d["engine_b"]

w_a, d_a, l_a = 0, 0, 0
white_wins, black_wins, draws = 0, 0, 0

for p in d["pair_results"]:
    for g in [p["game1"], p["game2"]]:
        res = g["result"]
        if res == "1-0":
            white_wins += 1
            if g["white"] == eng_a: w_a += 1
            else: l_a += 1
        elif res == "0-1":
            black_wins += 1
            if g["white"] == eng_a: l_a += 1
            else: w_a += 1
        else:
            draws += 1
            d_a += 1

print(f"Total Games: {len(d['pair_results']) * 2}")
print(f"{eng_a}: +{w_a} ={d_a} -{l_a} -> {w_a + 0.5*d_a} / 100 ({d['statistics']['score_rate_a']*100:.1f}%)")
print(f"{eng_b}: +{l_a} ={d_a} -{w_a} -> {l_a + 0.5*d_a} / 100 ({(1-d['statistics']['score_rate_a'])*100:.1f}%)")
print(f"Color distribution: White Wins={white_wins}, Black Wins={black_wins}, Draws={draws}")
print(f"Statistics: Elo={d['statistics']['elo_point']:+.1f}, t={d['statistics']['paired_t_statistic']:+.4f}, p={d['statistics']['p_value']:.4e}")
print(f"Conversion: Fixed-T1={d['conversion_telemetry']['engine_a']}, EGS={d['conversion_telemetry']['engine_b']}")
print(f"Probing: {d['endgame_probing_telemetry']}")
