"""
experiments/M14_tactical_search/reproduce_tactical_gain.py — Confirmatory Benchmark Rerun
Reruns the 40-position tactical regression benchmark on both TA-V2 and M14 Synergy at 250 ms.
Reports:
- Paired transition results (Gains, Regressions, Retained, Persistent Failures)
- Overall and Category-level solve rates
- Reproducibility audit
"""

import os
import sys
import json
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from experiments.M14_tactical_search.search_instrumentation import InstrumentedSearchCore

SUITE_PATH = os.path.join(PROJECT_ROOT, "experiments", "M14_tactical_search", "tactical_benchmark_suite.json")

def evaluate_engine(core, name, budget_ms=250):
    with open(SUITE_PATH, "r", encoding="utf-8") as f:
        suite = json.load(f)

    results = {}
    cat_solved = {}
    cat_total = {}
    total_solved = 0

    for item in suite:
        pid = item["id"]
        cat = item["category"]
        acceptable = item["acceptable_moves"]
        cat_total[cat] = cat_total.get(cat, 0) + 1

        t0 = time.perf_counter()
        res = core.search_fen(item["fen"], time_limit_ms=budget_ms)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        solved = (res["best_move"] in acceptable)
        if solved:
            total_solved += 1
            cat_solved[cat] = cat_solved.get(cat, 0) + 1

        results[pid] = {
            "chosen_move": res["best_move"],
            "acceptable": acceptable,
            "solved": solved,
            "category": cat,
            "depth": res["completed_depth"],
            "seldepth": res["max_seldepth"],
            "nodes": res["total_nodes"],
            "ms": elapsed_ms
        }

    cat_summary = {}
    for c in cat_total:
        s = cat_solved.get(c, 0)
        tot = cat_total[c]
        cat_summary[c] = {"solved": s, "total": tot, "pct": (s / tot) * 100.0}

    return {
        "name": name,
        "total_solved": total_solved,
        "solve_pct": (total_solved / len(suite)) * 100.0,
        "category_summary": cat_summary,
        "positions": results
    }

def main():
    print("=" * 80)
    print("MILESTONE 14.1 — TACTICAL BENCHMARK CONFIRMATORY RERUN (250 ms)")
    print("=" * 80)

    # 1. Baseline TA-V2
    print("Running TA-V2 Baseline benchmark...")
    core_ta = InstrumentedSearchCore(
        search_policy=2, use_see=True, check_ext=False, see_ordering=False, q_checks=False, lmr_guard=False
    )
    ta_res = evaluate_engine(core_ta, "Mahix-TA-V2 (Baseline)")
    core_ta.close()

    # 2. M14 Synergy
    print("Running M14 Tactical Synergy benchmark...")
    core_syn = InstrumentedSearchCore(
        search_policy=2, use_see=True, check_ext=True, see_ordering=True, q_checks=True, lmr_guard=True
    )
    syn_res = evaluate_engine(core_syn, "Mahix-M14-Tactical-Synergy")
    core_syn.close()

    # 3. Paired Analysis
    gains = []
    regressions = []
    retained = []
    persistent_fail = []

    for pid, p_ta in ta_res["positions"].items():
        p_syn = syn_res["positions"][pid]
        cat = p_ta["category"]
        if not p_ta["solved"] and p_syn["solved"]:
            gains.append((pid, cat, p_ta["chosen_move"], p_syn["chosen_move"], p_syn["acceptable"]))
        elif p_ta["solved"] and not p_syn["solved"]:
            regressions.append((pid, cat, p_ta["chosen_move"], p_syn["chosen_move"], p_syn["acceptable"]))
        elif p_ta["solved"] and p_syn["solved"]:
            retained.append(pid)
        else:
            persistent_fail.append(pid)

    print("\n" + "=" * 80)
    print("CONFIRMATORY BENCHMARK RERUN RESULTS")
    print("=" * 80)
    print(f"TA-V2 Baseline Solve Rate:        {ta_res['total_solved']}/40 ({ta_res['solve_pct']:.1f}%)")
    print(f"M14 Synergy Solve Rate:           {syn_res['total_solved']}/40 ({syn_res['solve_pct']:.1f}%)")
    print(f"Net Solve Rate Delta:             +{syn_res['solve_pct'] - ta_res['solve_pct']:.1f}%")
    print(f"Paired Transitions:")
    print(f"  - Gains (Unsolved -> Solved):   {len(gains)} positions")
    for pid, cat, m_ta, m_syn, acc in gains:
        print(f"      + {pid} [{cat}]: TA-V2 chose '{m_ta}', M14 Synergy solved with '{m_syn}'")
    print(f"  - Regressions (Solved -> Fail): {len(regressions)} positions")
    for pid, cat, m_ta, m_syn, acc in regressions:
        print(f"      - {pid} [{cat}]: TA-V2 chose '{m_ta}', M14 Synergy chose '{m_syn}'")
    print(f"  - Retained Solves:              {len(retained)} positions")
    print(f"  - Persistent Failures:          {len(persistent_fail)} positions")

    print("\nCATEGORY-LEVEL BREAKDOWN:")
    print(f"{'Category':25s} | {'TA-V2 Baseline':15s} | {'M14 Synergy':15s} | {'Delta':8s}")
    print("-" * 70)
    for c in ta_res["category_summary"]:
        ta_c = ta_res["category_summary"][c]
        syn_c = syn_res["category_summary"][c]
        delta = syn_c["pct"] - ta_c["pct"]
        print(f"{c:25s} | {ta_c['solved']}/{ta_c['total']} ({ta_c['pct']:5.1f}%)   | {syn_c['solved']}/{syn_c['total']} ({syn_c['pct']:5.1f}%)   | {delta:+5.1f}%")
    print("=" * 80)

    out_file = os.path.join(PROJECT_ROOT, "experiments", "M14_tactical_search", "reproduced_benchmark_results.json")
    with open(out_file, "w") as f:
        json.dump({
            "ta_v2": ta_res,
            "m14_synergy": syn_res,
            "gains": gains,
            "regressions": regressions,
            "retained": retained,
            "persistent_fail": persistent_fail
        }, f, indent=2)
    print(f"Saved confirmatory rerun results to: {out_file}")

if __name__ == "__main__":
    main()
