"""
experiments/M14_tactical_search/run_ablation_benchmarks.py — Controlled Single-Component Ablation Runner
Evaluates:
- Baseline TA-V2 (all ablations off)
- Ablation 1: Check Extension (+CheckExt)
- Ablation 2: SEE-guided Capture Ordering (+SEE-Ord)
- Ablation 3: Quiescence Check Evasion (+Q-Checks)
- Ablation 4: LMR Tactical Protection (+LMR-Guard)
- Combined: Synergistic candidate (+Combined)

Measures:
- Tactical Benchmark Solve Rate (overall and per category)
- Search Instrumentation Metrics (effective depth, nodes, evals, q-cost, re-searches, SEE decisions)
- Deadline compliance (max latency, 0 overshoots)
"""

import os
import sys
import time
import json
import chess

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from experiments.M14_tactical_search.search_instrumentation import InstrumentedSearchCore

SUITE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tactical_benchmark_suite.json")

ABLATION_VARIANTS = [
    {
        "id": "TA-V2-Baseline",
        "name": "Mahix TA-V2 Baseline",
        "desc": "Exact frozen baseline configuration",
        "check_ext": False,
        "see_ordering": False,
        "q_checks": False,
        "lmr_guard": False,
        "uncertainty": 0.040,
    },
    {
        "id": "Ablation-1-CheckExt",
        "name": "TA-V2 + CheckExt",
        "desc": "1-ply check extension in main search",
        "check_ext": True,
        "see_ordering": False,
        "q_checks": False,
        "lmr_guard": False,
        "uncertainty": 0.040,
    },
    {
        "id": "Ablation-2-SEE-Ord",
        "name": "TA-V2 + SEE-Ordering",
        "desc": "SEE-guided capture ordering in main search",
        "check_ext": False,
        "see_ordering": True,
        "q_checks": False,
        "lmr_guard": False,
        "uncertainty": 0.040,
    },
    {
        "id": "Ablation-3-Q-Checks",
        "name": "TA-V2 + Q-Checks",
        "desc": "Quiescence check evasion & no stand-pat while in check",
        "check_ext": False,
        "see_ordering": False,
        "q_checks": True,
        "lmr_guard": False,
        "uncertainty": 0.040,
    },
    {
        "id": "Ablation-4-LMR-Guard",
        "name": "TA-V2 + LMR-Guard",
        "desc": "Tactical exemption of killer moves from LMR",
        "check_ext": False,
        "see_ordering": False,
        "q_checks": False,
        "lmr_guard": True,
        "uncertainty": 0.040,
    },
    {
        "id": "Candidate-Combined",
        "name": "TA-V2 + Tactical Synergy",
        "desc": "Combined demonstrated tactical search improvements",
        "check_ext": True,
        "see_ordering": True,
        "q_checks": True,
        "lmr_guard": True,
        "uncertainty": 0.040,
    }
]

def run_ablation_eval(var_cfg, time_budget_ms=250):
    with open(SUITE_PATH, "r", encoding="utf-8") as f:
        suite = json.load(f)

    core = InstrumentedSearchCore(
        search_policy=2,
        use_see=True,
        check_ext=var_cfg["check_ext"],
        see_ordering=var_cfg["see_ordering"],
        q_checks=var_cfg["q_checks"],
        lmr_guard=var_cfg["lmr_guard"],
        uncertainty_threshold=var_cfg["uncertainty"]
    )

    print("=" * 80)
    print(f"RUNNING ABLATION: {var_cfg['name']} ({var_cfg['id']})")
    print(f"Description: {var_cfg['desc']}")
    print(f"Wall-Clock Budget: {time_budget_ms} ms")
    print("=" * 80)

    total_solved = 0
    cat_solved = {}
    cat_total = {}
    max_latency_ms = 0.0
    overshoots = 0

    # Aggregate instrumentation
    total_nodes = 0
    total_main_nodes = 0
    total_q_nodes = 0
    total_eval_calls = 0
    total_verifier_calls = 0
    total_pvs_researches = 0
    total_lmr_researches = 0
    total_see_evals = 0
    total_see_pruned = 0
    total_seldepth = 0
    total_completed_depth = 0

    for item in suite:
        fen = item["fen"]
        cat = item["category"]
        acceptable = item["acceptable_moves"]

        cat_total[cat] = cat_total.get(cat, 0) + 1

        t0 = time.perf_counter()
        res = core.search_fen(fen, time_limit_ms=time_budget_ms)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if elapsed_ms > max_latency_ms:
            max_latency_ms = elapsed_ms
        if elapsed_ms > time_budget_ms:
            overshoots += 1

        solved = (res["best_move"] in acceptable)
        if solved:
            total_solved += 1
            cat_solved[cat] = cat_solved.get(cat, 0) + 1

        total_nodes += res["total_nodes"]
        total_main_nodes += res["main_nodes"]
        total_q_nodes += res["q_nodes"]
        total_eval_calls += res["eval_calls"]
        total_verifier_calls += res["verifier_calls"]
        total_pvs_researches += res["pvs_researches"]
        total_lmr_researches += res["lmr_researches"]
        total_see_evals += res["see_evals"]
        total_see_pruned += res["see_pruned"]
        total_seldepth += res["max_seldepth"]
        total_completed_depth += res["completed_depth"]

    core.close()

    n = len(suite)
    solve_pct = (total_solved / n) * 100.0
    avg_nodes = total_nodes / n
    avg_main_nodes = total_main_nodes / n
    avg_q_nodes = total_q_nodes / n
    q_cost_pct = (total_q_nodes / max(1, total_nodes)) * 100.0
    avg_evals = total_eval_calls / n
    avg_verifier = total_verifier_calls / n
    avg_pvs_res = total_pvs_researches / n
    avg_lmr_res = total_lmr_researches / n
    avg_see_evals = total_see_evals / n
    avg_see_pruned = total_see_pruned / n
    see_prune_pct = (total_see_pruned / max(1, total_see_evals)) * 100.0
    avg_seldepth = total_seldepth / n
    avg_completed_depth = total_completed_depth / n

    cat_breakdown = {}
    for c in cat_total:
        s = cat_solved.get(c, 0)
        tot = cat_total[c]
        cat_breakdown[c] = {
            "solved": s,
            "total": tot,
            "pct": (s / tot) * 100.0
        }

    out = {
        "variant_id": var_cfg["id"],
        "name": var_cfg["name"],
        "description": var_cfg["desc"],
        "config": var_cfg,
        "solve_rate_pct": solve_pct,
        "solved": total_solved,
        "total_positions": n,
        "category_breakdown": cat_breakdown,
        "instrumentation": {
            "avg_completed_depth": avg_completed_depth,
            "avg_seldepth": avg_seldepth,
            "avg_nodes": avg_nodes,
            "avg_main_nodes": avg_main_nodes,
            "avg_q_nodes": avg_q_nodes,
            "quiescence_cost_pct": q_cost_pct,
            "avg_eval_calls": avg_evals,
            "avg_verifier_calls": avg_verifier,
            "avg_pvs_researches": avg_pvs_res,
            "avg_lmr_researches": avg_lmr_res,
            "avg_see_evals": avg_see_evals,
            "avg_see_pruned": avg_see_pruned,
            "see_prune_pct": see_prune_pct,
        },
        "timing": {
            "max_latency_ms": max_latency_ms,
            "overshoots_gt_250ms": overshoots
        }
    }

    print(f"Results for {var_cfg['name']}:")
    print(f"  Solve Rate:         {total_solved}/{n} ({solve_pct:.1f}%)")
    print(f"  Category Solves:    Sac={cat_breakdown.get('sacrifices',{}).get('pct',0):.1f}% | Def={cat_breakdown.get('defensive_resources',{}).get('pct',0):.1f}% | Qui={cat_breakdown.get('quiet_tactical_moves',{}).get('pct',0):.1f}% | Mat={cat_breakdown.get('mating_threats',{}).get('pct',0):.1f}% | Hor={cat_breakdown.get('horizon_effect',{}).get('pct',0):.1f}%")
    print(f"  Effective Depth:    Depth={avg_completed_depth:.1f}, Seldepth={avg_seldepth:.1f}")
    print(f"  Nodes / Search:     Total={avg_nodes:.0f} (Main={avg_main_nodes:.0f}, Q={avg_q_nodes:.0f}, Q-cost={q_cost_pct:.1f}%)")
    print(f"  Evaluation Calls:   NNUE={avg_evals:.0f}, Verifier={avg_verifier:.0f}")
    print(f"  Re-search Cost:     PVS={avg_pvs_res:.1f}, LMR={avg_lmr_res:.1f}")
    print(f"  SEE Decisions:      Evals={avg_see_evals:.0f}, Pruned={avg_see_pruned:.0f} ({see_prune_pct:.1f}%)")
    print(f"  Peak Latency:       {max_latency_ms:.1f} ms | Overshoots: {overshoots}")
    print("-" * 80)

    return out

def main():
    print("=" * 80)
    print("CONTROLLED SEARCH ABLATIONS: TACTICAL BENCHMARK & INSTRUMENTATION AUDIT")
    print("=" * 80)

    all_results = []
    for var in ABLATION_VARIANTS:
        res = run_ablation_eval(var, time_budget_ms=250)
        all_results.append(res)

    out_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ablation_benchmark_results.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    print("=" * 80)
    print("ABLATION COMPARISON MATRIX (at 250 ms tournament clock budget)")
    print(f"{'Variant':26s} | {'Solve %':7s} | {'Depth':5s} | {'Seldepth':8s} | {'Nodes':6s} | {'Q-Cost%':7s} | {'PVS Res':7s} | {'SEE Prune%':10s} | {'Max Lat':7s}")
    print("-" * 95)
    for r in all_results:
        inst = r["instrumentation"]
        tm = r["timing"]
        print(f"{r['name']:26s} | {r['solve_rate_pct']:6.1f}% | {inst['avg_completed_depth']:5.1f} | {inst['avg_seldepth']:8.1f} | {inst['avg_nodes']:6.0f} | {inst['quiescence_cost_pct']:6.1f}% | {inst['avg_pvs_researches']:7.1f} | {inst['see_prune_pct']:9.1f}% | {tm['max_latency_ms']:6.1f}ms")
    print("=" * 80)
    print(f"Full results saved to: {out_file}")

if __name__ == "__main__":
    main()
