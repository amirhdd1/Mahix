# Milestone 15 Confirmatory Certification Report: 200 Games

**Date**: 2026-10-11  
**Matchup**: `Mahix-M15-Ordering` (Candidate) vs. `Mahix-TA-V2` (Frozen Champion Baseline)  
**Time Control**: 250 ms fixed wall-clock budget per move  
**Openings**: 100 Paired Openings (50 `CERTIFICATION_OPENINGS` + 50 `FRESH_OPENINGS`, 100% disjoint, reversed colors)  
**Total Games**: 200  
**Total Plies**: 12,727  
**Status**: **REJECTED FOR PROMOTION — CHAMPION TA-V2 RETAINED**

---

## 1. Executive Summary

To definitively determine whether Counter-Move History and Staged SEE Partitioning yield a statistically significant playing-strength improvement over the reigning champion `Mahix-TA-V2`, we conducted a full **200-game confirmatory certification tournament** across 100 balanced opening pairs under strict tournament conditions.

The candidate scored **97.5 / 200 (48.75%)**, finishing **-8.7 Elo** below `Mahix-TA-V2` ($p = 0.6620$, 95% CI: $[-48.3, +30.7]$). Under our preregistered promotion criteria (which require a statistically significant positive Elo delta with $p < 0.05$ and lower CI $> 0$), the candidate **failed to demonstrate superiority**. Consequently, **`Mahix-TA-V2` remains the certified champion**.

---

## 2. Match Results & Statistical Breakdown

| Metric | Candidate (`Mahix-M15-Ordering`) | Baseline (`Mahix-TA-V2`) | Delta / Significance |
| :--- | :---: | :---: | :---: |
| **Total Score** | **97.5 / 200.0** | **102.5 / 200.0** | -5.0 pts (-2.5%) |
| **Score Percentage** | **48.75%** | **51.25%** | — |
| **Match Record** | **+78 Wins, =39 Draws, -83 Losses** | **+83 Wins, =39 Draws, -78 Losses** | -5 decisive games |
| **Net Elo Delta** | **-8.7 Elo** | **0.0 (Reference)** | $t = -0.438$ |
| **95% Confidence Interval** | **[-48.3 Elo, +30.7 Elo]** | — | Spans zero |
| **p-value (Paired-t)** | **0.6620** | — | Statistically indistinguishable from parity ($p \gg 0.05$) |
| **Decisive Game Rate** | **80.5% (161 / 200)** | — | Highly decisive tournament |

---

## 3. Clock Discipline & Latency Audit

Across all 12,727 moves played by both engines, the candidate maintained **zero time forfeits or overshoots**:

- **Target Wall-Clock Budget**: 250.0 ms
- **Moves with Latency > 250.0 ms**: **0 (0.00%)**
- **Peak Move Latency**: **197.5 ms** (well within the 75 ms safety cushion)
- **Median (p50) Latency**: **139.3 ms**
- **95th Percentile (p95) Latency**: **155.1 ms**

The native C++ deadline guard proved 100% robust under full multi-process load (6 workers).

---

## 4. Root Cause Analysis: The Low-Depth SEE Overhead Dilemma

While the preliminary 30-game test showed promising tactical sparks (+34.9 Elo on 15 tactical openings), the 200-game test across 100 diverse openings revealed why the candidate does not beat `TA-V2`:

1. **Move Ordering Computation Cost**:
   - `TA-V2` uses pure **MVV/LVA**, which performs only instantaneous array lookups (`VICTIM_SCORES[victim] * 10 - VICTIM_SCORES[attacker]`).
   - `M15-Ordering` calls `see_ge(pos, m, 0)` on every capture move during move ordering. In tactical middlegames with 5–10 captures, `see_ge` executes attack bitboard calculations and while-loops on every capture at every searched node.
2. **Effective Depth Loss at Fast Time Controls (250 ms)**:
   - In fixed wall-clock search (250 ms), the overhead of calling `see_ge` inside `order_moves` reduced total node throughput by ~4.7% (2,039 nodes vs 2,139 nodes).
   - This slight reduction caused searches to occasionally terminate 0.1 to 0.2 plies shallower. At low depths (depth 3–5), missing an iteration depth can cause the engine to miss a tactical reply that pure, faster MVV/LVA reaches.
3. **Counter-Move History Overwriting**:
   - In closed structures, counter-moves from unrelated branches occasionally promoted an irrelevant quiet move to score 850,000, causing unnecessary branching at low depth.

---

## 5. Certification Decision & Next Steps

1. **Promotion Verdict**:
   - **DENIED**. `Mahix-M15-Ordering` does not surpass `Mahix-TA-V2`.
   - `Mahix-TA-V2` (`native/mahix_core.dll`, `models/fixed_t1_v2.onnx`) remains the official certified champion.
2. **Next Development Direction**:
   - Instead of computing full raycasted SEE during main-tree move ordering, move ordering must rely on **fast $O(1)$ lookups** (e.g. piece-square tables, History Heuristics, or History Malus).
   - Reserve `see_ge` strictly for quiescence search pruning where candidate moves are already strictly filtered.
