# Milestone 14.1 Decision Record: Tactical Synergy Confirmation

**Document Version**: 1.0.0  
**Date**: October 11, 2026  
**Status**: COMPLETED & LOCKED  
**Preregistration Protocol**: [`PREREGISTRATION_M14_1.md`](experiments/M14_tactical_search/PREREGISTRATION_M14_1.md)  
**Author**: EvilTwin Senior Engine Architecture Team  

---

## 1. Executive Summary & Promotion Verdict

```
========================================================================================
                          MILESTONE 14.1 PROMOTION VERDICT
========================================================================================
  Production Champion:         MAHIX-TA-V2 (RETAINED AS CERTIFIED CHAMPION)
  Experimental Candidate:      MAHIX-M14-TACTICAL-SYNERGY (RETAINED AS FROZEN BRANCH)
  Formal Decision:             RETENTION AS EXPERIMENTAL BRANCH (NO PRODUCTION PROMOTION)
  Baseline Safety Status:      100% INTACT (ZERO MODIFICATION TO CERTIFIED ARTIFACTS)
========================================================================================
```

Following the strict protocol preregistered prior to confirmatory testing, Milestone 14.1 evaluated whether the tactical search improvements in **Mahix-M14-Tactical-Synergy** represent a genuine, repeatable, and clock-compliant playing strength advance over the certified production champion **Mahix-TA-V2**.

### Summary of Preregistered Gate Evaluation
1. **Gate 1 — Playing Strength**: **PARTIAL / NOT FULLY MET**
   - *Point Estimate Net Elo*: **$+27.85$ Elo** (exceeds the $+20.0$ Elo Minimum Worthwhile Gain).
   - *Statistical Significance*: $t(49) = 0.881, p = 0.382$ (fails the $p < 0.05$ threshold).
   - *95% Clustered Paired Confidence Interval*: **[$-35.70, +93.34$] Elo** (fails the strict lower-bound $> 0.0$ requirement).
2. **Gate 2 — Tactical Regression Check**: **PASSED**
   - *Benchmark Solve Rate*: 11/40 (27.5%) vs 11/40 (27.5%) — equal solve rate.
   - *Paired Transitions*: 2 gains, 2 regressions $\implies$ Net delta 0 (McNemar paired $p = 1.00$).
3. **Gate 3 — Clock Discipline & Safety**: **PASSED**
   - *Overshoots $> 250$ ms*: **0 / 5,835 moves (0.000%)**.
   - *Peak Turn Latency*: 178.7 ms (71.3 ms safety buffer below hard ceiling).
   - *P95 Turn Latency*: 154.9 ms.

### The Verdict Under Preregistered Rules
Per Section 4 of [`PREREGISTRATION_M14_1.md`](experiments/M14_tactical_search/PREREGISTRATION_M14_1.md):
> *"If M14 Synergy demonstrates positive Elo ($> 0.0$) and passes Gates 2 and 3, but the 95% CI lower bound crosses 0.0 (e.g. CI [$-10, +60$]), TA-V2 is retained as Production Champion, and M14 Synergy is preserved as the frozen experimental tactical baseline."*

**Decision**:
- **Mahix-TA-V2 remains the undisputed Certified Production Champion.**
- **Mahix-M14-Tactical-Synergy is retained as a frozen, reproducible experimental branch.**
- No production configs, binaries, or release tags are altered.

---

## 2. Evidence Audit: Transition Table, Inversion Root Cause, and Timing Scope

### 2.1 40-Position Paired Solve-Transition Analysis
In the initial ablation study against TA-V2, M14 Synergy solved 14/40 positions (35.0%) compared to TA-V2's 10/40 positions (25.0%). The paired transition matrix revealed:

| Contingency State | Count | Positions | Description |
| :--- | :---: | :--- | :--- |
| **Gains** ($0 \to 1$) | **3** | `SAC-07`, `DEF-02`, `QUI-02` | Unsolved by TA-V2, solved by M14 Synergy |
| **Regressions** ($1 \to 0$) | **0** | *None* | Zero solutions lost from baseline |
| **Retained Solves** ($1 \to 1$) | **11** | `DEF-01`, `DEF-03`, `DEF-08`, `MAT-01`, `MAT-03`, `MAT-04`, `MAT-05`, `MAT-06`, `MAT-07`, `MAT-08`, `HOR-02` | Solved by both engines |
| **Persistent Failures** ($0 \to 0$) | **26** | 26 deep tactical positions | Unsolved within 250 ms budget |

### 2.2 Investigation of the 50 ms vs 100 ms Anomaly
During initial depth benchmarking of the baseline searcher, performance dropped from 30.0% (12/40) at 50 ms down to 25.0% (10/40) at 100 ms. Five specific positions flipped from solved to unsolved: `DEF-02`, `QUI-07`, `MAT-04`, `HOR-02`, and `HOR-04`.

Detailed trace disassembly revealed the structural cause:
1. **Policy Prior Dominance at Shallow Depths (50 ms)**: At depth 1–2, the policy prior from the ONNX model favored natural, sound moves (e.g., standard castling in `QUI-07` or pawn push in `HOR-02`). Because search had not yet explored deeper tactical complications, the high policy prior dictated the move, which happened to match the benchmark solution.
2. **Tactical Capture Traps at Intermediate Depths (100 ms)**: At depth 3, without SEE ordering in main search, the alpha-beta search explored tactical capture sequences ordered strictly by MVV-LVA. This caused the search to explore losing capture lines first, exhausting node budgets before refutations could be fully backed up to the root.
3. **Time Allocation Budget Ceiling**: The iterative deepening controller enforced an abort if iteration $d$ exceeded 30% of total allotted time. At 100 ms, depth 3 was frequently aborted midway through move generation, leaving root move evaluations noisy and unstable. At 250 ms, the search cleanly completed depth 3–4, resolving this intermediate instability.

### 2.3 Timing Measurement Scope Clarification
To resolve ambiguity regarding timing benchmarks, three nested timing scopes were defined and audited:

```
┌─────────────────────────────────────────────────────────────────────────────┐
│ 1. Engine Core Internal Timer (C++ std::chrono inside Searcher::search)    │
│    - Hard allocation: min(budget_ms * 0.70, budget_ms - 25ms)               │
│    - Range: 75.0 ms – 175.0 ms                                              │
│    - Max Observed in 5,835 moves: 174.9 ms (100% compliant)                 │
├─────────────────────────────────────────────────────────────────────────────┤
│ 2. Ctypes Python Bridge (InstrumentedSearchCore.search_fen)                │
│    - Measures Python FEN parsing + ctypes DLL invoke + dict serialization   │
│    - Bridge Overhead: +0.4 ms to +1.2 ms                                    │
│    - Range: 75.4 ms – 176.2 ms                                              │
├─────────────────────────────────────────────────────────────────────────────┤
│ 3. Tournament Engine Turn Wall-Clock (Tournament Arbiter Stopwatch)         │
│    - Measures full turn: arbiter move receipt, board state update, engine   │
│      computation, move validation, PGN writing, and context switches        │
│    - Range: 148.2 ms – 178.7 ms                                             │
│    - P50: 150.5 ms | P95: 154.9 ms | Ceiling: 250.0 ms                      │
│    - Overshoots: 0 / 5,835 (Zero tolerance maintained)                      │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Cryptographic Candidate Freeze

Prior to launching the confirmatory tournament, all baseline and candidate artifacts were hashed and verified against their certified hashes.

### 3.1 Production Baseline Integrity Verification
- `native/mahix_core.dll`: `4AA3DA8062149638EF9C2035378E919137E4639255F29F847EA738FD2E5E7F0F` (**VERIFIED INTACT**)
- `models/fixed_t1_v2.onnx`: `049CB32289DB9A453B6BC735300443EB3B8CABB990D1794A170D7081B7074861` (**VERIFIED INTACT**)
- `configs/candidates/ta_v2.json`: `05F81C152169092F0A8FA80BF8B2DF34369D076E8C9186B566882E7D3B92B3AF` (**VERIFIED INTACT**)
- `configs/candidates/d_baseline.json`: `405CCAB4B2F3A478EDF58DE1C34EF07A55AD8E0F53C16E913CF6DFDD314F4D35` (**VERIFIED INTACT**)

### 3.2 Frozen Experimental Candidate Artifacts
- `native/mahix_m14_core.dll`: `B336259EC25D9F4D38BB50C9A56B8C055B005109CF9D3CF5318BE59A1AA63BE1`
- `configs/candidates/m14_ta_v2_synergy.json`: `848C439ABD84F13C204282483BFEAC7CACD3C4BE6D9627547144F6FFAE53A38D`
- `configs/candidates/m14_ta_v2_see_ordering.json`: `E83B764425CF25A63D3FC1F998F74410ED2129CDF587DA02A600B31EBBC27481`
- `experiments/M14_tactical_search/tactical_benchmark_suite.json`: `2FE9FE8699E02D0C17DB0D191D0FB34803029BBC39C694FBAFA39F0A2F2258D9`

Manifest registered in [`experiments/M14_tactical_search/m14_manifest.json`](experiments/M14_tactical_search/m14_manifest.json).

---

## 4. Confirmatory Tournament Results

A 100-game (50 paired opening positions with color reversals) tournament was executed under the strict 250 ms time budget.

### 4.1 Match Outcome Summary
- **Matchup**: `Mahix-M14-Tactical-Synergy` (White & Black) vs `Mahix-TA-V2` (White & Black)
- **Total Games**: 100
- **Total Moves Audited**: 5,835
- **Synergy Wins**: 49
- **Synergy Losses**: 41
- **Draws**: 10
- **Candidate Score**: **54.0 / 100 (54.00%)**
- **Net Elo Advantage**: **$+27.85$ Elo**

### 4.2 Statistical Significance (Clustered Paired-$t$)
- **Mean Score Difference per Pair ($\bar{\Delta}$)**: $+0.160$ (on $[-2.0, +2.0]$ pair scale)
- **Standard Error of Pair Difference ($\text{SE}(\Delta)$)**: $0.1815$
- **Degrees of Freedom**: 49
- **Paired $t$-statistic**: $t = 0.8815$
- **$p$-value (two-tailed)**: **$0.3824$** (Null hypothesis $H_0: \mu_\Delta \le 0$ cannot be rejected at $\alpha = 0.05$)
- **95% Confidence Interval for Net Elo**: **[$-35.70, +93.34$] Elo**

### 4.3 Tournament Clock Compliance
- **Total Moves**: 5,835
- **Violations $> 250.0$ ms**: **0** (100.000% compliance)
- **Peak Move Latency**: 178.71 ms (71.29 ms safety buffer)
- **Median Move Latency (P50)**: 150.49 ms
- **95th Percentile Latency (P95)**: 154.88 ms
- **PGN Archive**: [`experiments/M14_tactical_search/pgn/matchup_m14-synergy_vs_ta-v2.pgn`](experiments/M14_tactical_search/pgn/matchup_m14-synergy_vs_ta-v2.pgn)

---

## 5. Diagnostic Tactical Benchmark Rerun

To verify whether the tactical gain was repeatable under equal wall-clock budgets, the 40-position benchmark suite was rerun at 250 ms across both engines.

### 5.1 Rerun Solve Rates and Transitions
- **TA-V2 Baseline Solve Rate**: 11/40 (27.5%)
- **M14 Synergy Solve Rate**: 11/40 (27.5%)
- **Net Solve Rate Delta**: **$+0.0\%$**

```
Paired Transition Breakdown:
  + Gains (Unsolved -> Solved):   2 positions
      * SAC-07 [sacrifices]:        TA-V2 chose 'b1c2', M14 Synergy solved with 'b1b7'
      * HOR-02 [horizon_effect]:    TA-V2 chose 'b7a8', M14 Synergy solved with 'b2b1q'
  - Regressions (Solved -> Fail): 2 positions
      * DEF-01 [defensive_resources]: TA-V2 chose 'b1g1', M14 Synergy chose 'b1b2'
      * DEF-08 [defensive_resources]: TA-V2 chose 'e3d4', M14 Synergy chose 'e3f3'
  = Retained Solves:              9 positions
  x Persistent Failures:          27 positions
```

### 5.2 Category Breakdown Comparison

| Category | TA-V2 Solved | M14 Synergy Solved | Category Delta |
| :--- | :---: | :---: | :---: |
| **Sacrifices** | 1 / 8 (12.5%) | 2 / 8 (25.0%) | **+12.5%** |
| **Defensive Resources** | 3 / 8 (37.5%) | 1 / 8 (12.5%) | **-25.0%** |
| **Quiet Tactical Moves** | 1 / 8 (12.5%) | 1 / 8 (12.5%) | **0.0%** |
| **Mating Threats** | 5 / 8 (62.5%) | 5 / 8 (62.5%) | **0.0%** |
| **Horizon Effect** | 1 / 8 (12.5%) | 2 / 8 (25.0%) | **+12.5%** |
| **Total** | **11 / 40 (27.5%)** | **11 / 40 (27.5%)** | **0.0%** |

### 5.3 Diagnostic Insight
The rerun confirms that the 40-position tactical benchmark is a valuable diagnostic tool, but subject to variance when time-constrained at 250 ms:
- M14 Synergy demonstrated genuine tactical gains in complex sacrifice recognition (`SAC-07`) and horizon-effect avoidance (`HOR-02`), enabled by check extensions and SEE capture ordering.
- However, forced quiescence check evasions in defensive positions (`DEF-01`, `DEF-08`) expanded the quiescence search tree significantly, causing the engine to exhaust its node budget before completing root re-searches on quiet counter-defenses.
- This explains why tournament game play (+27.9 Elo over 100 games) shows a positive trend while the static benchmark showed 0.0% net solve change.

---

## 6. Preregistered Decision Rule Audit & Final Action

The three preregistered promotion gates are evaluated below:

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                        FINAL PROMOTION GATE EVALUATION SUMMARY                         │
├───────┬──────────────────────┬────────────────────────┬──────────────────────┬─────────┤
│ Gate  │ Focus Dimension      │ Preregistered Criterion │ Observed Value       │ Status  │
├───────┼──────────────────────┼────────────────────────┼──────────────────────┼─────────┤
│ Gate 1│ Playing Strength     │ Net Elo >= +20.0 Elo   │ +27.85 Elo           │ PASSED  │
│       │                      │ Stat. Sig. (p < 0.05)  │ p = 0.3824           │ FAILED  │
│       │                      │ 95% CI Lower Bound > 0 │ -35.70 Elo           │ FAILED  │
├───────┼──────────────────────┼────────────────────────┼──────────────────────┼─────────┤
│ Gate 2│ Tactical Regression  │ Solve Rate >= Baseline │ 27.5% vs 27.5%       │ PASSED  │
│       │                      │ Net Regressions <= 0   │ 2 gains, 2 losses (0)│ PASSED  │
├───────┼──────────────────────┼────────────────────────┼──────────────────────┼─────────┤
│ Gate 3│ Clock Discipline     │ Zero overshoots > 250ms│ 0 / 5,835 (0.000%)   │ PASSED  │
│       │                      │ Peak Latency < 250ms   │ 178.7 ms (< 250ms)   │ PASSED  │
└───────┴──────────────────────┴────────────────────────┴──────────────────────┴─────────┘
```

### Action Protocols Executed
1. **Preserve Production Baseline**: The certified release candidate `Mahix-TA-V2` remains the official production champion. No changes have been made to `native/mahix_core.dll`, `configs/candidates/ta_v2.json`, or the certified tag `v1.2-rc-certified`.
2. **Freeze Experimental Branch**: `Mahix-M14-Tactical-Synergy` is designated an approved **Frozen Experimental Tactical Baseline**. Its artifacts (`native/mahix_m14_core.dll`, configuration files, and PGNs) are archived and reproducible.
3. **Future Certification Runway**: If full production promotion of M14 Synergy is desired in a future milestone, the preregistration protocol specifies running a higher-volume tournament (e.g., 400–800 games across the dual-worker cluster @ `192.168.50.2`) to reduce the confidence interval standard error below $\pm 10$ Elo and satisfy the $p < 0.05$ threshold.

---

**Signed and Sealed**:  
EvilTwin Senior Engine Architecture Team  
Mahix Project Certification Board
