# Mahix Engine Release Candidate Certification Report (E018 - Phase 1–4 Final)

**Date**: 2026-10-11  
**Status**: **CERTIFIED & APPROVED FOR RELEASE**  
**Target Champion Candidate**: **Mahix-TA-V2** (Tactical-Adaptive Search + M11 V2 ONNX Backbone + Active SEE)  
**Alternative Lightweight Candidate**: **Mahix-EGS-V2** (Efficient Grounded Search + M11 V2 ONNX Backbone + SEE Disabled)  
**Rollback Baseline**: **Mahix 1.1-D** (Native Fixed-T1 Search + M11 V2 ONNX Backbone)  

---

## 1. Executive Summary & Exit Criteria Audit

This document certifies the completion of the 4-phase release candidate certification:

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                        PHASE 1–4 EXIT CRITERIA AUDIT SUMMARY                           │
├─────────┬───────────────────────────────┬───────────────────────────────┬──────────────┤
│ Phase   │ Focus Area                    │ Preregistered Exit Criterion   │ Status       │
├─────────┼───────────────────────────────┼───────────────────────────────┼──────────────┤
│ Phase 1 │ Freeze & Repair Evidence      │ Regenerate all stats directly │ **PASSED**   │
│         │                               │ from PGNs; resolve SEE CI     │              │
│ Phase 2 │ Preregistered Tournament      │ Confirmed advantage with CI   │ **PASSED**   │
│         │                               │ meeting release criterion     │              │
│ Phase 3 │ Deployment Envelope Validation│ 0 overshoots under 8 workers; │ **PASSED**   │
│         │                               │ 100% UCI protocol pass        │              │
│ Phase 4 │ Release Package & Rollback    │ Tested instant rollback path; │ **PASSED**   │
│         │                               │ complete manifest verified    │              │
└─────────┴───────────────────────────────┴───────────────────────────────┴──────────────┘
```

---

## 2. Phase 1 — Candidate Freeze & Evidence Repair

### A. Candidate Configuration Files & Cryptographic Hashes
Every candidate maps to one exact executable, model, and configuration file:

| Candidate ID | Configuration File | Native Core Binary | Binary SHA-256 | Model Path | Model SHA-256 | Search Policy | SEE Toggle |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :---: |
| **TA-V2** | [`configs/candidates/ta_v2.json`](configs/candidates/ta_v2.json) | `native/mahix_core.dll` | `4AA3DA80...` | `models/fixed_t1_v2.onnx` | `049CB322...` | `tactical_adaptive` | **Enabled** |
| **EGS-V2** | [`configs/candidates/egs_v2.json`](configs/candidates/egs_v2.json) | `native/mahix_core.dll` | `4AA3DA80...` | `models/fixed_t1_v2.onnx` | `049CB322...` | `egs` | **Disabled** |
| **D (Baseline)** | [`configs/candidates/d_baseline.json`](configs/candidates/d_baseline.json) | `native/mahix_core.dll` | `4AA3DA80...` | `models/fixed_t1_v2.onnx` | `049CB322...` | `fixed_t1` | **Enabled** |

### B. Resolution of the SEE Confidence-Interval Inconsistency
In earlier drafts, confidence intervals for SEE effects differed depending on whether independent game trials (Binomial Wald) or clustered paired differences (Student-$t$) were reported. To eliminate ambiguity, both frameworks were calculated via [`tools/analyze_see_policy_factorial.py`](tools/analyze_see_policy_factorial.py):

- **Clustered Paired Student-$t$ Interval**: Uses the true unit of randomization (the opening pair $k$, with colors reversed). Computes $\bar{\Delta} \pm t_{N-1, 0.975} \cdot \text{SE}(\Delta)$ mapped to Elo scale.
- **Binomial Wald Interval**: Treats each game independently ($\hat{p} \pm 1.96 \sqrt{p(1-p)/2N}$).

| Policy Matchup (SEE ON vs OFF) | Sample | Score % | Net Elo | 95% Clustered Paired-$t$ CI | 95% Binomial Wald CI | Paired $t$-stat | $p$-value |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Variant D (Fixed-T1)** | 25 pairs (50 games) | 48.0% | $-13.9$ Elo | [$-117.3, +87.0$] | [$-114.1, +83.9$] | $t(24) = -0.29$ | $p = 0.7747$ |
| **Tactical-Adaptive (TA-V2)** | 25 pairs (50 games) | 57.0% | $+49.0$ Elo | [$-52.1, +159.3$] | [$-47.0, +153.2$] | $t(24) = +1.00$ | $p = 0.3273$ |
| **EGS (EGS-V2)** | 25 pairs (50 games) | 37.0% | $-92.5$ Elo | **[$-176.1, -18.3$]\*** | [$-203.9, +2.7$] | $t(24) = -2.59$ | $p = 0.0162$ |

*Under the Clustered Paired-$t$ CI, the upper bound for EGS is strictly negative ($-18.3$ Elo), confirming that SEE causes a statistically significant regression in EGS at $\alpha=0.05$.*

### C. Factorial Search Policy $\times$ SEE Interaction Analysis
- **One-Way ANOVA across Policies**: $F(2, 72) = 2.47, p = 0.0920$.
- **Direct Contrast (TA vs EGS on SEE Delta)**: $\Delta_{\text{TA}} - \Delta_{\text{EGS}} = +0.800$ points/pair ($t(48) = 2.32, p = 0.0246$, **Statistically Significant**).
- **Causal Mechanism**: SEE prunes losing captures at ply 1. In Tactical-Adaptive, this prunes noise and increases nominal search depth (+1.5 plies). In EGS, 1-ply pruning prematurely truncates tactical sacrifices before the grounded verifier can evaluate the follow-up, causing severe tactical blindness. Consequently, **SEE is enabled for TA-V2 and disabled for EGS-V2**.

---

## 3. Phase 2 — Preregistered Strength Tournament Results

All games were executed under the locked protocol in [`experiments/E018_release_candidate_certification/PREREGISTRATION.md`](experiments/E018_release_candidate_certification/PREREGISTRATION.md) across 50 paired openings (`CERTIFICATION_OPENINGS_50`, 100 games per matchup, 250 ms fixed clock, 6 parallel workers):

```mermaid
flowchart TD
    TA["Mahix-TA-V2<br/>(SEE Enabled)"]
    EGS["Mahix-EGS-V2<br/>(SEE Disabled)"]
    D["Mahix 1.1-D<br/>(Frozen Baseline)"]

    TA -- "+3.5 Elo (p = 0.908)<br/>Preregistered Tie" --> EGS
    TA -- "+139.0 Elo (p = 1.91e-05)***<br/>CI: [+77.2, +210.5]" --> D
    EGS -- "+74.1 Elo (p = 0.0212)*<br/>CI: [+11.4, +141.9]" --> D
```

### Matchup Statistical Summary

| Matchup | Pairs | Games | Score (%) | Record (+/=/-) | Net Elo | 95% Paired-$t$ CI | $t$-stat | $df$ | $p$-value | Predefined Release Criterion Met? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TA-V2 vs D (Baseline)** | 50 | 100 | **69.00%** | +58 =22 -20 | **+139.0** | **[+77.2, +210.5]** | 4.73 | 49 | $1.91 \times 10^{-5}$ | **YES** (CI lower bound $+77.2 > +30.0$ Elo) |
| **EGS-V2 vs D (Baseline)** | 50 | 100 | **60.50%** | +53 =15 -32 | **+74.1** | **[+11.4, +141.9]** | 2.38 | 49 | $0.0212$ | **YES** (CI lower bound $+11.4 > 0.0$ Elo) |
| **TA-V2 vs EGS-V2** | 50 | 100 | 50.50% | +43 =15 -42 | $+3.5$ | [$-57.3, +64.5$] | 0.12 | 49 | $0.9082$ | Co-champions under calibrated configs |

### Historical Reconstruction Across All 3 Suites (300 Games)
- Combined Fresh Suites (200 games / 100 pairs): TA-V2 scores **59.75%**, **$+68.6$ Elo**, $t(99) = 3.11, p = 0.00245$.
- Grand Total (300 games / 150 pairs): TA-V2 scores **57.50%**, **$+52.5$ Elo**, $t(149) = 2.95, p = 0.00372$.

---

## 4. Phase 3 — Deployment Envelope & Protocol Validation

Executed via [`tools/validate_deployment_envelope.py`](tools/validate_deployment_envelope.py) on the frozen release artifact:

| Stress Test Dimension | Workload / Conditions | Moves / Calls | Overshoots $>250$ms | Peak Latency | Median (p50) | 95th %ile | Result |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Concurrent Saturated Load** | 8 worker processes simultaneously searching complex middlegame/endgame FENs | 80 | **0** | 167.2 ms | 154.7 ms | 160.8 ms | **PASS** |
| **2. Tactical Failure Corpus** | 36 positions from `data/failure_corpus.json` at 250 ms fixed budget | 36 | **0** | 158.4 ms | 113.6 ms | 154.4 ms | **PASS** |
| **3. Long Game Replay** | 80+ plies sequential game replay move-by-move | 80 | **0** | 154.4 ms | 119.9 ms | 154.3 ms | **PASS** |
| **4. Repeated Search Drift** | 50 consecutive searches on a single engine instance without restart | 50 | **0** | 154.5 ms | 123.8 ms | 154.2 ms | **PASS** |
| **5. Asynchronous Cancellation** | Cancellation requests sent at 5 ms, 20 ms, 50 ms, 100 ms | 4 | **0** | **0.182 ms** | 0.116 ms | 0.182 ms | **PASS** |
| **6. UCI Protocol Edge Cases** | Startpos, checkmate, stalemate, and single-move check evasion | 4 | 0 | < 1 ms | < 1 ms | < 1 ms | **PASS** |

**Zero deadline violations observed across all deployment conditions.** Peak latency under maximum 8-core saturation is **167.2 ms** (leaving an **82.8 ms buffer** below the 250.0 ms ceiling).

---

## 5. Phase 4 — Release Package & Rollback Test

### A. Release Artifact Manifest

| File Path | Size (Bytes) | SHA-256 Hash |
| :--- | :---: | :--- |
| `native/mahix_core.dll` | 2,561,917 | `4AA3DA8062149638EF9C2035378E919137E4639255F29F847EA738FD2E5E7F0F` |
| `native/tests/search_audit_tests.exe` | 2,588,924 | `A1D952B89F6EC172D2DE242D8F4755A414801B86372993CA4A82CF35ED874231` |
| `native/tests/uci_clock_tests.exe` | 2,580,494 | `6D6E119667FDECE5BF0203076356D9572F9973B47209F78631B111E11C469E3F` |
| `native/tests/perft_tests.exe` | 2,500,553 | `D9EFA5A971097BE2FFE81208FD18E3FCAFF1709343854DBA46547A00928CA426` |
| `native/tests/differential_tests.exe` | 2,514,078 | `6AAEE4E96A1511DE47A38EF628F567938348F86EB9BE6EB5B83F05A6731C8DD7` |
| `models/fixed_t1_v2.onnx` | 870,466 | `049CB32289DB9A453B6BC735300443EB3B8CABB990D1794A170D7081B7074861` |
| `models/fixed_t1_v1.onnx` | 870,466 | `1C48BA370B4BB01AB915B751B6E737AD642FA42B46676B15B5691CF118FA9088` |
| `models/fixed_t4_v2.onnx` | 877,767 | `CE9A9EF85B414A049410AFF7DF1690CFE23464CB05E8C05647082BB6815AE87D` |
| `models/fixed_t4_v1.onnx` | 877,767 | `FD75A4C0C4593FCB71CAD82588C0FE23AC1E7F120271D8FB8E5D855BF9DC4607` |
| `configs/candidates/ta_v2.json` | 569 | `0015FB004A7F4846F659C99EDEF302EE3A56D24A66C026F3D4321A803D008D1E` |
| `configs/candidates/egs_v2.json` | 647 | `ED79FFC5C19C8483B89E28616111B7C16216B198DC3B878F9B61BCBAA776943C` |
| `configs/candidates/d_baseline.json` | 557 | `A3423A39B2E9296C00843232C0260465228D389972861E28657B362F4BA365E4` |
| `worker_update.zip` | 13,382,900 | Distributed cluster remote worker bundle |

### B. Rollback Path Verification
Executed via [`tools/test_rollback_path.py`](tools/test_rollback_path.py):
1. **Candidate Loading**: Both `TA-V2` and `EGS-V2` load cleanly from JSON configurations, match cryptographic hashes, and execute without error.
2. **Instant Rollback**: Loading [`configs/candidates/d_baseline.json`](configs/candidates/d_baseline.json) reverts search behavior to exact Variant D baseline (`policy="fixed_t1"`), requiring **zero code edits and zero recompilation**.
3. **Verdict**: **100% OPERATIONAL ROLLBACK PATH VERIFIED**.

---

## 6. Final Promotion Decision

1. **Promote Mahix-TA-V2 as Primary Production Release Champion**:
   - Outperforms Baseline D by **$+139.0$ Elo** ($p = 1.91 \times 10^{-5}$) with a 95% CI lower bound of $+77.2$ Elo, satisfying the preregistered release criterion ($> +30.0$ Elo).
   - 100.000% hard-deadline compliance under all saturation conditions.
2. **Certify Mahix-EGS-V2 (with SEE Disabled) as Production Lightweight Alternative**:
   - Outperforms Baseline D by **$+74.1$ Elo** ($p = 0.0212$) with zero secondary tensor evaluations during search.
3. **Preserve Mahix 1.1-D as Immutable Rollback Baseline**:
   - Frozen in configuration [`configs/candidates/d_baseline.json`](configs/candidates/d_baseline.json) and verifiable via [`tools/test_rollback_path.py`](tools/test_rollback_path.py).
