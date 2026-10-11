# Preregistration Protocol: Milestone 14.1 Confirmatory Tournament

**Protocol Registration Timestamp**: 2026-10-11T22:25:00Z  
**Protocol Status**: LOCKED PRIOR TO CONFIRMATORY TOURNAMENT EXECUTION  
**Investigator**: EvilTwin Senior Engine Architecture Team  

---

## 1. Objective & Candidates

To determine whether the tactical search improvements in **Mahix-M14-Tactical-Synergy** represent a genuine, repeatable, and clock-compliant playing strength advance over the certified production champion **Mahix-TA-V2**.

### Candidate Definitions & Hashes
1. **Target Candidate**: **Mahix-M14-Tactical-Synergy**
   - Config: [`configs/candidates/m14_ta_v2_synergy.json`](configs/candidates/m14_ta_v2_synergy.json)
   - Binary: `native/mahix_m14_core.dll` (SHA-256: `B336259EC25D9F4D...`)
   - Model: `models/fixed_t1_v2.onnx` (SHA-256: `049CB32289DB9A45...`)
   - Search Policy: `tactical_adaptive`
   - Active Ablation Flags: CheckExt=True, SEE-Ordering=True, Q-Checks=True, LMR-Guard=True
2. **Production Reference Champion**: **Mahix-TA-V2**
   - Config: [`configs/candidates/ta_v2.json`](configs/candidates/ta_v2.json)
   - Binary: `native/mahix_core.dll` (SHA-256: `4AA3DA8062149638...`)
   - Model: `models/fixed_t1_v2.onnx` (SHA-256: `049CB32289DB9A45...`)
   - Search Policy: `tactical_adaptive` (Active SEE, zero ablation overrides)

---

## 2. Experimental Design & Parameters

- **Test Suite**: `CERTIFICATION_OPENINGS_50` (50 paired opening positions covering standard opening praxis).
- **Match Structure**: Paired matches with reversed colors.
  - Game 1: M14 Synergy White, TA-V2 Black.
  - Game 2: TA-V2 White, M14 Synergy Black.
- **Sample Size**: Exactly 50 opening pairs = 100 games total.
- **Time Control**: Fixed 250 ms wall-clock limit per move (`time_limit=0.250`).
- **Stopping Rule**: Full 50-pair horizon. Early stopping is strictly prohibited.

---

## 3. Prespecified Statistical Analysis Plan

1. **Unit of Randomization**: Opening pair $k \in \{1, \dots, N\}$ ($N = 50$).
2. **Score Difference per Pair**:
   $$\Delta_k = S_{k,\text{cand}} - S_{k,\text{base}} \in [-2.0, +2.0]$$
3. **Hypothesis Test**:
   - $H_0: \mu_\Delta \le 0.0$ (No improvement or regression)
   - $H_1: \mu_\Delta > 0.0$ (Demonstrated superiority)
   - Test statistic: Clustered paired Student-$t$:
     $$t = \frac{\bar{\Delta}}{\text{SE}(\Delta)}, \quad \text{SE}(\Delta) = \frac{s_\Delta}{\sqrt{N}}, \quad df = 49$$
4. **Confidence Intervals**:
   - 95% Clustered Paired-$t$ Interval:
     $$\text{CI}_{95\%}(\Delta) = \left[ \bar{\Delta} \pm t_{49, 0.975} \cdot \text{SE}(\Delta) \right]$$
   - Mapped to Elo scale using the standard logistic transformation:
     $$\text{Elo} = -400 \log_{10}\left(\frac{1}{p} - 1\right), \quad p = \frac{\bar{\Delta} + 2}{4}$$

---

## 4. Predefined Decision Rules & Gates

Promotion to primary production candidate requires passing **all three gates simultaneously**:

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                        PREREGISTERED PROMOTION CRITERIA GATES                          │
├───────┬──────────────────────┬────────────────────────────────────────────────────────┤
│ Gate  │ Focus Dimension      │ Preregistered Acceptance Threshold                     │
├───────┼──────────────────────┼────────────────────────────────────────────────────────┤
│ Gate 1│ Playing Strength     │ 1. Point estimate Net Elo >= +20.0 Elo (MWG).          │
│       │                      │ 2. Statistically significant advantage (p < 0.05).     │
│       │                      │ 3. 95% CI lower bound strictly > 0.0 Elo.              │
├───────┼──────────────────────┼────────────────────────────────────────────────────────┤
│ Gate 2│ Tactical Regression  │ 1. Solve rate >= TA-V2 baseline on rerun benchmark.   │
│       │                      │ 2. Zero net regressions on paired McNemar test.        │
├───────┼──────────────────────┼────────────────────────────────────────────────────────┤
│ Gate 3│ Clock Discipline     │ Zero move latencies exceeding 250.0 ms across 100% of  │
│       │                      │ audit moves (100.000% compliance under saturation).    │
└───────┴──────────────────────┴────────────────────────────────────────────────────────┘
```

### Action Protocols
- **PROMOTION**: If Gates 1, 2, and 3 pass, M14 Synergy is promoted to Production Champion.
- **RETENTION AS EXPERIMENTAL BRANCH**: If M14 Synergy demonstrates positive Elo ($> 0.0$) and passes Gates 2 and 3, but the 95% CI lower bound crosses 0.0 (e.g. CI [$-10, +60$]), TA-V2 is retained as Production Champion, and M14 Synergy is preserved as the frozen experimental tactical baseline.
- **REJECTION**: If Net Elo $\le 0.0$ or any deadline violations occur, the candidate is discarded.
