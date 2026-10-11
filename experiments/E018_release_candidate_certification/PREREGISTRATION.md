# Preregistered Release Strength Tournament Protocol (E018-Phase2)

**Registration Timestamp**: 2026-10-11T21:40:00Z  
**Protocol Status**: LOCKED PRIOR TO TOURNAMENT EXECUTION  
**Primary Investigators**: EvilTwin Automated Certification Agent  

---

## 1. Objectives & Hypotheses

The primary purpose of this tournament is to conduct a confirmatory evaluation to determine whether **Mahix-TA-V2** meets the predefined release criterion over **Mahix-EGS-V2** and the frozen rollback baseline **Mahix 1.1-D**.

### Hypotheses
1. **Primary Hypothesis ($H_{1A}$)**: Mahix-TA-V2 demonstrates superior playing strength over Mahix-EGS-V2 with a point estimate advantage $\Delta_{\text{Elo}} \ge +30.0$ Elo and two-tailed $p < 0.10$.
2. **Baseline Superiority Hypothesis ($H_{1B}$)**: Mahix-TA-V2 demonstrates statistically significant dominance over Mahix 1.1-D ($p < 0.05$) with a 95% Confidence Interval lower bound $> +30.0$ Elo.
3. **Alternative Candidate Viability ($H_{1C}$)**: Mahix-EGS-V2 demonstrates statistically significant dominance over Mahix 1.1-D ($p < 0.05$).

---

## 2. Experimental Design & Parameters

- **Test Suite**: `CERTIFICATION_OPENINGS_50` (50 diverse, post-freeze opening pairs curated from standard master tournament theory, covering ECO A00–E99).
- **Match Structure**: Paired opening matches. Each pair consists of 2 games from the exact same starting position with engine colors reversed (Game 1: Engine A White, Game 2: Engine B White).
- **Total Games**: 50 pairs = 100 games per matchup (300 games total across the 3 matchups).
- **Time Control**: Fixed 250 ms wall-clock limit per move (`time_limit=0.250`).
- **Stopping Rule**: Fixed horizon of 50 pairs (100 games). Early stopping is strictly prohibited.
- **Engine Settings & Candidates**:
  - `TA-V2`: Configuration [`configs/candidates/ta_v2.json`](configs/candidates/ta_v2.json), `policy="tactical_adaptive"`, `use_see=True`, `hash=32MB`.
  - `EGS-V2`: Configuration [`configs/candidates/egs_v2.json`](configs/candidates/egs_v2.json), `policy="egs"`, `use_see=False` (SEE disabled per Phase 1 factorial empirical finding), `hash=32MB`.
  - `Variant D`: Configuration [`configs/candidates/d_baseline.json`](configs/candidates/d_baseline.json), `policy="fixed_t1"`, `use_see=True`, `hash=32MB`.
  - Binary for all candidates: [`native/mahix_core.dll`](native/mahix_core.dll) (`SHA-256: 4AA3DA80...`).
  - Model for all candidates: [`models/fixed_t1_v2.onnx`](models/fixed_t1_v2.onnx) (`SHA-256: 049CB322...`).

---

## 3. Prespecified Statistical Analysis Plan

1. **Unit of Observation**: The independent sampling unit is the opening pair $k \in \{1, \dots, N\}$.
2. **Score Difference per Pair**:
   $$\Delta_k = S_{k,\text{cand}} - S_{k,\text{base}} \in [-2.0, +2.0]$$
   where $S_k \in \{0.0, 0.5, 1.0\}$ per game.
3. **Test Statistic**:
   $$t = \frac{\bar{\Delta}}{\text{SE}(\Delta)}, \quad \text{SE}(\Delta) = \frac{s_\Delta}{\sqrt{N}}, \quad df = N - 1$$
4. **Confidence Intervals**:
   - Clustered Paired Student-$t$ Interval on $\Delta$:
     $$\text{CI}_{95\%}(\Delta) = \left[ \bar{\Delta} - t_{N-1, 0.975} \cdot \text{SE}(\Delta), \; \bar{\Delta} + t_{N-1, 0.975} \cdot \text{SE}(\Delta) \right]$$
   - Mapped to Elo scale using the standard logistic link $\text{Elo} = -400 \log_{10}(1/p - 1)$ where $p = \frac{\Delta + 2}{4}$.
5. **Predefined Release Criteria**:
   - Primary: TA-V2 achieves $\Delta_{\text{Elo}} \ge +30.0$ Elo vs EGS-V2.
   - Significant dominance vs Baseline D ($p < 0.05, \text{CI}_{\text{low}} > +30.0$ Elo).
   - Absolute timing compliance: Zero moves exceeding 250.0 ms across all audited games.
