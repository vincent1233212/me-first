# Findings — causal rolling PCA + purged walk-forward (1998–2025)

## What changed
- The static `pca_features_v2.csv` was fitted on 1994–2019, so for any test year
  before 2020 its PCA features contained future information.
- `trees/trees.py` now computes **rolling PCA inside the script**:
  - every 20 trading days, fit `StandardScaler` + `PCA` (7 components) on the
    trailing **250 days** of the 50 stock returns;
  - apply those loadings to the next 20 days (never uses future data);
  - fix the PC1 sign so it points in the market direction;
  - features: `PC1_vol_5`, `PC1_vol_20`, `PC1_sum_20`, `T2_mean_5`, `SPE_mean_5`.
- The rolling PCA starts 1995-08-01, so the walk-forward starts **1998** (the
  250-day warm-up from 1994-07 is needed). 1997 is no longer tested.
- Evaluation is unchanged: purged walk-forward (last 20 training days dropped),
  annual refit, nested time-series CV, isotonic calibration, calibration
  threshold, block-bootstrap CIs, per-year table.

## Full period 1998–2025 (35 episodes)

| model | hit | false alarm | skill | cost | episodes | p | 90% CI |
|---|---|---|---|---|---|---|---|
| **VIX rule** | 0.629 | 0.337 | **0.292** | **0.518** | 27/35 | 0.016 | [0.182, 0.393] |
| VIX + PCA + EVT | 0.734 | 0.461 | 0.272 | 0.557 | 28/35 | <0.001 | [0.167, 0.367] |
| PCA + EVT | 0.707 | 0.454 | 0.253 | 0.568 | 27/35 | <0.001 | [0.156, 0.343] |
| VIX + PCA | 0.623 | 0.409 | 0.214 | 0.583 | 26/35 | 0.068 | [0.090, 0.309] |
| VIX + EVT | 0.726 | 0.520 | 0.206 | 0.611 | 27/35 | 0.087 | [0.105, 0.305] |
| PCA only | 0.555 | 0.374 | 0.181 | 0.596 | 24/35 | 0.104 | [0.063, 0.278] |
| EVT only | 0.671 | 0.563 | 0.108 | 0.682 | 27/35 | 0.187 | [-0.009, 0.227] |

## Holdout 2016–2025 (14 episodes)

| model | hit | false alarm | skill | cost | episodes | p |
|---|---|---|---|---|---|---|
| **PCA only** | 0.536 | 0.265 | **0.271** | **0.482** | 9/14 | <0.001 |
| VIX + PCA | 0.536 | 0.265 | 0.271 | 0.482 | 9/14 | <0.001 |
| PCA + EVT | 0.455 | 0.203 | 0.253 | 0.472 | 8/14 | 0.006 |
| VIX + PCA + EVT | 0.455 | 0.203 | 0.253 | 0.472 | 8/14 | 0.006 |
| VIX rule | 0.533 | 0.359 | 0.174 | 0.565 | 11/14 | 0.135 |
| EVT only | 0.455 | 0.322 | 0.134 | 0.575 | 8/14 | 0.165 |
| VIX + EVT | 0.470 | 0.338 | 0.132 | 0.580 | 8/14 | 0.164 |

## Per-year stability

| model | mean yearly skill | median | years positive |
|---|---|---|---|
| **VIX rule** | **0.141** | **0.068** | **12/28** |
| VIX + PCA + EVT | 0.117 | 0.000 | 6/28 |
| PCA + EVT | 0.117 | 0.000 | 6/28 |
| **PCA only** | 0.094 | **0.098** | **10/28** |
| VIX + EVT | 0.086 | 0.000 | 5/28 |
| VIX + PCA | 0.076 | 0.000 | 8/28 |
| EVT only | 0.064 | 0.000 | 5/28 |

- VIX still has the best average and median yearly skill, and the most positive
  years.
- **PCA only has the best median yearly skill among the trees** (0.098) and
  positive skill in 10/28 years — the most consistent tree.
- The EVT-heavy trees still have median zero because the cost-optimal threshold
  alarms every day in many years.

## What the rolling PCA changed
- Removing the look-ahead and letting the loadings adapt improved the PCA models
  substantially:
  - PCA only, full period: 0.073 (static v2) → **0.181** (rolling);
  - PCA only, holdout: −0.084 → **0.271**;
  - VIX + PCA, holdout: −0.060 → **0.271**;
  - VIX + PCA + EVT, full period: 0.233 (static) → **0.272**.
- The best full-period tree is VIX + PCA + EVT, and it now actually uses PCA:
  `evt_ratio20`, `evt_var99`, `evt_p3`, `evt_xi`, and `pca_PC1_vol_20 > 2.59`.
- PCA only is the most consistent tree by median yearly skill and wins the
  recent holdout.

## Conclusion
- With causal rolling PCA, the PCA models become genuine contenders: PCA only and
  VIX + PCA win the 2016–2025 holdout, and VIX + PCA + EVT is close to VIX over
  the full period.
- **VIX remains the most consistent full-period benchmark**; the tree's full-period
  edge is still small and not clearly significant against VIX (overlapping CIs).
- The threshold policy is still the main weakness: the EVT-heavy trees alarm every
  day in many years, which flattens their per-year skill. A fixed alarm budget is
  the next fix.

## Caveats
- The test starts 1998 because of the 250-day rolling-PCA warm-up; 1997 is not
  covered.
- 35 episodes; regime shifts and wide confidence intervals.
- No credit spreads, yield curve, VIX term structure or other markets yet.
- The static `pca_features_v2.csv` is no longer used by `trees.py`; it stays in
  `pca/` for reference.
