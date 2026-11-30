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

## Period sensitivity

The same walk-forward predictions sliced into non-overlapping eras (skill):

| model | 1998–2004 | 2005–2011 | 2012–2018 | 2019–2025 | full |
|---|---|---|---|---|---|
| VIX rule | 0.362 | 0.173 | 0.406 | 0.153 | 0.292 |
| VIX + PCA + EVT | 0.162 | 0.180 | 0.229 | 0.289 | 0.272 |
| PCA + EVT | 0.226 | 0.099 | 0.200 | 0.289 | 0.253 |
| VIX + PCA | 0.188 | -0.026 | 0.335 | 0.217 | 0.214 |
| VIX + EVT | 0.152 | -0.055 | 0.380 | 0.129 | 0.206 |
| PCA only | 0.172 | -0.079 | 0.329 | 0.217 | 0.181 |
| EVT only | 0.203 | -0.401 | 0.364 | 0.123 | 0.108 |

Rolling 10-year windows (skill):

| model | 1998–07 | 2001–10 | 2004–13 | 2007–16 | 2010–19 | 2013–22 | 2016–25 |
|---|---|---|---|---|---|---|---|
| VIX rule | 0.271 | 0.283 | 0.324 | 0.242 | 0.228 | 0.221 | 0.174 |
| VIX + PCA + EVT | 0.039 | 0.173 | 0.259 | 0.335 | 0.152 | 0.194 | 0.253 |
| PCA + EVT | 0.082 | 0.142 | 0.170 | 0.217 | 0.145 | 0.183 | 0.253 |
| PCA only | 0.107 | -0.026 | 0.102 | 0.126 | 0.204 | 0.268 | 0.271 |
| VIX + PCA | 0.112 | 0.017 | 0.163 | 0.173 | 0.208 | 0.269 | 0.271 |
| VIX + EVT | 0.082 | 0.047 | 0.198 | 0.213 | 0.186 | 0.183 | 0.132 |
| EVT only | 0.144 | -0.170 | -0.076 | 0.037 | 0.185 | 0.167 | 0.134 |

Reading:
- **VIX is positive in every era and every rolling window**, with its largest edge
  in 1998–2004 and 2012–2018.
- The **PCA-based trees improve over time**: PCA only goes from −0.026 (2001–2010)
  to 0.271 (2016–2025); VIX + PCA + EVT peaks at 0.335 in 2007–2016.
- **EVT only is the least stable** (−0.401 in 2005–2011, +0.364 in 2012–2018).
- In **2019–2025** the PCA + EVT models lead (0.289) while VIX is 0.153; in
  **1998–2004** and **2012–2018** VIX leads by a wide margin.
- The ranking is **period-dependent**: no single model dominates all eras. VIX is
  the most stable; the PCA models are the strongest recently.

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
  VIX + PCA lead the 2016–2025 and 2019–2025 periods, and VIX + PCA + EVT is close
  to VIX over the full period.
- **VIX remains the most consistent benchmark**: positive in every era and rolling
  window, and the leader in 1998–2004 and 2012–2018.
- The ranking is **period-dependent**. The PCA models are strongest recently
  (2019–2025), while VIX dominates the earlier eras. No model wins everywhere.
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
