# Findings — split and rolling tests (1998–2025)

## What changed
- **2016–2025 holdout removed.**
- **New split test: first 80% of days train, last 20% test.**
  - Train through **2019-05-21**; test **2019-05-22 to 2025-10-02**
    (1,601 days, 7 crash episodes).
- **Rolling test**: purged walk-forward 1998–2025.
- Both tests use the same models, causal rolling PCA, tree settings and threshold
  procedure.

## Models
- VIX rule (benchmark)
- PCA only
- EVT only
- PCA + EVT
- VIX + PCA
- VIX + EVT
- **VIX + PCA + EVT** (final product)

## Full walk-forward 1998–2025 (35 episodes)

| model | hit | false alarm | precision | skill | episodes | p | 90% CI |
|---|---|---|---|---|---|---|---|
| **VIX rule** | 0.629 | 0.337 | 0.294 | **0.292** | 27/35 | 0.016 | [0.182, 0.393] |
| **VIX + PCA + EVT** | 0.734 | 0.461 | 0.297 | 0.272 | 28/35 | <0.001 | [0.167, 0.367] |
| PCA + EVT | 0.707 | 0.454 | 0.297 | 0.253 | 27/35 | <0.001 | [0.156, 0.343] |
| VIX + PCA | 0.623 | 0.409 | 0.302 | 0.214 | 26/35 | 0.068 | [0.090, 0.309] |
| VIX + EVT | 0.726 | 0.520 | 0.285 | 0.206 | 27/35 | 0.087 | [0.105, 0.305] |
| PCA only | 0.555 | 0.374 | 0.306 | 0.181 | 24/35 | 0.104 | [0.063, 0.278] |
| EVT only | 0.671 | 0.563 | 0.264 | 0.108 | 27/35 | 0.187 | [-0.009, 0.227] |

## Split test 20/80 (test 2019-05-22 to 2025-10-02, 7 episodes)

| model | hit | false alarm | precision | skill | episodes | p | 90% CI |
|---|---|---|---|---|---|---|---|
| **EVT only** | 0.475 | 0.179 | 0.251 | **0.296** | 4/7 | 0.019 | [0.104, 0.491] |
| VIX + EVT | 0.475 | 0.179 | 0.251 | 0.296 | 4/7 | 0.019 | [0.104, 0.491] |
| PCA + EVT | 0.475 | 0.179 | 0.251 | 0.296 | 4/7 | 0.019 | [0.104, 0.491] |
| **VIX + PCA + EVT** | 0.475 | 0.179 | 0.251 | **0.296** | 4/7 | 0.019 | [0.104, 0.491] |
| PCA only | 0.402 | 0.175 | 0.224 | 0.227 | 4/7 | <0.001 | [0.037, 0.405] |
| VIX + PCA | 0.402 | 0.175 | 0.224 | 0.227 | 4/7 | <0.001 | [0.037, 0.405] |
| VIX rule | 0.721 | 0.662 | 0.120 | 0.058 | 7/7 | 0.350 | [-0.137, 0.271] |

- In the split test, **EVT, VIX+EVT, PCA+EVT and VIX+PCA+EVT produce identical
  alarms**: the fitted tree is a single split on `evt_ratio20 > 0.75`.
- **PCA only and VIX+PCA are also identical**: the tree uses only the PCA
  features.
- The EVT-heavy trees beat the VIX rule on skill (0.296 vs 0.058); the VIX rule
  warns all 7 episodes but fires on 66% of calm days.

## Per-year stability (rolling test)

| model | mean yearly skill | median | years positive |
|---|---|---|---|
| **VIX rule** | **0.141** | **0.068** | **12/28** |
| VIX + PCA + EVT | 0.117 | 0.000 | 6/28 |
| PCA + EVT | 0.117 | 0.000 | 6/28 |
| PCA only | 0.094 | 0.098 | 10/28 |
| VIX + EVT | 0.086 | 0.000 | 5/28 |
| VIX + PCA | 0.076 | 0.000 | 8/28 |
| EVT only | 0.064 | 0.000 | 5/28 |

## Period pattern (rolling test)

| model | 1998–2004 | 2005–2011 | 2012–2018 | 2019–2025 | full |
|---|---|---|---|---|---|
| VIX rule | 0.362 | 0.173 | 0.406 | 0.153 | 0.292 |
| VIX + PCA + EVT | 0.162 | 0.180 | 0.229 | 0.289 | 0.272 |
| PCA + EVT | 0.226 | 0.099 | 0.200 | 0.289 | 0.253 |
| VIX + PCA | 0.188 | -0.026 | 0.335 | 0.217 | 0.214 |
| VIX + EVT | 0.152 | -0.055 | 0.380 | 0.129 | 0.206 |
| PCA only | 0.172 | -0.079 | 0.329 | 0.217 | 0.181 |
| EVT only | 0.203 | -0.401 | 0.364 | 0.123 | 0.108 |

## Rolling trees over time

The illustrative VIX+PCA+EVT tree, refitted on all data before selected years
(not the 80/20 fit subset used inside each walk-forward fold):

| year | trained through | leaves | depth | root split |
|---|---|---|---|---|
| 2000 | 1999-12-02 | 2 | 1 | `evt_p3 <= 0` |
| 2008 | 2007-11-30 | 6 | 3 | `evt_ratio20 <= 0.535` (uses `pca_SPE_mean_5`) |
| 2020 | 2019-12-02 | 2 | 1 | `evt_ratio20 <= 0.75` |
| 2025 | 2024-12-02 | 14 | 5 | `evt_ratio20 <= 0.75` (uses `pca_PC1_vol_20`, `evt_xi`, `evt_var99`) |

- Early years: a single EVT question is enough.
- 2008: PCA’s SPE (unexplained stock movement) enters the tree alongside EVT.
- 2025: the tree is larger and uses both EVT and PCA. The tree grows as more
  history becomes available.

Files: `results/rolling_trees/summary.csv`,
`results/rolling_trees/tree_VIX_PCA_EVT_<year>.txt`,
`figures/rolling_trees/rolling_trees_VIX_PCA_EVT.png`.

## What the two tests say
- **Split test 20/80 (2019–2025)**: the EVT-heavy trees look strong (skill 0.296,
  4/7 episodes) and the VIX rule looks weak (0.058, 7/7 but 66% false alarms).
- **Rolling test 1998–2025**: **VIX is the most consistent** (skill 0.292, 27/35),
  while **VIX+PCA+EVT is the best tree** (0.272, 28/35).
- The split test's tree advantage is **period-specific**; the rolling test shows
  the tree is competitive but not dominant.
- **VIX+PCA+EVT** is the final product: best full-period tree, ties the best split
  skill, and is the only model family that combines all three information sources.

## Caveats
- The split test has only **7 episodes**; its p-values are indicative.
- The rolling test has **35 episodes**; confidence intervals are wide.
- The alarm threshold is **cost-optimal** on the calibration slice and can be very
  low in high-base-rate years; a fixed top-20% budget is a natural alternative.
- The 2019–2025 period had already been seen, so the split test is a readout, not
  an untouched holdout.
- No credit spreads, yield curve or other markets.
