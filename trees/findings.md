# Findings — split and rolling tests (1998–2025)

## What changed
- **2016–2025 holdout removed.** The walk-forward already makes every year
  out-of-sample; there is no separate holdout.
- **New split test**: train on everything before 2020, test 2020–2025.
- **Rolling test**: the existing purged walk-forward 1998–2025.
- Both tests use the **same models, same rolling PCA, same tree settings, same
  threshold procedure**.
- Causal rolling PCA (250-day window, refit every 20 days) is used throughout.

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

## Split test 2020–2025 (train before 2020, 6 episodes)

| model | hit | false alarm | precision | skill | episodes | p |
|---|---|---|---|---|---|---|
| **EVT only** | 0.513 | 0.165 | 0.267 | **0.348** | 4/6 | 0.020 |
| VIX + EVT | 0.513 | 0.165 | 0.267 | 0.348 | 4/6 | 0.020 |
| PCA + EVT | 0.513 | 0.165 | 0.267 | 0.348 | 4/6 | 0.020 |
| **VIX + PCA + EVT** | 0.513 | 0.165 | 0.267 | **0.348** | 4/6 | 0.020 |
| PCA only | 0.474 | 0.183 | 0.233 | 0.291 | 4/6 | 0.000 |
| VIX + PCA | 0.474 | 0.183 | 0.233 | 0.291 | 4/6 | 0.000 |
| VIX rule | 0.750 | 0.614 | 0.126 | 0.136 | 5/6 | 0.199 |

- In the split test, **EVT, VIX+EVT, PCA+EVT and VIX+PCA+EVT produce identical
  alarms**: the tree uses only the EVT features.
- **PCA only and VIX+PCA are also identical**: the tree uses only the PCA
  features.
- The EVT-heavy trees beat the VIX rule on skill (0.348 vs 0.136), but the VIX
  rule warns one more episode and has a much higher false-alarm rate.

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

## What the two tests say
- **Split test 2020–2025**: the EVT-heavy trees look strong (skill 0.348, 4/6
  episodes) and the VIX rule looks weak (0.136, 5/6 but 61% false alarms).
- **Rolling test 1998–2025**: **VIX is the most consistent** (skill 0.292, 27/35
  episodes, positive in 12/28 years), while **VIX+PCA+EVT is the best tree**
  (0.272, 28/35).
- The split test's tree advantage is **period-specific**; the rolling test shows
  the tree is competitive but not dominant.
- **VIX+PCA+EVT** is the final product: best full-period tree, ties the best split
  skill, and is the only model that combines all three information sources in the
  model family (even when the tree itself picks mostly EVT splits).

## Caveats
- The split test has only **6 episodes**; its p-values are indicative, not
  definitive.
- The rolling test has **35 episodes**; confidence intervals are wide.
- The alarm threshold is **cost-optimal** on the calibration slice and can be very
  low in high-base-rate years; a fixed top-20% budget is a natural alternative.
- The 2020–2025 period had already been seen, so the split test is a readout, not
  an untouched holdout.
- No credit spreads, yield curve or other markets.
