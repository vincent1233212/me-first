# Findings — purged walk-forward (1997–2025)

## Method
- Crash label: S&P 500 loss above its rolling 99% GPD VaR; `Y = 1` if an extreme day
  occurs in the next 20 trading days.
- **Purged walk-forward**: expanding window, refit every year, test on the next year,
  1997–2025 (39 episodes). The last **20 training days are dropped** before each
  year so no training label looks into the test year.
- **Nested time-series CV** inside each training window chooses the tree pruning;
  the last 20% of the training window is used for probability calibration and the
  alarm threshold. The test year is never used for any choice.
- Two reporting periods: full 1997–2025, and the recent holdout 2016–2025
  (14 episodes).
- Block-bootstrap 90% CIs, shifted-alarm p-values, episode counts/lead time and
  false-alarm days per year.
- Frozen model list: VIX rule, PCA only, EVT only, PCA + EVT, VIX + PCA,
  VIX + EVT, VIX + PCA + EVT.

## Full period 1997–2025 (39 episodes)

| model | hit | false alarm | skill | cost | episodes | p | 90% CI |
|---|---|---|---|---|---|---|---|
| **VIX rule** | 0.664 | 0.352 | **0.312** | **0.519** | 31/39 | 0.014 | [0.215, 0.415] |
| PCA + EVT | 0.812 | 0.551 | 0.261 | 0.585 | 32/39 | <0.001 | [0.165, 0.353] |
| VIX + PCA + EVT | 0.709 | 0.475 | 0.233 | 0.592 | 30/39 | <0.001 | [0.121, 0.341] |
| VIX + EVT | 0.752 | 0.531 | 0.221 | 0.609 | 31/39 | 0.063 | [0.118, 0.315] |
| EVT only | 0.702 | 0.573 | 0.129 | 0.677 | 31/39 | 0.119 | [0.007, 0.248] |
| VIX + PCA | 0.587 | 0.504 | 0.082 | 0.698 | 28/39 | 0.244 | [-0.024, 0.183] |
| PCA only | 0.600 | 0.526 | 0.073 | 0.707 | 31/39 | 0.270 | [-0.039, 0.179] |

VIX still has the highest skill and lowest cost, but PCA + EVT is close, catches
more episodes and is highly significant. The CIs overlap.

## Holdout 2016–2025 (14 episodes)

| model | hit | false alarm | skill | cost | episodes | p |
|---|---|---|---|---|---|---|
| **PCA + EVT** | 0.455 | 0.234 | **0.221** | **0.499** | 8/14 | 0.008 |
| VIX + PCA + EVT | 0.455 | 0.234 | 0.221 | 0.499 | 8/14 | 0.008 |
| VIX rule | 0.533 | 0.359 | 0.174 | 0.565 | 11/14 | 0.135 |
| EVT only | 0.455 | 0.322 | 0.134 | 0.575 | 8/14 | 0.165 |
| VIX + EVT | 0.470 | 0.338 | 0.132 | 0.580 | 8/14 | 0.164 |
| VIX + PCA | 0.368 | 0.428 | -0.060 | 0.714 | 8/14 | 0.709 |
| PCA only | 0.365 | 0.449 | -0.084 | 0.734 | 10/14 | 0.767 |

On the recent holdout PCA + EVT beats VIX on skill (0.221 vs 0.174) and is
significant, at the cost of a lower hit rate and fewer episodes warned.

## Per-year stability (the important check)

| model | mean yearly skill | median | years with positive skill |
|---|---|---|---|
| **VIX rule** | **0.134** | **0.044** | **12/29** |
| VIX + EVT | 0.081 | 0.000 | 5/29 |
| VIX + PCA + EVT | 0.072 | 0.000 | 6/29 |
| EVT only | 0.060 | 0.000 | 5/29 |
| PCA + EVT | 0.030 | 0.000 | 4/29 |
| PCA only | 0.008 | 0.000 | 7/29 |
| VIX + PCA | -0.006 | 0.000 | 8/29 |

- **PCA + EVT's full-period skill is crisis-driven.** It is positive in only 4 of
  29 years (mainly 2009, 2018, 2022, 2025) and has zero skill in many years
  because the cost-optimal threshold alarms every day.
- **The VIX rule is the only model with a positive median yearly skill** and is
  positive in 12 of 29 years. It is the most consistent.
- VIX + PCA + EVT produces the same holdout alarms as PCA + EVT: the tree ignores
  VIX once EVT is present.

## Threshold instability
The cost-optimal threshold is very low when the calibration base rate is high
(missing a crash costs ~5× a false alarm). As a result the alarm is **on every
day in many years** (e.g. 1997–2002, 2008, 2013–2015 for PCA + EVT), where hit and
false alarm are both 1 and skill is 0. The pooled hit rate is therefore flattered
by these all-on years. The per-year table is the honest view.

A follow-up should replace the cost-optimal threshold with a fixed alarm-rate or
skill-maximising threshold, so the alarm is not trivially on all year.

## The selected tree
The best full-period tree (PCA + EVT) is essentially an EVT tree:
`evt_ratio20 > 0.75` → crash; otherwise `evt_var99 <= 0.03` → crash. The PCA
features are not used in the full fit, which matches the earlier finding that
M4 collapses to M3.

## Conclusion
- The purged walk-forward confirms that **VIX is the most robust benchmark**: it
  has the highest full-period skill and, more importantly, the most consistent
  year-to-year performance.
- **PCA + EVT is the best tree** and wins the 2016–2025 holdout, but its pooled
  edge comes from a few crisis years; in a typical year it has no skill and often
  alarms every day.
- Nothing beats VIX consistently. The honest result is a qualified win on the
  recent holdout, not a robust improvement over the benchmark.
