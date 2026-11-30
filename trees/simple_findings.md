# Simple walk-forward tree (1998–2025)

## Pipeline
- **Rolling PCA (causal)**: every 20 trading days, fit `StandardScaler` + `PCA`
  (7 components) on the trailing 250 days of the 50 stock returns, then apply the
  loadings to the next 20 days. Indicators: `PC1_vol_5`, `PC1_vol_20`,
  `PC1_sum_20`, `T2_mean_5`, `SPE_mean_5`.
- **Market EVT**: `evt_ratio20` (20-day max loss / VaR), `evt_var99`,
  `evt_exceed20` (extreme days in the last 20).
- **VIX** level.
- **Label**: S&P 500 loss above its rolling 99% GPD VaR, in the next 20 trading
  days.
- **Walk-forward**: for each year 1998–2025, train only on earlier data, drop the
  last 20 training days (label purge), then predict the year.
- **Tree**: one `DecisionTreeClassifier`, `max_depth=3`, `min_samples_leaf=100`,
  `class_weight="balanced"`, fixed settings.
- **Alarm rule**: top 20% of the tree's training probabilities (the 80th
  percentile). No calibration, no cost optimisation.
- **Benchmark**: VIX rule, same top-20% alarm budget.

## Full walk-forward 1998–2025 (35 episodes)

| model | hit | false alarm | precision | skill | alarm rate | episodes warned |
|---|---|---|---|---|---|---|
| **VIX rule** | 0.460 | 0.208 | 0.294 | **0.253** | 24.8% | 18/35 |
| VIX + PCA + EVT | 0.392 | 0.155 | **0.322** | 0.237 | 19.3% | 17/35 |
| PCA only | 0.444 | 0.212 | 0.282 | 0.232 | 24.9% | **24/35** |
| PCA + EVT | 0.384 | 0.160 | 0.310 | 0.224 | 19.6% | 17/35 |
| EVT only | 0.342 | 0.142 | 0.312 | 0.201 | 17.3% | 17/35 |

- VIX still has the highest skill.
- VIX + PCA + EVT is close, with **fewer false alarms** (15.5% vs 20.8%) and
  **higher precision** (0.322 vs 0.294), but a lower hit rate.
- PCA only catches the most episodes (24/35), at the cost of more false alarms.
- EVT only has the lowest false-alarm rate.

## Per-year stability

| model | mean yearly skill | median | years positive |
|---|---|---|---|
| **VIX rule** | **0.147** | **0.085** | **12/28** |
| EVT only | 0.091 | 0.000 | 6/28 |
| PCA only | 0.083 | 0.061 | 11/28 |
| PCA + EVT | 0.034 | 0.000 | 6/28 |
| VIX + PCA + EVT | 0.034 | 0.000 | 7/28 |

- VIX is the most consistent across years.
- PCA only is the most consistent tree (median 0.061, positive in 11/28 years).
- The EVT-heavy trees have median zero: they are strong in a few crisis years and
  quiet or all-on in many others.

## Selected tree (trained through 2019)

The illustrative VIX + PCA + EVT tree splits on:
- `evt_ratio20` (20-day max loss / VaR),
- `evt_var99`,
- `conv_vix`,
- `pca_PC1_sum_20` (cumulative market-factor move).

So PCA does enter the tree, through the cumulative PC1 move.

## Caveats
- The alarm rule is deliberately simple (top 20% of training days); it is not
  calibrated, and the test-year alarm rate varies.
- The tree's full-period skill is crisis-driven; VIX is more stable year to year.
- No macro variables, no other markets.
- The label uses the S&P 500 only; the 50 stocks are used only for the PCA
  features.
