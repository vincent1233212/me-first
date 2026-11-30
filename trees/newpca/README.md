# Rerun with the new PCA indicators (2026-12-01)

The teammate's new PCA set (`pca/pca_features_v3.csv`, `pca/pca.ipynb`, 2026-11-30):

| | old set (v2) | new set (v3 file) |
|---|---|---|
| kept | PC1_vol_20, PC1_sum_20, T2_mean_5, SPE_mean_5 | same four, identical values |
| swapped | PC1_vol_5 | PC1_share_change (change over 20 days in PC1's variance share, 120-day rolling window) |

- PC1_share_change is recomputed here with the teammate's own function (`common.py`, copied from notebook cell 20); it matches the CSV on all 7,744 days (maximum difference 1e-15)
- it uses only data up to each day, so it has no look-ahead
- the new set was chosen by the teammate on 1994-2019 data, so in every walk-forward the **choice** of indicators saw the test years: **all numbers here are readouts**
- original results are untouched; the frozen v3 run in `results_v3/` stays the primary result

## What was rerun
| folder | what | how |
|---|---|---|
| `v3/` | v3 walk-forward 1998-2025, all 15 models, full statistics | v3 code imported unchanged; only the PCA block swapped (PCA: causal rolling 250-day for 4 indicators + teammate's 120-day share change) |
| `old_single/` | old single split (`trees.py`: train to 2019, test 2020-2025), all models, classification and regression | copy of `trees.py`; only changes: data path and `pca_features_v3.csv` (fitted on data up to 2019, so legitimate for a 2020-2025 test) |
| `old_walkforward/` | old walk-forward (`walkforward.py`, 1997-2025) | copy; PC1_vol_5 -> PC1_share_change in the yearly-refit block; static readout file -> `pca_features_v3.csv` |
| `compare/` | the v3-vs-old scorecard (`trees/compare/`) on the new outputs | same script, inputs pointed here |

Checks:
- in every rerun, the models that use no PCA feature give exactly the same predictions as before, with one exception: the old single split, where the training window starts later (1995-01-25, the first day of the new file) because `trees.py` drops a row if any feature is missing
- the comparison's refit of the old single split reproduces `old_single/results/classification.csv` exactly
- the original `compare/` results still reproduce byte for byte

## Results

### 1. v3 walk-forward (`v3/results/`)
| family test (vs T0) | metric | old PCA set | new PCA set | result (new) |
|---|---|---|---|---|
| T1 (EVT; no PCA) | fresh-day AUC (P1) | +0.155, p Holm 0.036 | +0.155, p Holm 0.036 | rejected (unchanged) |
| T2 (PCA) | P1 | +0.047, p Holm 0.34 | +0.011, p Holm 0.84 | no effect |
| T3 (PCA + EVT) | P1 | +0.120, p Holm 0.10 | +0.111, p Holm 0.11 | not shown |
| T1 | all-day AUC (P2) | +0.104, p Holm 0.10 | +0.104, p Holm 0.11 | not shown |
| T2 | P2 | +0.043, p Holm 0.34 | +0.009, p Holm 0.84 | no effect |
| T3 | P2 | +0.062, p Holm 0.32 | +0.057, p Holm 0.38 | no effect |

- the claims are the same as in the frozen run: only "EVT adds beyond a VIX-only tree"
- the PCA tree gets slightly worse with the new set: T2 AUC fresh 0.579 -> 0.543, all 0.666 -> 0.633
- T3 is essentially unchanged: AUC fresh 0.652 -> 0.643; skill 0.228 -> 0.236
- PCA alone (TA_PCA): AUC fresh 0.601 -> 0.588
- -10% falls (L3): T2 and T3 are still worse than T0

### 2. Old single split 2020-2025 (`old_single/results/`, 6 episodes)
| model | skill old set | skill new set | episodes warned (new) |
|---|---|---|---|
| VIX rule | 0.168 | 0.192 | 5/6 |
| M1 conventional | 0.190 | 0.189 | 6/6 |
| M2 + PCA | 0.000 (alarm every day) | 0.110 | 5/6 |
| M3 + EVT | 0.348 | 0.348 | 4/6 |
| M4 + PCA + EVT | 0.348 | 0.348 | 4/6 |
| M5 PCA only | 0.084 | 0.094 | 6/6 |
| M1 chg | 0.256 | 0.256 | 5/6 |
| M2 chg | 0.084 | 0.094 | 6/6 |
| M3 chg, M4 chg | 0.348 | 0.348 | 4/6 |

- the VIX rule and M1 move only because training now starts on 1995-01-25 (VIX cutoff 17.8 -> 18.4)
- M2 no longer alarms every day (SPE_mean_5 no longer dominates it)
- M3/M4 (the best) are unchanged: their trees split only on one EVT feature
- regression trees: R2 practically unchanged (M5 0.063 -> 0.062; M3/M4 chg 0.155 -> 0.155; macro-level models -6.84)

### 3. Old walk-forward 1997-2025 (`old_walkforward/results/`, 39 episodes)
| model | skill old set | skill new set | skill - VIX rule (new) [90% CI] |
|---|---|---|---|
| VIX rule | 0.236 | 0.236 | - |
| M2 + PCA | 0.021 | -0.022 | -0.26 [-0.44, -0.09] worse |
| M4 + PCA + EVT | 0.063 | 0.212 | -0.03 [-0.18, +0.13] tie (was significantly worse) |
| M5 PCA only | 0.062 | 0.125 | -0.11 [-0.20, -0.02] worse |
| M2 chg | -0.025 | 0.110 | -0.13 [-0.22, -0.04] worse |
| M4 chg | 0.120 | 0.213 | -0.02 [-0.14, +0.10] tie |
| M1, M3, M1 chg, M3 chg | unchanged | unchanged | (no PCA) |

- one swapped indicator moves the old PCA trees' skill by up to 0.15, more than most gaps between models
- that shows how fragile single CV-pruned trees are, not that PCA has a signal: the new set was chosen on the same years, and no model beats the VIX rule

### 4. Comparison, same scorecard (`compare/results/`; full tables in `compare/README.md`)
| model | test | AUC all old -> new | AUC fresh old -> new | skill old -> new |
|---|---|---|---|---|
| v3 T3 | walk-forward | 0.690 -> 0.686 | 0.661 -> 0.659 | 0.228 -> 0.236 |
| old M4 chg | walk-forward | 0.648 -> 0.678 | 0.609 -> 0.610 | 0.148 -> 0.236 |
| old M5 | walk-forward | 0.623 -> 0.584 | 0.565 -> 0.531 | 0.070 -> 0.104 |
| v3 T3 | single split | 0.743 -> 0.743 | 0.739 -> 0.739 | 0.167 -> 0.167 |
| old M4 chg | single split | 0.674 -> 0.674 | 0.652 -> 0.652 | 0.348 -> 0.348 |
| old M5 | single split | 0.542 -> 0.547 | 0.509 -> 0.515 | 0.084 -> 0.094 |

- walk-forward vs raw VIX (new set): old M4 chg now ties raw VIX on every measure (AUC fresh +0.001, skill -0.002)
- old M5 ranks worse than raw VIX (AUC all -0.10 [-0.20, -0.02])
- v3 T1/T3: unchanged, not significantly above raw VIX
- single split: the v3 trees trained to 2019 still use no PCA feature, so nothing changes

## Bottom line
- the new indicators change no conclusion: EVT is the only block with a (weak) gain, PCA adds no reliable information, and no model beats raw VIX over 1998-2025
- the one visible effect is on the old walk-forward trees, where the swap lifts M4 / M4 chg to a tie with the VIX rule; given the fragility, and that the indicators were chosen on the same years, this is not evidence for PCA

## Files
| path | content |
|---|---|
| `common.py` | new indicator list; teammate's PC1_share_change function (verbatim) |
| `v3/run_v3_newpca.py`, `v3/results/`, `v3/figures/`, `v3/run_log.txt` | v3 rerun (no forward models) |
| `old_single/trees_newpca.py`, `results/`, `figures/`, `data/features.csv`, `run_log.txt` | old single-split rerun |
| `old_walkforward/walkforward_newpca.py`, `results/`, `figures/`, `run_log.txt` | old walk-forward rerun |
| `compare/compare_newpca.py`, `results/`, `figures/`, `run_log.txt` | comparison rerun |
