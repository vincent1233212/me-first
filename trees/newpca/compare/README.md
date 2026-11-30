# v3 vs the earlier studies, with the NEW PCA indicators: one scorecard, two tests

Same comparison as `trees/compare/README.md`, rerun with the teammate's new PCA set (`pca/pca_features_v3.csv`, 2026-11-30).

Run: `python newpca/compare/compare_newpca.py` (from `trees/`, about 3 minutes). It needs the three reruns in `newpca/v3/`, `newpca/old_single/` and `newpca/old_walkforward/` first (see `newpca/README.md`).

**Everything here is a readout.** All of 1998-2025 had been seen before; the old models were picked after seeing their results; and the new indicators were chosen by the teammate on 1994-2019 data. Nothing in this folder is a test.

## The new PCA indicators
| | old set | new set |
|---|---|---|
| indicators | PC1_vol_5, PC1_vol_20, PC1_sum_20, T2_mean_5, SPE_mean_5 | PC1_sum_20, T2_mean_5, PC1_vol_20, SPE_mean_5, **PC1_share_change** |

How each study computes them:
| study | PC1_sum_20, T2_mean_5, PC1_vol_20, SPE_mean_5 | PC1_share_change |
|---|---|---|
| v3 (T2, T3) | v3's own causal rolling PCA: 250-day window, refit every 20 days, 7 components | the teammate's causal 120-day rolling function (`newpca/common.py`), identical to the CSV |
| old walk-forward (M4 chg, M5) | PCA refit every year on past data only (as in `walkforward.py`) | same function, causal |
| old single split (M4 chg, M5) | the teammate's file `pca_features_v3.csv`: one PCA fitted on 1994-2019, which is legitimate for a 2020-2025 test | from the same file |

- v3's rolling values of the four kept indicators are not the teammate's numbers: correlation with the CSV is 0.93 (PC1_sum_20), 0.85 (PC1_vol_20), 0.70 (SPE_mean_5) and 0.66 (T2_mean_5)
- the CSV's single 1994-2019 fit sees future data for any test day before 2020, so the walk-forwards recompute PCA from past data only

## What is compared
| study | model | what it is |
|---|---|---|
| v3 | raw VIX | VIX level; alarm on about the top 20% of training days |
| v3 | persistence B1 | alarm if an extreme day happened in the last 20 days |
| v3 | T1 | depth-3 tree on VIX + EVT (no PCA; unchanged by the new set) |
| v3 | T3 | depth-3 tree on VIX + **new** PCA + EVT |
| old | VIX rule | VIX above a cost-optimal threshold |
| old | M3 | CV-pruned tree on conventional + macro levels + EVT (no PCA) |
| old | M4 chg | CV-pruned tree on conventional + macro changes + **new** PCA + EVT |
| old | M5 | CV-pruned tree on **new** PCA only |

**Two tests.**
1. **Walk-forward 1998-2025:** daily predictions from `newpca/v3/` and `newpca/old_walkforward/` on their 6,981 common days, with no refit. The label is identical in both and checked day by day.
2. **Single split:** train up to 2019 with a 20-day gap, test 2020-01 to 2025-10 (1,446 days, 6 crash episodes). Both sides are refit:
   - v3 side: v3 code with the new PCA block
   - old side: the `trees.py` logic on `pca_features_v3.csv`, which reproduces `newpca/old_single/results/classification.csv` exactly (`results/replication_check.csv`)

**Same scorecard for every model.** AUC on all days and on fresh days (no extreme day in the last 20); hit, false alarm, skill = hit - false alarm, precision, alarm rate; episodes warned (an alarm in the 20 days before an episode starts); a paired block bootstrap of each model minus raw VIX, with a one-sided p (small p = better than raw VIX). AUC is on raw scores.

## Walk-forward 1998-2025 (6,981 days, 34 episodes)
| model | AUC all | AUC fresh | hit | false alarm | skill | precision | alarm rate | skill fresh | episodes warned |
|---|---|---|---|---|---|---|---|---|---|
| raw VIX (v3) | 0.686 | 0.609 | 0.41 | 0.17 | 0.24 | 0.31 | 21% | 0.15 | 17/34 |
| persistence B1 | 0.657 | - | 0.42 | 0.11 | **0.31** | 0.42 | 16% | 0.00 | 7/34 |
| v3 T1 VIX+EVT | **0.721** | **0.683** | 0.26 | 0.05 | 0.20 | **0.48** | 8% | 0.10 | 8/34 |
| v3 T3 VIX+PCA+EVT | 0.686 | 0.659 | 0.30 | 0.06 | 0.24 | 0.47 | 10% | 0.10 | 11/34 |
| old VIX rule | 0.686 | 0.609 | 0.53 | 0.32 | 0.21 | 0.24 | 36% | 0.08 | 19/34 |
| old M3 conv+EVT | 0.615 | 0.581 | 0.64 | 0.51 | 0.12 | 0.19 | 53% | 0.11 | 25/34 |
| old M4 chg | 0.678 | 0.610 | 0.62 | 0.39 | 0.24 | 0.23 | 42% | **0.16** | 23/34 |
| old M5 PCA only | 0.584 | 0.531 | 0.68 | 0.57 | 0.10 | 0.18 | 59% | 0.05 | 28/34 |

**Difference vs raw VIX (90% CI, one-sided p)**
| model | AUC all | AUC fresh | skill | skill fresh |
|---|---|---|---|---|
| v3 T1 | +0.036 [-0.06, +0.13], p 0.25 | +0.074 [-0.05, +0.20], p 0.16 | -0.034 [-0.21, +0.14], p 0.58 | -0.047 [-0.21, +0.13], p 0.66 |
| v3 T3 | -0.000 [-0.10, +0.10], p 0.48 | +0.050 [-0.07, +0.16], p 0.22 | -0.002 [-0.21, +0.19], p 0.48 | -0.051 [-0.20, +0.09], p 0.73 |
| persistence B1 | -0.029 [-0.11, +0.05], p 0.71 | - | +0.076 [-0.08, +0.22], p 0.20 | -0.151 [-0.25, -0.05] (worse) |
| old VIX rule | (same ranking) | (same ranking) | -0.030 [-0.15, +0.08], p 0.69 | -0.070 [-0.21, +0.06], p 0.83 |
| old M3 | -0.071 [-0.18, +0.03], p 0.87 | -0.027 [-0.15, +0.09], p 0.67 | -0.113 [-0.33, +0.09], p 0.81 | -0.041 [-0.24, +0.12], p 0.68 |
| old M4 chg | -0.008 [-0.10, +0.06], p 0.57 | +0.001 [-0.10, +0.09], p 0.51 | -0.002 [-0.14, +0.11], p 0.53 | +0.004 [-0.18, +0.15], p 0.53 |
| old M5 | -0.102 [-0.20, -0.02] (worse) | -0.078 [-0.18, +0.02], p 0.90 | -0.133 [-0.26, +0.00], p 0.94 | -0.102 [-0.27, +0.07], p 0.84 |

- no model is significantly better than raw VIX on any measure (unchanged from the old set)
- **old M4 chg is the one model that moves**: with the new set it ties raw VIX on every measure (skill 0.15 -> 0.24, AUC all 0.65 -> 0.68). Under the old set it trailed (skill -0.09 vs raw VIX)
- old M5 (PCA only) ranks worse: AUC all 0.62 -> 0.58, now significantly below raw VIX
- v3 T3 barely moves (AUC fresh 0.661 -> 0.659, skill 0.23 -> 0.24); v3 T1 has no PCA and is unchanged
- the old trees still alarm on 42-59% of days and warn most episodes that way; the v3 trees still alarm rarely (8-10%) and precisely (precision about 0.47) but miss most episodes

## Single split, test 2020-2025 (1,446 days, 6 episodes)
| model | AUC all | AUC fresh | hit | false alarm | skill | precision | alarm rate | skill fresh | episodes warned |
|---|---|---|---|---|---|---|---|---|---|
| raw VIX (v3) | 0.673 | 0.629 | 0.52 | 0.21 | 0.31 | 0.23 | 24% | 0.24 | 4/6 |
| persistence B1 | 0.559 | - | 0.21 | 0.09 | 0.12 | 0.21 | 11% | 0.00 | 0/6 |
| v3 T1 VIX+EVT | **0.743** | **0.739** | 0.21 | 0.04 | 0.17 | **0.36** | 6% | 0.00 | 0/6 |
| v3 T3 VIX+PCA+EVT | 0.743 | 0.739 | 0.21 | 0.04 | 0.17 | 0.36 | 6% | 0.00 | 0/6 |
| old VIX rule | 0.673 | 0.629 | 0.72 | 0.53 | 0.19 | 0.14 | 55% | 0.15 | 5/6 |
| old M3 conv+EVT | 0.674 | 0.652 | 0.51 | 0.17 | **0.35** | 0.27 | 20% | **0.30** | 4/6 |
| old M4 chg | 0.674 | 0.652 | 0.51 | 0.17 | 0.35 | 0.27 | 20% | 0.30 | 4/6 |
| old M5 PCA only | 0.547 | 0.515 | 0.69 | 0.60 | 0.09 | 0.12 | 61% | 0.03 | 6/6 |

- **Identical models, as before:**
  - v3 T1 = T3: with the new set too, the tree trained to 2019 uses no PCA feature
  - old M3 = M4 chg: one split on the same EVT feature
- **Changes from the old set:**
  - old VIX rule skill 0.17 -> 0.19: training now starts on 1995-01-25 (the new file's first day), so its threshold moves from 17.8 to 18.4
  - old M5 skill 0.08 -> 0.09
  - everything else is the same as before
- **v3 trees:** best ranking (AUC 0.74), but they alarm only right after extreme days: never on a fresh day, 0 of 6 episodes warned
- **old M3 / M4 chg:** best skill (0.35)
- **No p-values for this test:** about 6 one-year bootstrap blocks only, and the bootstrap under-samples 2020 and 2025. `results/vs_raw_vix.csv` marks those rows `reliable = False`

## Old set vs new set at a glance
| model | test | AUC all | AUC fresh | skill |
|---|---|---|---|---|
| v3 T3 | walk-forward | 0.690 -> 0.686 | 0.661 -> 0.659 | 0.23 -> 0.24 |
| old M4 chg | walk-forward | 0.648 -> 0.678 | 0.609 -> 0.610 | 0.15 -> 0.24 |
| old M5 | walk-forward | 0.623 -> 0.584 | 0.565 -> 0.531 | 0.07 -> 0.10 |
| v3 T3 | single split | 0.743 -> 0.743 | 0.739 -> 0.739 | 0.17 -> 0.17 |
| old M4 chg | single split | 0.674 -> 0.674 | 0.652 -> 0.652 | 0.35 -> 0.35 |
| old M5 | single split | 0.542 -> 0.547 | 0.509 -> 0.515 | 0.08 -> 0.09 |

Models without a PCA feature (raw VIX, persistence, T1, old VIX rule, M3) are unchanged, except the old VIX rule in the single split (later training start).

## Bottom line
- the new indicators do not change the picture: over 28 years no tree beats raw VIX significantly, and the single split and the walk-forward still pick different winners (old M3 vs v3 T1)
- PCA alone remains the weakest model, and is now significantly below raw VIX on AUC
- old M4 chg rises to a tie with raw VIX, but one swapped indicator moving a single tree by about 0.09 skill reflects how fragile these trees are; the new indicators were also chosen on the same years, so this is not evidence that PCA helps

## Files
| file | content |
|---|---|
| `compare_newpca.py` | runs `trees/compare/compare_v3.py` with the new inputs |
| `results/scorecard.csv` | the scorecard for both tests (plus within-year AUC) |
| `results/vs_raw_vix.csv` | differences vs raw VIX: point, 90% CI, one-sided p, `reliable` flag |
| `results/replication_check.csv` | refit old models vs `newpca/old_single/results/classification.csv` |
| `results/single_split_predictions.csv` | daily scores and alarms of every model, 2020-2025 |
| `results/run_info.txt`, `run_log.txt` | training windows, cutoffs, tree sizes; full printout |
| `figures/scorecard.png` | AUC and skill bars, both tests |
| `figures/single_split_timeline.png` | alarm days of every model, 2020-2025 |
