# v3 vs the earlier studies: one scorecard, two tests

Run: `python compare/compare_v3.py` (from `trees/`, about 3 minutes). It reads, never changes, `results_v3/`, `results_walkforward/` and `results/`.

**Everything here is a readout.** All of 1998-2025 had been seen before, and the old models were picked after seeing their results. Nothing in this folder is a test.

## What is compared
| study | model | what it is |
|---|---|---|
| v3 | raw VIX | VIX level; alarm on about the top 20% of training days |
| v3 | persistence B1 | alarm if an extreme day happened in the last 20 days |
| v3 | T1 | depth-3 tree on VIX + EVT (the only v3 family test that passed) |
| v3 | T3 | depth-3 tree on VIX + PCA + EVT |
| old | VIX rule | VIX above a cost-optimal threshold |
| old | M3 | CV-pruned tree on conventional + macro levels + EVT (best old model) |
| old | M4 chg | CV-pruned tree on conventional + macro changes + PCA + EVT |
| old | M5 | CV-pruned tree on PCA only |

**Two tests.**
1. **Walk-forward 1998-2025:** the saved daily predictions of both studies (`results_v3/`, `results_walkforward/`), on their 6,981 common days, with no refit. The label (extreme day in the next 20 days) is identical in both and checked day by day.
2. **Single split:** train up to 2019 with a 20-day gap, test 2020-01 to 2025-10 (1,446 days, 6 crash episodes). Both sides are refit here:
   - v3 side: the v3 code and settings
   - old side: a copy of the `trees.py` logic, which reproduces the stored `results/classification.csv` exactly (`results/replication_check.csv`: same days, hit, false alarm, skill)

**Same scorecard for every model.**
- AUC on all days and on fresh days (no extreme day in the last 20)
- hit, false alarm, skill = hit - false alarm, precision, alarm rate
- episodes warned: an alarm in the 20 days before an episode starts
- a paired block bootstrap of each model minus raw VIX, with a one-sided p (small p = better than raw VIX)

AUC here is on raw scores: the old study saved no training scores, so the v3 percentile scale cannot be used. That is why v3's raw VIX shows 0.686 here vs 0.703 in `results_v3`.

## Walk-forward 1998-2025 (6,981 days, 34 episodes)
| model | AUC all | AUC fresh | hit | false alarm | skill | precision | alarm rate | skill fresh | episodes warned |
|---|---|---|---|---|---|---|---|---|---|
| raw VIX (v3) | 0.686 | 0.609 | 0.41 | 0.17 | 0.24 | 0.31 | 21% | 0.15 | 17/34 |
| persistence B1 | 0.657 | - | 0.43 | 0.11 | **0.31** | 0.42 | 16% | 0 | 7/34 |
| v3 T1 VIX+EVT | **0.721** | **0.683** | 0.26 | 0.05 | 0.20 | **0.48** | 8% | 0.10 | 8/34 |
| v3 T3 VIX+PCA+EVT | 0.690 | 0.661 | 0.29 | 0.06 | 0.23 | 0.47 | 10% | 0.08 | 11/34 |
| old VIX rule | 0.686 | 0.609 | 0.53 | 0.33 | 0.21 | 0.24 | 36% | 0.08 | 19/34 |
| old M3 conv+EVT | 0.615 | 0.581 | 0.64 | 0.51 | 0.13 | 0.19 | 53% | 0.11 | 25/34 |
| old M4 chg | 0.648 | 0.609 | 0.71 | 0.56 | 0.15 | 0.19 | 58% | 0.09 | 24/34 |
| old M5 PCA only | 0.623 | 0.565 | 0.69 | 0.62 | 0.07 | 0.17 | 63% | 0.03 | 30/34 |

**Difference vs raw VIX (90% CI, one-sided p)**
| model | AUC all | AUC fresh | skill | skill fresh |
|---|---|---|---|---|
| v3 T1 | +0.036 [-0.06, +0.13], p 0.25 | +0.074 [-0.05, +0.20], p 0.16 | -0.034, p 0.58 | -0.047, p 0.66 |
| v3 T3 | +0.004, p 0.44 | +0.052 [-0.06, +0.16], p 0.20 | -0.010, p 0.50 | -0.068, p 0.77 |
| persistence B1 | -0.029, p 0.71 | - | +0.076 [-0.08, +0.22], p 0.20 | -0.151 (worse) |
| old VIX rule | (same ranking) | (same ranking) | -0.030, p 0.69 | -0.070, p 0.83 |
| old M3 | -0.071, p 0.87 | -0.027, p 0.67 | -0.113, p 0.81 | -0.041, p 0.68 |
| old M4 chg | -0.038, p 0.75 | 0.000, p 0.53 | -0.090, p 0.88 | -0.057, p 0.76 |
| old M5 | -0.062, p 0.91 | -0.044, p 0.79 | -0.168 [-0.30, -0.04] (worse) | -0.124, p 0.90 |

- no model is significantly better than raw VIX on any measure
- the v3 trees rank days best (T1 AUC 0.72 all, 0.68 fresh), but the margin over raw VIX is within noise
- the old trees rank worse than raw VIX and alarm on more than half of all days; they "warn" most episodes (24-30 of 34) mainly because the alarm is almost always on
- the v3 trees are the opposite: rare alarms (8-10%), the fewest false alarms (5-6%), the highest precision (about 0.47), but they miss most episodes
- PCA only (old M5) is the weakest: significantly worse skill than raw VIX

## Single split, test 2020-2025 (1,446 days, 6 episodes)
| model | AUC all | AUC fresh | hit | false alarm | skill | precision | alarm rate | skill fresh | episodes warned |
|---|---|---|---|---|---|---|---|---|---|
| raw VIX (v3) | 0.673 | 0.629 | 0.52 | 0.21 | 0.31 | 0.23 | 24% | **0.24** | 4/6 |
| persistence B1 | 0.559 | - | 0.21 | 0.09 | 0.12 | 0.21 | 11% | 0 | 0/6 |
| v3 T1 VIX+EVT | **0.743** | **0.739** | 0.21 | 0.04 | 0.17 | **0.36** | 6% | 0 | 0/6 |
| v3 T3 VIX+PCA+EVT | 0.743 | 0.739 | 0.21 | 0.04 | 0.17 | 0.36 | 6% | 0 | 0/6 |
| old VIX rule | 0.673 | 0.629 | 0.74 | 0.58 | 0.17 | 0.13 | 59% | 0.13 | 5/6 |
| old M3 conv+EVT | 0.674 | 0.652 | 0.51 | 0.17 | **0.35** | 0.27 | 20% | **0.30** | 4/6 |
| old M4 chg | 0.674 | 0.652 | 0.51 | 0.17 | 0.35 | 0.27 | 20% | 0.30 | 4/6 |
| old M5 PCA only | 0.542 | 0.509 | 0.69 | 0.61 | 0.08 | 0.12 | 62% | 0.02 | 6/6 |

- **Identical models:**
  - v3 T1 = T3: the tree trained to 2019 never uses a PCA feature
  - old M3 = M4 chg: both trees make one split on the same EVT feature
- **v3 trees: best ranking, but too late to warn.**
  - they have the best AUC (0.74), but alarm only right after extreme days: never on a fresh day, 0 of 6 episodes warned
  - see `figures/single_split_timeline.png`
- **Old M3: best skill here (0.35).** This matches the earlier single test; the walk-forward showed it does not hold over 1998-2025 (0.13).
- **Raw VIX with the v3 alarm rule** has skill 0.31, close to M3, against 0.17 for the old VIX rule. The alarm threshold alone moves skill by about 0.14.
- **No p-values for this test:** about 6 years give only about 6 one-year bootstrap blocks, and the bootstrap under-samples both ends (2020 Covid, 2025). The intervals in `results/vs_raw_vix.csv` are marked `reliable = False` and should not be quoted.

## Bottom line
- the single 2020-2025 test and the walk-forward pick different winners (old M3 vs v3 T1), so neither is robust
- over 28 years, no tree beats raw VIX significantly on any measure
- adding EVT (v3) improves the ranking but makes the alarm late and rare
- PCA adds nothing in any version
- how the alarm threshold is set matters about as much as which model is used

## Files
| file | content |
|---|---|
| `compare_v3.py` | the script |
| `results/scorecard.csv` | the scorecard for both tests (plus within-year AUC) |
| `results/vs_raw_vix.csv` | differences vs raw VIX: point, 90% CI, one-sided p, `reliable` flag |
| `results/replication_check.csv` | refit old models vs stored `results/classification.csv` |
| `results/single_split_predictions.csv` | daily scores and alarms of every model, 2020-2025 |
| `results/run_info.txt`, `results/run_log.txt` | training windows, cutoffs, tree sizes; full printout |
| `figures/scorecard.png` | AUC and skill bars, both tests |
| `figures/single_split_timeline.png` | alarm days of every model, 2020-2025 |
