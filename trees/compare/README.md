# v3 vs the earlier studies vs the teammate's branch: one scorecard, two tests

Run (from `trees/`, about 3 minutes):
1. `python teammate_wf/trees_walkforward_test.py`, then `python teammate_wf/single_split_teammate.py` (run from `teammate_wf/`)
2. `python compare/compare_v3.py`

The comparison reads, never changes, `results_v3/`, `results_walkforward/`, `results/` and `teammate_wf/`.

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
| teammate | VIX rule | VIX above a threshold chosen on the calibration slice (last 20% of training) |
| teammate | PCA only, EVT only, PCA + EVT, VIX + PCA, VIX + EVT, VIX + PCA + EVT | CV-pruned, isotonic-calibrated trees; no macro variables |

### Old models vs the teammate's branch: different models
The teammate's models are on branch `origin/walk-forward-test`, commit cd78573 (lokman524), copied unchanged to `teammate_wf/`.

| | old models (`trees.py`, `walkforward.py`) | teammate's branch |
|---|---|---|
| inputs | conventional (VIX, VIX change, 10y yield and change, 20-day volatility and return) + macro (CPI, unemployment, GDP) as levels (M1-M5) or 1-year changes (`chg`) | VIX only, with no other conventional or macro variable (avoids the era bias of macro levels) |
| PCA | walk-forward: refit once a year on all past data; single split: fixed 1994-2019 file | causal rolling PCA: 250-day window, refit every 20 days (the same function v3 uses) |
| model sets | M1 conv, M2 + PCA, M3 + EVT, M4 + both, M5 PCA only | PCA only, EVT only, PCA + EVT, VIX + PCA, VIX + EVT, VIX + PCA + EVT |
| tree | depth 5, leaf 40, pruning by time-ordered CV | the same tree, CV pruning on the first 80% of training |
| calibration | walk-forward: isotonic on the last 20%; single split: none | isotonic on the last 20% |
| alarm threshold | cost-optimal; missed crash cost from the whole window | cost-optimal on the calibration slice, with the cost from the first 80% (a mismatch for trees; the VIX rule uses the slice's own cost) |

- the closest pairs are old M3 vs teammate VIX + EVT (but M3 also has conventional and macro inputs), and old M5 vs teammate PCA only (but the PCA differs)
- all of the teammate's models are new to this comparison

### Two tests
1. **Walk-forward 1998-2025:** saved daily predictions of all three studies on their 6,981 common days, with no refit. The label is identical in all three and checked day by day.
   - The teammate's walk-forward is rerun from the copied script (`teammate_wf/results/`).
   - It matches the predictions saved on his branch for 6 of the 7 models. For VIX + EVT, 47 alarm days in 2021 differ: floating-point noise of about 1e-12 in the features (different library versions) flips one knife-edge tree.
2. **Single split:** train up to 2019 with a 20-day gap, test 2020-01 to 2025-10 (1,446 days, 6 crash episodes). All three are refit:
   - v3 side: the v3 code and settings
   - old side: a copy of the `trees.py` logic, which reproduces the stored `results/classification.csv` exactly (`results/replication_check.csv`)
   - teammate side: his fitting steps done once instead of each year (`teammate_wf/single_split_teammate.py`; his branch had no single split)

### Same scorecard for every model
- AUC on all days and on fresh days (no extreme day in the last 20)
- hit, false alarm, skill = hit - false alarm, precision, alarm rate
- episodes warned: an alarm in the 20 days before an episode starts
- a paired block bootstrap of each model minus raw VIX, with a one-sided p (small p = better than raw VIX)

AUC here is on raw scores: neither earlier study saved training scores, so the v3 percentile scale cannot be used. That is why v3's raw VIX shows 0.686 here vs 0.703 in `results_v3`.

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
| teammate VIX rule | 0.686 | 0.609 | 0.63 | 0.34 | 0.29 | 0.26 | 38% | **0.19** | 26/34 |
| teammate PCA only | 0.613 | 0.564 | 0.56 | 0.37 | 0.18 | 0.22 | 40% | 0.07 | 23/34 |
| teammate EVT only | 0.605 | 0.606 | 0.67 | 0.56 | 0.11 | 0.18 | 58% | 0.12 | 26/34 |
| teammate PCA + EVT | 0.660 | 0.619 | 0.71 | 0.45 | 0.25 | 0.23 | 49% | 0.17 | 26/34 |
| teammate VIX + PCA | 0.606 | 0.550 | 0.62 | 0.41 | 0.21 | 0.22 | 44% | 0.11 | 25/34 |
| teammate VIX + EVT | 0.670 | 0.627 | 0.73 | 0.51 | 0.21 | 0.21 | 55% | 0.13 | 26/34 |
| teammate VIX + PCA + EVT | 0.711 | 0.652 | 0.73 | 0.46 | 0.27 | 0.23 | 50% | 0.17 | 27/34 |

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
| teammate VIX rule | (same ranking) | (same ranking) | +0.054 [-0.05, +0.15], p 0.18 | +0.036 [-0.08, +0.15], p 0.29 |
| teammate PCA only | -0.073, p 0.89 | -0.044, p 0.75 | -0.057, p 0.74 | -0.078, p 0.80 |
| teammate EVT only | -0.080, p 0.91 | -0.003, p 0.56 | -0.130, p 0.86 | -0.032, p 0.67 |
| teammate PCA + EVT | -0.025, p 0.65 | +0.010, p 0.43 | +0.015, p 0.44 | +0.018, p 0.48 |
| teammate VIX + PCA | -0.080, p 0.93 | -0.059, p 0.83 | -0.024, p 0.61 | -0.037, p 0.67 |
| teammate VIX + EVT | -0.016, p 0.63 | +0.018, p 0.40 | -0.023, p 0.63 | -0.020, p 0.64 |
| teammate VIX + PCA + EVT | +0.025 [-0.07, +0.11], p 0.34 | +0.044 [-0.06, +0.14], p 0.26 | +0.035 [-0.10, +0.16], p 0.34 | +0.021 [-0.13, +0.16], p 0.45 |

- no model is significantly better than raw VIX on any measure
- **Old vs teammate trees:** 5 of the teammate's 6 trees (skill 0.18-0.27) do better than every old tree shown (0.07-0.15); his EVT-only tree is 0.11:
  - dropping macro levels and using rolling PCA seems to help
  - but none of his trees beats raw VIX: the best, VIX + PCA + EVT, is +0.035 skill (p 0.34)
- **The VIX rules:** the teammate's VIX rule has the highest skill of the three (0.29, fresh 0.19).
  - It uses the same VIX numbers as raw VIX and only sets the alarm line differently (lower, alarm on 38% of days).
  - Its +0.05 over raw VIX is not significant (p 0.18), and the line came from a slice of training data.
  - Three ways of setting the same VIX line give skill 0.21, 0.24 and 0.29: the threshold matters as much as the model.
- **Rankings:** the v3 trees still rank days best (T1 AUC 0.72 all, 0.68 fresh). Within noise of raw VIX, the teammate's VIX + PCA + EVT ranks next (0.71, 0.65).
- **Alarms:** the old and teammate trees alarm on 40-63% of days and "warn" 23-30 of 34 episodes that way. The v3 trees alarm rarely (8-10%) and precisely, but miss most episodes.
- **PCA only** is the weakest in every study.

## Single split, test 2020-2025 (1,446 days, 6 episodes)
| model | AUC all | AUC fresh | hit | false alarm | skill | precision | alarm rate | skill fresh | episodes warned |
|---|---|---|---|---|---|---|---|---|---|
| raw VIX (v3) | 0.673 | 0.629 | 0.52 | 0.21 | 0.31 | 0.23 | 24% | 0.24 | 4/6 |
| persistence B1 | 0.559 | - | 0.21 | 0.09 | 0.12 | 0.21 | 11% | 0 | 0/6 |
| v3 T1 VIX+EVT | **0.743** | **0.739** | 0.21 | 0.04 | 0.17 | **0.36** | 6% | 0 | 0/6 |
| v3 T3 VIX+PCA+EVT | 0.743 | 0.739 | 0.21 | 0.04 | 0.17 | 0.36 | 6% | 0 | 0/6 |
| old VIX rule | 0.673 | 0.629 | 0.74 | 0.58 | 0.17 | 0.13 | 59% | 0.13 | 5/6 |
| old M3 conv+EVT | 0.674 | 0.652 | 0.51 | 0.17 | **0.35** | 0.27 | 20% | **0.30** | 4/6 |
| old M4 chg | 0.674 | 0.652 | 0.51 | 0.17 | 0.35 | 0.27 | 20% | 0.30 | 4/6 |
| old M5 PCA only | 0.542 | 0.509 | 0.69 | 0.61 | 0.08 | 0.12 | 62% | 0.02 | 6/6 |
| teammate VIX rule | 0.673 | 0.629 | 0.75 | 0.61 | 0.14 | 0.13 | 63% | 0.10 | 5/6 |
| teammate PCA only | 0.645 | 0.581 | 0.47 | 0.18 | 0.29 | 0.23 | 21% | 0.16 | 4/6 |
| teammate EVT only | 0.700 | 0.688 | 0.51 | 0.17 | 0.35 | 0.27 | 20% | 0.30 | 4/6 |
| teammate PCA + EVT | 0.718 | 0.714 | 0.51 | 0.17 | 0.35 | 0.27 | 20% | 0.30 | 4/6 |
| teammate VIX + PCA | 0.645 | 0.581 | 0.47 | 0.18 | 0.29 | 0.23 | 21% | 0.16 | 4/6 |
| teammate VIX + EVT | 0.732 | 0.717 | 0.51 | 0.17 | 0.35 | 0.27 | 20% | 0.30 | 4/6 |
| teammate VIX + PCA + EVT | 0.726 | 0.724 | 0.51 | 0.17 | 0.35 | 0.27 | 20% | 0.30 | 4/6 |

- **Identical models:**
  - v3 T1 = T3: the tree trained to 2019 never uses a PCA feature
  - old M3 = M4 chg: both trees make one split on the same EVT feature
  - every teammate model with EVT alarms on exactly the same days as old M3 (skill 0.35); only their AUC differs
  - teammate PCA only = VIX + PCA: a 2-leaf tree on a PCA feature
- **Best skill (0.35):** any tree with EVT in the old and teammate setups, against 0.31 for raw VIX at the v3 alarm rule.
- **Best ranking:** v3 T1/T3 (AUC 0.74), then teammate VIX + EVT (0.73). The v3 trees alarm only right after extreme days: never on a fresh day, 0 of 6 episodes warned (see `figures/single_split_timeline.png`).
- **Teammate PCA only** does better here (skill 0.29) than old M5 (0.08): in this test, rolling PCA did better than the fixed 1994-2019 PCA (one 6-episode test only).
- **No p-values for this test:** about 6 years give only about 6 one-year bootstrap blocks, and the bootstrap under-samples both ends (2020 Covid, 2025). The intervals in `results/vs_raw_vix.csv` are marked `reliable = False` and should not be quoted.

## Bottom line
- **Over 28 years, no tree from any of the three studies beats raw VIX significantly on any measure.**
- **The single 2020-2025 test and the walk-forward pick different winners:** EVT trees of the old and teammate setups in the single test. Over 28 years: v3 T1 by ranking, and the teammate's VIX rule by skill (only persistence, which cannot warn on fresh days, scores higher). So none of these wins is robust.
- **The teammate's branch is the better of the two earlier designs:** no macro, rolling PCA. Its trees reach raw VIX's level but not beyond.
- **EVT is the block that helps in every setup; PCA alone is the weakest everywhere.**
- **How the alarm threshold is set matters about as much as which model is used:** three VIX lines give skill 0.21-0.29.

## Files
| file | content |
|---|---|
| `compare_v3.py` | the script; `INCLUDE_TEAMMATE` adds the teammate's models (on by default) |
| `results/scorecard.csv` | the scorecard for both tests (plus within-year AUC) |
| `results/vs_raw_vix.csv` | differences vs raw VIX: point, 90% CI, one-sided p, `reliable` flag |
| `results/replication_check.csv` | refit old models vs stored `results/classification.csv` |
| `results/single_split_predictions.csv` | daily scores and alarms of every model, 2020-2025 |
| `results/run_info.txt`, `results/run_log.txt` | training windows, cutoffs, tree sizes; full printout |
| `figures/scorecard.png` | AUC and skill bars, both tests |
| `figures/single_split_timeline.png` | alarm days of every model, 2020-2025 |
| `../teammate_wf/` | teammate's script copied from cd78573 (only `ROOT` changed), its rerun outputs, and the single-split runner |
