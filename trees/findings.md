# Findings (test 2020-01 to 2025-10, 6 crash episodes)

PCA features v2 (`pca/pca_features_v2.csv`, 2026-11-30). Results with the first PCA file are in `backup_pca_v1/`.

## Models
- M1 conventional: VIX, 10y yield, 20-day volatility and return, CPI, unemployment, GDP growth
- M2: M1 + PCA features
- M3: M1 + EVT features (tail index, VaR, recent extreme days)
- M4: M1 + PCA + EVT
- M5: PCA features only
- VIX rule (baseline): alarm when VIX > 17.8

## Classification
- VIX rule: hit 0.74, false alarm 0.58, skill 0.17, p 0.16, warned 5/6
- M1 conventional: hit 0.74, false alarm 0.55, skill 0.19, p 0.27, warned 6/6
- M2 + PCA: hit 1.00, false alarm 1.00, skill 0.00, warned 6/6 (pruned to no split -> alarm every day)
- M3 + EVT: hit 0.51, false alarm 0.17, skill 0.35, p 0.02, warned 4/6
- M4 + both: same as M3, tree only uses one EVT feature
- M5 PCA only: hit 0.69, false alarm 0.61, skill 0.08, p 0.11, warned 6/6
- skill = hit - false alarm (random = 0)
- EVT best: far fewer false alarms, but misses about half the crash days
- PCA no longer helps: M5 below VIX rule and M1, M2 useless

## Regression (R2 vs predicting the training mean)
- M1 to M4: -6.84
- M5 PCA only: 0.06

## PCA v2 vs v1
- v2: SPE replaced by SPE_mean_5 (5-day mean), other 4 features almost the same (corr ~1.00)
- SPE_mean_5 vs old SPE: corr 0.76
- v2 starts 1994-08-04 (v1 1994-07-06) -> train 20 days shorter for all models
- M5 tree: 17 splits -> 1 split, SPE_mean_5 > 15.06 -> crash
  - v1: hit 0.62, false alarm 0.33, skill 0.29, p 0.002
  - v2: hit 0.69, false alarm 0.61, skill 0.08, p 0.11
- M2 tree: 4 splits -> none, alarm always (v1 skill 0.11)
- M1, M3, M4, VIX rule, all regressions: same to 2 decimals
- no `pca.py` for v2 yet, but v2 SPE_mean_5 = 5-day mean of old SPE (ratio 0.999) -> same 1994-2019 PCA, no look-ahead

### Why worse (checked with ablations)
- M5 drop: 20 fewer training days, not the new feature (old file from 1994-08-04 -> 1 split, skill 0.07)
- old 17-split M5 came from a CV tie (cost 0.7206) -> lucky pick
- old file: skill > 0.2 in only 3 of 81 tree settings, median 0.07 -> old result fragile
- v2 M5: skill 0.08 in all 81 settings -> tree settings not the problem
- M2 always alarm: caused by SPE_mean_5 (without it: 12 splits, skill 0.19)
- other 4 PCA features: old vs new give same trees
- PCA features weak: AUC 0.63-0.67, same in train and test
- SPE level drifts: 1994-2003 very high, 2004-19 low, 2020-25 in between
- one cut at 15.06 -> 61% of calm test days alarm (2021, 2023: no crash, ~half days alarm)
- same problem as CPI levels: level = era -> would need SPE relative to its own past (decided after test -> follow-up only)
- p 0.002 not credible: shifted-null draws ~12 independent, 9 models, 6 episodes
- only stable result: M3/M4 EVT, same under both PCA files (p 0.02, same small test)

## Inflation problem
- all of M1 to M4 split on CPI inflation > 4.94% -> predict 87% of stocks crash
- in 1994-2019 inflation > 5% only in mid 2008, right before the GFC
- 2021-2023 inflation 5-9% (post Covid), no crash -> wrong on 460 test days
- macro levels = economic era, tree memorises one era

### Fix: macro as 1-year changes instead of levels
- CPI 12m change, unemployment 12m change, GDP growth 4q change
- decided after seeing the test result -> follow-up check, not the original plan
- regression R2: M1/M2 0.04, M3/M4 0.16 (was -6.84)
- M1 classification: hit 0.69, false alarm 0.43, skill 0.26, p 0.20, warned 5/6 (v1: 0.39, 0.30, 0.15)
- M2 classification: only uses SPE_mean_5 -> same as M5 (v1: same as M1)
- M3/M4 unchanged (only use EVT)
- 10y yield still a level, M1 splits on yield > 4.62% (same risk, no failure in test)

## Walk-forward test (`walkforward.py`, 1997-2025, 39 episodes)
- expanding window, refit every year, test on the next year, 20-day purge
- pruning by time-ordered CV inside training; last 20% of training = calibration + alarm threshold
- fixes vs teammate's branch: PCA refit every year on past data only; purge between fit and calibration; same cost for VIX and trees; paired bootstrap vs VIX; Holm-corrected p
- still not fixed: the 5 PCA indicators were chosen in pca.py on 1994-2019
- no holdout: 2020-2025 already seen, all periods are readouts
- outputs: `results_walkforward/`, `figures_walkforward/timeline.png`

### Full period 1997-2025 (skill, 90% CI, skill - VIX)
- VIX rule: 0.24 [0.13, 0.34]
- M3 EVT: 0.15 [0.03, 0.27], -0.09 (tie)
- M3 EVT chg: 0.14 [0.03, 0.24], -0.10 (tie)
- M4 chg: 0.12 [0.02, 0.22], -0.12 (tie)
- M4: 0.06 [-0.05, 0.16], -0.17 (significantly worse)
- M5 PCA only: 0.06 [-0.04, 0.16], -0.17 (significantly worse)
- M1, M2 (and chg): -0.10 to 0.03, all significantly worse than VIX
- no model beats VIX; no Holm p < 0.5

### By period
- 1997-2019 (33 episodes): VIX 0.26; every model significantly worse, most near 0 (M3 0.06, M4 -0.04, M5 0.07)
- 2020-2025 (6 episodes): EVT wins (M3 0.39, M4 0.40, M4 chg 0.41 vs VIX 0.10) -> only in the already-seen period
- EVT warns later: median lead 15.5 days vs 20 -> reacts once losses start

### Per year (19 years with crash and calm days)
- VIX: positive in 11/19, alarm all year in 3
- M3/M4: positive in 5-7, alarm all year in 7-9
- M1/M2: alarm all year in 11-14 -> useless (macro levels + cost-optimal threshold)

### PCA look-ahead
- refit vs static 1994-2019 PCA: M5 0.06 vs 0.02, M4 chg 0.12 vs 0.15, M2 0.02 vs -0.02
- leak did not create a fake result; PCA has no signal either way
- PCA components kept (eigenvalue > 1): 6-15 across years, more in short early windows

### Conclusion
- VIX is the most reliable warning
- EVT helps only in 2020-2025 crises, which we had already seen
- PCA and macro add nothing
- single-test 0.35 for M3/M4 does not survive 29 years
- same conclusion as teammate's branch, with the PCA leak removed
- VIX 0.24 here vs 0.31 in teammate's run: one cost per window for all models, scored on common days
