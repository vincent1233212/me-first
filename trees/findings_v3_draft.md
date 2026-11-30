<!-- DRAFT for findings.md (plan TREES_PLAN_V3.md section 12). Paste in after review. -->

## v3 walk-forward (`walkforward_v3.py`, plan `TREES_PLAN_V3.md`, run once 2026-11-30, commit da55bf6)

All of 1998-2025 had been seen before this plan was written, so **every number below is a readout, not a test**. The only clean test is the forward period 2025-10-31 to 2027-12-31, scored on or after 2028-02-15.

### Setup
- label L1: an extreme day (loss above yesterday's rolling 99% GPD VaR) in the next 20 days; L3 (robustness): S&P down at least 10% within 20 days
- fresh day: no extreme day in the last 20 days (today included)
- P1 = AUC on fresh days (the warning question); P2 = AUC on all days (detection, including persistence)
- AUC is computed on training percentiles q, so no alarm threshold enters P1 or P2
- trees: depth 3, minimum leaf 250, refit each year 1998-2025, 20-day purge; no macro variables; rolling PCA (250-day window, refit every 20 days)
- models: T0 = VIX tree, T1 = + EVT, T2 = + PCA, T3 = + both; B2 = raw VIX
- 6,981 test days (5,862 fresh); 106 extreme days in 35 episodes and 7 clusters; base rate 0.158 on all days, 0.108 on fresh days
- L3: 22 spells, base rate 0.046; 1998 skipped (fewer than 20 positives in training)

### Family tests (L1, Holm over 6 tests, one-sided, 2,000 shared 250-day block draws)
| contrast | metric | diff | 90% CI | MDE | p | p Holm | result |
|---|---|---|---|---|---|---|---|
| T1 (EVT) - T0 | P1 | +0.155 | [+0.053, +0.276] | 0.215 | 0.006 | **0.036** | rejected |
| T2 (PCA) - T0 | P1 | +0.047 | [-0.050, +0.141] | 0.189 | 0.218 | 0.344 | no effect (CI top < MDE) |
| T3 (both) - T0 | P1 | +0.120 | [+0.029, +0.222] | 0.188 | 0.020 | 0.103 | not shown |
| T1 - T0 | P2 | +0.104 | [+0.021, +0.200] | 0.176 | 0.021 | 0.103 | not shown |
| T2 - T0 | P2 | +0.043 | [-0.034, +0.114] | 0.143 | 0.172 | 0.344 | no effect |
| T3 - T0 | P2 | +0.062 | [-0.021, +0.150] | 0.163 | 0.106 | 0.320 | no effect |

- claim, under the section 9 rules: **EVT features add warning information beyond a VIX-only tree, and beyond raw VIX** (readout on seen data)
- "beyond raw VIX" passes only the plan's point-estimate rule: T1 - B2 on P1 is +0.047 [-0.083, +0.185], p 0.27, so it is not significant
- PCA: no effect on either metric (the whole CI lies below the MDE)
- the sign of T1 - T0 holds in all 4 eras (P1 +0.12 to +0.28) and both leave-outs (without 2007-09: +0.10; without 2020: +0.15)
- T2 - T0 changes sign by era (P1: +0.25 in 1998-2004, -0.07 in 2012-18)

### Classification at the alarm rule (L1, 1998-2025, readouts; no p-values by design)
| model | AUC fresh (P1) | AUC all (P2) | hit | false alarm | skill | precision | alarm rate | fresh-day skill |
|---|---|---|---|---|---|---|---|---|
| B1 persistence | - | 0.656 | 0.43 | 0.11 | 0.31 | 0.42 | 0.16 | 0 |
| B2 raw VIX | 0.640 | 0.703 | 0.41 | 0.17 | 0.24 | 0.31 | 0.21 | 0.15 |
| B3 VIX / VaR | 0.742 | 0.802 | 0.28 | 0.03 | 0.25 | 0.64 | 0.07 | 0.02 |
| T0 VIX tree | 0.532 | 0.623 | 0.30 | 0.17 | 0.13 | 0.25 | 0.19 | 0.04 |
| T1 + EVT | 0.687 | 0.727 | 0.26 | 0.05 | 0.20 | 0.48 | 0.08 | 0.10 |
| T2 + PCA | 0.579 | 0.666 | 0.31 | 0.09 | 0.22 | 0.39 | 0.13 | 0.11 |
| T3 + both | 0.652 | 0.685 | 0.29 | 0.06 | 0.23 | 0.47 | 0.10 | 0.08 |
- hit, false alarm, skill, precision and alarm rate are on all days; skill = hit - false alarm (random = 0)
- the alarm rule targets 20% of training days, but test-year alarm rates differ (T1 8%)

### Why the EVT result is weaker than it looks (readouts)
- part of the gain is the VIX tree's own loss: T0 is 0.108 below raw VIX on P1 (0.532 vs 0.640) and 0.080 below on P2
- most of the gain is between years: within-year (stratified) P1 is T1 0.589, raw VIX 0.580, T0 0.536
- T1 = C2 (VIX + count of recent extreme days + VaR level): T1 - C2 = -0.014 -> the gain comes from persistence and the label's own VaR level
- EVT alone (TA_EVT) does as well as T1 (+0.168 vs T0) -> VIX adds nothing inside the EVT tree
- T1 rarely alarms on fresh days (2.1%) and never alarms in 18 of 28 years; onset skill 0.10 vs 0.15 for raw VIX
- absolute crashes (L3): every added block is worse than T0 (T1 -0.08, T2 -0.08, T3 -0.14), and T3 is 0.15 below raw VIX -> the EVT gain does not carry over to -10% falls

### Other readouts
- VIX scaled by the EVT VaR (B3_vixrel) is the best score: P1 0.742, P2 0.802 (+0.10 over raw VIX) [idea found after seeing data]
- forests: RF_T3 - RF_T0 +0.18 on P1, the same direction as T1/T3; RF_T0 is no better than T0
- episode warnings (alarm in the 20 days before an episode starts, 34 episodes): no model beats its own random-shift baseline; raw VIX 17/34 (random mean 18.4), T1 8/34 (random 9.2), T3 11/34 (random 11.2)
- persistence (B1): P2 0.656, below raw VIX (0.703; B1 - B2 -0.047 [-0.165, +0.060]); at its own alarm rule its all-day skill is 0.31 vs 0.24 for raw VIX
- raw VIX on fresh days: P1 0.640, onset skill 0.15

### Changes to the earlier conclusions
- "VIX is the most reliable warning" -> persistence does not beat raw VIX on P2 by AUC (B1 0.656 vs B2 0.703), but it has the higher all-day skill at its own alarm rule; on fresh days raw VIX has P1 0.640 and onset skill 0.15
- "EVT helps only in 2020-2025" -> EVT features add warning information beyond a VIX-only tree, and beyond raw VIX (readout; the margin over raw VIX is not significant; the gain is persistence plus the VaR level; it fails on -10% falls)
- "PCA and macro add nothing" -> PCA: no effect (v3); macro: dropped in v3, not retested
- "holdout 2016-2025" (teammate's branch) -> a readout; drop every p < 0.001 claim and the single-test p 0.002 / p 0.02

### Caveats
- survivorship: the 50 stocks are current S&P 500 members
- few independent events: 35 episodes in 7 clusters
- source prices are forward-filled up to 5 days (`data/Data_README.md`); 5 zero-return ^GSPC days on the calendar
- AUC ties are heavy for depth-3 trees (few leaves)

### Forward test: not run (project deadline)
- the project ends before any forward data exists, so every result in this report is a readout on seen data
- the forward models stay frozen in `forward_v3/` (last training day 2025-10-02, md5 in `MD5SUMS.txt`) for anyone who wants to score them after 2027
- what would check the EVT result: T1 > T0 and T1 > raw VIX on fresh-day AUC from 2025-10-31 to 2027-12-31
