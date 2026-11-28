# Findings (test 2020-01 to 2025-10, 6 crash episodes)

## Models
- M1 conventional: VIX, 10y yield, 20-day volatility and return, CPI, unemployment, GDP growth
- M2: M1 + PCA features
- M3: M1 + EVT features (tail index, VaR, recent extreme days)
- M4: M1 + PCA + EVT
- M5: PCA features only
- VIX rule (baseline): alarm when VIX > 17.8

## Classification
- VIX rule: hit 0.74, false alarm 0.58, skill 0.17, p 0.16, warned 5/6
- M1 conventional: hit 0.74, false alarm 0.55, skill 0.19, p 0.28, warned 6/6
- M2 + PCA: hit 0.64, false alarm 0.53, skill 0.11, p 0.35, warned 5/6
- M3 + EVT: hit 0.51, false alarm 0.17, skill 0.35, p 0.02, warned 4/6
- M4 + both: same as M3, tree only uses one EVT feature
- M5 PCA only: hit 0.62, false alarm 0.33, skill 0.29, p 0.002, warned 6/6
- skill = hit - false alarm (random = 0)
- EVT best: far fewer false alarms, but misses about half the crash days
- PCA alone beats VIX and M1, but gets lost when mixed with VIX/macro (M2 < M1)

## Regression (R2 vs predicting the training mean)
- M1 to M4: -6.84
- M5 PCA only: 0.06

## Inflation problem
- all of M1 to M4 split on CPI inflation > 4.94% -> predict 87% of stocks crash
- in 1994-2019 inflation > 5% only in mid 2008, right before the GFC
- 2021-2023 inflation 5-9% (post Covid), no crash -> wrong on 460 test days
- macro levels = economic era, tree memorises one era

### Fix: macro as 1-year changes instead of levels
- CPI 12m change, unemployment 12m change, GDP growth 4q change
- decided after seeing the test result -> follow-up check, not the original plan
- regression R2: M1/M2 0.04, M3/M4 0.16 (was -6.84)
- M1 classification: hit 0.69, false alarm 0.39, skill 0.30, p 0.15, warned 5/6
- M3/M4 unchanged (only use EVT)
- 10y yield still a level, M1 splits on yield > 4.62% (same risk, no failure in test)
