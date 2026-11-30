# Crash-warning trees v3: plain-language explanation

What v3 is, what was done, and what the results mean. Details: plan `project/trees/TREES_PLAN_V3.md` (frozen 2026-11-30), code `walkforward_v3.py`, outputs `results_v3/`, findings draft `findings_v3_draft.md`.

## The question
- Can a decision tree warn of a stock-market crash better than just watching VIX (the "fear index")?
- More precisely: do the EVT features (tail risk) or PCA features (how 50 stocks move together) add anything on top of VIX?

## The frozen plan, intuitively
The plan was written and frozen before anything was run, so the results could not steer the choices.

**Why redo the study (plan section 1).** Our earlier study and the teammate's had three main flaws:
- they mostly rewarded "a crash is already happening, so more bad days will follow"; that is persistence, not warning
- features were raw levels (CPI, SPE), so trees memorised eras ("inflation above 5% = 2008")
- the alarm-threshold step was so fragile that one line of code moved results by about 0.1

**The question, asked twice (section 2).**
- fresh days (P1): days with no extreme day in the last 20. This is the real warning question
- all days (P2): includes "already in turmoil". A gain here alone means detection, not warning

**What counts as danger (section 3).**
- extreme day: the S&P loses more than yesterday's 99% EVT VaR
- label L1: an extreme day in the next 20 trading days
- label L3 (robustness check): the S&P falls 10% or more within 20 days

**Features and models (sections 4-5).**
- features: VIX, EVT features, PCA features; macro variables dropped (they let trees memorise eras)
- baselines: always alarm; persistence (alarm if an extreme day happened in the last 20 days); raw VIX
- trees: T0 = VIX only, T1 = VIX + EVT, T2 = VIX + PCA, T3 = VIX + both; plus control trees and random forests

**Training (sections 6-7).**
- each year is predicted using only earlier years, with a 20-day gap so labels cannot leak
- tree settings are fixed (depth 3, at least 250 days per leaf), so a leaf cannot memorise one crash
- alarm rule: switch on for about the top 20% most dangerous-looking days, judged on training data

**Scoring (section 8).**
- main score is AUC: pick one dangerous day and one calm day at random; AUC is the chance the model rates the dangerous day higher (0.5 = coin flip, 1.0 = perfect)
- AUC replaced skill as the main score because it does not depend on the fragile alarm threshold

**Statistics (section 9).**
- only 6 tests are pre-registered: T1, T2, T3 minus T0, each on P1 and P2
- they are corrected for testing 6 things at once (Holm)
- uncertainty comes from resampling history 2,000 times in one-year chunks (block bootstrap)
- MDE (minimum detectable effect) = how big a gain the test could reliably detect
- the wording for every possible result was fixed in advance

**Forward test and run once (sections 10-11).**
- freeze the final models and test them on future data
- run the historical study exactly once

## What was done in the session (2026-11-30)
1. **Built the code exactly to the plan.**
   - tests came first: small fake datasets with known answers, checking for example that changing tomorrow's data never changes today's features (no look-ahead)
   - then `walkforward_v3.py`; all 20 tests pass
2. **Dress rehearsal on fake data.** A made-up market from 1989 to 2028 went through the whole pipeline (including the forward step), so a crash could not waste the one real run.
3. **Committed, then ran once for real.**
   - the program writes a stamp (`results_v3/RUN_STAMP.txt`) first and refuses to run again
   - so the study cannot be rerun with tweaks until the answer looks nicer
4. **How the test works.**
   - walk forward year by year: for each year 1998-2025, train only on earlier years, then predict that year; this imitates real-time use
   - score each model's ranking on fresh days and on all days
   - use the bootstrap to see how much of each gap could be luck

## What the results mean
All of 1998-2025 had been seen before the plan was written, so these numbers are **readouts (exploratory), not a clean test**.

### Classification at the alarm rule (L1, 1998-2025)
| model | AUC fresh (P1) | AUC all (P2) | hit | false alarm | skill | precision | alarm rate |
|---|---|---|---|---|---|---|---|
| B1 persistence | - | 0.66 | 0.43 | 0.11 | 0.31 | 0.42 | 16% |
| B2 raw VIX | 0.64 | 0.70 | 0.41 | 0.17 | 0.24 | 0.31 | 21% |
| T0 VIX tree | 0.53 | 0.62 | 0.30 | 0.17 | 0.13 | 0.25 | 19% |
| T1 + EVT | 0.69 | 0.73 | 0.26 | 0.05 | 0.20 | 0.48 | 8% |
| T2 + PCA | 0.58 | 0.67 | 0.31 | 0.09 | 0.22 | 0.39 | 13% |
| T3 + both | 0.65 | 0.69 | 0.29 | 0.06 | 0.23 | 0.47 | 10% |

How to read the columns:
- hit: on dangerous days, how often the alarm was on
- false alarm: on calm days, how often the alarm was on
- skill = hit - false alarm (0 = no better than random)
- precision: when the alarm was on, how often danger really followed

### The pre-registered tests (AUC differences vs the VIX tree)
| contrast | fresh days (P1) | all days (P2) |
|---|---|---|
| T1 (EVT) - T0 | +0.155, p Holm 0.036, **passed** | +0.104, p Holm 0.10 |
| T2 (PCA) - T0 | +0.047, p Holm 0.34, no effect | +0.043, p Holm 0.34, no effect |
| T3 (both) - T0 | +0.120, p Holm 0.10 | +0.062, p Holm 0.32, no effect |

### In plain words
- **Raw VIX** is a decent warning: skill 0.24, and it keeps 0.15 skill on fresh days.
- **Persistence** has the best skill on all days (0.31) but zero on fresh days. Much of the apparent "prediction" is turmoil simply continuing.
- **EVT** makes the tree cautious: fewer alarms (8%), very few false alarms (5%), higher precision (48%), but it misses more danger.
  - its ranking beats the VIX tree significantly (+0.155, p 0.036); this is the one test that passed
  - it does not significantly beat raw VIX (+0.047, p 0.27)
  - part of the gain is the VIX tree's own weakness: it scores 0.11 below raw VIX
  - most of the gain separates calm years from turbulent years, not timing within a year
  - it amounts to "recent big losses plus the current risk level"
- **PCA** adds nothing (the whole confidence interval lies below the MDE).
- **Real -10% crashes (L3):** every added block makes the tree worse than the VIX tree.
- **Episode warnings:** no model warns crash episodes better than its own alarms shifted at random within each year.
- **Best score overall:** VIX divided by the EVT VaR (B3): AUC 0.74 on fresh days and 0.80 on all days. The idea came after seeing the data, so it is only a hint for future work.

### Where the p-values are
- every p-value in v3 is for AUC differences: `results_v3/family_tests.csv`
- skill has no p-values by design: one threshold line moves skill by about 0.1, more than the gaps between models
- so the old skill p-values (such as "p 0.02 for EVT") should not be relied on

## Comparison with the earlier studies
- `compare/README.md` puts T1, T3, raw VIX and persistence next to the old best models (M3 EVT, M4 chg, M5 PCA-only) on one scorecard
- two tests: the walk-forward 1998-2025, and a single split (train to 2019, test 2020-2025)
- result: over 28 years no tree beats raw VIX significantly; the single 2020-2025 test picks a different winner (old M3) than the walk-forward (v3 T1)

## Forward test: not run
- the project ends before any forward data exists, so there is no clean test; every result above is exploratory
- the final models are frozen in `forward_v3/`: trained on data up to 2025-10-02, with md5 fingerprints in `MD5SUMS.txt`
- how it would be scored after 2027:
  - download Yahoo Finance prices (^GSPC, ^VIX and the 50 stocks in `data/stock_list_v2.csv`), one CSV per ticker, into `data/forward_raw_<date>/`
  - run `python walkforward_v3.py forward data/forward_raw_<date>/`
  - the program checks the fingerprints, appends the new returns to the old data, scores the frozen models without retraining, and writes a verdict
- what would confirm the EVT result: T1 beats both T0 and raw VIX on fresh-day AUC from 2025-10-31 to 2027-12-31

## Caveats
- survivorship: the 50 stocks are current S&P 500 members
- few independent events: 35 crash episodes in 7 clusters over 1998-2025
- source prices are forward-filled for up to 5 days
