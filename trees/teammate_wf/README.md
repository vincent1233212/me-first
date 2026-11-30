# Teammate's walk-forward models (branch `walk-forward-test`, commit cd78573, lokman524)

Copied so that the comparison in `../compare/` can include them. The branch itself is not merged.

| file | content |
|---|---|
| `trees_walkforward_test.py` | `trees/trees.py` from cd78573; the only change is `ROOT` (header comment says so) |
| `single_split_teammate.py` | the same models fitted once: train up to 2019, test 2020-2025 (his own functions; the body of his `walk_forward()` for one window) |
| `results/`, `figures/`, `data/features.csv`, `run_log.txt` | outputs of the copied script |
| `results_single/` | single-split predictions and fit details |

**Run from this folder only.** The copied `main()` deletes every file in `./results` and `./figures`, and the module changes the working directory when imported.
1. `python trees_walkforward_test.py`
2. `python single_split_teammate.py`

**Models:**
- VIX rule
- PCA only, EVT only, PCA + EVT, VIX + PCA, VIX + EVT, VIX + PCA + EVT
- no macro variables; causal rolling PCA (250-day window, refit every 20 days); trees with depth 5 and leaf 40, pruned by CV and isotonic-calibrated; cost-optimal alarm threshold on the last 20% of training

**Reproduction check:**
- the rerun matches the predictions saved on the branch (`trees/results/walkforward_predictions.csv` at cd78573) for 6 of 7 models
- VIX + EVT differs on 47 alarm days in 2021: features differ by about 1e-12 between library versions, which flips one knife-edge tree
- the comparison uses this rerun

All results are readouts on data seen before. The branch's "holdout 2016-2025" is not a clean holdout (see `project/trees/TREES_PLAN_V3.md`, section 1).
