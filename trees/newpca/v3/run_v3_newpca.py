"""v3 walk-forward rerun with the new PCA indicator set (READOUT, not the frozen v3 run).

Identical to walkforward_v3.py (same code, imported) except the PCA block:
  frozen v3: PC1_vol_5, PC1_vol_20, PC1_sum_20, T2_mean_5, SPE_mean_5
  this run:  PC1_sum_20, T2_mean_5, PC1_vol_20, SPE_mean_5, PC1_share_change
The first four come from v3's causal rolling PCA (250-day window, refit every 20 days);
PC1_share_change from the teammate's causal 120-day function (newpca/common.py).
The indicator set was chosen by the teammate on 1994-2019 data, all of which has been seen:
every number here is a readout. The frozen v3 results in results_v3/ stay the primary result.
No forward models are fitted (no forward test).

Run: python newpca/v3/run_v3_newpca.py   (writes newpca/v3/results/ and newpca/v3/figures/)
"""
import os
import subprocess
import sys
from datetime import date

HERE = os.path.dirname(os.path.abspath(__file__))
NEWPCA = os.path.dirname(HERE)
TREES = os.path.dirname(NEWPCA)
sys.path.insert(0, TREES)
sys.path.insert(0, NEWPCA)
import walkforward_v3 as wf  # noqa: E402
from common import NEW_PCA, share_change  # noqa: E402


def configure():
    """Swap the PCA block everywhere walkforward_v3 uses it (module globals are read at call time)."""
    old = list(wf.PCA_COLS)
    wf.PCA_COLS = list(NEW_PCA)
    wf.FEATURES = ["vix", "vix_rel", "rv_rel"] + wf.PCA_COLS + wf.EVT_COLS
    models = {}
    for m, (kind, feats) in wf.MODELS.items():
        if set(feats) & set(old):
            feats = [f for f in feats if f not in old]
            feats = feats[:1] + wf.PCA_COLS + feats[1:] if feats[:1] == ["vix"] else wf.PCA_COLS + feats
        models[m] = (kind, feats)
    wf.MODELS = models
    wf.PCA_MODELS = [m for m, (_, f) in models.items() if set(f) & set(wf.PCA_COLS)]
    base_pca = wf.rolling_pca_features

    def pca_with_share(returns, *a, **k):
        f = base_pca(returns, *a, **k)
        f["PC1_share_change"] = share_change(returns)
        return f

    wf.rolling_pca_features = pca_with_share
    wf.fit_forward = lambda *a, **k: print("  (forward fit skipped: readout run)")


def main():
    configure()
    out, fig = os.path.join(HERE, "results"), os.path.join(HERE, "figures")
    os.makedirs(out, exist_ok=True)
    commit = subprocess.run(["git", "-C", TREES, "rev-parse", "--short", "HEAD"], capture_output=True,
                            text=True).stdout.strip()
    with open(os.path.join(out, "RUN_INFO.txt"), "w") as f:
        f.write(f"date {date.today().isoformat()}\ngit HEAD {commit}\nreadout: v3 code with the new PCA set\n")
        f.write(f"PCA block: {wf.PCA_COLS}\n")
        for m in ["T2", "T3", "TA_PCA", "RF_T3"]:
            f.write(f"{m}: {wf.MODELS[m][1]}\n")
    print("PCA block:", wf.PCA_COLS, flush=True)
    wf.run_study(*wf.load_history(), out, fig, None)


if __name__ == "__main__":
    main()
