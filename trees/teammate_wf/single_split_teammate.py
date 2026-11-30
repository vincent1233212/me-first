"""The teammate's models (branch walk-forward-test, cd78573) fitted ONCE: train up to 2019, test 2020-2025.

Uses the functions of trees_walkforward_test.py unchanged. fit_once() is the body of its
walk_forward() for a single window (purge 20 days, 80/20 fit/calibration split, nested CV
pruning, isotonic calibration, cost-optimal threshold on the calibration part);
vix_once() is the body of walk_forward_vix(). READOUT on data seen before.

Run from trees/: python teammate_wf/single_split_teammate.py
Writes teammate_wf/results_single/single_split_predictions.csv (main() of the copied script
clears ./results, so this goes to a separate folder).
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trees_walkforward_test as tm  # noqa: E402  (chdirs to this folder at import, as in the original)

SPLIT = pd.Timestamp("2020-01-01")
MODELS = ["PCA_only", "EVT_only", "PCA_EVT", "VIX_PCA", "VIX_EVT", "VIX_PCA_EVT"]


def fit_once(df, cols):
    train = df[df["date"] < SPLIT].iloc[:-tm.H].dropna(subset=cols + ["Y"])
    test = df[df["date"] >= SPLIT].dropna(subset=cols + ["Y"])
    cut = int(len(train) * 0.8)
    fit, calib = train.iloc[:cut], train.iloc[cut:]
    c_miss = float(np.clip((1 - fit["Y"].mean()) / max(1e-6, fit["Y"].mean()), 1.0, 20.0))
    X_fit, y_fit = fit[cols].to_numpy(float), fit["Y"].to_numpy()
    alpha = tm.choose_alpha(X_fit, y_fit, c_miss)
    tree = tm.make_tree(X_fit, y_fit, c_miss, alpha)
    p_cal = tree.predict_proba(calib[cols].to_numpy(float))[:, 1]
    calib_y = calib["Y"].to_numpy()
    calibrator = tm.fit_calibrator(p_cal, calib_y)
    p_cal_cal = calibrator.predict(p_cal) if calibrator is not None else p_cal
    thr = tm.choose_threshold(p_cal_cal, calib_y, c_miss)
    p_test = tree.predict_proba(test[cols].to_numpy(float))[:, 1]
    p_test = calibrator.predict(p_test) if calibrator is not None else p_test
    info = {"train": f"{train['date'].min().date()} to {train['date'].max().date()}", "leaves": tree.get_n_leaves(),
            "c_miss": round(c_miss, 3), "threshold": thr}
    return pd.DataFrame({"date": test["date"].to_numpy(), "prob": p_test,
                         "alarm": (p_test >= thr).astype(int)}), info


def vix_once(df):
    train = df[df["date"] < SPLIT].iloc[:-tm.H].dropna(subset=["conv_vix", "Y"])
    test = df[df["date"] >= SPLIT].dropna(subset=["conv_vix", "Y"])
    calib = train.iloc[int(len(train) * 0.8):]
    c_miss = float(np.clip((1 - calib["Y"].mean()) / max(1e-6, calib["Y"].mean()), 1.0, 20.0))
    thr = tm.choose_threshold(calib["conv_vix"].to_numpy(), calib["Y"].to_numpy(), c_miss)
    return pd.DataFrame({"date": test["date"].to_numpy(), "prob": test["conv_vix"].to_numpy(),
                         "alarm": (test["conv_vix"] >= thr).astype(int).to_numpy()}), {"threshold": thr}


def main():
    df = tm.build_features()
    vix = ["conv_vix"]
    pca_cols = [c for c in df.columns if c.startswith("pca_")]
    evt = [c for c in df.columns if c.startswith("evt_")]
    cols = {"PCA_only": pca_cols, "EVT_only": evt, "PCA_EVT": pca_cols + evt, "VIX_PCA": vix + pca_cols,
            "VIX_EVT": vix + evt, "VIX_PCA_EVT": vix + pca_cols + evt}       # as in main() of the copy
    out, infos = None, []
    for name in ["VIX_rule"] + MODELS:
        p, info = vix_once(df) if name == "VIX_rule" else fit_once(df, cols[name])
        infos.append(f"{name}: {info}")
        p = p.rename(columns={"prob": f"{name}_prob", "alarm": f"{name}_alarm"})
        out = p if out is None else out.merge(p, on="date", how="outer")
    os.makedirs("results_single", exist_ok=True)
    out.to_csv("results_single/single_split_predictions.csv", index=False)
    with open("results_single/run_info.txt", "w") as f:
        f.write("\n".join(infos) + "\n")
    print("\n".join(infos))


if __name__ == "__main__":
    main()
