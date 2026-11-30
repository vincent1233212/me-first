"""Tests for walkforward_v3.py (plan TREES_PLAN_V3.md section 11). Synthetic data only.

Run: python test_walkforward_v3.py   (plain asserts; also works under pytest)
"""
import os
import sys
import tempfile

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import walkforward_v3 as wf  # noqa: E402


# --------------------------------------------------------------------------- helpers
def flat_spx(n, level=100.0):
    return pd.Series(np.full(n, level))


def synthetic_market(n=1500, n_stocks=10, seed=1):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2000-01-03", periods=n)
    ret = rng.standard_t(4, size=n) * 0.01
    spx = pd.Series(100 * np.exp(np.cumsum(ret)))
    vix = pd.Series(15 + 5 * np.abs(rng.standard_normal(n)))
    common = rng.standard_normal(n) * 0.01
    stocks = pd.DataFrame(common[:, None] + 0.01 * rng.standard_normal((n, n_stocks)),
                          index=dates, columns=[f"S{i}" for i in range(n_stocks)])
    return dates, spx, vix, stocks


def build(dates, spx, vix, stocks):
    pca = wf.rolling_pca_features(stocks)
    feat = wf.make_features(dates, spx, vix, pca)
    return feat


def synthetic_panel(start="1990-01-01", end="1999-12-31", seed=0, y3_zero_before=None):
    """A panel with random features and labels, every row complete."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    n = len(dates)
    p = pd.DataFrame({"date": dates})
    for c in wf.FEATURES:
        p[c] = rng.standard_normal(n)
    p["vix"] = 15 + 5 * np.abs(rng.standard_normal(n))
    p["Y1"] = (rng.random(n) < 0.2).astype(float)
    p["Y3"] = (rng.random(n) < 0.1).astype(float)
    if y3_zero_before is not None:
        p.loc[p["date"] < pd.Timestamp(y3_zero_before), "Y3"] = 0.0
    p["E"] = (rng.random(n) < 0.02).astype(float)
    p["fresh"] = (rng.random(n) < 0.7).astype(float)
    p["spx"] = 100.0
    return wf.finish_panel(p)


# --------------------------------------------------------------------------- labels
def test_labels_E_uses_var_of_yesterday():
    n = 80
    spx = flat_spx(n)
    spx.iloc[50:] = 100 * np.exp(-0.06)           # loss 0.06 on row 50
    var = np.full(n, 0.05)
    var[50] = 0.07                                 # today's VaR is higher, yesterday's is 0.05
    lab = wf.make_labels(spx, var99=var)
    assert lab["E"].iloc[50] == 1
    var2 = np.full(n, 0.05)
    var2[49] = 0.07                                # yesterday's VaR above the loss -> not extreme
    lab2 = wf.make_labels(spx, var99=var2)
    assert lab2["E"].iloc[50] == 0


def test_labels_Y1_forward_window_and_fresh():
    n = 120
    spx = flat_spx(n)
    spx.iloc[50:] = 100 * np.exp(-0.06)
    lab = wf.make_labels(spx, var99=np.full(n, 0.05))
    E, Y1, fresh = lab["E"], lab["Y1"], lab["fresh"]
    assert E.sum() == 1 and E.iloc[50] == 1
    assert (Y1.iloc[30:50] == 1).all()             # t+1..t+20 contains row 50
    assert Y1.iloc[29] == 0                        # row 50 is t+21
    assert Y1.iloc[50] == 0                        # day t itself does not count
    assert fresh.iloc[50] == 0                     # fresh = 0 when E_t = 1
    assert (fresh.iloc[50:70] == 0).all() and fresh.iloc[70] == 1 and fresh.iloc[49] == 1
    assert Y1.iloc[n - 20:].isna().all()           # forward window incomplete


def test_labels_nan_E_inside_window():
    n = 120
    spx = flat_spx(n)
    var = np.full(n, 0.05)
    var[59] = np.nan                               # -> E[60] is NaN
    lab = wf.make_labels(spx, var99=var)
    assert np.isnan(lab["E"].iloc[60])
    assert lab["Y1"].iloc[40:60].isna().all()      # windows t+1..t+20 that contain row 60
    assert lab["Y1"].iloc[39] == 0 and lab["Y1"].iloc[60] == 0
    assert lab["fresh"].iloc[60:80].isna().all()


def test_labels_Y3_minus_10pct_t20_counts_t21_not():
    n = 120
    spx = flat_spx(n)
    spx.iloc[70:] = 90.0                           # exactly -10% from row 70 on
    lab = wf.make_labels(spx, var99=np.full(n, 1.0))
    Y3 = lab["Y3"]
    assert Y3.iloc[50] == 1                        # row 70 is t+20
    assert Y3.iloc[49] == 0                        # row 70 is t+21
    assert (Y3.iloc[50:70] == 1).all() and Y3.iloc[70] == 0
    assert Y3.iloc[n - 20:].isna().all()
    spx2 = spx.copy()
    spx2.iloc[55] = np.nan                         # a missing forward price -> NaN
    Y3b = wf.make_labels(spx2, var99=np.full(n, 1.0))["Y3"]
    assert Y3b.iloc[35:55].isna().all()


# --------------------------------------------------------------------------- features
def test_features_causal():
    dates, spx, vix, stocks = synthetic_market()
    f1 = build(dates, spx, vix, stocks)
    t = 1300
    spx2, vix2, stocks2 = spx.copy(), vix.copy(), stocks.copy()
    rng = np.random.default_rng(9)
    spx2.iloc[t + 1:] = spx2.iloc[t + 1:] * np.exp(rng.standard_normal(len(spx) - t - 1) * 0.05)
    vix2.iloc[t + 1:] = 80.0
    stocks2.iloc[t + 1:] = rng.standard_normal(stocks2.iloc[t + 1:].shape) * 0.1
    f2 = build(dates, spx2, vix2, stocks2)
    a = f1[wf.FEATURES].iloc[:t + 1].to_numpy()
    b = f2[wf.FEATURES].iloc[:t + 1].to_numpy()
    assert np.allclose(a, b, equal_nan=True)
    assert np.isfinite(a[-1]).all()                # every feature exists at row t
    assert not np.allclose(f1[wf.FEATURES].iloc[t + 21:].to_numpy(),
                           f2[wf.FEATURES].iloc[t + 21:].to_numpy(), equal_nan=True)


# --------------------------------------------------------------------------- training rows
def test_purge():
    dates = pd.bdate_range("2000-01-03", "2003-12-31")
    ok = np.ones(len(dates), bool)
    ok[np.flatnonzero(dates < pd.Timestamp("2002-01-01"))[-5:]] = False   # NaN rows at the end
    tr, te = wf.training_rows(dates, 2002, ok)
    assert te[0] - tr[-1] >= 21
    cand = np.flatnonzero(dates < pd.Timestamp("2002-01-01"))
    assert tr[-1] == cand[-21]                     # purge before the NaN filter
    assert (pd.DatetimeIndex(dates[te]).year == 2002).all()


# --------------------------------------------------------------------------- cutoff and q
def test_choose_cutoff():
    assert wf.choose_cutoff(np.full(50, 0.3)) == np.inf
    assert not (np.full(5, 0.3) >= wf.choose_cutoff(np.full(50, 0.3))).any()
    s = np.r_[np.full(65, 0.2), np.full(35, 0.8)]  # top leaf 35%
    c = wf.choose_cutoff(s)
    assert c == 0.8 and np.mean(s >= c) == 0.35
    s = np.r_[np.full(97, 0.1), np.full(3, 0.9)]   # min(D) would give 100%
    assert wf.choose_cutoff(s) == 0.9
    s = np.r_[np.full(75, 1.0), np.full(10, 2.0), np.full(15, 3.0)]   # shares 25% and 15%
    assert wf.choose_cutoff(s) == 3.0              # tie -> larger d
    s = np.arange(100, dtype=float)
    assert wf.choose_cutoff(s) == 80.0             # share exactly 0.20


def test_cutoff_uses_training_rows_only():
    p = synthetic_panel()
    pred, ay = wf.run_walkforward(p, years=[1996], models=["B2_vix"], labels=["L1"])
    dates = pd.DatetimeIndex(p["date"])
    tr, te = wf.training_rows(dates, 1996, p["ok"].to_numpy())
    want = wf.choose_cutoff(p["vix"].to_numpy()[tr])
    assert ay["cutoff"].iloc[0] == want
    q = wf.to_percentile(p["vix"].to_numpy()[tr], p["vix"].to_numpy()[te])
    assert np.allclose(pred["q"].to_numpy(), q)


def test_to_percentile():
    assert np.allclose(wf.to_percentile(np.full(4, 5.0), np.array([5.0])), 0.5)
    assert wf.to_percentile(np.array([1.0, 2.0, 3.0]), np.array([9.0]))[0] == 1.0
    assert wf.to_percentile(np.array([1.0, 2.0, 3.0]), np.array([0.0]))[0] == 0.0
    assert wf.to_percentile(np.array([1.0, 2.0, 2.0, 3.0]), np.array([2.0]))[0] == 0.5


def test_skill():
    y = np.array([1, 1, 0, 0, 0])
    a = np.array([1, 0, 1, 0, 0])
    r = wf.skill(y, a)
    assert np.isclose(r["hit"], 0.5) and np.isclose(r["false_alarm"], 1 / 3)
    assert np.isclose(r["skill"], 0.5 - 1 / 3) and np.isclose(r["precision"], 0.5)
    assert np.isnan(wf.skill(np.zeros(3), np.ones(3))["hit"])


# --------------------------------------------------------------------------- insufficient positives
def test_insufficient_pos():
    p = synthetic_panel(y3_zero_before="1995-06-01")
    pred, ay = wf.run_walkforward(p, years=[1995, 1996, 1997], models=["B0_always", "B2_vix", "T0", "T3"])
    # 1995: training up to 1994 has no L3 positive (one class)
    ins = ay[(ay["label"] == "L3") & (ay["year"] == 1995)]
    assert ins["insufficient_pos"].all() and len(ins) == 4
    assert ins["cutoff"].isna().all() and (ins["n_train_pos"] == 0).all()
    assert len(pred[(pred["label"] == "L3") & (pred["year"] == 1995)]) == 0
    assert len(pred[(pred["label"] == "L1") & (pred["year"] == 1995)]) > 0
    # 1996: two classes but fewer than 20 positives
    y96 = ay[(ay["label"] == "L3") & (ay["year"] == 1996)]
    assert y96["insufficient_pos"].all() and y96["n_train_pos"].between(1, 19).all()
    assert len(pred[(pred["label"] == "L3") & (pred["year"] == 1996)]) == 0
    # 1997: enough positives
    assert not ay[(ay["label"] == "L3") & (ay["year"] == 1997)]["insufficient_pos"].any()
    assert len(pred[(pred["label"] == "L3") & (pred["year"] == 1997)]) > 0
    # same rows for every model within a label-year
    g = pred.groupby(["label", "year", "model"]).size().unstack("model")
    assert (g.nunique(axis=1) == 1).all()


def test_tree_score_is_class1_proba():
    p = synthetic_panel()
    pred, ay = wf.run_walkforward(p, years=[1996], models=["T0"], labels=["L1"])
    assert pred["score"].between(0, 1).all()
    assert np.isfinite(ay["n_leaves"]).all()


# --------------------------------------------------------------------------- bootstrap
def test_block_indices():
    n, b = 1000, 250
    d = wf.block_indices(n, n_draws=50, block=b, seed=0)
    assert d.shape == (50, n)
    for idx in d:
        starts = idx[::b]
        assert (starts <= n - b).all() and (starts >= 0).all()
        for k, s in enumerate(starts):
            seg = idx[k * b:(k + 1) * b]
            assert (seg == s + np.arange(len(seg))).all()   # no wrap
    assert np.array_equal(d, wf.block_indices(n, n_draws=50, block=b, seed=0))


def test_paired_bootstrap():
    rng = np.random.default_rng(3)
    n = 1000
    y = (rng.random(n) < 0.3).astype(float)
    a = rng.random(n) + y * 0.3
    draws = wf.block_indices(n, n_draws=200)
    keep = np.ones(n, bool)
    r = wf.paired_bootstrap(draws, y, a, a.copy(), keep)
    assert r["n_valid"] == 200 and np.all(r["diffs"] == 0)
    # positives only in rows 0-9: draws without them are dropped
    y2 = np.zeros(n)
    y2[:10] = 1
    r2 = wf.paired_bootstrap(draws, y2, a, rng.random(n), keep)
    expect = sum(bool((y2[idx] == 1).any()) for idx in draws)
    assert r2["n_valid"] == expect < 200
    # fresh subsetting happens after resampling
    fresh = rng.random(n) < 0.6
    b = rng.random(n)
    r3 = wf.paired_bootstrap(draws, y, a, b, fresh)
    idx = draws[0]
    idx = idx[fresh[idx]]
    want = roc_auc_score(y[idx], a[idx]) - roc_auc_score(y[idx], b[idx])
    assert np.isclose(r3["diffs"][0], want)


def test_auc_fast_matches_sklearn():
    rng = np.random.default_rng(5)
    y = (rng.random(500) < 0.2).astype(float)
    s = np.round(rng.random(500), 1)              # heavy ties
    assert np.isclose(wf.auc_fast(y, s), roc_auc_score(y, s))


def test_holm():
    out = wf.holm([0.01, 0.04, 0.03, 0.2])
    assert np.allclose(out, [0.04, 0.09, 0.09, 0.2])


# --------------------------------------------------------------------------- episodes
def test_episodes_merge_rule():
    assert len(wf.episodes(np.array([10, 30]))) == 1
    assert len(wf.episodes(np.array([10, 31]))) == 2
    ep = wf.episodes(np.array([5, 10, 31, 40]))
    assert ep == [(5, 10, 2), (31, 40, 2)]


def test_random_shift_within_year():
    years = np.r_[np.full(100, 2000), np.full(80, 2001), np.full(120, 2002)]
    a = np.zeros(300)
    a[100:110] = 1                                 # alarms only in 2001
    rng = np.random.default_rng(0)
    for _ in range(50):
        s = wf.shift_alarms(a, years, rng)
        assert s[years != 2001].sum() == 0 and s[years == 2001].sum() == 10


def test_warned():
    alarm_cal = np.full(100, np.nan)
    alarm_cal[10:100] = 0
    alarm_cal[45] = 1
    w = wf.warned_flags([(50, 55, 2), (40, 40, 1), (90, 95, 1), (25, 26, 2)], alarm_cal)
    assert w == [True, False, False, None]        # 25: rows 5..24 include non-test rows


# --------------------------------------------------------------------------- forward fit
def test_fit_forward_roundtrip():
    p = synthetic_panel(start="2023-01-02", end="2025-10-30", seed=4)
    models = ["B0_always", "B1_persist", "B2_vix", "T3", "RF_T0"]
    with tempfile.TemporaryDirectory() as d:
        wf.fit_forward(p, d, models=models, lock=False)
        dates = pd.DatetimeIndex(p["date"])
        tr, _ = wf.training_rows(dates, pd.Timestamp(wf.FORWARD_START), p["ok"].to_numpy())
        assert len(dates) - 1 - tr[-1] >= 20        # last 20 calendar rows purged
        for lab in ["L1", "L3"]:
            for m in models:
                obj = wf.load_forward(d, lab, m)
                s = wf.score_model(m, obj["model"], p.iloc[tr])
                assert np.array_equal(s, obj["train_scores"])
                if m not in ("B0_always", "B1_persist"):
                    assert obj["cutoff"] == wf.choose_cutoff(obj["train_scores"])
        wf.check_md5(d)                            # files unchanged -> no error
        with open(os.path.join(d, "L1_T3.joblib"), "ab") as fh:
            fh.write(b"x")
        try:
            wf.check_md5(d)
            raise AssertionError("md5 mismatch not detected")
        except SystemExit:
            pass


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"{len(tests)} tests passed")
