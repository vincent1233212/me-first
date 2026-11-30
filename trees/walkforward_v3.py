"""Crash-warning trees v3: walk-forward study and forward test.

Implements project/trees/TREES_PLAN_V3.md (frozen 2026-11-30), sections 3-11.
Every date up to 2025-10-30 has been seen before, so every historical number is a
readout; the forward period (2025-10-31 to 2027-12-31) is the only clean test.

Run (once; aborts if results_v3/RUN_STAMP.txt exists):
    python walkforward_v3.py
Forward scoring (on or after 2028-02-15):
    python walkforward_v3.py forward <raw_dir>
  <raw_dir> = me-first/data/forward_raw_<YYYY-MM-DD>/ holding one Yahoo Finance CSV per
  ticker, named <ticker>.csv (^GSPC.csv, ^VIX.csv and the 50 symbols of
  data/stock_list_v2.csv), saved unchanged from
      yf.download(t, start="2025-01-01", auto_adjust=False, multi_level_index=False).to_csv(path)
  Columns used: Date and Adj Close (Close if Adj Close is absent).

No side effects at import: all file I/O happens inside main() and forward().
"""
import hashlib
import math
import os
import subprocess
import sys
import warnings
from datetime import date

import joblib
import numpy as np
import pandas as pd
from scipy.stats import genpareto, rankdata
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                                   # me-first/
PLAN_PATH = "/Users/jermac/CUHK/Year 4 Sem 1/RMSC4002/project/trees/TREES_PLAN_V3.md"
OUT = os.path.join(HERE, "results_v3")
FIG = os.path.join(HERE, "figures_v3")
FWD = os.path.join(HERE, "forward_v3")

H = 20
FIRST_TEST_YEAR = 1998
LAST_TEST_YEAR = 2025
PCA_START = "1994-07-08"
DATA_END = "2025-10-30"
FORWARD_START = "2025-10-31"
FORWARD_END = "2027-12-31"
ALARM_SHARE = 0.20
MIN_POS = 20
N_BOOT = 2000
BLOCK = 250
MIN_VALID = 1000
MDE_Z = 3.2
N_RANDOM = 1000
L3_CUT = -0.10

PCA_COLS = ["PC1_vol_5", "PC1_vol_20", "PC1_sum_20", "T2_mean_5", "SPE_mean_5"]
EVT_COLS = ["evt_ratio20", "evt_exceed20", "evt_var99", "evt_xi", "evt_p3"]
FEATURES = ["vix", "vix_rel", "rv_rel"] + PCA_COLS + EVT_COLS
LABELS = {"L1": "Y1", "L3": "Y3"}

MODELS = {
    "B0_always": ("const", []),
    "B1_persist": ("persist", ["fresh"]),
    "B2_vix": ("rule", ["vix"]),
    "B3_vixrel": ("rule", ["vix_rel"]),
    "B4_rvrel": ("rule", ["rv_rel"]),
    "T0": ("tree", ["vix"]),
    "T1": ("tree", ["vix"] + EVT_COLS),
    "T2": ("tree", ["vix"] + PCA_COLS),
    "T3": ("tree", ["vix"] + PCA_COLS + EVT_COLS),
    "C1": ("tree", ["vix", "rv_rel"]),
    "C2": ("tree", ["vix", "evt_exceed20", "evt_var99"]),
    "TA_PCA": ("tree", PCA_COLS),
    "TA_EVT": ("tree", EVT_COLS),
    "RF_T0": ("rf", ["vix"]),
    "RF_T3": ("rf", ["vix"] + PCA_COLS + EVT_COLS),
}
PCA_MODELS = [m for m, (_, f) in MODELS.items() if set(f) & set(PCA_COLS)]
STRAT_MODELS = ["T0", "T1", "T2", "T3", "B2_vix"]
FAMILY = [("T1", "T0"), ("T2", "T0"), ("T3", "T0")]
BLOCK_NAME = {"T1": "EVT", "T2": "PCA", "T3": "PCA and EVT"}
READOUT_PAIRS = [("T2", "C1"), ("T1", "C2"), ("TA_PCA", "T0"), ("TA_EVT", "T0"),
                 ("RF_T3", "RF_T0"), ("RF_T0", "T0")]
ERAS = {"era_1998_2004": (1998, 2004), "era_2005_2011": (2005, 2011),
        "era_2012_2018": (2012, 2018), "era_2019_2025": (2019, 2025)}
PERIODS = ["full"] + list(ERAS) + ["lo_gfc", "lo_2020"]


# =========================================================================== copied verbatim
# rolling_gpd, extreme_days: walkforward.py:54-83; holm: walkforward.py:292-301;
# rolling_pca_features: git show cd78573:trees/trees.py, lines 72-109.
def rolling_gpd(losses, window=1000, refit=20, q=0.95):
    x = np.asarray(losses, dtype=float)
    n = len(x)
    out = np.full((n, 3), np.nan)
    for t in range(window - 1, n, refit):
        z = x[t - window + 1:t + 1]
        z = z[~np.isnan(z)]
        if len(z) < 0.8 * window:
            continue
        u = np.quantile(z, q)
        n_u = np.sum(z > u)
        xi, _, beta = genpareto.fit(z[z > u] - u, floc=0)
        var99 = u + beta / xi * ((0.01 * len(z) / n_u) ** (-xi) - 1)
        base = 1 + xi * (0.03 - u) / beta
        if u >= 0.03:
            p3 = np.mean(z > 0.03)
        elif base <= 0:
            p3 = 0.0
        else:
            p3 = n_u / len(z) * base ** (-1 / xi)
        out[t:t + refit] = [xi, var99, p3]
    return pd.DataFrame(out, columns=["xi", "var99", "p3"])


def extreme_days(losses, var99):
    loss = pd.Series(losses, dtype=float)
    var_yesterday = pd.Series(var99, dtype=float).shift(1)
    result = (loss > var_yesterday).astype(float)
    result[loss.isna() | var_yesterday.isna()] = np.nan
    return result.to_numpy()


def holm(p):
    p = np.asarray(p, dtype=float)
    out = np.full(len(p), np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    order = ok[np.argsort(p[ok])]
    m, running = len(order), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        out[i] = running
    return out


def rolling_pca_features(returns, window=250, refit=20, n_components=7):
    # fit scaler/PCA on the trailing window only, then apply the loadings to the
    # next `refit` days. The features never use future data.
    X = returns.to_numpy(float)
    n = len(X)
    pc1 = np.full(n, np.nan)
    t2 = np.full(n, np.nan)
    spe = np.full(n, np.nan)

    for t in range(window, n, refit):
        z = X[t - window:t]
        if np.isnan(z).any():
            continue
        scaler = StandardScaler().fit(z)
        pca = PCA(n_components=n_components).fit(scaler.transform(z))
        # keep PC1 pointing in the market direction so PC1_sum_20 stays comparable
        if pca.components_[0].sum() < 0:
            pca.components_[0] *= -1.0

        block = X[t:t + refit]
        if np.isnan(block).any():
            block = np.nan_to_num(block, nan=0.0)
        zb = scaler.transform(block)
        scores = pca.transform(zb)

        pc1[t:t + refit] = scores[:, 0]
        t2[t:t + refit] = np.sum(scores ** 2 / pca.explained_variance_[:n_components], axis=1)
        rec = pca.inverse_transform(scores)
        spe[t:t + refit] = np.sum((zb - rec) ** 2, axis=1)

    f = pd.DataFrame(index=returns.index)
    s1 = pd.Series(pc1, index=returns.index)
    f["PC1_vol_5"] = s1.rolling(5).std()
    f["PC1_vol_20"] = s1.rolling(20).std()
    f["PC1_sum_20"] = s1.rolling(20).sum()
    f["T2_mean_5"] = pd.Series(t2, index=returns.index).rolling(5).mean()
    f["SPE_mean_5"] = pd.Series(spe, index=returns.index).rolling(5).mean()
    return f


# =========================================================================== labels, features
def make_labels(spx, var99=None):
    """E, Y1, Y3, fresh on the full calendar (section 3). spx = S&P adjusted close."""
    spx = pd.Series(np.asarray(spx, dtype=float))
    loss = -np.log(spx).diff()
    if var99 is None:
        var99 = rolling_gpd(loss)["var99"]
    E = pd.Series(extreme_days(loss, np.asarray(var99, dtype=float)))
    Y1 = E.rolling(H).max().shift(-H)                 # any E in t+1..t+20, NaN if any NaN
    fresh = 1.0 - E.rolling(H).max()                  # no E in t-19..t, NaN if any NaN
    fwd_min = spx.rolling(H).min().shift(-H)          # min S over t+1..t+20, NaN unless all 20 exist
    Y3 = ((fwd_min / spx - 1) <= L3_CUT + 1e-12).astype(float)   # 1e-12: float guard at exactly -10%
    Y3[fwd_min.isna() | spx.isna()] = np.nan
    return pd.DataFrame({"E": E.to_numpy(), "Y1": Y1.to_numpy(), "Y3": Y3.to_numpy(),
                         "fresh": fresh.to_numpy()})


def make_features(dates, spx, vix, pca):
    """Section 4 features. pca = rolling_pca_features output indexed by date."""
    spx = pd.Series(np.asarray(spx, dtype=float))
    vix = pd.Series(np.asarray(vix, dtype=float))
    ret = np.log(spx).diff()
    loss = -ret
    gpd = rolling_gpd(loss)
    E = pd.Series(extreme_days(loss, gpd["var99"]))
    f = pd.DataFrame({"date": pd.DatetimeIndex(dates)})
    f["vix"] = vix.to_numpy()
    f["vix_rel"] = (vix / 100 / np.sqrt(252) * 2.326 / gpd["var99"]).to_numpy()
    f["rv_rel"] = (ret.rolling(20).std(ddof=1) / ret.rolling(250).std(ddof=1)).to_numpy()
    pj = pca[PCA_COLS].reindex(f["date"])
    for c in PCA_COLS:
        f[c] = pj[c].to_numpy()
    f["evt_ratio20"] = (loss.rolling(20).max() / gpd["var99"]).to_numpy()
    f["evt_exceed20"] = E.rolling(20).sum().to_numpy()
    f["evt_var99"] = gpd["var99"].to_numpy()
    f["evt_xi"] = gpd["xi"].to_numpy()
    f["evt_p3"] = gpd["p3"].to_numpy()
    return f


def finish_panel(p, required=None):
    """Add year, calendar row and the shared non-NaN filter `ok` (section 6 step 2)."""
    p = p.reset_index(drop=True).copy()
    p["date"] = pd.to_datetime(p["date"])
    p["year"] = p["date"].dt.year
    p["row"] = np.arange(len(p))
    req = (FEATURES if required is None else required) + ["Y1", "Y3", "fresh"]
    p["ok"] = p[req].notna().all(axis=1)
    return p


def build_panel(dates, spx, vix, pca, required=None):
    feat = make_features(dates, spx, vix, pca)
    lab = make_labels(spx, var99=feat["evt_var99"].to_numpy())
    p = pd.concat([feat, lab], axis=1)
    p["spx"] = np.asarray(spx, dtype=float)
    return finish_panel(p, required)


def load_history(root=ROOT):
    r = pd.read_csv(os.path.join(root, "data/log_returns_v2.csv"), parse_dates=["date"])
    prices = pd.read_csv(os.path.join(root, "data/prices_adj_close_v2.csv"), parse_dates=["date"])
    prices = prices[prices["date"].isin(r["date"])].reset_index(drop=True)
    assert prices["date"].equals(r["date"]), "price and return calendars differ"
    stocks = [c for c in r.columns if c not in ("date", "^GSPC", "^VIX")]
    return r, prices, stocks


# =========================================================================== training, scoring
def training_rows(dates, start, ok, purge=H):
    """Section 6 steps 1-2. start = test year (int) or a Timestamp boundary.
    Train = calendar rows dated before start, minus the last `purge` rows, then filtered by ok.
    Test = rows in that year (int start) that pass ok; empty for a Timestamp start."""
    dates = pd.DatetimeIndex(dates)
    ok = np.asarray(ok, dtype=bool)
    bound = pd.Timestamp(f"{start}-01-01") if isinstance(start, (int, np.integer)) else pd.Timestamp(start)
    cand = np.flatnonzero(dates < bound)
    cand = cand[:len(cand) - purge] if purge else cand
    train = cand[ok[cand]]
    if isinstance(start, (int, np.integer)):
        test = np.flatnonzero((dates.year == start) & ok)
    else:
        test = np.array([], dtype=int)
    return train, test


def make_estimator(kind):
    if kind == "tree":
        return DecisionTreeClassifier(max_depth=3, min_samples_leaf=250, class_weight="balanced",
                                      random_state=0)
    return RandomForestClassifier(n_estimators=500, min_samples_leaf=250, max_features="sqrt",
                                  class_weight="balanced", random_state=0, n_jobs=1)


def score_model(model_id, clf, df):
    kind, feats = MODELS[model_id]
    if kind == "const":
        return np.zeros(len(df))
    if kind == "persist":
        return 1.0 - df["fresh"].to_numpy(float)
    if kind == "rule":
        return df[feats[0]].to_numpy(float)
    proba = clf.predict_proba(df[feats].to_numpy(float))
    return proba[:, list(clf.classes_).index(1)]


def fit_score(model_id, train_df, test_df, ycol=None):
    """Fit (trees/forests only) on train_df, score train and test rows."""
    kind, feats = MODELS[model_id]
    clf = None
    if kind in ("tree", "rf"):
        clf = make_estimator(kind).fit(train_df[feats].to_numpy(float), train_df[ycol].to_numpy(int))
    return {"model": clf, "features": feats,
            "s_train": score_model(model_id, clf, train_df),
            "s_test": score_model(model_id, clf, test_df) if test_df is not None else None}


def choose_cutoff(s_train):
    """Section 7: the d in D minus min(D) whose share mean(s_train >= d) is closest to 0.20,
    tie -> larger d. Returns inf (= never alarm) when D has one value."""
    s = np.sort(np.asarray(s_train, dtype=float))
    D = np.unique(s)
    if len(D) <= 1:
        return np.inf
    cand = D[1:]
    n = len(s)
    cnt = n - np.searchsorted(s, cand, side="left")          # rows with s >= d
    dist = np.abs(5 * cnt - n)                 # = 5n |cnt/n - 0.20|, exact in integers (ALARM_SHARE)
    best = np.flatnonzero(dist == dist.min())
    return float(cand[best.max()])


def alarms_for(model_id, s, cutoff):
    kind = MODELS[model_id][0]
    if kind == "const":
        return np.ones(len(s), dtype=int)
    if kind == "persist":
        return np.asarray(s).astype(int)                # alarm = s_t (0 or 1)
    return (np.asarray(s) >= cutoff).astype(int)


def to_percentile(s_train, s):
    t = np.sort(np.asarray(s_train, dtype=float))
    s = np.asarray(s, dtype=float)
    lo = np.searchsorted(t, s, side="left")
    hi = np.searchsorted(t, s, side="right")
    return (lo + 0.5 * (hi - lo)) / len(t)


def skill(y, alarm):
    y = np.asarray(y, dtype=float)
    a = np.asarray(alarm, dtype=float)
    pos, neg = y == 1, y == 0
    hit = a[pos].mean() if pos.any() else np.nan
    fa = a[neg].mean() if neg.any() else np.nan
    prec = y[a == 1].mean() if (a == 1).any() else np.nan
    return {"hit": hit, "false_alarm": fa, "skill": hit - fa, "precision": prec,
            "alarm_rate": a.mean() if len(a) else np.nan}


def run_walkforward(panel, years=range(FIRST_TEST_YEAR, LAST_TEST_YEAR + 1), models=None,
                    labels=("L1", "L3"), verbose=False):
    models = list(MODELS) if models is None else list(models)
    dates = pd.DatetimeIndex(panel["date"])
    ok = panel["ok"].to_numpy(bool)
    preds, ay = [], []
    for year in years:
        tr, te = training_rows(dates, int(year), ok)
        dtr, dte = panel.iloc[tr], panel.iloc[te]
        cache = {}
        for lab in labels:
            ycol = LABELS[lab]
            ytr = dtr[ycol].to_numpy(float)
            npos = int(np.sum(ytr == 1))
            insuff = len(np.unique(ytr)) < 2 or npos < MIN_POS
            for m in models:
                kind = MODELS[m][0]
                row = {"label": lab, "model": m, "year": int(year), "n_train": len(tr),
                       "n_train_pos": npos, "insufficient_pos": insuff}
                if insuff or len(te) == 0:
                    row.update({k: np.nan for k in ["cutoff", "n_D", "q_saturated", "alarm_rate_all",
                                                    "alarm_rate_fresh", "all_on", "never_on", "n_leaves"]})
                    ay.append(row)
                    continue
                if kind in ("const", "persist", "rule"):
                    if m not in cache:
                        cache[m] = fit_score(m, dtr, dte)
                    r = cache[m]
                else:
                    r = fit_score(m, dtr, dte, ycol)
                s_tr, s_te = r["s_train"], r["s_test"]
                cutoff = np.nan if kind in ("const", "persist") else choose_cutoff(s_tr)
                alarm = alarms_for(m, s_te, cutoff)
                q = to_percentile(s_tr, s_te)
                fr = dte["fresh"].to_numpy(float) == 1
                row.update({"cutoff": cutoff, "n_D": len(np.unique(s_tr)),
                            "q_saturated": float(np.mean((q == 0) | (q == 1))),
                            "alarm_rate_all": alarm.mean(),
                            "alarm_rate_fresh": alarm[fr].mean() if fr.any() else np.nan,
                            "all_on": bool(alarm.all()), "never_on": bool(not alarm.any()),
                            "n_leaves": r["model"].get_n_leaves() if kind == "tree" else np.nan})
                ay.append(row)
                preds.append(pd.DataFrame({
                    "date": dte["date"].to_numpy(), "year": int(year), "label": lab, "model": m,
                    "score": s_te, "q": q, "cutoff": cutoff, "alarm": alarm,
                    "Y": dte[ycol].to_numpy(float), "E": dte["E"].to_numpy(float),
                    "fresh": dte["fresh"].to_numpy(float), "row": dte["row"].to_numpy()}))
        if verbose:
            print(f"  {year}: train {len(tr)}, test {len(te)}", flush=True)
    pred = pd.concat(preds, ignore_index=True) if preds else pd.DataFrame()
    return pred, pd.DataFrame(ay)


# =========================================================================== metrics
def auc_fast(y, s):
    """Mann-Whitney AUC with mid-ranks (ties count half) = roc_auc_score."""
    y = np.asarray(y) == 1
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(s)
    return (r[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def auc(y, s):
    y = np.asarray(y, dtype=float)
    if len(np.unique(y)) < 2:
        return np.nan
    return roc_auc_score(y, s)


def auc_strat(y, s, years):
    num = den = 0.0
    for yr in np.unique(years):
        k = years == yr
        a = auc(y[k], s[k])
        if np.isfinite(a):
            w = np.sum(y[k] == 1) * np.sum(y[k] == 0)
            num += a * w
            den += w
    return num / den if den else np.nan


def period_mask(dates, period):
    d = pd.DatetimeIndex(dates)
    if period == "full" or period == "forward":
        return np.ones(len(d), bool)
    if period in ERAS:
        a, b = ERAS[period]
        return (d.year >= a) & (d.year <= b)
    if period == "lo_gfc":
        return ~((d >= pd.Timestamp("2007-01-01")) & (d <= pd.Timestamp("2009-12-31")))
    if period == "lo_2020":
        return d.year != 2020
    raise ValueError(period)


def metrics_table(pred, periods=PERIODS):
    rows = []
    for (lab, m), g in pred.groupby(["label", "model"], sort=False):
        subsets = ["all", "fresh"] if lab == "L1" else ["all"]
        for period in periods:
            gp = g[period_mask(g["date"], period)]
            for sub in subsets:
                gs = gp[gp["fresh"] == 1] if sub == "fresh" else gp
                y = gs["Y"].to_numpy(float)
                row = {"label": lab, "subset": sub, "period": period, "model": m,
                       "n": len(gs), "n_pos": int(np.sum(y == 1))}
                if m == "B1_persist" and sub == "fresh":
                    row.update(auc_q=np.nan, auc_raw=np.nan, auc_yearly_mean=np.nan, auc_strat=np.nan)
                else:
                    yrs = gs["year"].to_numpy()
                    ya = [auc(y[yrs == yr], gs["score"].to_numpy()[yrs == yr]) for yr in np.unique(yrs)]
                    ya = [a for a in ya if np.isfinite(a)]
                    row.update(auc_q=auc(y, gs["q"].to_numpy()), auc_raw=auc(y, gs["score"].to_numpy()),
                               auc_yearly_mean=np.mean(ya) if ya else np.nan,
                               auc_strat=auc_strat(y, gs["score"].to_numpy(), yrs) if m in STRAT_MODELS else np.nan)
                row.update(skill(y, gs["alarm"].to_numpy()))
                rows.append(row)
    cols = ["label", "subset", "period", "model", "n", "n_pos", "auc_q", "auc_raw", "auc_yearly_mean",
            "auc_strat", "skill", "hit", "false_alarm", "precision", "alarm_rate"]
    return pd.DataFrame(rows)[cols]


# =========================================================================== bootstrap
def block_indices(n, n_draws=N_BOOT, block=BLOCK, seed=0):
    """Moving-block bootstrap draws (non-circular), one rng, generated up front."""
    rng = np.random.default_rng(seed)
    nb = math.ceil(n / block)
    out = np.empty((n_draws, n), dtype=np.int64)
    for d in range(n_draws):
        starts = rng.integers(0, n - block + 1, size=nb)
        out[d] = (starts[:, None] + np.arange(block)).ravel()[:n]
    return out


def boot_auc(draws, y, s, keep):
    """AUC of s on each draw after keeping only rows with keep=True (subset after resampling).
    NaN where the kept rows lack a class."""
    y = np.asarray(y, dtype=float)
    s = np.asarray(s, dtype=float)
    keep = np.asarray(keep, dtype=bool)
    out = np.full(len(draws), np.nan)
    for d, idx in enumerate(draws):
        idx = idx[keep[idx]]
        out[d] = auc_fast(y[idx], s[idx])
    return out


def summarise_diff(da, db):
    valid = np.isfinite(da) & np.isfinite(db)
    diffs = (da - db)[valid]
    nv = int(valid.sum())
    if nv == 0:
        return {"diffs": diffs, "n_valid": 0, "ci_lo": np.nan, "ci_hi": np.nan, "sd": np.nan, "p": np.nan}
    return {"diffs": diffs, "n_valid": nv, "ci_lo": float(np.percentile(diffs, 5)),
            "ci_hi": float(np.percentile(diffs, 95)),
            "sd": float(np.std(diffs, ddof=1)) if nv > 1 else np.nan,
            "p": float(np.mean(diffs <= 0))}


def paired_bootstrap(draws, y, a, b, keep):
    return summarise_diff(boot_auc(draws, y, a, keep), boot_auc(draws, y, b, keep))


def family_and_readouts(pred, panel):
    """Section 9: shared draws, family tests with Holm, readouts, eras and leave-outs."""
    test = panel[panel["ok"] & panel["year"].between(FIRST_TEST_YEAR, LAST_TEST_YEAR)]
    index = test["date"].to_numpy()
    n = len(index)
    draws = block_indices(n)                          # generated before any metric
    fresh = test["fresh"].to_numpy(float) == 1
    rows, cache = [], {}

    def wide(lab):
        g = pred[pred["label"] == lab]
        q = g.pivot(index="date", columns="model", values="q").reindex(index)
        y = g.groupby("date")["Y"].first().reindex(index).to_numpy(float)
        return q, y

    W = {lab: wide(lab) for lab in LABELS}

    def keep_for(lab, metric, period="full"):
        q, y = W[lab]
        k = np.isfinite(y)                            # non-insufficient label-years
        if metric == "P1":
            k &= fresh
        return k & period_mask(index, period)

    def point(lab, metric, m, period="full"):
        q, y = W[lab]
        if m == "B1_persist" and metric == "P1":
            return np.nan
        k = keep_for(lab, metric, period)
        return auc(y[k], q[m].to_numpy()[k])

    def boot(lab, metric, m):
        key = (lab, metric, m)
        if key not in cache:
            q, y = W[lab]
            if m == "B1_persist" and metric == "P1":
                cache[key] = np.full(len(draws), np.nan)
            else:
                cache[key] = boot_auc(draws, y, q[m].to_numpy(), keep_for(lab, metric))
        return cache[key]

    def add(lab, metric, m, c, family):
        r = summarise_diff(boot(lab, metric, m), boot(lab, metric, c))
        rows.append({"label": lab, "metric": metric, "period": "full", "model": m, "comparator": c,
                     "diff": point(lab, metric, m) - point(lab, metric, c),
                     "ci_lo": r["ci_lo"], "ci_hi": r["ci_hi"], "sd": r["sd"],
                     "mde": MDE_Z * r["sd"] if family else np.nan, "p_raw": r["p"], "p_holm": np.nan,
                     "n_valid": r["n_valid"], "family": "yes" if family else "readout"})

    for metric in ["P1", "P2"]:
        for m, c in FAMILY:
            add("L1", metric, m, c, True)
    fam = [i for i, r in enumerate(rows)]
    p_in = [1.0 if rows[i]["n_valid"] < MIN_VALID or not np.isfinite(rows[i]["p_raw"]) else rows[i]["p_raw"]
            for i in fam]
    for i, ph in zip(fam, holm(p_in)):
        rows[i]["p_holm"] = ph
    for metric in ["P1", "P2"]:
        for m in MODELS:
            if m != "B2_vix":
                add("L1", metric, m, "B2_vix", False)
        for m, c in READOUT_PAIRS:
            add("L1", metric, m, c, False)
    for m, c in FAMILY + [("T3", "B2_vix")]:
        add("L3", "P2", m, c, False)
    # point-only: eras and leave-outs for the 6 family pairs
    for period in list(ERAS) + ["lo_gfc", "lo_2020"]:
        for metric in ["P1", "P2"]:
            for m, c in FAMILY:
                rows.append({"label": "L1", "metric": metric, "period": period, "model": m, "comparator": c,
                             "diff": point("L1", metric, m, period) - point("L1", metric, c, period),
                             "ci_lo": np.nan, "ci_hi": np.nan, "sd": np.nan, "mde": np.nan, "p_raw": np.nan,
                             "p_holm": np.nan, "n_valid": np.nan, "family": "readout"})
    cols = ["label", "metric", "period", "model", "comparator", "diff", "ci_lo", "ci_hi", "sd", "mde",
            "p_raw", "p_holm", "n_valid", "family"]
    return pd.DataFrame(rows)[cols], n


def make_claims(ft):
    """Section 9 claim rules. Returns (text lines, claimed contrasts for the forward verdict)."""
    fam = ft[(ft["family"] == "yes") & (ft["period"] == "full")].set_index(["metric", "model"])
    b2 = ft[(ft["family"] == "readout") & (ft["period"] == "full") & (ft["label"] == "L1")
            & (ft["comparator"] == "B2_vix")].set_index(["metric", "model"])
    rej = {(mt, m): bool(fam.loc[(mt, m), "p_holm"] < 0.05) for mt in ["P1", "P2"] for m, _ in FAMILY}
    lines, claimed = [], []
    for m, _ in FAMILY:
        blk = BLOCK_NAME[m]
        beyond = bool(b2.loc[("P1", m), "diff"] > 0)
        suffix = "and beyond raw VIX" if beyond else "but not beyond raw VIX (B2)"
        if rej[("P1", m)]:
            if m == "T3" and (rej[("P1", "T1")] or rej[("P1", "T2")]):
                lines.append(f"{m} - T0, P1: rejected; supporting (T1 or T2 also rejected)")
            else:
                verb = "jointly add" if m == "T3" else "features add"
                lines.append(f"{m} - T0, P1: {blk} {verb} warning information beyond a VIX-only tree, {suffix}")
                claimed.append({"model": m, "comparator": "T0", "metric": "P1", "need_b2": beyond})
        elif rej[("P2", m)]:
            lines.append(f"{m} - T0, P2: {blk} adds detection, may be persistence; not a warning claim")
            claimed.append({"model": m, "comparator": "T0", "metric": "P2", "need_b2": False})
        for mt in ["P1", "P2"]:
            r = fam.loc[(mt, m)]
            if not rej[(mt, m)]:
                txt = "no effect (ci_hi < MDE)" if r["ci_hi"] < r["mde"] else "not shown"
                if r["ci_hi"] < 0:
                    txt += "; worse than T0 (readout)"
                lines.append(f"{m} - T0, {mt}: {txt}")
            elif mt == "P2" and rej[("P1", m)]:
                lines.append(f"{m} - T0, P2: rejected (supports the P1 result)")
    return lines, claimed


# =========================================================================== episodes
def episodes(e_rows, gap=H):
    """E rows (calendar row numbers, sorted) -> [(start, end, n_E)]; rows <= gap apart merge."""
    e_rows = np.asarray(e_rows, dtype=int)
    out = []
    for r in e_rows:
        if out and r - out[-1][1] <= gap:
            s, _, k = out[-1]
            out[-1] = (s, int(r), k + 1)
        else:
            out.append((int(r), int(r), 1))
    return out


def clusters(eps, gap=250):
    out = []
    for s, e, k in eps:
        if out and s - out[-1][1] < gap:
            out[-1] = (out[-1][0], e, out[-1][2] + k)
        else:
            out.append((s, e, k))
    return out


def warned_flags(eps, alarm_cal):
    """alarm_cal: alarm per calendar row, NaN where the row is not a test row.
    True/False per episode, None if any row s-20..s-1 is not a test row."""
    out = []
    for s, _, _ in eps:
        if s - H < 0:
            out.append(None)
            continue
        w = alarm_cal[s - H:s]
        out.append(None if np.isnan(w).any() else bool((w == 1).any()))
    return out


def shift_alarms(alarm, years, rng):
    a = np.asarray(alarm).copy()
    out = a.copy()
    for yr in np.unique(years):                      # ascending
        k = np.flatnonzero(years == yr)
        out[k] = np.roll(a[k], rng.integers(1, len(k)))
    return out


def episode_tables(pred, panel):
    e_rows = panel.index[panel["E"] == 1].to_numpy()
    eps = episodes(panel.loc[e_rows, "row"].to_numpy())
    dates = panel["date"].to_numpy()
    N = len(panel)
    ep_rows, summ = [], []
    g1 = pred[pred["label"] == "L1"]
    for m in MODELS:
        g = g1[g1["model"] == m].sort_values("row")
        rows_ = g["row"].to_numpy()
        alarm = g["alarm"].to_numpy(float)
        cal = np.full(N, np.nan)
        cal[rows_] = alarm
        flags = warned_flags(eps, cal)
        kept = [(ep, f) for ep, f in zip(eps, flags) if f is not None]
        for (s, e, k), f in kept:
            ep_rows.append({"model": m, "start": dates[s], "end": dates[e], "n_E": k, "warned": f})
        # random baseline: shift alarms within each test year
        pos = np.full(N, -1)
        pos[rows_] = np.arange(len(rows_))
        win = np.array([pos[s - H:s] for (s, _, _), _ in kept]) if kept else np.empty((0, H), int)
        years = g["year"].to_numpy()
        rng = np.random.default_rng(0)
        shares = np.empty(N_RANDOM)
        for d in range(N_RANDOM):
            sh = shift_alarms(alarm, years, rng)
            shares[d] = (sh[win] == 1).any(axis=1).mean() if len(win) else np.nan
        nw = sum(f for _, f in kept)
        summ.append({"model": m, "n_episodes": len(kept), "n_warned": int(nw),
                     "share_warned": nw / len(kept) if kept else np.nan,
                     "random_mean": float(np.mean(shares)), "random_p95": float(np.percentile(shares, 95))})
    return pd.DataFrame(ep_rows), pd.DataFrame(summ), eps


def counts_table(pred, panel, ay, eps):
    rows = []
    for lab in LABELS:
        g = pred[(pred["label"] == lab) & (pred["model"] == "B0_always")]
        y = g["Y"].to_numpy(float)
        fr = g["fresh"].to_numpy(float) == 1
        n_ins = int(ay[(ay["label"] == lab) & (ay["model"] == "B0_always")]["insufficient_pos"].sum())
        add = [("n_rows", len(g)), ("n_fresh", int(fr.sum())), ("base_rate_all", y.mean()),
               ("base_rate_fresh", y[fr].mean() if fr.any() else np.nan), ("n_insufficient_pos_years", n_ins)]
        if lab == "L1":
            lo, hi = g["row"].min(), g["row"].max()
            ep_in = [e for e in eps if lo <= e[0] <= hi]
            add += [("n_E", int(np.sum(g["E"].to_numpy(float) == 1))), ("n_episodes", len(ep_in)),
                    ("n_clusters", len(clusters(ep_in)))]
        else:
            add += [("n_L3_spells", len(episodes(g.loc[g["Y"] == 1, "row"].to_numpy())))]
        rows += [{"quantity": k, "label": lab, "value": v} for k, v in add]
    return pd.DataFrame(rows)


# =========================================================================== figures
def make_figures(pred, metrics, fig_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(fig_dir, exist_ok=True)
    g = pred[pred["label"] == "L1"]
    fig, ax = plt.subplots(figsize=(13, 3.6))
    for i, m in enumerate(["T3", "B2_vix"]):
        d = g[g["model"] == m]
        on = d[d["alarm"] == 1]["date"]
        ax.scatter(on, np.full(len(on), i), marker="|", s=60, lw=0.6, color=["C3", "C0"][i])
    e = g[(g["model"] == "T3") & (g["E"] == 1)]["date"]
    ax.scatter(e, np.full(len(e), 2), marker="v", s=14, color="k")
    ax.set_yticks([0, 1, 2], ["T3 alarm", "B2_vix alarm", "extreme day (E)"])
    ax.set_ylim(-0.6, 2.6)
    ax.set_title("L1 alarms by day, 1998-2025 (readout)")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "alarm_timeline_T3_vs_B2.png"), dpi=130)
    plt.close(fig)

    ms = ["B2_vix", "T0", "T1", "T2", "T3"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, (sub, name) in zip(axes, [("fresh", "P1 (fresh days)"), ("all", "P2 (all days)")]):
        mt = metrics[(metrics["label"] == "L1") & (metrics["subset"] == sub)]
        x = np.arange(len(ERAS))
        for j, m in enumerate(ms):
            v = [mt[(mt["model"] == m) & (mt["period"] == p)]["auc_q"].iloc[0] for p in ERAS]
            ax.bar(x + (j - 2) * 0.16, v, width=0.16, label=m)
        ax.axhline(0.5, color="grey", lw=0.8)
        ax.set_xticks(x, [p.replace("era_", "").replace("_", "-") for p in ERAS])
        ax.set_title(name)
        ax.set_ylim(0.3, 1.0)
    axes[0].set_ylabel("AUC on training percentiles q")
    axes[1].legend(fontsize=8, ncol=5, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "auc_by_era.png"), dpi=130)
    plt.close(fig)


# =========================================================================== forward fit
def md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_lock(path):
    from importlib import metadata
    lines = [f"# python {sys.version.split()[0]}"]
    lines += sorted(f"{d.metadata['Name']}=={d.version}" for d in metadata.distributions())
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def fit_forward(panel, out_dir, models=None, lock=True):
    """Section 10: fit every label and model on all rows up to 2025-10-30 (last 20 purged)."""
    models = list(MODELS) if models is None else list(models)
    os.makedirs(out_dir, exist_ok=True)
    dates = pd.DatetimeIndex(panel["date"])
    tr, _ = training_rows(dates, pd.Timestamp(FORWARD_START), panel["ok"].to_numpy(bool))
    dtr = panel.iloc[tr]
    files = []
    for lab, ycol in LABELS.items():
        ytr = dtr[ycol].to_numpy(float)
        npos = int(np.sum(ytr == 1))
        insuff = len(np.unique(ytr)) < 2 or npos < MIN_POS
        for m in models:
            kind = MODELS[m][0]
            obj = {"label": lab, "model_id": m, "model": None, "features": MODELS[m][1], "cutoff": np.nan,
                   "train_scores": None, "insufficient_pos": insuff, "n_train": len(tr),
                   "train_end": str(dates[tr[-1]].date()) if len(tr) else None}
            if not insuff:
                r = fit_score(m, dtr, None, ycol)
                obj.update(model=r["model"], train_scores=r["s_train"],
                           cutoff=np.nan if kind in ("const", "persist") else choose_cutoff(r["s_train"]))
            path = os.path.join(out_dir, f"{lab}_{m}.joblib")
            joblib.dump(obj, path)
            files.append(path)
    if lock:
        lp = os.path.join(out_dir, "requirements.lock")
        write_lock(lp)
        files.append(lp)
    with open(os.path.join(out_dir, "MD5SUMS.txt"), "w") as f:
        for p in files:
            f.write(f"{md5_file(p)}  {os.path.basename(p)}\n")
    return files


def load_forward(fwd_dir, label, model_id):
    return joblib.load(os.path.join(fwd_dir, f"{label}_{model_id}.joblib"))


def check_md5(fwd_dir):
    with open(os.path.join(fwd_dir, "MD5SUMS.txt")) as f:
        for line in f:
            want, name = line.split()
            got = md5_file(os.path.join(fwd_dir, name))
            if got != want:
                sys.exit(f"ABORT: md5 mismatch for {name} ({got} != {want})")


# =========================================================================== forward scoring
def read_raw(raw_dir, tickers):
    px = {}
    for t in tickers:
        p = os.path.join(raw_dir, f"{t}.csv")
        if not os.path.exists(p):
            continue
        d = pd.read_csv(p, parse_dates=["Date"])
        col = "Adj Close" if "Adj Close" in d.columns else "Close"
        s = pd.to_numeric(d.set_index("Date")[col], errors="coerce").dropna()
        s.index = pd.DatetimeIndex(s.index).tz_localize(None) if s.index.tz is not None else s.index
        px[t] = s[~s.index.duplicated()]
    return px


def join_forward(r, prices, stocks, px):
    """Section 10 join: original rows unchanged, later rows from the download's log returns."""
    end = pd.Timestamp(DATA_END)
    tickers = ["^GSPC", "^VIX"] + stocks
    if "^GSPC" not in px:
        sys.exit("ABORT: ^GSPC missing from the download")
    cal = px["^GSPC"].index[px["^GSPC"].index >= end].sort_values()
    if len(cal) == 0 or cal[0] != end:
        sys.exit("ABORT: the download has no 2025-10-30 ^GSPC close")
    wide = pd.DataFrame({t: px[t].reindex(cal) if t in px else np.nan for t in tickers}, index=cal)
    wide = wide.ffill(limit=5)
    new_ret = np.log(wide).diff().iloc[1:]
    # revision report on the overlap (download rows up to 2025-10-30, original calendar)
    ocal = r["date"][r["date"] >= px["^GSPC"].index.min()]
    ov = pd.DataFrame({t: px[t].reindex(ocal) if t in px else np.nan for t in tickers}, index=ocal)
    ov_ret = np.log(ov.ffill(limit=5)).diff().iloc[1:]
    orig = r.set_index("date").loc[ov_ret.index, tickers]
    rev = (ov_ret - orig).abs().max()
    joined = pd.concat([r.set_index("date")[tickers], new_ret])
    joined.index.name = "date"
    level = {}
    for t, col in [("^GSPC", "^GSPC"), ("^VIX", "^VIX")]:
        last = prices.set_index("date").loc[end, col]
        fwd_level = last * np.exp(new_ret[t].cumsum())
        level[t] = pd.concat([prices.set_index("date")[col], fwd_level])
    return joined, level, rev


def forward(raw_dir, root=ROOT, fwd=None, out=None):
    fwd = FWD if fwd is None else fwd
    out = OUT if out is None else out
    check_md5(fwd)
    base = os.path.basename(os.path.normpath(raw_dir))
    dl = base.replace("forward_raw_", "")
    out_dir = os.path.join(fwd, f"results_{dl}")
    os.makedirs(out_dir, exist_ok=True)
    r, prices, stocks = load_history(root)
    px = read_raw(raw_dir, ["^GSPC", "^VIX"] + stocks)
    joined, level, rev = join_forward(r, prices, stocks, px)
    dates = joined.index
    fwin = (dates >= pd.Timestamp(FORWARD_START)) & (dates <= pd.Timestamp(FORWARD_END))
    fret = joined.loc[fwin, stocks]
    missing = [s for s in stocks if fret[s].isna().any()]
    remain = [s for s in stocks if s not in missing]
    pca = rolling_pca_features(joined[stocks].loc[PCA_START:])
    if missing:
        pca2 = rolling_pca_features(joined[remain].loc[PCA_START:])
        fidx = pca.index[(pca.index >= pd.Timestamp(FORWARD_START))]
        pca.loc[fidx, PCA_COLS] = pca2.loc[fidx, PCA_COLS]
    pca_ok = len(remain) >= 45
    models = [m for m in MODELS if pca_ok or m not in PCA_MODELS]
    required = sorted({f for m in models for f in MODELS[m][1] if f != "fresh"})
    panel = build_panel(dates, level["^GSPC"].reindex(dates).to_numpy(), level["^VIX"].reindex(dates).to_numpy(),
                        pca, required=required)
    test = panel[panel["ok"] & fwin]
    preds = []
    for lab, ycol in LABELS.items():
        for m in models:
            obj = load_forward(fwd, lab, m)
            if obj["insufficient_pos"]:
                continue
            s = score_model(m, obj["model"], test)
            preds.append(pd.DataFrame({
                "date": test["date"].to_numpy(), "year": test["year"].to_numpy(), "label": lab, "model": m,
                "score": s, "q": to_percentile(obj["train_scores"], s), "cutoff": obj["cutoff"],
                "alarm": alarms_for(m, s, obj["cutoff"]), "Y": test[ycol].to_numpy(float),
                "E": test["E"].to_numpy(float), "fresh": test["fresh"].to_numpy(float),
                "row": test["row"].to_numpy()}))
    pred = pd.concat(preds, ignore_index=True)
    pred.drop(columns="row").to_csv(os.path.join(out_dir, "predictions_forward.csv"), index=False)
    met = metrics_table(pred, periods=["forward"])
    met.to_csv(os.path.join(out_dir, "metrics_forward.csv"), index=False)

    # verdict
    eps = episodes(panel.loc[panel["E"] == 1, "row"].to_numpy())
    fwd_rows = panel.loc[fwin, "row"]
    n_ep = sum(1 for s, _, _ in eps if fwd_rows.min() <= s <= fwd_rows.max()) if len(fwd_rows) else 0
    g = pred[(pred["label"] == "L1") & (pred["model"] == "B0_always")]
    fresh_y = g.loc[g["fresh"] == 1, "Y"]
    P = {}
    for m in ["T0", "T1", "T2", "T3", "B2_vix"]:
        for mt, sub in [("P1", "fresh"), ("P2", "all")]:
            x = met[(met["label"] == "L1") & (met["model"] == m) & (met["subset"] == sub)]
            P[(mt, m)] = x["auc_q"].iloc[0] if len(x) else np.nan
    ft = pd.read_csv(os.path.join(out, "family_tests.csv"))
    lines, claimed = make_claims(ft)
    reason, verdict = "", None
    if n_ep < 3:
        verdict, reason = "not evaluable", f"only {n_ep} L1 episodes start in the forward period"
    elif fresh_y.nunique() < 2:
        verdict, reason = "not evaluable", "fresh forward rows lack a class"
    elif not claimed:
        verdict, reason = "not evaluable", "no historical claim to check"
    elif not pca_ok and any(c["model"] in PCA_MODELS for c in claimed):
        verdict, reason = "not evaluable", f"only {len(remain)} stocks remain for PCA"
    else:
        bad = []
        for c in claimed:
            d = P[(c["metric"], c["model"])] - P[(c["metric"], c["comparator"])]
            if not d > 0:
                bad.append(f"{c['model']}-{c['comparator']} {c['metric']} {d:+.3f}")
            if c["need_b2"]:
                d2 = P[("P1", c["model"])] - P[("P1", "B2_vix")]
                if not d2 > 0:
                    bad.append(f"{c['model']}-B2_vix P1 {d2:+.3f}")
        verdict = "consistent" if not bad else "not consistent"
        reason = "every claimed contrast has the same sign" if not bad else "; ".join(bad)
    with open(os.path.join(out_dir, "forward_verdict.txt"), "w") as f:
        f.write(f"{verdict}\nreason: {reason}\n\n")
        f.write(f"download date {dl}; L1 episodes starting in forward period: {n_ep}; "
                f"stocks missing: {len(missing)} {missing}\n")
        for mt in ["P1", "P2"]:
            f.write(f"{mt}: " + ", ".join(f"{m} {P[(mt, m)]:.3f}" for m in ["T0", "T1", "T2", "T3", "B2_vix"]) + "\n")
        f.write("signs on P1 (descriptive): " + ", ".join(
            f"{m}-T0 {P[('P1', m)] - P[('P1', 'T0')]:+.3f}" for m in ["T1", "T2", "T3"]) + "\n")
        f.write("historical claims:\n" + "\n".join("  " + x for x in lines) + "\n")
    with open(os.path.join(out_dir, "revision_report.txt"), "w") as f:
        f.write(f"largest absolute log-return difference on the overlap: {rev.max():.3g} ({rev.idxmax()})\n")
        f.write(rev.sort_values(ascending=False).head(10).to_string() + "\n")
    print(open(os.path.join(out_dir, "forward_verdict.txt")).read())


# =========================================================================== main
def git(*args):
    return subprocess.run(["git", "-C", ROOT] + list(args), capture_output=True, text=True).stdout.strip()


def main():
    stamp = os.path.join(OUT, "RUN_STAMP.txt")
    if os.path.exists(stamp):
        sys.exit(f"ABORT: {stamp} exists; v3 runs once")
    dirty = git("status", "--porcelain", "--", "trees/walkforward_v3.py", "trees/test_walkforward_v3.py")
    if dirty:
        sys.exit("ABORT: commit walkforward_v3.py and its tests before the run\n" + dirty)
    import scipy
    import sklearn
    os.makedirs(OUT, exist_ok=True)
    with open(stamp, "w") as f:
        f.write(f"date {date.today().isoformat()}\ngit commit {git('rev-parse', 'HEAD')}\n"
                f"plan md5 {md5_file(PLAN_PATH)}\nnumpy {np.__version__}\nscipy {scipy.__version__}\n"
                f"sklearn {sklearn.__version__}\npandas {pd.__version__}\n")
    run_study(*load_history(), OUT, FIG, FWD)


def run_study(r, prices, stocks, out, fig, fwd):
    warnings.filterwarnings("ignore")
    print("building features", flush=True)
    pca = rolling_pca_features(r.set_index("date")[stocks].loc[PCA_START:])
    panel = build_panel(r["date"], prices["^GSPC"].to_numpy(), prices["^VIX"].to_numpy(), pca)
    print(f"  calendar {len(panel)} rows, complete rows {int(panel['ok'].sum())}, "
          f"first complete {panel.loc[panel['ok'], 'date'].min().date()}", flush=True)

    print("walk-forward 1998-2025", flush=True)
    pred, ay = run_walkforward(panel, verbose=True)
    pred.drop(columns="row").to_csv(os.path.join(out, "predictions.csv"), index=False)
    ay.to_csv(os.path.join(out, "alarm_years.csv"), index=False)

    print("metrics", flush=True)
    met = metrics_table(pred)
    met.to_csv(os.path.join(out, "metrics.csv"), index=False)

    print("bootstrap and family tests", flush=True)
    ft, n_idx = family_and_readouts(pred, panel)
    ft.to_csv(os.path.join(out, "family_tests.csv"), index=False)

    print("episodes", flush=True)
    ep, eps_sum, eps = episode_tables(pred, panel)
    ep.to_csv(os.path.join(out, "episodes.csv"), index=False)
    eps_sum.to_csv(os.path.join(out, "episodes_summary.csv"), index=False)
    counts_table(pred, panel, ay, eps).to_csv(os.path.join(out, "counts.csv"), index=False)

    make_figures(pred, met, fig)
    lines, _ = make_claims(ft)
    print("claims (section 9):\n" + "\n".join("  " + x for x in lines), flush=True)
    zero = int((np.log(prices["^GSPC"]).diff() == 0).sum())
    print(f"bootstrap index rows {n_idx}; zero-return ^GSPC days on the calendar: {zero}", flush=True)

    print("forward fit", flush=True)
    fit_forward(panel, fwd)
    print("done", flush=True)


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "forward":
        if len(sys.argv) != 3:
            sys.exit("usage: python walkforward_v3.py forward <raw_dir>")
        forward(sys.argv[2])
    else:
        main()
