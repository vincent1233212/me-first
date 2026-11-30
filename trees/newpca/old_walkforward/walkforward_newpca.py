# COPY of trees/walkforward.py for the rerun with the new PCA indicators.
# Changes: ROOT, output folders (results/, figures/ here), PC1_vol_5 -> PC1_share_change
# (yearly-refit block) and the static readout file pca_features_v2.csv -> pca_features_v3.csv.
"""Purged walk-forward test of our models M1-M5 (and the _chg versions).

Same test design as the walk-forward-test branch (expanding window, refit every year,
test on the next year, nested time-series CV for pruning, calibration + cost-optimal
alarm threshold), with these fixes:
  1. PCA refit every year on past returns only (scaler, loadings, Kaiser k, PC1 sign).
     The static pca_features_v2.csv (fit on 1994-2019) is run only as a labelled readout
     to show how much its look-ahead matters.
  2. No "holdout": every year 2020-2025 has been looked at before. Periods are readouts.
  3. Purge of H days between the fit part and the calibration part of each training window.
  4. One cost of a missed crash per training window, shared by the trees and the VIX rule.
  5. Paired block-bootstrap of skill minus VIX-rule skill; Holm correction of the p-values.
  6. Per-year counts use only years that contain both crash and calm days.
Remaining caveat: the five PCA indicators were chosen in pca.py using 1994-2019 data,
so the feature *choice* still saw that period.

Run: python walkforward.py   (writes only to results_walkforward/ and figures_walkforward/)
"""
import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import genpareto
from sklearn.decomposition import PCA
from sklearn.isotonic import IsotonicRegression
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common import share_change  # noqa: E402
os.chdir(os.path.dirname(os.path.abspath(__file__)))
OUT = "results"
FIG = "figures"
os.makedirs(OUT, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

ROOT = "../../.."   # newpca copy: me-first/ is three levels up
H = 20
FIRST_TEST_YEAR = 1997
LAST_TEST_YEAR = 2025
PCA_START = "1994-07-08"      # as in pca.py (ESS and KIM start in 1994)
MIN_LEAF = 40
MAX_DEPTH = 5
C_MISS_REPORT = 4.0
PERIODS = {"full_1997_2025": ("1997-01-01", "2026-01-01"),
           "1997_2019": ("1997-01-01", "2020-01-01"),
           "2020_2025": ("2020-01-01", "2026-01-01")}


# --------------------------------------------------------------------------- EVT (as trees.py)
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


# --------------------------------------------------------------------------- features
def build_base_features():
    """Everything except PCA, exactly as in trees.py."""
    stock_ret = pd.read_csv(os.path.join(ROOT, "data/log_returns_v2.csv"), parse_dates=["date"])
    prices = pd.read_csv(os.path.join(ROOT, "data/prices_adj_close_v2.csv"), parse_dates=["date"])
    prices = prices[prices["date"].isin(stock_ret["date"])]
    prices = prices[["date", "^GSPC", "^VIX"]].rename(columns={"^GSPC": "spx", "^VIX": "vix"}).reset_index(drop=True)

    ret = np.log(prices["spx"]).diff()
    loss = -ret
    gpd = rolling_gpd(loss)
    E = extreme_days(loss, gpd["var99"])

    feat = pd.DataFrame({"date": prices["date"], "E": E})
    feat["evt_xi"] = gpd["xi"]
    feat["evt_var99"] = gpd["var99"]
    feat["evt_p3"] = gpd["p3"]
    feat["evt_exceed20"] = pd.Series(E).rolling(20).sum()
    feat["evt_ratio20"] = loss.rolling(20).max() / gpd["var99"]

    def available_from(df, col, lag):
        z = df.dropna(subset=[col]).copy()
        z["date"] = z["date"] + lag
        z = z[["date", col]].sort_values("date")
        return pd.merge_asof(feat[["date"]], z, on="date")[col].to_numpy()

    feat["conv_vix"] = prices["vix"]
    feat["conv_vix_chg20"] = np.log(prices["vix"]).diff(20)
    yields = pd.read_csv(os.path.join(ROOT, "data/dgs10.csv"), parse_dates=["date"])
    feat["conv_dgs10"] = available_from(yields, "dgs10", pd.Timedelta(days=1))
    feat["conv_dgs10_chg20"] = feat["conv_dgs10"].diff(20)
    feat["conv_rv20"] = np.sqrt(252 * (ret ** 2).rolling(20).mean())
    feat["conv_ret20"] = ret.rolling(20).sum()

    macro = pd.read_csv(os.path.join(ROOT, "data/macro_monthly.csv"), parse_dates=["date"])
    feat["macro_cpi_yoy"] = available_from(macro, "cpi_yoy", pd.DateOffset(months=2))
    feat["macro_unrate"] = available_from(macro, "unrate", pd.DateOffset(months=2))
    quarterly = macro[macro["date"].dt.month.isin([1, 4, 7, 10])]
    feat["macro_gdp_growth"] = available_from(quarterly, "gdp_growth", pd.DateOffset(months=4))
    macro["cpi_chg12"] = macro["cpi_yoy"].diff(12)
    macro["unrate_chg12"] = macro["unrate"].diff(12)
    quarterly = quarterly.assign(gdp_chg4=quarterly["gdp_growth"].diff(4))
    feat["mchg_cpi_yoy"] = available_from(macro, "cpi_chg12", pd.DateOffset(months=2))
    feat["mchg_unrate"] = available_from(macro, "unrate_chg12", pd.DateOffset(months=2))
    feat["mchg_gdp_growth"] = available_from(quarterly, "gdp_chg4", pd.DateOffset(months=4))

    feat["Y"] = feat["E"].rolling(H).max().shift(-H)
    return feat, stock_ret


def pca_features(returns, fit_end):
    """The five pca.py indicators, with scaler and PCA fit only on returns before fit_end.

    Returns the features for every date up to the end of the year that starts at fit_end,
    plus the number of components kept (Kaiser: eigenvalue > 1, as in pca.py).
    """
    x_fit = returns.loc[:fit_end - pd.Timedelta(days=1)]
    x_use = returns.loc[:fit_end + pd.DateOffset(years=1) - pd.Timedelta(days=1)]
    scaler = StandardScaler().fit(x_fit)
    pca = PCA().fit(scaler.transform(x_fit))
    k = max(1, int(np.sum(pca.explained_variance_ > 1)))
    comps = pca.components_[:k].copy()
    if comps[0].mean() < 0:                       # PC1 > 0 means the market went up
        comps[0] = -comps[0]
    z = scaler.transform(x_use)
    pcs = (z - pca.mean_) @ comps.T
    rec = pcs @ comps + pca.mean_
    f = pd.DataFrame(index=x_use.index)
    pc1 = pd.Series(pcs[:, 0], index=x_use.index)
    f["PC1_share_change"] = share_change(x_use)   # newpca copy: replaces PC1_vol_5 (causal, 120-day window)
    f["PC1_vol_20"] = pc1.rolling(20).std()
    f["PC1_sum_20"] = pc1.rolling(20).sum()
    f["T2_mean_5"] = pd.Series((pcs ** 2 / pca.explained_variance_[:k]).sum(axis=1), index=x_use.index).rolling(5).mean()
    f["SPE_mean_5"] = pd.Series(((z - rec) ** 2).sum(axis=1), index=x_use.index).rolling(5).mean()
    return f.add_prefix("pca_"), k


# --------------------------------------------------------------------------- model helpers
def make_tree(X, y, c_miss=1.0, alpha=0.0):
    return DecisionTreeClassifier(min_samples_leaf=MIN_LEAF, min_samples_split=3 * MIN_LEAF,
                                  max_depth=MAX_DEPTH, ccp_alpha=alpha, random_state=0,
                                  class_weight={0: 1.0, 1: c_miss}).fit(X, y.astype(int))


def cost(y, pred, c_miss):
    return (c_miss * np.sum((y == 1) & (pred == 0)) + np.sum((y == 0) & (pred == 1))) / len(y)


def choose_alpha(X, y, c_miss, n_folds=3):
    # nested time-ordered CV inside the fit window, H-day purge before each validation fold
    path = make_tree(X, y, c_miss).cost_complexity_pruning_path(X, y.astype(int))
    alphas = np.unique(path.ccp_alphas[path.ccp_alphas > 0])
    if len(alphas) == 0:
        return 0.0
    if len(alphas) > 20:
        alphas = alphas[np.unique(np.linspace(0, len(alphas) - 1, 20).astype(int))]
    middle = np.sqrt(alphas[1:] * alphas[:-1]) if len(alphas) > 1 else np.array([])
    grid = np.sort(np.unique(np.concatenate([[1.5 * alphas.max()], middle, [0.0]])))[::-1]
    n = len(X)
    edges = np.floor(np.linspace(n // 2 + 1, n + 1, n_folds + 1)).astype(int)
    scores = np.zeros((len(grid), n_folds))
    for i, alpha in enumerate(grid):
        for j in range(n_folds):
            tr = np.arange(0, edges[j] - H - 1)
            va = np.arange(edges[j] - 1, edges[j + 1] - 1)
            if len(tr) < 100 or len(va) < 10:
                scores[i, j] = np.inf
                continue
            scores[i, j] = cost(y[va], make_tree(X[tr], y[tr], c_miss, alpha).predict(X[va]), c_miss)
    return grid[int(np.argmin(np.round(scores.mean(axis=1), 12)))]   # ties -> simpler tree


def choose_threshold(p, y, c_miss):
    grid = np.unique(np.quantile(p, np.linspace(0.0, 1.0, 101)))
    costs = [cost(y, (p >= t).astype(int), c_miss) for t in grid]
    return grid[int(np.argmin(costs))]


def split_window(train):
    """fit = first 80% minus an H-day purge, calib = last 20%; one c_miss for the window."""
    cut = int(len(train) * 0.8)
    fit, calib = train.iloc[:cut - H], train.iloc[cut:]
    y = train["Y"]
    c_miss = float(np.clip((1 - y.mean()) / max(1e-6, y.mean()), 1.0, 20.0))
    return fit, calib, c_miss


def predict_year(train, test, cols):
    fit, calib, c_miss = split_window(train)
    X_fit, y_fit = fit[cols].to_numpy(float), fit["Y"].to_numpy()
    alpha = choose_alpha(X_fit, y_fit, c_miss)
    tree = make_tree(X_fit, y_fit, c_miss, alpha)
    p_cal = tree.predict_proba(calib[cols].to_numpy(float))[:, 1]
    y_cal = calib["Y"].to_numpy()
    calibrator = None
    if len(np.unique(p_cal)) >= 2 and y_cal.sum() >= 15 and (1 - y_cal).sum() >= 15:
        calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(p_cal, y_cal)
        p_cal = calibrator.predict(p_cal)
    thr = choose_threshold(p_cal, y_cal, c_miss)
    p_test = tree.predict_proba(test[cols].to_numpy(float))[:, 1]
    if calibrator is not None:
        p_test = calibrator.predict(p_test)
    n_splits = tree.tree_.node_count - tree.get_n_leaves()
    return p_test, (p_test >= thr).astype(int), n_splits


def vix_year(train, test):
    _, calib, c_miss = split_window(train)
    thr = choose_threshold(calib["conv_vix"].to_numpy(), calib["Y"].to_numpy(), c_miss)
    return test["conv_vix"].to_numpy(), (test["conv_vix"] >= thr).astype(int).to_numpy(), 0


# --------------------------------------------------------------------------- evaluation
def skill(y, a):
    if (y == 1).sum() == 0 or (y == 0).sum() == 0:
        return np.nan
    return float(a[y == 1].mean() - a[y == 0].mean())


def shift_p(y, a, min_shift=250):
    obs = skill(y, a)
    if np.std(a) == 0 or not np.isfinite(obs):
        return np.nan
    sh = [skill(y, np.roll(a, -s)) for s in range(min_shift, len(y) - min_shift + 1)]
    return float(np.mean(np.array(sh) >= obs))


def block_idx(n, rng, block=60):
    starts = rng.integers(0, max(1, n - block), int(np.ceil(n / block)))
    return np.concatenate([np.arange(s, min(s + block, n)) for s in starts])[:n]


def bootstrap(y, a, a_vix, n_boot=1000, seed=0):
    """90% CIs for skill and for skill minus VIX-rule skill (same resampled blocks)."""
    rng = np.random.default_rng(seed)
    s, d = [], []
    for _ in range(n_boot):
        i = block_idx(len(y), rng)
        s.append(skill(y[i], a[i]))
        d.append(skill(y[i], a[i]) - skill(y[i], a_vix[i]))
    s, d = np.array(s), np.array(d)
    return (np.nanpercentile(s, 5), np.nanpercentile(s, 95), np.nanpercentile(d, 5),
            np.nanpercentile(d, 95), float(np.nanmean(d <= 0)))


def episode_stats(dates, E, a):
    days = np.flatnonzero(E == 1)
    if len(days) == 0:
        return 0, 0, np.nan, pd.DataFrame()
    starts, ends = [days[0]], []
    for prev, cur in zip(days[:-1], days[1:]):
        if cur - prev > H:
            ends.append(prev)
            starts.append(cur)
    ends.append(days[-1])
    rows = []
    for s, e in zip(starts, ends):
        pre = a[max(0, s - H):s]
        warned = bool(pre.any())
        lead = len(pre) - int(np.flatnonzero(pre == 1)[0]) if warned else np.nan
        rows.append({"start": dates[s], "end": dates[e], "warned": warned, "lead": lead,
                     "n_extreme": int(np.sum(E[s:e + 1] == 1))})
    ep = pd.DataFrame(rows)
    return len(ep), int(ep["warned"].sum()), float(ep.loc[ep["warned"], "lead"].median()), ep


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


# --------------------------------------------------------------------------- main
def main():
    base, stock_ret = build_base_features()
    returns = stock_ret.set_index("date").drop(columns=["^GSPC", "^VIX"]).loc[PCA_START:]
    static = pd.read_csv(os.path.join(ROOT, "pca/pca_features_v3.csv"), parse_dates=["date"])
    static = static.set_index("date").add_prefix("pca_")
    pca_cols = ["pca_PC1_share_change", "pca_PC1_vol_20", "pca_PC1_sum_20", "pca_T2_mean_5", "pca_SPE_mean_5"]

    conv = [c for c in base.columns if c.startswith(("conv_", "macro_"))]
    conv_chg = [c for c in base.columns if c.startswith(("conv_", "mchg_"))]
    evt = [c for c in base.columns if c.startswith("evt_")]
    models = {"M1_conventional": conv, "M2_conv_PCA": conv + pca_cols, "M3_conv_EVT": conv + evt,
              "M4_conv_PCA_EVT": conv + pca_cols + evt, "M5_PCA_only": pca_cols,
              "M1_conventional_chg": conv_chg, "M2_conv_PCA_chg": conv_chg + pca_cols,
              "M3_conv_EVT_chg": conv_chg + evt, "M4_conv_PCA_EVT_chg": conv_chg + pca_cols + evt}
    readouts = [m for m in models if "PCA" in m]      # rerun with the static (look-ahead) PCA file

    preds = {name: [] for name in ["VIX_rule"] + list(models) + [f"{m}__staticPCA" for m in readouts]}
    splits, pca_k = [], []
    for year in range(FIRST_TEST_YEAR, LAST_TEST_YEAR + 1):
        start, end = pd.Timestamp(f"{year}-01-01"), pd.Timestamp(f"{year + 1}-01-01")
        pf, k = pca_features(returns, start)
        pca_k.append({"year": year, "k": k})
        df = {"refit": base.join(pf, on="date"), "static": base.join(static, on="date")}
        print(f"{year}: PCA k={k}", flush=True)
        for name in preds:
            if name == "VIX_rule":
                cols, d = ["conv_vix"], df["refit"]
            elif name.endswith("__staticPCA"):
                cols, d = models[name.replace("__staticPCA", "")], df["static"]
            else:
                cols, d = models[name], df["refit"]
            train = d[d["date"] < start].iloc[:-H].dropna(subset=cols + ["Y"])   # purge H days
            test = d[(d["date"] >= start) & (d["date"] < end)].dropna(subset=cols + ["Y"])
            if len(train) < 400 or len(test) < 20 or train["Y"].nunique() < 2:
                continue
            if name == "VIX_rule":
                p, a, ns = vix_year(train, test)
            else:
                p, a, ns = predict_year(train, test, cols)
            splits.append({"model": name, "year": year, "n_splits": ns})
            preds[name].append(pd.DataFrame({"date": test["date"].to_numpy(), "Y": test["Y"].to_numpy(),
                                             "E": test["E"].to_numpy(), "prob": p, "alarm": a}))
    preds = {k: pd.concat(v, ignore_index=True) for k, v in preds.items() if v}

    # common dates so every model is scored on the same days
    common = set.intersection(*[set(p["date"]) for p in preds.values()])
    preds = {k: v[v["date"].isin(common)].sort_values("date").reset_index(drop=True) for k, v in preds.items()}
    vix = preds["VIX_rule"]

    rows, year_rows, ep_rows = [], [], []
    for name, p in preds.items():
        for period, (a0, a1) in PERIODS.items():
            m = (p["date"] >= a0) & (p["date"] < a1)
            y, a, av = p.loc[m, "Y"].to_numpy(), p.loc[m, "alarm"].to_numpy(), vix.loc[m, "alarm"].to_numpy()
            E, dates = p.loc[m, "E"].to_numpy(), p.loc[m, "date"].dt.strftime("%Y-%m-%d").to_numpy()
            tp, fn = np.sum((y == 1) & (a == 1)), np.sum((y == 1) & (a == 0))
            fp, tn = np.sum((y == 0) & (a == 1)), np.sum((y == 0) & (a == 0))
            n_ep, n_warn, lead, ep = episode_stats(dates, E, a)
            lo, hi, dlo, dhi, p_not_better = bootstrap(y, a, av)
            rows.append({"model": name, "period": period, "n": len(y), "base_rate": y.mean(),
                         "alarm_rate": a.mean(), "hit": tp / (tp + fn), "false_alarm": fp / (fp + tn),
                         "skill": skill(y, a), "cost": (C_MISS_REPORT * fn + fp) / len(y),
                         "episodes": n_ep, "warned": n_warn, "median_lead": lead,
                         "p_shift": shift_p(y, a), "ci_low": lo, "ci_high": hi,
                         "skill_minus_vix": skill(y, a) - skill(y, av), "diff_ci_low": dlo,
                         "diff_ci_high": dhi, "p_not_better_than_vix": p_not_better})
            if period == "full_1997_2025" and len(ep):
                ep_rows.append(ep.assign(model=name))
        for year, q in p.groupby(p["date"].dt.year):
            y, a = q["Y"].to_numpy(), q["alarm"].to_numpy()
            year_rows.append({"model": name, "year": year, "has_crash": bool((y == 1).any() and (y == 0).any()),
                              "alarm_rate": a.mean(), "skill": skill(y, a),
                              "vix_skill": skill(y, vix.loc[vix["date"].isin(q["date"]), "alarm"].to_numpy())})

    met = pd.DataFrame(rows)
    met["p_shift_holm"] = np.nan
    for period in PERIODS:                      # Holm across the 10 main models (readouts excluded)
        m = (met["period"] == period) & ~met["model"].str.endswith("__staticPCA")
        met.loc[m, "p_shift_holm"] = holm(met.loc[m, "p_shift"])
    by_year = pd.DataFrame(year_rows)

    stab = []
    for name, g in by_year[by_year["has_crash"]].groupby("model"):
        stab.append({"model": name, "crash_years": len(g), "median_skill": g["skill"].median(),
                     "years_positive": int((g["skill"] > 0).sum()),
                     "years_beat_vix": int((g["skill"] > g["vix_skill"]).sum()),
                     "years_alarm_all_on": int((g["alarm_rate"] == 1).sum())})
    stab = pd.DataFrame(stab)

    met.to_csv(f"{OUT}/metrics.csv", index=False)
    by_year.to_csv(f"{OUT}/by_year.csv", index=False)
    stab.to_csv(f"{OUT}/stability.csv", index=False)
    pd.concat(ep_rows, ignore_index=True).to_csv(f"{OUT}/episodes.csv", index=False)
    pd.DataFrame(splits).to_csv(f"{OUT}/n_splits_by_year.csv", index=False)
    pd.DataFrame(pca_k).to_csv(f"{OUT}/pca_k_by_year.csv", index=False)
    out = None
    for name, p in preds.items():
        q = p.rename(columns={"prob": f"{name}_prob", "alarm": f"{name}_alarm"})
        out = q if out is None else out.merge(q, on=["date", "Y", "E"], how="outer")
    out.to_csv(f"{OUT}/predictions.csv", index=False)

    show = ["model", "hit", "false_alarm", "skill", "ci_low", "ci_high", "skill_minus_vix",
            "diff_ci_low", "diff_ci_high", "warned", "episodes", "median_lead", "p_shift", "p_shift_holm"]
    pd.set_option("display.width", 250)
    for period in PERIODS:
        print(f"\n== {period}")
        print(met[met["period"] == period][show].round(3).to_string(index=False))
    print("\n== per-year stability (years with crash and calm days)")
    print(stab.round(3).to_string(index=False))

    fig, axes = plt.subplots(3, 1, figsize=(16, 8), sharex=True)
    for ax, name in zip(axes, ["VIX_rule", "M3_conv_EVT_chg", "M4_conv_PCA_EVT"]):
        q = preds[name]
        ax.fill_between(q["date"], 0, 1, where=q["alarm"] == 1, color="lightgrey", step="mid")
        for day in q.loc[q["E"] == 1, "date"]:
            ax.axvline(day, color="red", linewidth=0.6)
        ax.set_yticks([])
        ax.set_title(f"{name} (grey = alarm, red = extreme day)")
    plt.tight_layout()
    plt.savefig(f"{FIG}/timeline.png", dpi=110)
    plt.close()


if __name__ == "__main__":
    main()
