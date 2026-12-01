import os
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
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

warnings.filterwarnings("ignore")

os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.makedirs("data", exist_ok=True)
os.makedirs("results", exist_ok=True)
os.makedirs("figures", exist_ok=True)

ROOT = ".."
H = 20                       # predict a crash in the next 20 trading days
FIRST_TEST_YEAR = 1998       # rolling PCA needs a 250-day warm-up from 1994-07
LAST_TEST_YEAR = 2025
TEST_FRACTION = 0.20         # split test: first 80% train, last 20% test
MIN_LEAF = 40
MAX_DEPTH = 5
C_MISS_REPORT = 4.0          # cost of a missed crash used when reporting


# ---------------------------------------------------------------------------
# Crash label
# ---------------------------------------------------------------------------
def rolling_gpd(losses, window=1000, refit=20, q=0.95):
    # fit a GPD to the last 1000 losses every 20 days (only past data is used)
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
    # day t is extreme if its loss is above the VaR from day t-1
    loss = pd.Series(losses, dtype=float)
    var_yesterday = pd.Series(var99, dtype=float).shift(1)
    result = (loss > var_yesterday).astype(float)
    result[loss.isna() | var_yesterday.isna()] = np.nan
    return result.to_numpy()


# ---------------------------------------------------------------------------
# Rolling PCA (causal)
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# Model helpers
# ---------------------------------------------------------------------------
def make_tree(X, y, c_miss=1.0, alpha=0.0):
    tree = DecisionTreeClassifier(
        min_samples_leaf=MIN_LEAF, min_samples_split=3 * MIN_LEAF,
        max_depth=MAX_DEPTH, ccp_alpha=alpha, random_state=0,
        class_weight={0: 1.0, 1: c_miss})
    return tree.fit(X, y.astype(int))


def cost(y, pred, c_miss):
    missed = np.sum((y == 1) & (pred == 0))
    false_alarms = np.sum((y == 0) & (pred == 1))
    return (c_miss * missed + false_alarms) / len(y)


def choose_alpha(X, y, c_miss=1.0, n_folds=3):
    # nested time-series CV inside the training window (20-day purge between folds)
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
            tree = make_tree(X[tr], y[tr], c_miss, alpha)
            scores[i, j] = cost(y[va], tree.predict(X[va]), c_miss)
    return grid[int(np.argmin(np.round(scores.mean(axis=1), 12)))]


def fit_calibrator(p, y):
    if len(np.unique(p)) < 2 or y.sum() < 15 or (1 - y).sum() < 15:
        return None
    return IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(p, y)


def choose_threshold(p, y, c_miss):
    grid = np.unique(np.quantile(p, np.linspace(0.0, 1.0, 101)))
    best_t, best_c = grid[0], np.inf
    for t in grid:
        c = cost(y, (p >= t).astype(int), c_miss)
        if c < best_c:
            best_c, best_t = c, t
    return best_t


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def evaluate(y, alarm):
    tp = int(np.sum((y == 1) & (alarm == 1)))
    fn = int(np.sum((y == 1) & (alarm == 0)))
    fp = int(np.sum((y == 0) & (alarm == 1)))
    tn = int(np.sum((y == 0) & (alarm == 0)))
    hit = tp / (tp + fn) if tp + fn else np.nan
    fa = fp / (fp + tn) if fp + tn else np.nan
    precision = tp / (tp + fp) if tp + fp else np.nan
    return {"n": len(y), "base_rate": float(np.mean(y)), "alarm_rate": float(np.mean(alarm)),
            "hit": hit, "fa": fa, "precision": precision, "skill": hit - fa,
            "cost": (C_MISS_REPORT * fn + fp) / len(y), "TP": tp, "FN": fn, "FP": fp, "TN": tn}


def skill(y, alarm):
    if (y == 1).sum() == 0 or (y == 0).sum() == 0:
        return np.nan
    return float(alarm[y == 1].mean() - alarm[y == 0].mean())


def skill_test(y, alarm, min_shift=250):
    observed = skill(y, alarm)
    if np.std(alarm) == 0 or not np.isfinite(observed):
        return observed, np.nan
    shifted = [skill(y, np.roll(alarm, -s)) for s in range(min_shift, len(y) - min_shift + 1)]
    return observed, float(np.mean(np.array(shifted) >= observed))


def episodes(dates, E, H=20):
    days = np.flatnonzero(E == 1)
    if len(days) == 0:
        return []
    starts, ends = [days[0]], []
    for prev, cur in zip(days[:-1], days[1:]):
        if cur - prev > H:
            ends.append(prev)
            starts.append(cur)
    ends.append(days[-1])
    return list(zip(starts, ends))


def episode_report(dates, E, alarm, H=20):
    spans = episodes(dates, E, H)
    if not spans:
        return pd.DataFrame(), 0, 0.0
    pre_mask = np.zeros(len(E), dtype=bool)
    in_mask = np.zeros(len(E), dtype=bool)
    rows = []
    for s, e in spans:
        lo = max(0, s - H)
        pre = alarm[lo:s]
        warned = bool(pre.any())
        lead = np.nan
        if warned:
            lead = s - (lo + int(np.flatnonzero(pre == 1)[0]))
        rows.append({"start": pd.Timestamp(dates[s]), "end": pd.Timestamp(dates[e]),
                     "warned": warned, "lead": lead, "n_extreme": int(np.sum(E[s:e + 1] == 1))})
        pre_mask[lo:s] = True
        in_mask[s:e + 1] = True
    fa_days = int(np.sum((alarm == 1) & (~pre_mask) & (~in_mask)))
    years = (pd.Timestamp(dates[-1]) - pd.Timestamp(dates[0])).days / 365.25
    return pd.DataFrame(rows), fa_days, years


def block_bootstrap_ci(y, alarm, block=60, n_boot=500, seed=0):
    rng = np.random.default_rng(seed)
    n = len(y)
    block = min(block, max(5, n // 4))
    n_blocks = int(np.ceil(n / block))
    out = []
    for _ in range(n_boot):
        starts = rng.integers(0, max(1, n - block), n_blocks)
        idx = np.concatenate([np.arange(s, min(s + block, n)) for s in starts])[:n]
        out.append(skill(y[idx], alarm[idx]))
    return np.nanpercentile(out, [5, 50, 95])


# ---------------------------------------------------------------------------
# Purged walk-forward
# ---------------------------------------------------------------------------
def walk_forward(df, cols, years):
    rows = []
    for year in years:
        start = pd.Timestamp(f"{year}-01-01")
        end = pd.Timestamp(f"{year + 1}-01-01")
        # purge the last H training days: their labels look into the test year
        train = df[df["date"] < start].iloc[:-H].dropna(subset=cols + ["Y"])
        test = df[(df["date"] >= start) & (df["date"] < end)].dropna(subset=cols + ["Y"])
        if len(train) < 400 or len(test) < 20 or train["Y"].nunique() < 2:
            continue

        cut = int(len(train) * 0.8)
        fit, calib = train.iloc[:cut], train.iloc[cut:]
        c_miss = float(np.clip((1 - fit["Y"].mean()) / max(1e-6, fit["Y"].mean()), 1.0, 20.0))

        X_fit, y_fit = fit[cols].to_numpy(float), fit["Y"].to_numpy()
        alpha = choose_alpha(X_fit, y_fit, c_miss)
        tree = make_tree(X_fit, y_fit, c_miss, alpha)

        p_cal = tree.predict_proba(calib[cols].to_numpy(float))[:, 1]
        calib_y = calib["Y"].to_numpy()
        calibrator = fit_calibrator(p_cal, calib_y)
        p_cal_cal = calibrator.predict(p_cal) if calibrator is not None else p_cal
        thr = choose_threshold(p_cal_cal, calib_y, c_miss)

        p_test = tree.predict_proba(test[cols].to_numpy(float))[:, 1]
        p_test = calibrator.predict(p_test) if calibrator is not None else p_test

        rows.append(pd.DataFrame({
            "date": test["date"].to_numpy(),
            "Y": test["Y"].to_numpy(),
            "E": test["E"].to_numpy(),
            "prob": p_test,
            "alarm": (p_test >= thr).astype(int),
        }))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def walk_forward_vix(df, years):
    rows = []
    for year in years:
        start = pd.Timestamp(f"{year}-01-01")
        end = pd.Timestamp(f"{year + 1}-01-01")
        train = df[df["date"] < start].iloc[:-H].dropna(subset=["conv_vix", "Y"])
        test = df[(df["date"] >= start) & (df["date"] < end)].dropna(subset=["conv_vix", "Y"])
        if len(train) < 400 or len(test) < 20:
            continue
        calib = train.iloc[int(len(train) * 0.8):]
        c_miss = float(np.clip((1 - calib["Y"].mean()) / max(1e-6, calib["Y"].mean()), 1.0, 20.0))
        thr = choose_threshold(calib["conv_vix"].to_numpy(), calib["Y"].to_numpy(), c_miss)
        rows.append(pd.DataFrame({
            "date": test["date"].to_numpy(),
            "Y": test["Y"].to_numpy(),
            "E": test["E"].to_numpy(),
            "prob": test["conv_vix"].to_numpy(),
            "alarm": (test["conv_vix"] >= thr).astype(int),
        }))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


# ---------------------------------------------------------------------------
# Single split test: first 80% train, last 20% test
# ---------------------------------------------------------------------------
def split_test(df, cols, split_start):
    train = df[df["date"] < split_start].iloc[:-H].dropna(subset=cols + ["Y"])
    test = df[df["date"] >= split_start].dropna(subset=cols + ["Y"])
    if len(train) < 400 or len(test) < 20 or train["Y"].nunique() < 2:
        return pd.DataFrame()

    cut = int(len(train) * 0.8)
    fit, calib = train.iloc[:cut], train.iloc[cut:]
    c_miss = float(np.clip((1 - fit["Y"].mean()) / max(1e-6, fit["Y"].mean()), 1.0, 20.0))

    X_fit, y_fit = fit[cols].to_numpy(float), fit["Y"].to_numpy()
    alpha = choose_alpha(X_fit, y_fit, c_miss)
    tree = make_tree(X_fit, y_fit, c_miss, alpha)

    p_cal = tree.predict_proba(calib[cols].to_numpy(float))[:, 1]
    calib_y = calib["Y"].to_numpy()
    calibrator = fit_calibrator(p_cal, calib_y)
    p_cal_cal = calibrator.predict(p_cal) if calibrator is not None else p_cal
    thr = choose_threshold(p_cal_cal, calib_y, c_miss)

    p_test = tree.predict_proba(test[cols].to_numpy(float))[:, 1]
    p_test = calibrator.predict(p_test) if calibrator is not None else p_test

    return pd.DataFrame({
        "date": test["date"].to_numpy(),
        "Y": test["Y"].to_numpy(),
        "E": test["E"].to_numpy(),
        "prob": p_test,
        "alarm": (p_test >= thr).astype(int),
    })


def split_test_vix(df, split_start):
    train = df[df["date"] < split_start].iloc[:-H].dropna(subset=["conv_vix", "Y"])
    test = df[df["date"] >= split_start].dropna(subset=["conv_vix", "Y"])
    if len(train) < 400 or len(test) < 20:
        return pd.DataFrame()
    calib = train.iloc[int(len(train) * 0.8):]
    c_miss = float(np.clip((1 - calib["Y"].mean()) / max(1e-6, calib["Y"].mean()), 1.0, 20.0))
    thr = choose_threshold(calib["conv_vix"].to_numpy(), calib["Y"].to_numpy(), c_miss)
    return pd.DataFrame({
        "date": test["date"].to_numpy(),
        "Y": test["Y"].to_numpy(),
        "E": test["E"].to_numpy(),
        "prob": test["conv_vix"].to_numpy(),
        "alarm": (test["conv_vix"] >= thr).astype(int),
    })


# ---------------------------------------------------------------------------
# Rolling per-year trees (for the presentation)
# ---------------------------------------------------------------------------
def save_rolling_trees(df, cols, model_name, years):
    os.makedirs("results/rolling_trees", exist_ok=True)
    os.makedirs("figures/rolling_trees", exist_ok=True)
    rows, trees, dates = [], {}, {}

    for year in years:
        start = pd.Timestamp(f"{year}-01-01")
        train = df[df["date"] < start].iloc[:-H].dropna(subset=cols + ["Y"])
        if len(train) < 400 or train["Y"].nunique() < 2:
            continue
        c_miss = float(np.clip((1 - train["Y"].mean()) / max(1e-6, train["Y"].mean()), 1.0, 20.0))
        alpha = choose_alpha(train[cols].to_numpy(float), train["Y"].to_numpy(), c_miss)
        tree = make_tree(train[cols].to_numpy(float), train["Y"].to_numpy(), c_miss, alpha)

        trees[year] = tree
        dates[year] = train["date"].max().date()
        rows.append({"year": year, "trained_through": dates[year],
                     "n_leaves": tree.get_n_leaves(), "depth": tree.get_depth(),
                     "root_feature": cols[tree.tree_.feature[0]],
                     "root_threshold": float(tree.tree_.threshold[0]),
                     "alpha": alpha, "c_miss": c_miss})

        with open(f"results/rolling_trees/tree_{model_name}_{year}.txt", "w") as fh:
            fh.write(f"trained through {dates[year]} | alpha {alpha:.4g} | c_miss {c_miss:.2f}\n")
            fh.write(export_text(tree, feature_names=cols, show_weights=True))

        plt.figure(figsize=(12, 8))
        plot_tree(tree, feature_names=cols, class_names=["no crash", "crash"],
                  filled=True, impurity=False, fontsize=8)
        plt.title(f"{model_name} — trained through {dates[year]}")
        plt.savefig(f"figures/rolling_trees/tree_{model_name}_{year}.png", dpi=110, bbox_inches="tight")
        plt.close()

    pd.DataFrame(rows).to_csv("results/rolling_trees/summary.csv", index=False)

    if trees:
        fig, axes = plt.subplots(2, 2, figsize=(20, 14))
        for ax, (year, tree) in zip(axes.flatten(), trees.items()):
            plot_tree(tree, feature_names=cols, class_names=["no crash", "crash"],
                      filled=True, impurity=False, fontsize=7, ax=ax)
            ax.set_title(f"{year} model — trained through {dates[year]}")
        fig.suptitle(f"{model_name}: rolling trees", fontsize=15)
        fig.tight_layout()
        fig.savefig(f"figures/rolling_trees/rolling_trees_{model_name}.png", dpi=110, bbox_inches="tight")
        plt.close()


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def build_features():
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

    stocks = [c for c in stock_ret.columns if c not in ["date", "^GSPC", "^VIX"]]
    pca = rolling_pca_features(stock_ret.set_index("date")[stocks].loc["1994-07-08":])
    pca = pca.add_prefix("pca_")
    feat = feat.join(pca, on="date")
    print(f"rolling PCA: {pca.dropna().index.min().date()} to {pca.index.max().date()}")

    feat["conv_vix"] = prices["vix"]
    feat["Y"] = feat["E"].rolling(H).max().shift(-H)
    feat.to_csv("data/features.csv", index=False, na_rep="NA", date_format="%Y-%m-%d")
    return feat[feat["Y"].notna()].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    for f in os.listdir("results"):
        path = os.path.join("results", f)
        if os.path.isfile(path):
            os.remove(path)
    for f in os.listdir("figures"):
        path = os.path.join("figures", f)
        if os.path.isfile(path) and (f.startswith("tree_") or f.startswith("timeline_")):
            os.remove(path)

    df = build_features()
    print(f"rows: {len(df)}  {df['date'].min().date()} to {df['date'].max().date()}")

    split_idx = int(round((1 - TEST_FRACTION) * len(df)))
    split_start = df.iloc[split_idx]["date"]
    print(f"split: train through {df.iloc[split_idx - 1]['date'].date()}, "
          f"test {split_start.date()} to {df['date'].max().date()} ({len(df) - split_idx} days)")

    vix = ["conv_vix"]
    pca_cols = [c for c in df.columns if c.startswith("pca_")]
    evt = [c for c in df.columns if c.startswith("evt_")]

    models = {
        "PCA_only": pca_cols,
        "EVT_only": evt,
        "PCA_EVT": pca_cols + evt,
        "VIX_PCA": vix + pca_cols,
        "VIX_EVT": vix + evt,
        "VIX_PCA_EVT": vix + pca_cols + evt,
    }
    print("frozen model list:", ["VIX_rule"] + list(models))

    years = range(FIRST_TEST_YEAR, LAST_TEST_YEAR + 1)
    preds = {"VIX_rule": walk_forward_vix(df, years)}
    for name, cols in models.items():
        print(f"purged walk-forward: {name}")
        preds[name] = walk_forward(df, cols, years)

    # ---- single split test: first 80% train, last 20% test -----------------
    split_preds = {"VIX_rule": split_test_vix(df, split_start)}
    for name, cols in models.items():
        print(f"split test 20/80: {name}")
        split_preds[name] = split_test(df, cols, split_start)

    split_rows = []
    for name, p in split_preds.items():
        if p.empty:
            continue
        ev = evaluate(p["Y"].to_numpy(), p["alarm"].to_numpy())
        ep, fa_days, n_years = episode_report(p["date"].to_numpy(), p["E"].to_numpy(), p["alarm"].to_numpy())
        ci = block_bootstrap_ci(p["Y"].to_numpy(), p["alarm"].to_numpy())
        _, pv = skill_test(p["Y"].to_numpy(), p["alarm"].to_numpy())
        split_rows.append({
            "model": name, "n": ev["n"], "base_rate": ev["base_rate"], "alarm_rate": ev["alarm_rate"],
            "hit": ev["hit"], "false_alarm": ev["fa"], "precision": ev["precision"],
            "skill": ev["skill"], "cost": ev["cost"],
            "episodes": len(ep), "episodes_warned": int(ep["warned"].sum()) if len(ep) else 0,
            "median_lead": float(ep.loc[ep["warned"], "lead"].median()) if len(ep) and ep["warned"].any() else np.nan,
            "fa_days_per_year": fa_days / n_years if n_years else np.nan,
            "ci_low": ci[0], "ci_high": ci[2], "p_value": pv,
        })
    split_metrics = pd.DataFrame(split_rows).sort_values("skill", ascending=False)
    split_metrics.to_csv("results/split_metrics.csv", index=False)

    split_out = None
    for name, p in split_preds.items():
        if p.empty:
            continue
        q = p[["date", "Y", "E", "prob", "alarm"]].copy()
        q.columns = ["date", "Y", "E"] + [f"{name}_{c}" for c in ["prob", "alarm"]]
        split_out = q if split_out is None else split_out.merge(q, on=["date", "Y", "E"], how="outer")
    split_out.to_csv("results/split_predictions.csv", index=False)

    rows = []
    year_rows = []
    episode_rows = []
    for name, p in preds.items():
        for period, mask in [("full", pd.Series(True, index=p.index))]:
            y = p.loc[mask, "Y"].to_numpy()
            a = p.loc[mask, "alarm"].to_numpy()
            dates = p.loc[mask, "date"].to_numpy()
            E = p.loc[mask, "E"].to_numpy()
            ev = evaluate(y, a)
            ep, fa_days, n_years = episode_report(dates, E, a)
            ci = block_bootstrap_ci(y, a)
            sk, pv = skill_test(y, a)
            rows.append({
                "model": name, "period": period,
                "n": ev["n"], "base_rate": ev["base_rate"], "alarm_rate": ev["alarm_rate"],
                "hit": ev["hit"], "false_alarm": ev["fa"], "precision": ev["precision"],
                "skill": ev["skill"], "cost": ev["cost"],
                "episodes": len(ep), "episodes_warned": int(ep["warned"].sum()) if len(ep) else 0,
                "median_lead": float(ep.loc[ep["warned"], "lead"].median()) if len(ep) and ep["warned"].any() else np.nan,
                "fa_days_per_year": fa_days / n_years if n_years else np.nan,
                "ci_low": ci[0], "ci_high": ci[2], "p_value": pv,
            })
            if period == "full" and len(ep):
                e2 = ep.copy()
                e2.insert(0, "model", name)
                episode_rows.append(e2)

        # per-year stability
        for year, q in p.groupby(p["date"].dt.year):
            ev = evaluate(q["Y"].to_numpy(), q["alarm"].to_numpy())
            year_rows.append({"model": name, "year": int(year), "hit": ev["hit"],
                              "false_alarm": ev["fa"], "skill": ev["skill"],
                              "alarm_rate": ev["alarm_rate"]})

    metrics = pd.DataFrame(rows)
    metrics.to_csv("results/walkforward_metrics.csv", index=False)
    pd.DataFrame(year_rows).to_csv("results/walkforward_by_year.csv", index=False)
    pd.concat(episode_rows, ignore_index=True).to_csv("results/episodes.csv", index=False)

    cols_show = ["model", "hit", "false_alarm", "skill", "cost", "episodes_warned", "episodes", "p_value", "ci_low", "ci_high"]
    print(f"\nFull period {FIRST_TEST_YEAR}-{LAST_TEST_YEAR}, purged walk-forward:")
    print(metrics[metrics["period"] == "full"][cols_show]
          .round(3).sort_values("skill", ascending=False).to_string(index=False))
    print(f"\nSplit test 20/80 (test from {split_start.date()}):")
    print(split_metrics[cols_show].round(3).to_string(index=False))

    # ---- period sensitivity ------------------------------------------------
    eras = {
        "1998-2004": (1998, 2005),
        "2005-2011": (2005, 2012),
        "2012-2018": (2012, 2019),
        "2019-2025": (2019, 2026),
        "full": (FIRST_TEST_YEAR, LAST_TEST_YEAR + 1),
    }
    rolling = {
        "1998-2007": (1998, 2008),
        "2001-2010": (2001, 2011),
        "2004-2013": (2004, 2014),
        "2007-2016": (2007, 2017),
        "2010-2019": (2010, 2020),
        "2013-2022": (2013, 2023),
        "2016-2025": (2016, 2026),
    }
    period_rows = []
    for name, p in preds.items():
        for label, (lo, hi) in {**eras, **rolling}.items():
            m = (p["date"] >= pd.Timestamp(f"{lo}-01-01")) & (p["date"] < pd.Timestamp(f"{hi}-01-01"))
            y = p.loc[m, "Y"].to_numpy()
            a = p.loc[m, "alarm"].to_numpy()
            if len(y) < 100:
                continue
            ev = evaluate(y, a)
            ep, _, _ = episode_report(p.loc[m, "date"].to_numpy(), p.loc[m, "E"].to_numpy(), a)
            _, pv = skill_test(y, a)
            period_rows.append({"model": name, "period": label, "n": ev["n"],
                                "hit": ev["hit"], "false_alarm": ev["fa"], "skill": ev["skill"],
                                "episodes": len(ep),
                                "episodes_warned": int(ep["warned"].sum()) if len(ep) else 0,
                                "p_value": pv})
    period_metrics = pd.DataFrame(period_rows)
    period_metrics.to_csv("results/period_metrics.csv", index=False)
    piv = period_metrics.pivot(index="model", columns="period", values="skill")
    piv.to_csv("results/period_skill_pivot.csv")
    print("\nSkill by era:")
    print(piv[[c for c in eras if c in piv.columns]].round(3).to_string())
    print("\nSkill by rolling 10-year window:")
    print(piv[[c for c in rolling if c in piv.columns]].round(3).to_string())

    # predictions
    pred_out = None
    for name, p in preds.items():
        q = p[["date", "Y", "E", "prob", "alarm"]].copy()
        q.columns = ["date", "Y", "E"] + [f"{name}_{c}" for c in ["prob", "alarm"]]
        pred_out = q if pred_out is None else pred_out.merge(q, on=["date", "Y", "E"], how="outer")
    pred_out.to_csv("results/walkforward_predictions.csv", index=False)

    # timeline and interpretable tree for the best full-period tree
    fm = metrics[(metrics["period"] == "full") & (metrics["model"].isin(models))]
    best_tree = fm.sort_values("skill", ascending=False).iloc[0]["model"]
    print(f"\nbest tree: {best_tree}")

    fig, axes = plt.subplots(2, 1, figsize=(16, 7), sharex=True)
    for ax, name in zip(axes, [best_tree, "VIX_rule"]):
        q = preds[name]
        ax.fill_between(q["date"], 0, 1, where=q["alarm"] == 1, color="lightgrey", step="mid")
        for day in q.loc[q["E"] == 1, "date"]:
            ax.axvline(day, color="red", linewidth=0.6)
        ax.set_yticks([])
        ax.set_title(f"{name} (grey = alarm, red = extreme day)")
    plt.tight_layout()
    plt.savefig("figures/timeline_walkforward.png", dpi=110)
    plt.close()

    fig, axes = plt.subplots(2, 1, figsize=(16, 5), sharex=True)
    for ax, name in zip(axes, [best_tree, "VIX_rule"]):
        q = split_preds[name]
        ax.fill_between(q["date"], 0, 1, where=q["alarm"] == 1, color="lightgrey", step="mid")
        for day in q.loc[q["E"] == 1, "date"]:
            ax.axvline(day, color="red", linewidth=0.6)
        ax.set_yticks([])
        ax.set_title(f"{name} — split test 20/80 (from {split_start.date()})")
    plt.tight_layout()
    plt.savefig("figures/timeline_split_20_80.png", dpi=110)
    plt.close()

    cols = models[best_tree]
    train = df[df["date"] < split_start].iloc[:-H].dropna(subset=cols + ["Y"])
    c_miss = float(np.clip((1 - train["Y"].mean()) / max(1e-6, train["Y"].mean()), 1.0, 20.0))
    alpha = choose_alpha(train[cols].to_numpy(float), train["Y"].to_numpy(), c_miss)
    tree = make_tree(train[cols].to_numpy(float), train["Y"].to_numpy(), c_miss, alpha)
    with open(f"results/tree_{best_tree}.txt", "w") as fh:
        fh.write(export_text(tree, feature_names=cols, show_weights=True))
    plt.figure(figsize=(16, 9))
    plot_tree(tree, feature_names=cols, class_names=["no crash", "crash"],
              filled=True, impurity=False, fontsize=7)
    plt.title(f"{best_tree} (trained through {train['date'].max().date()})")
    plt.savefig(f"figures/tree_{best_tree}.png", dpi=110, bbox_inches="tight")
    plt.close()

    save_rolling_trees(df, models[best_tree], best_tree, [2000, 2008, 2020, 2025])


if __name__ == "__main__":
    main()
