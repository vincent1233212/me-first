import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import genpareto
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

warnings.filterwarnings("ignore")

os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.makedirs("data", exist_ok=True)
os.makedirs("results_simple", exist_ok=True)
os.makedirs("figures_simple", exist_ok=True)

ROOT = ".."
H = 20
FIRST_TEST_YEAR = 1998          # 250-day rolling PCA warm-up from 1994-07
LAST_TEST_YEAR = 2025
PCA_WINDOW = 250
PCA_REFIT = 20
GPD_WINDOW = 1000
GPD_REFIT = 20
MIN_LEAF = 100
MAX_DEPTH = 3
ALARM_QUANTILE = 0.80           # alarm on the top 20% of training days


# ---------------------------------------------------------------------------
# Crash label
# ---------------------------------------------------------------------------
def rolling_gpd(losses, window=GPD_WINDOW, refit=GPD_REFIT, q=0.95):
    x = np.asarray(losses, dtype=float)
    n = len(x)
    out = np.full(n, np.nan)
    for t in range(window - 1, n, refit):
        z = x[t - window + 1:t + 1]
        z = z[~np.isnan(z)]
        if len(z) < 0.8 * window:
            continue
        u = np.quantile(z, q)
        n_u = np.sum(z > u)
        xi, _, beta = genpareto.fit(z[z > u] - u, floc=0)
        out[t:t + refit] = u + beta / xi * ((0.01 * len(z) / n_u) ** (-xi) - 1)
    return out


def extreme_days(losses, var99):
    loss = pd.Series(losses, dtype=float)
    var_yesterday = pd.Series(var99, dtype=float).shift(1)
    e = (loss > var_yesterday).astype(float)
    e[loss.isna() | var_yesterday.isna()] = np.nan
    return e.to_numpy()


# ---------------------------------------------------------------------------
# Causal rolling PCA
# ---------------------------------------------------------------------------
def rolling_pca_features(returns, window=PCA_WINDOW, refit=PCA_REFIT, n_components=7):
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
        if pca.components_[0].sum() < 0:      # keep PC1 in the market direction
            pca.components_[0] *= -1.0

        block = X[t:t + refit]
        zb = scaler.transform(np.nan_to_num(block, nan=0.0))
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
# Data
# ---------------------------------------------------------------------------
def build_features():
    stock_ret = pd.read_csv(os.path.join(ROOT, "data/log_returns_v2.csv"), parse_dates=["date"])
    prices = pd.read_csv(os.path.join(ROOT, "data/prices_adj_close_v2.csv"), parse_dates=["date"])
    prices = prices[prices["date"].isin(stock_ret["date"])]
    prices = prices[["date", "^GSPC", "^VIX"]].rename(
        columns={"^GSPC": "spx", "^VIX": "vix"}).reset_index(drop=True)

    ret = np.log(prices["spx"]).diff()
    loss = -ret
    var99 = rolling_gpd(loss)
    E = extreme_days(loss, var99)

    feat = pd.DataFrame({"date": prices["date"], "E": E})
    feat["evt_var99"] = var99
    feat["evt_ratio20"] = loss.rolling(20).max().to_numpy() / var99
    feat["evt_exceed20"] = pd.Series(E).rolling(20).sum().to_numpy()

    stocks = [c for c in stock_ret.columns if c not in ["date", "^GSPC", "^VIX"]]
    pca = rolling_pca_features(stock_ret.set_index("date")[stocks].loc["1994-07-08":])
    pca = pca.add_prefix("pca_")
    feat = feat.join(pca, on="date")
    print("rolling PCA:", pca.dropna().index.min().date(), "to", pca.index.max().date())

    feat["conv_vix"] = prices["vix"]
    feat["Y"] = feat["E"].rolling(H).max().shift(-H)
    feat.to_csv("data/features_simple.csv", index=False, na_rep="NA", date_format="%Y-%m-%d")
    return feat[feat["Y"].notna()].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Walk-forward
# ---------------------------------------------------------------------------
def walk_forward(df, cols, years):
    rows = []
    for year in years:
        start = pd.Timestamp(f"{year}-01-01")
        end = pd.Timestamp(f"{year + 1}-01-01")
        train = df[df["date"] < start].iloc[:-H].dropna(subset=cols + ["Y"])
        test = df[(df["date"] >= start) & (df["date"] < end)].dropna(subset=cols + ["Y"])
        if len(train) < 400 or len(test) < 20 or train["Y"].nunique() < 2:
            continue

        tree = DecisionTreeClassifier(
            max_depth=MAX_DEPTH, min_samples_leaf=MIN_LEAF,
            class_weight="balanced", random_state=0)
        tree.fit(train[cols].to_numpy(float), train["Y"].to_numpy().astype(int))

        p_train = tree.predict_proba(train[cols].to_numpy(float))[:, 1]
        thr = np.quantile(p_train, ALARM_QUANTILE)
        p_test = tree.predict_proba(test[cols].to_numpy(float))[:, 1]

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
        thr = np.quantile(train["conv_vix"].to_numpy(), ALARM_QUANTILE)
        rows.append(pd.DataFrame({
            "date": test["date"].to_numpy(),
            "Y": test["Y"].to_numpy(),
            "E": test["E"].to_numpy(),
            "prob": test["conv_vix"].to_numpy(),
            "alarm": (test["conv_vix"] >= thr).astype(int),
        }))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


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
    return {"n": len(y), "base_rate": float(np.mean(y)), "hit": hit, "false_alarm": fa,
            "skill": hit - fa, "precision": tp / (tp + fp) if tp + fp else np.nan,
            "alarm_rate": float(np.mean(alarm))}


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
        return pd.DataFrame()
    rows = []
    for s, e in spans:
        before = alarm[max(0, s - H):s]
        first = np.flatnonzero(before == 1)
        rows.append({"start": pd.Timestamp(dates[s]), "end": pd.Timestamp(dates[e]),
                     "warned": bool(len(first)), "lead": int(len(before) - first[0]) if len(first) else np.nan})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    df = build_features()
    print(f"rows: {len(df)}  {df['date'].min().date()} to {df['date'].max().date()}")

    vix = ["conv_vix"]
    pca_cols = [c for c in df.columns if c.startswith("pca_")]
    evt = ["evt_ratio20", "evt_var99", "evt_exceed20"]

    models = {
        "PCA_only": pca_cols,
        "EVT_only": evt,
        "PCA_EVT": pca_cols + evt,
        "VIX_PCA_EVT": vix + pca_cols + evt,
    }
    print("models:", ["VIX_rule"] + list(models))

    years = range(FIRST_TEST_YEAR, LAST_TEST_YEAR + 1)
    preds = {"VIX_rule": walk_forward_vix(df, years)}
    for name, cols in models.items():
        print(f"walk-forward: {name}")
        preds[name] = walk_forward(df, cols, years)

    rows, year_rows = [], []
    for name, p in preds.items():
        ev = evaluate(p["Y"].to_numpy(), p["alarm"].to_numpy())
        ep = episode_report(p["date"].to_numpy(), p["E"].to_numpy(), p["alarm"].to_numpy())
        rows.append({"model": name, **ev, "episodes": len(ep),
                     "episodes_warned": int(ep["warned"].sum()) if len(ep) else 0})
        for year, q in p.groupby(p["date"].dt.year):
            e2 = evaluate(q["Y"].to_numpy(), q["alarm"].to_numpy())
            year_rows.append({"model": name, "year": int(year), "hit": e2["hit"],
                              "false_alarm": e2["false_alarm"], "skill": e2["skill"],
                              "alarm_rate": e2["alarm_rate"]})

    metrics = pd.DataFrame(rows).sort_values("skill", ascending=False)
    metrics.to_csv("results_simple/metrics.csv", index=False)
    pd.DataFrame(year_rows).to_csv("results_simple/by_year.csv", index=False)

    pred_out = None
    for name, p in preds.items():
        q = p[["date", "Y", "E", "prob", "alarm"]].copy()
        q.columns = ["date", "Y", "E"] + [f"{name}_{c}" for c in ["prob", "alarm"]]
        pred_out = q if pred_out is None else pred_out.merge(q, on=["date", "Y", "E"], how="outer")
    pred_out.to_csv("results_simple/predictions.csv", index=False)

    print("\nFull walk-forward 1998-2025:")
    print(metrics[["model", "n", "base_rate", "hit", "false_alarm", "precision", "skill",
                   "alarm_rate", "episodes_warned", "episodes"]].round(3).to_string(index=False))

    tm = metrics[metrics["model"].isin(models)]
    best_tree = tm.iloc[0]["model"]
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
    plt.savefig("figures_simple/timeline.png", dpi=110)
    plt.close()

    # illustrative tree: trained through 2019 with the same settings
    cols = models[best_tree]
    train = df[df["date"] < pd.Timestamp("2020-01-01")].iloc[:-H].dropna(subset=cols + ["Y"])
    tree = DecisionTreeClassifier(
        max_depth=MAX_DEPTH, min_samples_leaf=MIN_LEAF,
        class_weight="balanced", random_state=0)
    tree.fit(train[cols].to_numpy(float), train["Y"].to_numpy().astype(int))
    with open(f"results_simple/tree_{best_tree}.txt", "w") as fh:
        fh.write(export_text(tree, feature_names=cols, show_weights=True))
    plt.figure(figsize=(14, 7))
    plot_tree(tree, feature_names=cols, class_names=["no crash", "crash"],
              filled=True, impurity=False, fontsize=9)
    plt.title(f"{best_tree} (trained through 2019)")
    plt.savefig(f"figures_simple/tree_{best_tree}.png", dpi=110, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    main()
