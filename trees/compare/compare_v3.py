"""Side-by-side readout: v3 trees vs the best models of the earlier studies.

Two tests, one scorecard:
  A. walk-forward 1998-2025: saved daily predictions of both studies (no refit),
     results_v3/predictions.csv (v3) and results_walkforward/predictions.csv (old)
  B. single split: train up to 2019 (20-day purge), test 2020-2025, both sides refit here
     - v3 side: walkforward_v3 functions and settings (depth 3, leaf 250, top-20% alarm)
     - old side: copy of the trees.py logic (CV-pruned trees, cost-optimal VIX rule),
       checked against the stored results/classification.csv

Everything here is a READOUT on data seen before; models were picked after seeing results.
Nothing in walkforward_v3.py, trees.py, walkforward.py or their result folders is changed.

Run: python compare/compare_v3.py   (writes compare/results/ and compare/figures/)
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import genpareto  # noqa: F401  (used through wf.rolling_gpd)
from sklearn.tree import DecisionTreeClassifier

HERE = os.path.dirname(os.path.abspath(__file__))
TREES = os.path.dirname(HERE)
ROOT = os.path.dirname(TREES)
sys.path.insert(0, TREES)
import walkforward_v3 as wf  # noqa: E402  (no side effects at import)

OUT = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figures")
H = 20
SPLIT = pd.Timestamp("2020-01-01")

# (key, display name, study)
SHOW = [("B2_vix", "raw VIX (v3 top-20% rule)", "v3"),
        ("B1_persist", "persistence B1 (v3)", "v3"),
        ("T1", "v3 T1: VIX + EVT", "v3"),
        ("T3", "v3 T3: VIX + PCA + EVT", "v3"),
        ("VIX_rule", "old VIX rule (cost-optimal)", "old"),
        ("M3_conv_EVT", "old M3: conv + EVT", "old"),
        ("M4_conv_PCA_EVT_chg", "old M4 chg: conv(chg) + PCA + EVT", "old"),
        ("M5_PCA_only", "old M5: PCA only", "old")]
# teammate's models (branch walk-forward-test, cd78573): no macro, causal rolling PCA, calibrated trees
SHOW_TM = [("TM_VIX_rule", "teammate VIX rule (calibration-slice cost)", "teammate"),
           ("TM_PCA_only", "teammate PCA only", "teammate"),
           ("TM_EVT_only", "teammate EVT only", "teammate"),
           ("TM_PCA_EVT", "teammate PCA + EVT", "teammate"),
           ("TM_VIX_PCA", "teammate VIX + PCA", "teammate"),
           ("TM_VIX_EVT", "teammate VIX + EVT", "teammate"),
           ("TM_VIX_PCA_EVT", "teammate VIX + PCA + EVT", "teammate")]
INCLUDE_TEAMMATE = True             # newpca/compare sets False (the teammate ran only the old PCA set)
NAME = {k: n for k, n, _ in SHOW + SHOW_TM}
REF = "B2_vix"                      # comparator for every difference: raw VIX
SAME_RANKING_AS_REF = ("VIX_rule", "TM_VIX_rule")   # VIX level as score -> AUC identical to raw VIX

# inputs (defaults = the original studies; newpca/compare/compare_newpca.py points them elsewhere)
V3_PRED = os.path.join(TREES, "results_v3/predictions.csv")
OLD_WF_PRED = os.path.join(TREES, "results_walkforward/predictions.csv")
OLD_CLASSIFICATION = os.path.join(TREES, "results/classification.csv")
OLD_PCA_FILE = os.path.join(ROOT, "pca/pca_features_v2.csv")
TM_WF_PRED = os.path.join(TREES, "teammate_wf/results/walkforward_predictions.csv")
TM_SINGLE_PRED = os.path.join(TREES, "teammate_wf/results_single/single_split_predictions.csv")


# =========================================================================== scoring
def boot_skill(draws, y, alarm, keep):
    out = np.full(len(draws), np.nan)
    for d, idx in enumerate(draws):
        idx = idx[keep[idx]]
        yy, aa = y[idx], alarm[idx]
        if (yy == 1).any() and (yy == 0).any():
            out[d] = aa[yy == 1].mean() - aa[yy == 0].mean()
    return out


def scorecard(df, cal_E, test_name):
    """df: one row per test day with Y, fresh, year, row and <model>_score / <model>_alarm."""
    y = df["Y"].to_numpy(float)
    fr = df["fresh"].to_numpy(float) == 1
    yrs = df["year"].to_numpy()
    eps = wf.episodes(np.flatnonzero(cal_E == 1))
    rows = []
    for k, name, study in SHOW:
        s = df[f"{k}_score"].to_numpy(float)
        a = df[f"{k}_alarm"].to_numpy(float)
        cal = np.full(len(cal_E), np.nan)
        cal[df["row"].to_numpy()] = a
        flags = [f for f in wf.warned_flags(eps, cal) if f is not None]
        all_ = wf.skill(y, a)
        fresh = wf.skill(y[fr], a[fr])
        persist_fresh = k == "B1_persist"
        rows.append({
            "test": test_name, "model": k, "name": name, "study": study,
            "auc_all": wf.auc(y, s), "auc_fresh": np.nan if persist_fresh else wf.auc(y[fr], s[fr]),
            "auc_within_year_all": wf.auc_strat(y, s, yrs),
            "auc_within_year_fresh": np.nan if persist_fresh else wf.auc_strat(y[fr], s[fr], yrs[fr]),
            "hit": all_["hit"], "false_alarm": all_["false_alarm"], "skill": all_["skill"],
            "precision": all_["precision"], "alarm_rate": all_["alarm_rate"],
            "skill_fresh": fresh["skill"], "alarm_rate_fresh": fresh["alarm_rate"],
            "episodes_warned": f"{sum(flags)}/{len(flags)}"})
    return pd.DataFrame(rows)


def versus_vix(df, test_name, seed=0):
    """Paired moving-block bootstrap (250-day blocks, 2,000 draws) of model - raw VIX."""
    y = df["Y"].to_numpy(float)
    fr = df["fresh"].to_numpy(float) == 1
    allk = np.ones(len(df), bool)
    draws = wf.block_indices(len(df), seed=seed)
    ref_s, ref_a = df[f"{REF}_score"].to_numpy(float), df[f"{REF}_alarm"].to_numpy(float)
    base = {("auc_all", 0): wf.boot_auc(draws, y, ref_s, allk), ("auc_fresh", 0): wf.boot_auc(draws, y, ref_s, fr),
            ("skill", 0): boot_skill(draws, y, ref_a, allk), ("skill_fresh", 0): boot_skill(draws, y, ref_a, fr)}
    rows = []
    for k, name, study in SHOW:
        if k == REF:
            continue
        s, a = df[f"{k}_score"].to_numpy(float), df[f"{k}_alarm"].to_numpy(float)
        for metric, keep, kind in [("auc_all", allk, "auc"), ("auc_fresh", fr, "auc"),
                                   ("skill", allk, "skill"), ("skill_fresh", fr, "skill")]:
            if (k == "B1_persist" and metric == "auc_fresh") or (k in SAME_RANKING_AS_REF and kind == "auc"):
                continue                     # B1 is constant on fresh days; the VIX rules rank exactly like raw VIX
            mine = wf.boot_auc(draws, y, s, keep) if kind == "auc" else boot_skill(draws, y, a, keep)
            r = wf.summarise_diff(mine, base[(metric, 0)])
            if kind == "auc":
                point = wf.auc(y[keep], s[keep]) - wf.auc(y[keep], ref_s[keep])
            else:
                point = wf.skill(y[keep], a[keep])["skill"] - wf.skill(y[keep], ref_a[keep])["skill"]
            rows.append({"test": test_name, "model": k, "name": name, "metric": metric,
                         "diff_vs_raw_vix": point, "ci_lo": r["ci_lo"], "ci_hi": r["ci_hi"],
                         "p_one_sided": r["p"], "n_valid": r["n_valid"],
                         "reliable": len(df) >= 10 * wf.BLOCK})
    # fewer than ~10 one-year blocks (single split: ~6) -> the non-circular block bootstrap
    # under-samples both ends of the period (2020 and 2025): intervals and p are not reliable
    return pd.DataFrame(rows)


# =========================================================================== shared calendar
def calendar():
    r, prices, stocks = wf.load_history(ROOT)
    lab = wf.make_labels(prices["^GSPC"].to_numpy())
    cal = pd.DataFrame({"date": r["date"], "row": np.arange(len(r)), "E": lab["E"], "Y1": lab["Y1"],
                        "fresh": lab["fresh"]})
    return r, prices, stocks, cal


# =========================================================================== teammate predictions
def teammate_table(path, with_y):
    """Teammate predictions (<model>_prob, <model>_alarm) -> TM_<model>_score / TM_<model>_alarm by date."""
    t = pd.read_csv(path, parse_dates=["date"]).set_index("date")
    keys = [k for k, _, _ in SHOW_TM]
    out = pd.DataFrame(index=t.index)
    if with_y:
        out["Y_tm"] = t["Y"]
    for k in keys:
        out[f"{k}_score"] = t[f"{k[3:]}_prob"]
        out[f"{k}_alarm"] = t[f"{k[3:]}_alarm"]
    return out.dropna()


# =========================================================================== A. walk-forward
def walkforward_table(cal):
    v3 = pd.read_csv(V3_PRED, parse_dates=["date"])
    v3 = v3[v3["label"] == "L1"]
    keys3 = [k for k, _, s in SHOW if s == "v3"]
    sc = v3.pivot(index="date", columns="model", values="score")[keys3].add_suffix("_score")
    al = v3.pivot(index="date", columns="model", values="alarm")[keys3].add_suffix("_alarm")
    base = v3[v3["model"] == "B0_always"].set_index("date")[["year", "Y", "fresh"]]
    a = base.join(sc).join(al)
    old = pd.read_csv(OLD_WF_PRED, parse_dates=["date"])
    keys_o = [k for k, _, s in SHOW if s == "old"]
    o = old.set_index("date")[["Y"] + [f"{k}_prob" for k in keys_o] + [f"{k}_alarm" for k in keys_o]]
    o = o.rename(columns={f"{k}_prob": f"{k}_score" for k in keys_o}).rename(columns={"Y": "Y_old"})
    df = a.join(o, how="inner")
    mism = int((df["Y"] != df["Y_old"]).sum())
    assert mism == 0, f"labels differ on {mism} common days"
    df = df.drop(columns="Y_old")
    if INCLUDE_TEAMMATE:
        df = df.join(teammate_table(TM_WF_PRED, with_y=True), how="inner")
        mism = int((df["Y"] != df["Y_tm"]).sum())
        assert mism == 0, f"teammate labels differ on {mism} common days"
        df = df.drop(columns="Y_tm")
    df = df.reset_index()
    df["row"] = df["date"].map(cal.set_index("date")["row"])
    return df


# =========================================================================== B. single split, v3 side
def single_v3(r, prices, stocks):
    pca = wf.rolling_pca_features(r.set_index("date")[stocks].loc[wf.PCA_START:])
    panel = wf.build_panel(r["date"], prices["^GSPC"].to_numpy(), prices["^VIX"].to_numpy(), pca)
    dates = pd.DatetimeIndex(panel["date"])
    ok = panel["ok"].to_numpy(bool)
    tr, _ = wf.training_rows(dates, SPLIT, ok)
    te = np.flatnonzero((dates >= SPLIT) & ok)
    dtr, dte = panel.iloc[tr], panel.iloc[te]
    out = dte[["date", "year", "row", "Y1", "fresh"]].rename(columns={"Y1": "Y"}).reset_index(drop=True)
    info = {"v3_train": f"{dtr['date'].min().date()} to {dtr['date'].max().date()} ({len(dtr)} days)"}
    for k in ["B2_vix", "B1_persist", "T1", "T3"]:
        res = wf.fit_score(k, dtr, dte, "Y1")
        kind = wf.MODELS[k][0]
        cutoff = np.nan if kind in ("const", "persist") else wf.choose_cutoff(res["s_train"])
        out[f"{k}_score"] = res["s_test"]
        out[f"{k}_alarm"] = wf.alarms_for(k, res["s_test"], cutoff)
        if kind == "tree":
            info[f"{k}_leaves"] = res["model"].get_n_leaves()
        info[f"{k}_cutoff"] = cutoff
    return out, info


# =========================================================================== B. single split, old side (copy of trees.py)
def make_tree(X, y, c_miss=1.0, alpha=0.0):
    return DecisionTreeClassifier(class_weight={0: 1.0, 1: c_miss}, min_samples_leaf=40, min_samples_split=120,
                                  max_depth=5, ccp_alpha=alpha, random_state=0).fit(X, y.astype(int))


def old_cost(y, pred, c_miss):
    return (c_miss * np.sum((y == 1) & (pred == 0)) + np.sum((y == 0) & (pred == 1))) / len(y)


def choose_alpha(X, y, c_miss, folds):
    path = make_tree(X, y, c_miss).cost_complexity_pruning_path(X, y.astype(int))
    alphas = np.unique(path.ccp_alphas[path.ccp_alphas > 0])
    top = 1.5 * alphas.max() if len(alphas) > 0 else 1.0
    middle = np.sqrt(alphas[1:] * alphas[:-1])
    grid = np.sort(np.unique(np.concatenate([[top], middle, [0.0]])))[::-1]
    scores = np.zeros((len(grid), len(folds)))
    for i, alpha in enumerate(grid):
        for j, (tr, va) in enumerate(folds):
            scores[i, j] = old_cost(y[va], make_tree(X[tr], y[tr], c_miss, alpha).predict(X[va]), c_miss)
    return grid[np.argmin(np.round(scores.mean(axis=1), 12))]


def old_features(r, prices):
    """Feature table of trees.py (without the per-stock share S, used only for its regression target)."""
    px = prices[["date", "^GSPC", "^VIX"]].rename(columns={"^GSPC": "spx", "^VIX": "vix"}).reset_index(drop=True)
    ret = np.log(px["spx"]).diff()
    loss = -ret
    gpd = wf.rolling_gpd(loss)
    E = wf.extreme_days(loss, gpd["var99"])
    feat = pd.DataFrame({"date": px["date"], "E": E})
    feat["evt_xi"], feat["evt_var99"], feat["evt_p3"] = gpd["xi"], gpd["var99"], gpd["p3"]
    feat["evt_exceed20"] = pd.Series(E).rolling(20).sum()
    feat["evt_ratio20"] = loss.rolling(20).max() / gpd["var99"]
    pca = pd.read_csv(OLD_PCA_FILE, parse_dates=["date"]).set_index("date")
    feat = feat.join(pca.add_prefix("pca_"), on="date")

    def available_from(df, col, lag):
        z = df.dropna(subset=[col]).copy()
        z["date"] = z["date"] + lag
        return pd.merge_asof(feat[["date"]], z[["date", col]].sort_values("date"), on="date")[col].to_numpy()

    feat["conv_vix"] = px["vix"]
    feat["conv_vix_chg20"] = np.log(px["vix"]).diff(20)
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
    feat["Y"] = pd.Series(E).rolling(H).max().shift(-H)
    return feat


def single_old(r, prices):
    df = old_features(r, prices)
    features = [c for c in df.columns if c.startswith(("conv_", "pca_", "evt_", "macro_", "mchg_"))]
    df = df.dropna(subset=features + ["Y"]).reset_index(drop=True)
    train = df[df["date"] < SPLIT].iloc[:-H].reset_index(drop=True)
    test = df[df["date"] >= SPLIT].reset_index(drop=True)
    y_tr = train["Y"].to_numpy()
    c_miss = (1 - y_tr.mean()) / y_tr.mean()
    n = len(train)
    edges = np.floor(np.linspace(n // 2 + 1, n + 1, 6)).astype(int)
    folds = [(np.arange(0, edges[j] - H - 1), np.arange(edges[j] - 1, edges[j + 1] - 1)) for j in range(5)]
    conv = [f for f in features if f.startswith(("conv_", "macro_"))]
    conv_chg = [f for f in features if f.startswith(("conv_", "mchg_"))]
    pca_cols = [f for f in features if f.startswith("pca_")]
    evt = [f for f in features if f.startswith("evt_")]
    models = {"M3_conv_EVT": conv + evt, "M4_conv_PCA_EVT_chg": conv_chg + pca_cols + evt, "M5_PCA_only": pca_cols}
    out = test[["date", "Y"]].copy()
    ths = np.unique(np.quantile(train["conv_vix"], np.arange(0.50, 0.995, 0.01)))
    th = ths[np.argmin([old_cost(y_tr, (train["conv_vix"] > t).to_numpy().astype(int), c_miss) for t in ths])]
    out["VIX_rule_score"] = test["conv_vix"].to_numpy()
    out["VIX_rule_alarm"] = (test["conv_vix"] > th).astype(int).to_numpy()
    info = {"old_train": f"{train['date'].min().date()} to {train['date'].max().date()} ({len(train)} days)",
            "old_c_miss": c_miss, "old_vix_threshold": th}
    for name, cols in models.items():
        X_tr, X_te = train[cols].to_numpy(float), test[cols].to_numpy(float)
        alpha = choose_alpha(X_tr, y_tr, c_miss, folds)
        tree = make_tree(X_tr, y_tr, c_miss, alpha)
        out[f"{name}_score"] = tree.predict_proba(X_te)[:, list(tree.classes_).index(1)]
        out[f"{name}_alarm"] = tree.predict(X_te).astype(int)
        info[f"{name}_splits"] = tree.tree_.node_count - tree.get_n_leaves()
    return out, info


def replication_check(old):
    """Old-side alarms on the old test days vs the stored results/classification.csv."""
    stored = pd.read_csv(OLD_CLASSIFICATION).set_index("model")
    y = old["Y"].to_numpy(float)
    rows = []
    for k in ["VIX_rule", "M3_conv_EVT", "M4_conv_PCA_EVT_chg", "M5_PCA_only"]:
        m = wf.skill(y, old[f"{k}_alarm"].to_numpy(float))
        rows.append({"model": k, "n_days": len(y), "stored_n": stored.loc[k, "n"],
                     "hit": round(m["hit"], 3), "stored_hit": stored.loc[k, "hit_rate"],
                     "false_alarm": round(m["false_alarm"], 3), "stored_false_alarm": stored.loc[k, "false_alarm_rate"],
                     "skill": round(m["skill"], 3), "stored_skill": stored.loc[k, "skill"]})
    t = pd.DataFrame(rows)
    t["match"] = ((t["n_days"] == t["stored_n"]) & np.isclose(t["hit"], t["stored_hit"], atol=1e-3)
                  & np.isclose(t["false_alarm"], t["stored_false_alarm"], atol=1e-3)
                  & np.isclose(t["skill"], t["stored_skill"], atol=1e-3))
    return t


# =========================================================================== figures
def figures(cards, single):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(FIG, exist_ok=True)
    keys = [k for k, _, _ in SHOW]
    colors = {"v3": "C0", "old": "C1", "teammate": "C2"}
    fig, axes = plt.subplots(2, 2, figsize=(13, 3.0 + 0.7 * len(keys)), sharey="row")
    for j, test in enumerate(["walk-forward 1998-2025", "single split 2020-2025"]):
        c = cards[cards["test"] == test].set_index("model").loc[keys]
        y = np.arange(len(keys))[::-1]
        cl = [colors[s] for s in c["study"]]
        ax = axes[0, j]
        ax.barh(y + 0.2, c["auc_fresh"], height=0.4, color=cl, alpha=0.95, label="fresh days")
        ax.barh(y - 0.2, c["auc_all"], height=0.4, color=cl, alpha=0.45, label="all days")
        ax.axvline(0.5, color="grey", lw=0.8)
        ax.set_xlim(0.3, 0.9)
        ax.set_title(f"{test}: AUC (dark = fresh days, light = all days)", fontsize=9)
        ax = axes[1, j]
        ax.barh(y + 0.2, c["skill_fresh"], height=0.4, color=cl, alpha=0.95)
        ax.barh(y - 0.2, c["skill"], height=0.4, color=cl, alpha=0.45)
        ax.axvline(0, color="grey", lw=0.8)
        ax.set_title(f"{test}: skill = hit - false alarm (dark = fresh, light = all)", fontsize=9)
        for a in axes[:, j]:
            a.set_yticks(y, [NAME[k] for k in keys], fontsize=8)
    title = "v3 (blue) vs old studies (orange)" + (" vs teammate branch (green)" if INCLUDE_TEAMMATE else "")
    fig.suptitle(title + "; readouts on data seen before", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "scorecard.png"), dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(13, 1.5 + 0.38 * len(keys)))
    for i, k in enumerate(keys):
        on = single.loc[single[f"{k}_alarm"] == 1, "date"]
        ax.scatter(on, np.full(len(on), len(keys) - i), marker="|", s=50, lw=0.6,
                   color=colors[dict((a, s) for a, _, s in SHOW)[k]])
    e = single.loc[single["E"] == 1, "date"]
    ax.scatter(e, np.zeros(len(e)), marker="v", s=16, color="k")
    ax.set_yticks(range(len(keys) + 1), ["extreme day (E)"] + [NAME[k] for k in keys][::-1], fontsize=8)
    ax.set_title("single split 2020-2025: alarm days by model", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "single_split_timeline.png"), dpi=130)
    plt.close(fig)


# =========================================================================== main
def main():
    global SHOW
    if INCLUDE_TEAMMATE:
        SHOW = SHOW + SHOW_TM
    warnings.filterwarnings("ignore")
    os.makedirs(OUT, exist_ok=True)
    r, prices, stocks, cal = calendar()
    cal_E = cal["E"].to_numpy(float)

    print("A. walk-forward (saved predictions)", flush=True)
    wfd = walkforward_table(cal)
    print(f"   common days {len(wfd)}: {wfd['date'].min().date()} to {wfd['date'].max().date()}", flush=True)

    print("B. single split (refit)", flush=True)
    s3, info3 = single_v3(r, prices, stocks)
    so, info_o = single_old(r, prices)
    rep = replication_check(so)
    rep.to_csv(os.path.join(OUT, "replication_check.csv"), index=False)
    print(rep.to_string(index=False), flush=True)
    single = s3.merge(so.drop(columns="Y"), on="date", how="inner")
    assert (single["Y"].to_numpy() == so.set_index("date").loc[single["date"], "Y"].to_numpy()).all()
    if INCLUDE_TEAMMATE:
        n0 = len(single)
        single = single.merge(teammate_table(TM_SINGLE_PRED, with_y=False).reset_index(), on="date", how="inner")
        assert len(single) == n0, "teammate single-split predictions miss some test days"
    single["E"] = single["row"].map(cal["E"])
    print(f"   common test days {len(single)}: {single['date'].min().date()} to {single['date'].max().date()}",
          flush=True)

    tests = {"walk-forward 1998-2025": wfd, "single split 2020-2025": single}
    cards = pd.concat([scorecard(d, cal_E, t) for t, d in tests.items()], ignore_index=True)
    vs = pd.concat([versus_vix(d, t) for t, d in tests.items()], ignore_index=True)
    cards.to_csv(os.path.join(OUT, "scorecard.csv"), index=False)
    vs.to_csv(os.path.join(OUT, "vs_raw_vix.csv"), index=False)
    single.to_csv(os.path.join(OUT, "single_split_predictions.csv"), index=False)
    with open(os.path.join(OUT, "run_info.txt"), "w") as f:
        for d in (info3, info_o):
            for k, v in d.items():
                f.write(f"{k}: {v}\n")
        f.write(f"walk-forward common days: {len(wfd)}\nsingle split common test days: {len(single)}\n")
    figures(cards, single)
    pd.set_option("display.width", 220)
    print(cards.drop(columns=["name"]).round(3).to_string(index=False))
    print(vs.drop(columns=["name"]).round(3).to_string(index=False))
    print(open(os.path.join(OUT, "run_info.txt")).read())


if __name__ == "__main__":
    main()
