import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.isotonic import IsotonicRegression

PCA = ["pca_PC1_vol_5", "pca_PC1_vol_20", "pca_PC1_sum_20", "pca_T2_mean_5", "pca_SPE_mean_5"]
EVT = ["evt_xi", "evt_var99", "evt_p3", "evt_exceed20", "evt_ratio20"]
BASE = ["log_VIX", "CS", "DD60"]
TREES = {"PCA_only": PCA, "EVT_only": EVT, "PCA_EVT": PCA + EVT, "VIX_PCA": ["conv_vix"] + PCA,
         "VIX_EVT": ["conv_vix"] + EVT, "VIX_PCA_EVT": ["conv_vix"] + PCA + EVT}
R = {"fall10": 0.10 / 0.006, "extreme": 0.03 / 0.006}

d0 = pd.read_csv("data/panel.csv", parse_dates=["date"])
d1 = pd.read_csv("data/panel_old.csv", parse_dates=["date"])


def labels(d, label):
    d = d.copy()
    if label == "extreme":
        d["Y"] = d.E.rolling(20).max().shift(-20)
    else:
        P = d.P.to_numpy()
        fmin = pd.Series(P[::-1]).rolling(20).min().to_numpy()[::-1]
        y = np.full(len(P), np.nan)
        y[:-20] = (fmin[1:len(P) - 19] / P[:-20] <= 0.9).astype(float)
        d["Y"] = y
        pm = pd.Series(P).rolling(20, min_periods=1).max().shift(1)
        d["E"] = np.where(pm.isna(), np.nan, (P <= 0.9 * pm).astype(float))
    return d


def old_range(d, label):
    d = d[d.date <= "2025-10-30"].copy()
    start = {"evt_xi": "1993-12-13", "evt_var99": "1993-12-13", "evt_p3": "1993-12-13", "evt_ratio20": "1993-12-13",
             "evt_exceed20": "1994-01-11", "pca_PC1_vol_5": "1995-07-11", "pca_T2_mean_5": "1995-07-11",
             "pca_SPE_mean_5": "1995-07-11", "pca_PC1_vol_20": "1995-08-01", "pca_PC1_sum_20": "1995-08-01",
             "DD60": "1990-03-27"}
    for c in start:
        d.loc[d.date < start[c], c] = np.nan
    d.loc[d.date > "2025-10-02", "Y"] = np.nan
    if label == "extreme":
        d.loc[d.date < "1993-12-13", "Y"] = np.nan
    return d


# trees
def cost(y, a, c):
    return (c * np.sum((y == 1) & (a == 0)) + np.sum((y == 0) & (a == 1))) / len(y)


def tree(X, y, c, alpha=0.0):
    return DecisionTreeClassifier(min_samples_leaf=40, min_samples_split=120, max_depth=5, ccp_alpha=alpha,
                                  random_state=0, class_weight={0: 1.0, 1: c}).fit(X, y.astype(int))


def alpha_cv(X, y, c):
    al = tree(X, y, c).cost_complexity_pruning_path(X, y.astype(int)).ccp_alphas
    al = np.unique(al[al > 0])
    if len(al) == 0:
        return 0.0
    if len(al) > 20:
        al = al[np.unique(np.linspace(0, len(al) - 1, 20).astype(int))]
    mid = np.sqrt(al[1:] * al[:-1]) if len(al) > 1 else np.array([])
    grid = np.sort(np.unique(np.concatenate([[1.5 * al.max()], mid, [0.0]])))[::-1]
    n = len(X)
    e = np.floor(np.linspace(n // 2 + 1, n + 1, 4)).astype(int)
    sc = np.zeros((len(grid), 3))
    for i in range(len(grid)):
        for j in range(3):
            tr = np.arange(0, e[j] - 21)
            va = np.arange(e[j] - 1, e[j + 1] - 1)
            if len(tr) < 100 or len(va) < 10:
                sc[i, j] = np.inf
                continue
            sc[i, j] = cost(y[va], tree(X[tr], y[tr], c, grid[i]).predict(X[va]), c)
    return grid[int(np.argmin(np.round(sc.mean(axis=1), 12)))]


class Tree:
    def __init__(self, cols):
        self.cols = cols

    def fit(self, d, c):
        X, y = d[self.cols].to_numpy(float), d.Y.to_numpy()
        self.t = tree(X, y, c, alpha_cv(X, y, c))

    def predict(self, d):
        return self.t.predict_proba(d[self.cols].to_numpy(float))[:, 1]


# tree C
def episodes(L, idx):
    ep = np.full(len(L), np.nan)
    k = np.flatnonzero(L == 1)
    if len(k):
        ep[k] = np.cumsum(np.concatenate([[True], np.diff(idx[k]) >= 20]))
    return ep


def weights(L, idx):
    ep = episodes(L, idx)
    w = np.ones(len(L))
    k = np.flatnonzero(L == 1)
    if len(k):
        e = ep[k].astype(int)
        ne = np.bincount(e)
        w[k] = len(k) / (e.max() * ne[e])
    return w


EPS = np.finfo(float).eps


def inv(eta):
    t = np.where(eta < -30, EPS, np.where(eta > 30, 1 / EPS, np.exp(np.clip(eta, -30, 30))))
    return t / (1 + t)


def dev(y, mu, w):
    f = lambda a, b: np.where(a > 0, a * np.log(np.where(a > 0, a, 1) / b), 0.0)
    return np.sum(2 * w * (f(y, mu) + f(1 - y, 1 - mu)))


def glm(X, y, w):
    mu = (w * y + 0.5) / (w + 1)
    eta = np.log(mu / (1 - mu))
    mu = inv(eta)
    d1 = dev(y, mu, w)
    for it in range(25):
        e = np.exp(np.clip(eta, -30, 30))
        me = np.where(np.abs(eta) > 30, EPS, e / (1 + e) ** 2)
        z = eta + (y - mu) / me
        s = np.sqrt(w * me ** 2 / (mu * (1 - mu)))
        b = np.linalg.lstsq(X * s[:, None], z * s, rcond=None)[0]
        eta = X @ b
        mu = inv(eta)
        d2 = dev(y, mu, w)
        if abs(d2 - d1) / (abs(d2) + 0.1) < 1e-8:
            return b, True, mu
        d1 = d2
    return b, False, mu


def design(d, base, g=None, inter=False):
    X = [np.ones(len(d))]
    if g is not None:
        X.append(g)
    X += [d[b].to_numpy(float) for b in base]
    if inter:
        X += [g * d[b].to_numpy(float) for b in base]
    return np.column_stack(X)


def p(X, b):
    return np.clip(1 / (1 + np.exp(-X @ b)), 1e-4, 1 - 1e-4)


class TreeC:
    def __init__(self, base, cand=None):
        self.base = base
        self.cand = cand
        self.cols = list(dict.fromkeys(base + (cand or [])))
        self.prev = None

    def fit(self, d, c=None):
        L = d.Y.to_numpy()
        idx = d.idx.to_numpy()
        w = weights(L, idx)
        b, ok, mu = glm(design(d, self.base), L, w)
        if not (ok and b[1] > 0) and self.prev is not None:
            b = self.prev
        self.b = self.prev = b
        self.c = None
        if self.cand is None:
            return
        ep = episodes(L, idx)
        e = L - p(design(d, self.base), b)
        n = len(L)
        best = np.inf
        for v in self.cand:
            x = d[v].to_numpy(float)
            for t in np.unique(np.quantile(x, np.arange(1, 10) / 10)):
                g = x > t
                if min(g.sum(), n - g.sum()) < 0.1 * n:
                    continue
                if len(np.unique(ep[(L == 1) & g])) < 3 or len(np.unique(ep[(L == 1) & ~g])) < 3:
                    continue
                sse = 0
                for s in [g, ~g]:
                    sse += np.sum(w[s] * (e[s] - np.sum(w[s] * e[s]) / np.sum(w[s])) ** 2)
                if sse < best:
                    best = sse
                    self.var, self.thr = v, t
        if best == np.inf:
            return
        g = (d[self.var].to_numpy(float) > self.thr).astype(float)
        k = len(self.base)
        for inter in [True, False]:
            X = design(d, self.base, g, inter)
            if np.linalg.matrix_rank(X) < X.shape[1]:
                continue
            b2, ok, mu = glm(X, L, w)
            s1 = b2[2] + b2[2 + k] if inter else b2[2]
            if ok and b2[2] > 0 and s1 > 0 and np.all((mu > 1e-8) & (mu < 1 - 1e-8)):
                self.c, self.inter = b2, inter
                return

    def predict(self, d):
        if self.c is None:
            return p(design(d, self.base), self.b)
        g = (d[self.var].to_numpy(float) > self.thr).astype(float)
        return p(design(d, self.base, g, self.inter), self.c)


def thr(s, y, c):
    best, bt = np.inf, None
    for t in np.unique(np.quantile(s, np.linspace(0, 1, 101))):
        k = cost(y, (s >= t).astype(int), c)
        if k < best:
            best, bt = k, t
    return bt


def iso(s, y):
    if len(np.unique(s)) < 2 or y.sum() < 15 or (1 - y).sum() < 15:
        return None
    return IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(s, y)


def windows(d, cols, years, split):
    if years is None:
        span = [(split, d.date.max() + pd.Timedelta(days=1))]
    else:
        span = [(pd.Timestamp(f"{y}-01-01"), pd.Timestamp(f"{y + 1}-01-01")) for y in years]
    out = []
    for a, b in span:
        tr = d[d.date < a].iloc[:-20].dropna(subset=cols + ["Y"])
        te = d[(d.date >= a) & (d.date < b)].dropna(subset=cols + ["Y"])
        if len(tr) >= 400 and len(te) >= 20 and tr.Y.nunique() == 2:
            out.append((tr, te))
    return out


def run(d, name, method, label, years, split):
    if name == "VIX_rule":
        out = []
        for tr, te in windows(d, ["conv_vix"], years, split):
            if method == "recal":
                cal = tr.iloc[int(len(tr) * 0.8):]
                c = float(np.clip((1 - cal.Y.mean()) / max(1e-6, cal.Y.mean()), 1, 20))
                t = thr(cal.conv_vix.to_numpy(), cal.Y.to_numpy(), c)
            else:
                t = thr(tr.conv_vix.to_numpy(), tr.Y.to_numpy(), R[label])
            out.append(pd.DataFrame({"date": te.date, "Y": te.Y, "E": te.E, "score": te.conv_vix, "prob": np.nan,
                                     "alarm": (te.conv_vix >= t).astype(int)}))
        return pd.concat(out)
    if name in TREES:
        m = Tree(TREES[name])
    elif name == "VIX logistic":
        m = TreeC(["log_VIX"])
    else:
        b, s = name[2:].split("] ")
        base = BASE if b == "VIX+CS+DD60" else ["log_VIX"]
        m = TreeC(base, {"control": base, "PCA": PCA, "EVT": EVT, "PCA+EVT": PCA + EVT}[s])
    out = []
    for tr, te in windows(d, m.cols, years, split):
        if method == "recal":
            k = int(len(tr) * 0.8)
            f, cal = tr.iloc[:k], tr.iloc[k:]
            c = float(np.clip((1 - f.Y.mean()) / max(1e-6, f.Y.mean()), 1, 20))
            m.fit(f, c)
            pc = m.predict(cal)
            ir = iso(pc, cal.Y.to_numpy())
            if ir is not None:
                pc = ir.predict(pc)
            t = thr(pc, cal.Y.to_numpy(), c)
            s = m.predict(te)
            q = ir.predict(s) if ir is not None else s
            a = (q >= t).astype(int)
        else:
            c = float(np.clip((1 - tr.Y.mean()) / max(1e-6, tr.Y.mean()), 1, 20))
            m.fit(tr, c)
            s = m.predict(te)
            q = s / (c - (c - 1) * s) if name in TREES else s
            a = (q > 1 / (1 + R[label])).astype(int)
        out.append(pd.DataFrame({"date": te.date, "Y": te.Y, "E": te.E, "score": s, "prob": q, "alarm": a}))
    return pd.concat(out)


def auc(y, s):
    r = pd.Series(s).rank().to_numpy()
    n1 = (y == 1).sum()
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def ll(y, q):
    q = np.clip(q, 1e-4, 1 - 1e-4)
    return -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))


def sk(y, a):
    return a[y == 1].mean() - a[y == 0].mean()


def warned(E, a):
    k = np.flatnonzero(E == 1)
    if len(k) == 0:
        return 0, 0
    st = [k[0]] + [k[i] for i in range(1, len(k)) if k[i] - k[i - 1] > 20]
    return sum(a[max(0, s - 20):s].any() for s in st), len(st)


def paired(pa, pb):
    x = pa.merge(pb, on=["date", "Y"])
    y = x.Y.to_numpy()
    f = lambda i: [sk(y[i], x.alarm_x.to_numpy()[i]) - sk(y[i], x.alarm_y.to_numpy()[i]),
                   auc(y[i], x.score_x.to_numpy()[i]) - auc(y[i], x.score_y.to_numpy()[i]),
                   ll(y[i], x.prob_y.to_numpy()[i]) - ll(y[i], x.prob_x.to_numpy()[i])]
    rng = np.random.default_rng(0)
    n = len(y)
    nb = int(np.ceil(n / 60))
    dr = []
    for _ in range(1000):
        i = np.concatenate([np.arange(s, min(s + 60, n)) for s in rng.integers(0, n - 60, nb)])[:n]
        if y[i].min() < y[i].max():
            dr.append(f(i))
    dr = np.array(dr)
    return [(np.sum(dr[:, k] <= 0) + 1) / (len(dr) + 1) for k in range(3)]


def cell(args):
    label, version, test, method = args
    d = labels(d0, label)
    years = range(1993, 2026)
    if version != "new range":
        d = old_range(d, label) if version == "old range" else labels(d1, label)
        years = range(2000 if label == "fall10" else 1998, 2026)
        split = pd.Timestamp("2019-05-22")
    else:
        x = d[d.Y.notna()].reset_index(drop=True)
        split = x.date[int(round(0.8 * len(x)))]
    if test == "split":
        years = None
    names = ["VIX_rule"] + list(TREES) + ["VIX logistic"] + [f"C[{b}] {s}" for b in ["VIX+CS+DD60", "VIX"]
                                                              for s in ["control", "PCA", "EVT", "PCA+EVT"]]
    pr = {k: run(d, k, method, label, years, split) for k in names}
    rows = []
    for k in names:
        x = pr[k]
        y, a = x.Y.to_numpy(), x.alarm.to_numpy()
        w, ne = warned(x.E.to_numpy(), a)
        r = {"label": label, "version": version, "test": test, "method": method, "model": k,
             "hit": a[y == 1].mean(), "FA": a[y == 0].mean(), "skill": sk(y, a), "alarm": a.mean(),
             "prec": y[a == 1].mean(), "warned": f"{w}/{ne}", "AUC": auc(y, x.score.to_numpy()),
             "logloss": ll(y, x.prob.to_numpy())}
        if k != "VIX_rule":
            r["p_skill_VIXrule"], r["p_AUC_VIXrule"], _ = paired(x, pr["VIX_rule"])
        if k not in ["VIX_rule", "VIX logistic"]:
            r["p_skill_VIXlog"], r["p_AUC_VIXlog"], r["p_ll_VIXlog"] = paired(x, pr["VIX logistic"])
        rows.append(r)
    return pd.DataFrame(rows)


# bridge
def bridge():
    d = labels(d0, "fall10")
    d["L"] = d.Y
    ok = (d.date >= "1995-08-01") & (d.date <= "2025-10-30") & d[BASE + PCA + EVT].notna().all(axis=1)
    rows = []
    for step in [1, 2, 3, 4]:
        for k in ["C[VIX+CS+DD60] PCA", "VIX logistic"]:
            m = TreeC(BASE, PCA) if k != "VIX logistic" else TreeC(["log_VIX"])
            out = []
            for yr in range(2001, 2026):
                last = d.idx[d.date.dt.year == yr - 1].max()
                tr = d[ok & (d.idx <= last - 20) & d.Y.notna()]
                te = d[ok & (d.date.dt.year == yr) & d.Y.notna()].copy()
                f = tr.iloc[:int(len(tr) * 0.8)] if step >= 2 else tr
                cal = tr.iloc[int(len(tr) * 0.8):]
                m.fit(f)
                te["s"] = m.predict(te)
                te["q"] = te.s
                t = 1 / 17.7
                if step >= 3:
                    pc = m.predict(cal)
                    ir = iso(pc, cal.Y.to_numpy())
                    if ir is not None:
                        te["q"] = np.clip(ir.predict(te.s.to_numpy()), 1e-4, 1 - 1e-4)
                        pc = ir.predict(pc)
                te["a"] = (te.q > t).astype(int)
                if step == 4:
                    c = float(np.clip((1 - f.Y.mean()) / max(1e-6, f.Y.mean()), 1, 20))
                    te["a"] = (te.q >= thr(pc, cal.Y.to_numpy(), c)).astype(int)
                out.append(te)
            x = pd.concat(out)
            y, a = x.Y.to_numpy(), x.a.to_numpy()
            rows.append({"step": step, "model": k, "skill": sk(y, a), "AUC": auc(y, x.s.to_numpy()), "alarm": a.mean()})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    cells = [(l, v, t, m) for l in ["extreme", "fall10"] for v in ["old data", "old range", "new range"]
             for t in ["walk-forward", "split"] for m in ["recal", "fixed"]]
    with ProcessPoolExecutor() as ex:
        res = pd.concat(ex.map(cell, cells))
    res.to_csv("results.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    for k, g in res.groupby(["label", "version", "test", "method"], sort=False):
        print(k)
        print(g.drop(columns=["label", "version", "test", "method"]).round(3).to_string(index=False))
    b = bridge()
    b.to_csv("bridge.csv", index=False)
    print(b.round(3))

    os.makedirs("figures", exist_ok=True)
    col = ["#1f3a63", "#8c8c8c", "#c55a11", "#2a6631"]
    x = res[(res.label == "fall10") & (res.version == "old range") & (res.test == "walk-forward") & (res.method == "fixed")].set_index("model")
    x = x.loc[["VIX_rule", "VIX logistic", "VIX_PCA_EVT", "C[VIX+CS+DD60] PCA"]]
    nm = ["VIX rule", "VIX\nlogistic", "Deep\ntree", "Tree C"]
    fig, ax = plt.subplots(1, 2, figsize=(9, 4))
    for a, v, t, lo, hi in [(ax[0], x.skill, "Alarm skill  (hit − false alarm)", 0, 0.5), (ax[1], x.AUC, "AUC  (ranking; 0.5 = chance)", 0.5, 0.8)]:
        a.bar(nm, v, color=col, width=0.65, zorder=2)
        for i in range(4):
            a.text(i, v.iloc[i] + 0.005, f"{v.iloc[i]:.3f}", ha="center", va="bottom", fontweight="bold", fontsize=11)
        a.set_ylim(lo, hi)
        a.set_title(t, loc="left", fontsize=12)
        a.grid(axis="y", lw=0.6, color="#d0d0d0", zorder=0)
        a.spines[["top", "right"]].set_visible(False)
        a.tick_params(labelsize=11)
    plt.tight_layout()
    plt.savefig("figures/fig5_2_1.png", dpi=150)

    fig, a = plt.subplots(figsize=(8.5, 3.5))
    s1 = b.skill[b.model != "VIX logistic"].to_numpy()
    s2 = b.skill[b.model == "VIX logistic"].to_numpy()
    a.plot(range(4), s1, color=col[3], marker="o", lw=2, label="Tree C  VIX+CS+DD60", zorder=3)
    a.plot(range(4), s2, color=col[1], marker="s", lw=1.5, label="VIX logistic", zorder=3)
    for i in range(4):
        a.text(i, s1[i] + 0.012, f"{s1[i]:.3f}", ha="center", va="bottom", color=col[3], fontweight="bold", fontsize=10)
        a.text(i, s2[i] - 0.012, f"{s2[i]:.3f}", ha="center", va="top", color="#444444", fontsize=10)
    a.set_xticks(range(4), ["Whole\nwindow", "Fit first\n80%", "+ isotonic\ncalibration", "+ cost\nthreshold"])
    a.set_ylim(0.2, 0.505)
    a.set_ylabel("Alarm skill")
    a.grid(axis="y", lw=0.6, color="#d0d0d0", zorder=0)
    a.spines[["top", "right"]].set_visible(False)
    a.legend(frameon=False)
    plt.tight_layout()
    plt.savefig("figures/fig6_2_1.png", dpi=150)

    d = labels(d1, "extreme")
    c = ["conv_vix"] + PCA + EVT
    tr = d[d.date < "2019-05-22"].iloc[:-20].dropna(subset=c + ["Y"])
    X, y = tr[c].to_numpy(float), tr.Y.to_numpy()
    w = float(np.clip((1 - y.mean()) / y.mean(), 1, 20))
    t = tree(X, y, w, alpha_cv(X, y, w)).tree_
    ns = t.n_node_samples
    fig, a = plt.subplots(figsize=(7.5, 2.4))
    a.axis("off")
    a.set_xlim(0, 1)
    a.set_ylim(0, 1)
    for x0, y0, w0, fc in [(0.27, 0.62, 0.46, "white"), (0.05, 0.02, 0.34, "#f8dec6"), (0.61, 0.02, 0.34, "#bcd8ef")]:
        a.add_patch(FancyBboxPatch((x0, y0), w0, 0.3, boxstyle="round,pad=0,rounding_size=0.02", fc=fc, ec="#333333"))
    a.text(0.5, 0.83, f"{c[t.feature[0]]}  ≤  {t.threshold[0]:.2f}", ha="center", va="center", fontweight="bold", fontsize=11)
    a.text(0.5, 0.7, f"samples = {ns[0]:,}   |   class = crash", ha="center", va="center", fontsize=9.5)
    a.text(0.22, 0.23, "class = no crash", ha="center", va="center", fontweight="bold", fontsize=11)
    a.text(0.22, 0.1, f"samples = {ns[1]:,}", ha="center", va="center", fontsize=9.5)
    a.text(0.78, 0.23, "class = crash", ha="center", va="center", fontweight="bold", fontsize=11)
    a.text(0.78, 0.1, f"samples = {ns[2]:,}", ha="center", va="center", fontsize=9.5)
    a.annotate("", (0.22, 0.33), (0.43, 0.61), arrowprops=dict(arrowstyle="-|>", color="#333333"))
    a.annotate("", (0.78, 0.33), (0.57, 0.61), arrowprops=dict(arrowstyle="-|>", color="#333333"))
    a.text(0.3, 0.5, "True", ha="right", va="center", fontsize=10, color="#444444")
    a.text(0.7, 0.5, "False", ha="left", va="center", fontsize=10, color="#444444")
    plt.savefig("figures/fig4_1_1.png", dpi=150, bbox_inches="tight")
