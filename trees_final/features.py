import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import genpareto
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

m = pd.read_csv("data/market.csv", parse_dates=["date"])
dates = pd.DatetimeIndex(m.date)
n = len(m)
vw = m.vwretd.to_numpy()
P = np.cumprod(1 + vw)
loss = -np.log1p(vw)


# EVT
def nll(par, y):
    xi, beta = par
    if abs(xi) < 1e-6:
        return len(y) * np.log(beta) + np.sum(y / beta)
    a = 1 + xi * y / beta
    if np.any(a <= 0):
        return 1e10
    return len(y) * np.log(beta) + (1 + 1 / xi) * np.sum(np.log(a))


def grad(x, y):
    g = np.zeros(2)
    lo = [-0.9, 1e-8]
    hi = [1.5, np.inf]
    for i in range(2):
        xu = x.copy()
        xu[i] = min(x[i] + 1e-3, hi[i])
        xd = x.copy()
        xd[i] = max(x[i] - 1e-3, lo[i])
        g[i] = (nll(xu, y) - nll(xd, y)) / (xu[i] - xd[i])
    return g


gp = np.full((n, 3), np.nan)
for t in range(999, n, 20):
    z = loss[t - 999:t + 1]
    u = np.quantile(z, 0.95)
    y = z[z > u] - u
    nu = len(y)
    r = minimize(nll, [0.1, y.mean()], args=(y,), jac=grad, method="L-BFGS-B", bounds=[(-0.9, 1.5), (1e-8, None)],
                 options={"maxcor": 5, "ftol": 1e7 * np.finfo(float).eps, "gtol": 0, "maxiter": 100})
    xi, beta = r.x
    if abs(xi) < 1e-6:
        var99 = u + beta * np.log(nu / 10)
    else:
        var99 = u + beta / xi * ((10 / nu) ** (-xi) - 1)
    b = 1 + xi * (0.03 - u) / beta
    if u >= 0.03:
        p3 = np.mean(z > 0.03)
    elif b <= 0:
        p3 = 0
    else:
        p3 = nu / 1000 * b ** (-1 / xi)
    gp[t:t + 20] = [xi, var99, p3]

prev = np.concatenate([[np.nan], gp[:-1, 1]])
E = np.where(np.isnan(prev), np.nan, (loss > prev).astype(float))

d = pd.DataFrame({"date": dates, "idx": np.arange(1, n + 1), "P": P})
d["E"] = E
d["evt_xi"] = gp[:, 0]
d["evt_var99"] = gp[:, 1]
d["evt_p3"] = gp[:, 2]
d["evt_exceed20"] = pd.Series(E).rolling(20).sum()
d["evt_ratio20"] = pd.Series(loss).rolling(20).max() / gp[:, 1]

# PCA
s = pd.read_csv("data/stocks.csv", parse_dates=["date"])
R = np.log1p(s.pivot(index="date", columns="permno", values="ret").reindex(dates))
uni = pd.read_csv("data/universe.csv")
mem = {k: g.permno.tolist() for k, g in uni.groupby("use_ym")}
col = {p: j for j, p in enumerate(R.columns)}
A = R.to_numpy()
ym = dates.strftime("%Y-%m")
pc1 = np.full(n, np.nan)
t2 = np.full(n, np.nan)
spe = np.full(n, np.nan)
for t in range(250, n, 20):
    if ym[t - 1] not in mem:
        continue
    j = np.array([col[p] for p in mem[ym[t - 1]] if p in col])
    W = A[t - 250:t][:, j]
    k = (~np.isnan(W)).sum(axis=0) >= 238
    j = j[k]
    W = W[:, k]
    mu = np.nanmean(W, axis=0)
    sd = np.nanstd(W, axis=0, ddof=1)
    j, W, mu, sd = j[sd > 0], W[:, sd > 0], mu[sd > 0], sd[sd > 0]
    Z = np.nan_to_num((W - mu) / sd)
    zbar = Z.mean(axis=0)
    lam, V = np.linalg.eigh(np.cov(Z, rowvar=False))
    o = np.argsort(lam)[::-1][:7]
    lam, V = lam[o], V[:, o]
    if V[:, 0].sum() < 0:
        V[:, 0] = -V[:, 0]
    b = slice(t, min(t + 20, n))
    B = np.nan_to_num((A[b][:, j] - mu) / sd) - zbar
    S = B @ V
    pc1[b] = S[:, 0]
    t2[b] = (S ** 2 / lam).sum(axis=1)
    spe[b] = ((B - S @ V.T) ** 2).sum(axis=1)

d["pca_PC1_vol_5"] = pd.Series(pc1).rolling(5).std()
d["pca_PC1_vol_20"] = pd.Series(pc1).rolling(20).std()
d["pca_PC1_sum_20"] = pd.Series(pc1).rolling(20).sum()
d["pca_T2_mean_5"] = pd.Series(t2).rolling(5).mean()
d["pca_SPE_mean_5"] = pd.Series(spe).rolling(5).mean()

# VIX, CS, DD60
v = pd.read_csv("data/VIX_History.csv")
v.index = pd.to_datetime(v.DATE, format="%m/%d/%Y")
d["conv_vix"] = v.CLOSE.reindex(dates).ffill(limit=1).to_numpy()
d.loc[d.date < "1990-01-02", "conv_vix"] = np.nan
d["log_VIX"] = np.log(d.conv_vix)
a = pd.read_csv("data/DBAA.csv", na_values=".", index_col=0, parse_dates=True).iloc[:, 0].dropna()
b2 = pd.read_csv("data/DGS10.csv", na_values=".", index_col=0, parse_dates=True).iloc[:, 0].dropna()
d["CS"] = a.reindex(a.index.union(dates)).ffill().reindex(dates).to_numpy() - b2.reindex(b2.index.union(dates)).ffill().reindex(dates).to_numpy()
d["DD60"] = 1 - P / pd.Series(P).rolling(60).max()

d = d[d.date >= "1990-01-02"]
d.to_csv("data/panel.csv", index=False)

x = d[(d.date >= "1994-01-01") & d.E.notna()]
print("breach rate (CRSP)", x.E.mean())

# old data (50 stocks)
r = pd.read_csv("data/log_returns_v2.csv", parse_dates=["date"])
px = pd.read_csv("data/prices_adj_close_v2.csv", parse_dates=["date"])
px = px[px.date.isin(r.date)].reset_index(drop=True)
L = -np.log(px["^GSPC"]).diff().to_numpy()
n = len(L)
gp = np.full((n, 3), np.nan)
for t in range(999, n, 20):
    z = L[t - 999:t + 1]
    z = z[~np.isnan(z)]
    if len(z) < 800:
        continue
    u = np.quantile(z, 0.95)
    nu = np.sum(z > u)
    xi, _, beta = genpareto.fit(z[z > u] - u, floc=0)
    b = 1 + xi * (0.03 - u) / beta
    if u >= 0.03:
        p3 = np.mean(z > 0.03)
    elif b <= 0:
        p3 = 0
    else:
        p3 = nu / len(z) * b ** (-1 / xi)
    gp[t:t + 20] = [xi, u + beta / xi * ((0.01 * len(z) / nu) ** (-xi) - 1), p3]

prev = pd.Series(gp[:, 1]).shift(1).to_numpy()
E = np.where(np.isnan(L) | np.isnan(prev), np.nan, (L > prev).astype(float))
d = pd.DataFrame({"date": px.date, "idx": np.arange(1, n + 1), "P": px["^GSPC"]})
d["E"] = E
d["evt_xi"] = gp[:, 0]
d["evt_var99"] = gp[:, 1]
d["evt_p3"] = gp[:, 2]
d["evt_exceed20"] = pd.Series(E).rolling(20).sum()
d["evt_ratio20"] = pd.Series(L).rolling(20).max() / gp[:, 1]

st = r.set_index("date").drop(columns=["^GSPC", "^VIX"], errors="ignore").loc["1994-07-08":]
X = st.to_numpy(float)
m = len(X)
pc1 = np.full(m, np.nan)
t2 = np.full(m, np.nan)
spe = np.full(m, np.nan)
for t in range(250, m, 20):
    z = X[t - 250:t]
    if np.isnan(z).any():
        continue
    sc = StandardScaler().fit(z)
    pca = PCA(n_components=7).fit(sc.transform(z))
    if pca.components_[0].sum() < 0:
        pca.components_[0] *= -1
    zb = sc.transform(np.nan_to_num(X[t:t + 20]))
    S = pca.transform(zb)
    pc1[t:t + 20] = S[:, 0]
    t2[t:t + 20] = np.sum(S ** 2 / pca.explained_variance_, axis=1)
    spe[t:t + 20] = np.sum((zb - pca.inverse_transform(S)) ** 2, axis=1)
f = pd.DataFrame({"date": st.index})
f["pca_PC1_vol_5"] = pd.Series(pc1).rolling(5).std()
f["pca_PC1_vol_20"] = pd.Series(pc1).rolling(20).std()
f["pca_PC1_sum_20"] = pd.Series(pc1).rolling(20).sum()
f["pca_T2_mean_5"] = pd.Series(t2).rolling(5).mean()
f["pca_SPE_mean_5"] = pd.Series(spe).rolling(5).mean()
d = d.merge(f, on="date", how="left")

d["conv_vix"] = px["^VIX"]
d["log_VIX"] = np.log(d.conv_vix)
d["CS"] = a.reindex(a.index.union(d.date)).ffill().reindex(d.date).to_numpy() - b2.reindex(b2.index.union(d.date)).ffill().reindex(d.date).to_numpy()
d["DD60"] = 1 - d.P / d.P.rolling(60).max()
d.to_csv("data/panel_old.csv", index=False)

x = d[(d.date >= "1994-01-01") & d.E.notna()]
print("breach rate (S&P 500)", x.E.mean())
