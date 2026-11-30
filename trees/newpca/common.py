"""Shared pieces for the rerun with the new PCA indicator set (pca/pca_features_v3.csv, teammate 2026-11-30).

New set: PC1_sum_20, T2_mean_5, PC1_vol_20, SPE_mean_5, PC1_share_change (PC1_vol_5 dropped).
PC1_share_change comes from the teammate's function in pca/pca.ipynb (cell 20), copied verbatim
below; it uses a 120-day rolling window ending on the current day, so it has no look-ahead.
"""
import numpy as np
import pandas as pd

NEW_PCA = ["PC1_sum_20", "T2_mean_5", "PC1_vol_20", "SPE_mean_5", "PC1_share_change"]


# copied verbatim from pca/pca.ipynb, cell 20 (renamed from rolling_pca_features to avoid a name clash)
def teammate_rolling_pca_features(returns, window=120, h=20):
    n, p = returns.shape
    values = returns.to_numpy()
    shares = np.full(n, np.nan)
    vectors = np.full((n, p), np.nan)

    for t in range(window - 1, n):
        sample = values[t - window + 1:t + 1]
        corr = np.corrcoef(sample, rowvar=False)
        eigenvalues, eigenvectors = np.linalg.eigh(corr)
        shares[t] = eigenvalues[-1] / eigenvalues.sum()
        vectors[t] = eigenvectors[:, -1]

    rolling_features = pd.DataFrame(index=returns.index)
    rolling_features['PC1_variance_share'] = shares

    rolling_features['PC1_share_change'] = rolling_features['PC1_variance_share'].diff(h)

    dot_products = (vectors[h:] * vectors[:-h]).sum(axis=1)
    instability = 1 - np.clip(np.abs(dot_products), 0, 1)
    rolling_features['PC1_eigenvector_instability'] = np.r_[np.full(h, np.nan), instability]

    rolling_features['PC1_participation_ratio'] = 1 / (vectors**4).sum(axis=1)

    return rolling_features


def share_change(returns):
    """PC1_share_change for every date of `returns` (stock log returns from 1994-07-08, as the notebook)."""
    return teammate_rolling_pca_features(returns)["PC1_share_change"]
