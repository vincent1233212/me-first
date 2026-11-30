# PCA Indicators Dataset

## 1. Dataset Overview

The `pca_selected_indicators.csv` dataset contains five selected
PCA-derived risk indicators for extreme market loss prediction.

PCA was performed on the standardized daily log returns of 50
selected US stocks across 11 sectors. Seven principal components
were retained based on the Kaiser criterion, explaining
approximately 51.91% of the total variance.

The five indicators were selected from 19 candidates based on
ROC-AUC, Average Precision (AP), Conditional Probability (CP),
financial interpretation and information redundancy.

Average Precision was used as the primary selection criterion.
The risk direction of each indicator was determined using
training-period ROC-AUC.

## 2. Description of Indicators

| Indicator | Calculation | Financial Interpretation |
|---|---|---|
| `PC1_sum_20` | 20-day rolling sum of PC1 scores | Cumulative market-factor movement; negative values may indicate market deterioration |
| `PC1_vol_5` | 5-day rolling standard deviation of PC1 scores | Short-term systematic market volatility |
| `T2_mean_5` | 5-day rolling mean of Hotelling's T² statistic using the seven retained PCs | Persistent abnormal movements within the retained PCA space |
| `SPE_mean_5` | 5-day rolling mean of the squared PCA reconstruction error | Persistent abnormal stock movements unexplained by the retained PCA space |
| `PC1_share_change` | Change in PC1's explained variance share over 20 trading days, estimated using a 120-day rolling PCA | Changes in market-wide co-movement and systematic risk concentration |

PC1 represents the general market factor, with a training-period
correlation of approximately 0.945 with S&P 500 daily returns.

Hotelling's T² and SPE provide complementary measures of market
stress by capturing abnormal movements within and outside the
retained PCA space, respectively.

PC1 variance share change captures dynamic changes in market
correlation structure that may not be reflected in fixed PCA
scores.

## 3. Important Dates

| Item | Date / Period |
|---|---|
| Original log-return dataset | 1990-01-02 to 2025-10-30 |
| PCA estimation period | 1994-07-08 to 2019-12-31 |
| PCA testing period | 2020-01-01 to 2025-10-30 |
| Expected first complete indicator observation | 1995-01-25 |
| Last indicator observation | 2025-10-30 |

The first 139 observations are excluded because
`PC1_share_change` requires a 120-day rolling PCA window
and an additional 20 trading days for comparison.

The standardization parameters and fixed PCA loadings are
estimated using training data only and remain unchanged
throughout the testing period. Rolling PCA indicators are
calculated separately using historical observations up to
and including the current trading day.
