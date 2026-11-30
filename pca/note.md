# PCA Indicators Dataset

## 1. Dataset Overview

The `pca_selected_indicators.csv` dataset contains five selected
PCA-derived risk indicators for extreme market loss prediction.

PCA was performed on the standardized daily log returns of 50
selected US stocks across 11 sectors. Seven principal components
were retained based on the Kaiser criterion, explaining
approximately 51.91% of the total variance.

A total of 19 candidate indicators were constructed. Their
predictive performance was evaluated using training data only,
based on:

- ROC-AUC: Overall discrimination between extreme-loss and
  non-extreme-loss observations.
- Average Precision (AP): Ability to rank extreme-loss
  observations highly.
- Conditional Probability (CP): Probability of an extreme-loss
  event within the next 20 trading days when the indicator is
  in its highest-risk 20%.

Average Precision was used as the primary selection criterion,
with financial interpretation, conditional probability and
potential information redundancy also considered.

The risk direction of each indicator was determined using
training-period ROC-AUC.

## 2. Description of Indicators

| Indicator | Calculation | Financial Interpretation |
|---|---|---|
| `PC1_vol_5` | 5-day rolling standard deviation of PC1 scores | Short-term systematic market volatility |
| `PC1_vol_20` | 20-day rolling standard deviation of PC1 scores | Persistent systematic market volatility |
| `PC1_sum_20` | 20-day rolling sum of PC1 scores | Cumulative market-factor movement and potential market deterioration |
| `T2_mean_5` | 5-day rolling mean of Hotelling's T² statistic using the seven retained PCs | Persistent abnormal movements within the retained PCA space |
| `SPE` | Sum of squared differences between standardized returns and their PCA reconstruction | Abnormal stock movements unexplained by the retained PCA space |

PC1 represents the general market factor, with a training-period
correlation of approximately 0.945 with S&P 500 daily returns.

Hotelling's T² and SPE provide complementary measures of market
stress by capturing abnormal movements within and outside the
retained PCA space, respectively.

All rolling indicators are calculated using observations up to
and including the current trading day.

## 3. Dataset Period

| Item | Date / Period |
|---|---|
| Original log-return dataset | 1990-01-02 to 2025-10-30 |
| PCA estimation period | 1994-07-08 to 2019-12-31 |
| PCA testing period | 2020-01-01 to 2025-10-30 |
| Expected first complete indicator observation | 1995-01-25 |
| Last indicator observation | 2025-10-30 |

The first 19 PCA observations are excluded because the 20-day
rolling indicators require sufficient historical observations.

The standardization parameters and PCA loadings are estimated
using training data and remain fixed throughout the testing
period.
