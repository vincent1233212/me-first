#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import joblib
from pathlib import Path
from sklearn.metrics import roc_auc_score, average_precision_score


# In[2]:


data = pd.read_csv('log_returns_v2.csv',parse_dates=['date'])
data = data.set_index('date').sort_index()
returns = data.drop(columns=['^GSPC', '^VIX'])
returns = returns.loc['1994-07-08':]
stock_names = returns.columns


# In[3]:


returns.head()


# In[4]:


x_train = returns.loc[:'2019-12-31'] 
x_test = returns.loc['2020-01-01':]


# In[5]:


scaler = StandardScaler()
z_train = scaler.fit_transform(x_train)
z_test = scaler.transform(x_test)

z_train = pd.DataFrame(z_train)
z_test = pd.DataFrame(z_test)


# In[6]:


corr = x_train.corr()
p = corr.shape[0]
average_corr = (corr.to_numpy().sum()-p)/(p*(p-1))

sns.heatmap(corr,cmap='RdBu_r',center=0,vmin=-1,vmax=1)
plt.title('Correlation Matrix of 50 Selected Stocks')
plt.tight_layout()
plt.show()


# In[7]:


pca = PCA()
pca.fit(z_train)
explained_var = pca.explained_variance_ratio_
cumu_var = np.cumsum(explained_var)
eigenvalue = pca.explained_variance_

plt.bar(range(1,11),explained_var[:10]*100)
plt.xlabel('Principal Component')
plt.ylabel('Explained Variance(%)')
plt.savefig('Explained Var.jpg')
plt.show()


# In[8]:


plt.plot(range(1,11),cumu_var[:10]*100,marker='o')
plt.ylim(0,100)
plt.xlabel('Principal Component')
plt.ylabel('Cumulative Variance')
plt.show()


# In[9]:


pc_no = np.arange(1,len(eigenvalue)+1)
plt.plot(pc_no,eigenvalue,marker = "o")
plt.axhline(y = 1, color = 'orange',label = 'Eigenvalue=1')
plt.xlabel("Principal Component")
plt.ylabel("Eigenvalue")
plt.legend()
plt.show()


# In[10]:


kaiser_count = np.sum(eigenvalue > 1)
print('Number of PCs under Kaiser criterion:',kaiser_count)


# In[11]:


loadings = pd.DataFrame(pca.components_.T, index = stock_names, columns=[f"PC{i}" for i in range(1,51)])


# In[12]:


stock_list = pd.read_csv('stock_list_v2.csv')
sector_map = stock_list.set_index('symbol')['gics_sector']

selected_loading = loadings.iloc[:, :7]
squared_loading = selected_loading**2

sector_contribution = squared_loading.groupby(sector_map).sum() * 100


# In[13]:


sns.heatmap(sector_contribution,cmap='RdBu_r')
plt.title('Sector Contributions to Principal Components (%)')
plt.xlabel('Principal Component')
plt.ylabel('Sector')
plt.tight_layout()
plt.show()


# In[14]:


sns.heatmap(selected_loading,cmap='RdBu_r')
plt.title('Principal Component Loadings')
plt.xlabel('Principal Component')
plt.ylabel('Stock')
plt.tight_layout()
plt.show()


# In[15]:


pc_train = pca.transform(z_train)
pc_train = pc_train[:, :7]
pc_train = pd.DataFrame(pc_train, columns = [f"PC{i}" for i in range(1,8)],index = x_train.index)

pc_test = pca.transform(z_test)
pc_test = pc_test[:, :7]
pc_test = pd.DataFrame(pc_test, columns = [f"PC{i}" for i in range(1,8)],index = x_test.index)


# In[16]:


factor_corr = pd.concat([pc_train,data[['^GSPC', '^VIX']]], axis=1).loc[pc_train.index].corr()
sns.heatmap(factor_corr,annot=True,fmt='.2f',cmap='RdBu_r',center=0)
plt.title('Correlation between PCs and Market Indicators')
plt.show()


# In[17]:


for pc in selected_loading.columns:
    plt.figure(figsize=(14, 4))
    loadings[pc].plot(kind='bar')

    plt.axhline(0, color='black', linewidth=0.8)
    plt.ylabel('Loading')
    plt.title(f'Stock Loadings of {pc}')
    plt.tight_layout()
    plt.show()


# In[18]:


pc_all = pd.concat([pc_train, pc_test]).sort_index()

features = pc_all.copy()
features['PC1_vol_5'] = pc_all['PC1'].rolling(5).std()
features['PC1_vol_20'] = pc_all['PC1'].rolling(20).std()

features['PC1_sum_5'] = pc_all['PC1'].rolling(5).sum()
features['PC1_sum_20'] = pc_all['PC1'].rolling(20).sum()


# In[19]:


features['T2'] = (pc_all.pow(2)/ eigenvalue[:7]).sum(axis=1)
features['T2_mean_5'] = features['T2'].rolling(5).mean()


# In[20]:


z_all = pd.concat([z_train, z_test]).to_numpy()
H = pca.components_[:7].T
z_rec = pc_all.to_numpy() @ H.T + pca.mean_
features['SPE'] = np.sum((z_all - z_rec)**2, axis=1)
features['SPE_mean_5'] = features['SPE'].rolling(5).mean()


# In[21]:


def rolling_pca_features(returns, window=120, h=20):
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


# In[22]:


rolling120 = rolling_pca_features(returns,window=120,h=20)
features = features.join(rolling120)
indicators = features.columns.tolist()


# In[23]:


for indicator in indicators:
    plt.figure(figsize=(14, 4))
    features[indicator].loc['2007':'2009'].plot()
    plt.title(f'{indicator} from 2007 to 2009')
    plt.ylabel(indicator)
    plt.tight_layout()
    plt.show()


# In[24]:


from scipy.stats import genpareto

TRAIN_END = '2019-12-31'
HORIZON = 20

prices = pd.read_csv('prices_adj_close_v2.csv',parse_dates=['date'],usecols=['date', '^GSPC', '^VIX'])
prices = (prices.set_index('date').sort_index().dropna().loc['1990-01-01':TRAIN_END])

loss = -np.log(prices['^GSPC']).diff()


# In[25]:


def rolling_evt_var99(loss, window=1000, refit=20, q=0.95):
    values = loss.to_numpy()
    var99 = np.full(len(values), np.nan)

    for t in range(window-1, len(values), refit):
        sample = values[t-window + 1:t + 1]
        sample = sample[np.isfinite(sample)]

        if len(sample) < 0.8 * window:
            continue

        threshold = np.quantile(sample, q)
        excesses = sample[sample > threshold] - threshold
        xi, _, beta = genpareto.fit(excesses, floc=0)
        p_tail = len(excesses) / len(sample)

        var99[t:t + refit] = (threshold+beta*genpareto.isf(0.01/p_tail,c=xi))
    return pd.Series(var99, index=loss.index)


var99 = rolling_evt_var99(loss)


# In[26]:


previous_var = var99.shift(1)
E = (loss > previous_var).astype(float)
E = E.where(loss.notna() & previous_var.notna())


# In[27]:


target = (E.rolling(HORIZON, min_periods=HORIZON).max().shift(-HORIZON))
future_loss = (loss.rolling(HORIZON, min_periods=HORIZON).max().shift(-HORIZON))
labels = pd.DataFrame({'extreme_loss': target,'future_loss': future_loss})
train_analysis = (features.join(labels).loc[:TRAIN_END].dropna())
train_analysis['extreme_loss'] = (train_analysis['extreme_loss'].astype(int))

print('Baseline probability:', train_analysis['extreme_loss'].mean())


# In[28]:


def evaluate_indicators(analysis, indicators):
    results = []
    y = analysis['extreme_loss'].astype(int)
    baseline = y.mean()

    for indicator in indicators:
        x = analysis[indicator]
        raw_auc = roc_auc_score(y, x)
        direction = 1 if raw_auc >= 0.5 else -1
        score = direction * x

        auc = roc_auc_score(y, score)
        ap = average_precision_score(y, score)

        high_risk = score >= score.quantile(0.8)

        conditional_prob = y[high_risk].mean()

        results.append({
            'Indicator': indicator,
            'Risk_Direction': direction,
            'ROC_AUC': auc,
            'Average_Precision': ap,
            'AP_Lift': ap / baseline,
            'Conditional_Probability': conditional_prob})

    return pd.DataFrame(results).sort_values('Average_Precision', ascending=False).reset_index(drop=True)


indicator_results = evaluate_indicators(train_analysis,indicators)
display(indicator_results.round(4))


# In[29]:


selected_indicators = ['PC1_sum_20','T2_mean_5','PC1_vol_20','SPE_mean_5','PC1_vol_5']

selected_features = features[selected_indicators].dropna()
selected_features.to_csv('pca_selected_indicators.csv', index_label='date')

