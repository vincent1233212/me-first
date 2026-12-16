# RMSC4002 project code final version

## How to run
pip install -r requirements.txt
python features.py
python models.py

## Scripts
- features.py: makes data/panel.csv (CRSP) and data/panel_old.csv (50 stocks, Yahoo): EVT, PCA, VIX, credit spread, drawdown. prints VaR breach rates
- models.py: VIX rule, VIX logistic, 6 trees, tree C (8 versions), walk-forward + split test, 2 methods, both labels, 3 data versions. saves results.csv, bridge.csv and figures/ (fig 4.1.1, 5.2.1, 6.2.1). about 3 min

## Data:
- market.csv - CRSP value weighted index return (vwretd), 1946-2025
- stocks.csv - CRSP daily returns of the top 100 stocks (by market cap, last month end), 1988-2025
- universe.csv - top 100 list for each month
- log_returns_v2.csv, prices_adj_close_v2.csv - Yahoo, S&P 500, VIX and 50 stocks (same as data folder)
- VIX_History.csv - Cboe
- DBAA.csv, DGS10.csv - FRED

old data = 50 stock (Yahoo) data, 1998-2025 (2000-2025 for 10% fall)
old range = CRSP data on the same days and start dates as old data
new range = CRSP data, 1993-2025
recal = fit on first 80%, isotonic + cost threshold on last 20%
fixed = fit on all, alarm when p > 1/(1+R), R = 16.7 (10% fall), 5 (extreme)
