# US Retail Sales Forecasting: SARIMA vs ETS vs Prophet

## Overview

End-to-end time series forecasting project on 34 years of US monthly retail
sales data sourced from the Federal Reserve Economic Data (FRED) API. Three
models are trained and evaluated on a 23-month holdout period: SARIMA,
Exponential Smoothing (ETS), and Facebook Prophet. Recession indicators and
a COVID-19 shock dummy are included as external covariates. SARIMA achieves
0.62% MAPE over the full forecast horizon with 100% prediction interval
coverage.

---

## Dataset

**Source:** Federal Reserve Economic Data (FRED), St. Louis Fed
**No login or API key required** -- data pulled directly via `pandas_datareader`

| Series ID | Description | Frequency |
|---|---|---|
| RSXFS | Advance Retail Sales: Retail Trade (main series) | Monthly |
| USREC | NBER recession indicator (0/1) | Monthly |
| UMCSENT | University of Michigan consumer sentiment | Monthly |
| CPIAUCSL | Consumer Price Index (for real sales calculation) | Monthly |

- Date range: January 1992 to April 2026 (411 observations)
- Units: Millions of dollars, seasonally adjusted
- License: Public domain, citation requested

---

## Key Findings

### Model comparison (test period: May 2024 to April 2026, 23 months)

| Model | MAE | RMSE | MAPE | 95% CI Coverage |
|---|---|---|---|---|
| SARIMA(0,1,0)(0,1,1,12) | $3,901M | $5,529M | 0.62% | 100% |
| ETS (AAdA) | $17,726M | $20,421M | 2.81% | N/A |
| Prophet | $22,473M | $23,126M | 3.60% | 39% |

SARIMA wins by a wide margin. A MAPE under 5% is generally considered good
for macroeconomic forecasting -- 0.62% over a 23-month horizon is
production-grade accuracy.

### Per-horizon accuracy degradation

| Model | Months 1-6 | Months 7-12 | Months 13-23 |
|---|---|---|---|
| SARIMA | $3,108M | $4,273M | $4,130M |
| ETS | $6,274M | $15,682M | $25,086M |
| Prophet | $19,303M | $18,529M | $26,353M |

SARIMA degrades gracefully. ETS deteriorates sharply beyond 6 months as its
damped trend pulls forecasts down while actual sales kept growing. Prophet
overshoots from month 1 due to aggressive post-COVID trend extrapolation.

### SARIMA residual diagnostics

Ljung-Box test confirms SARIMA residuals are white noise at both lag 12
(p=0.24) and lag 24 (p=0.67) -- no remaining autocorrelation structure.
The model extracted all available signal from the training data.

---

## EDA Findings

**Stationarity:** Series is non-stationary in levels (ADF p=0.9977) and
stationary after first differencing (ADF p=0.0000), confirming d=1 for
SARIMA.

**Decomposition:** Clean additive trend with stable seasonal amplitude.
Seasonality is consistent across the full 34-year window. COVID-19 shock
(March-June 2020) is visible as a large residual outlier.

**Consumer sentiment:** UMich sentiment drops precede retail sales drops
at all three recessions (2001, 2008, 2020), validating it as a useful
leading indicator covariate.

**Recessions:** Three NBER recession periods are clearly visible in the
data: dot-com bust (2001), financial crisis (2008-2009), and COVID-19
(2020). Each shows a distinct V-shaped recovery pattern in retail sales.

---

## Methodology

### 1. Data collection

Four FRED series are pulled programmatically via `pandas_datareader` and
merged on monthly frequency. A COVID dummy is added manually covering
March-June 2020.

### 2. EDA and decomposition

- ADF stationarity test on levels and first differences
- Additive seasonal decomposition (period=12)
- ACF/PACF on first-differenced series to inform SARIMA order selection
- Year-over-year growth rate plot with recession shading

### 3. Train/test split

- Training: January 1992 to April 2024 (388 months)
- Test: May 2024 to April 2026 (23 months, ~2 full seasonal cycles)

### 4. Models

**SARIMA** -- fitted via `pmdarima.auto_arima` with stepwise AIC
minimization. Selected order: (0,1,0)(0,1,1,12). Recession and COVID
dummies included as exogenous regressors. The airline model structure
(double differencing + seasonal MA) is well-suited to stable trended
seasonal series.

**ETS** -- fitted via `statsmodels.ETSModel` with additive error,
additive damped trend, and additive seasonality (AAdA). Damped trend
selected to prevent over-extrapolation. Smoothing level = 0.87
(high recency weighting), smoothing trend = 0.02 (slow trend updates).

**Prophet** -- fitted via `prophet` with additive seasonality mode,
yearly seasonality enabled, recession and COVID shock as additional
regressors. 95% prediction intervals generated via posterior sampling.

### 5. Evaluation

Primary metrics: MAE, RMSE, MAPE, and prediction interval coverage.
Per-horizon breakdown (months 1-6, 7-12, 13-23) shows accuracy
degradation over the forecast horizon for each model.

---

## Why SARIMA Won

US retail sales has an exceptionally stable structure: consistent upward
trend plus fixed monthly seasonality with amplitude that barely changes
over 34 years. The simplest differencing model (airline model) captures
this without overfitting. ETS and Prophet are more flexible but that
flexibility works against them -- both try to adapt to the post-COVID
spending acceleration and either plateau too early (ETS) or extrapolate
it too aggressively (Prophet).

Prophet's 39% prediction interval coverage is particularly revealing. A
95% CI should contain the actual value 95% of the time. The fact that it
only covers 39% of test observations means the model is confidently wrong
-- it places narrow intervals around forecasts that systematically miss
the actual values.

---

## Plots

| File | Description |
|---|---|
| plots/eda_overview.png | Retail sales, consumer sentiment, YoY growth rate |
| plots/decomposition.png | Additive seasonal decomposition (trend, seasonal, residual) |
| plots/acf_pacf.png | ACF and PACF of first-differenced series |
| plots/forecast_comparison.png | All three model forecasts vs actual with CI |
| plots/residual_diagnostics.png | SARIMA residual time plot, distribution, ACF, actual vs predicted |

---

## Limitations

**No tariff or trade policy features.** The 2025-2026 period includes
significant tariff announcements and trade policy uncertainty not captured
by any of the three models. This partly explains why all models underestimate
sales in late 2025 and early 2026 as stimulus-driven front-loading inflated
retail demand.

**Seasonally adjusted series.** RSXFS is already seasonally adjusted by the
Census Bureau. Using the unadjusted series (RSXFSN) would give models
more seasonal structure to learn and is worth exploring as an extension.

**No ensemble.** A simple average or weighted combination of SARIMA and ETS
forecasts may outperform either individually. SARIMA dominates here but an
ensemble is more robust across different economic regimes.

**COVID shock dummy is approximate.** The March-June 2020 dummy captures the
initial shock but not the uneven recovery across retail categories (e-commerce
vs in-store). A category-level disaggregated model would handle this better.

---

## Repository Structure
us_retail_forecast/
├── notebooks/
│   └── timeseries.ipynb          -- full end-to-end pipeline
├── plots/
│   ├── eda_overview.png
│   ├── decomposition.png
│   ├── acf_pacf.png
│   ├── forecast_comparison.png
│   └── residual_diagnostics.png
├── data/
│   └── fred_data.csv             -- cached FRED data (git-tracked, public domain)
└── README.md


---

## Environment Setup

```bash
pip install pandas numpy matplotlib statsmodels pmdarima \
    prophet pandas-datareader scikit-learn
```

Tested on Python 3.10, statsmodels 0.14.x, pmdarima 2.x, prophet 1.x.
Full pipeline runtime: under 10 minutes on any laptop.

---

## Reproducing the Results

```python
import pandas_datareader.data as web
import pandas as pd

start = "1992-01-01"
retail    = web.DataReader("RSXFS",    "fred", start)
recession = web.DataReader("USREC",    "fred", start)
sentiment = web.DataReader("UMCSENT",  "fred", start)
cpi       = web.DataReader("CPIAUCSL", "fred", start)

df = pd.concat([retail, recession, sentiment, cpi], axis=1)
df.columns = ["retail_sales", "recession", "sentiment", "cpi"]
df = df.resample("MS").last().dropna()
df["covid_shock"] = ((df.index >= "2020-03-01") &
                     (df.index <= "2020-06-01")).astype(int)
```

All subsequent steps are in `notebooks/timeseries.ipynb`.

---

## Key Libraries

| Library | Purpose |
|---|---|
| pandas_datareader | FRED API data pull |
| statsmodels | ETS model, ADF test, seasonal decomposition, Ljung-Box |
| pmdarima | auto_arima for SARIMA order selection |
| prophet | Facebook Prophet forecasting |
| scikit-learn | MAE, RMSE evaluation metrics |
| matplotlib | All visualizations |

---

## Citation

U.S. Census Bureau, Advance Retail Sales: Retail Trade [RSXFS],
retrieved from FRED, Federal Reserve Bank of St. Louis;
https://fred.stlouisfed.org/series/RSXFS

University of Michigan, University of Michigan: Consumer Sentiment [UMCSENT],
retrieved from FRED, Federal Reserve Bank of St. Louis;
https://fred.stlouisfed.org/series/UMCSENT

---

## Author

Deveshree Mohile
M.S. Data Science, Arizona State University (GPA 3.5, May 2026)
github.com/devmohile
