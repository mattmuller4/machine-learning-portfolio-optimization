# Statistical Learning versus Deep Learning for Portfolio Optimization

A controlled comparison of traditional forecasting, regularized regression, and recurrent neural networks for monthly return prediction and mean-variance portfolio optimization.

**Course:** CPE 595, Applied Machine Learning | Stevens Institute of Technology | Fall 2026

**Authors:** Andrew Karnbad, Matthew Muller, and Mauro Alvarado

## Research question

Does a more complex stock-return forecasting model improve out-of-sample prediction accuracy and the risk-adjusted performance of a portfolio?

This project compares five return forecasting models while keeping the portfolio construction framework, stock universe, covariance estimation method, and evaluation periods aligned. The study evaluates both prediction errors and simulated portfolio performance rather than assuming that lower prediction error produces better portfolios.

## Data and feature engineering

- **Universe:** 24 U.S. large-cap stocks across technology, healthcare, financials, consumer staples, energy, and industrials.
- **Market reference:** SPY (excluded from the investable stock universe).
- **Data:** daily adjusted closing prices, January 2015 through the October 2026 evaluation cutoff, obtained through [yfinance](https://github.com/ranaroussi/yfinance).
- **Modeling panel:** 3,096 stock-month observations, with eight predictors and next-month stock return as the target.

| Predictor | Lookback (trading days) |
|---|---:|
| 1-month momentum | 21 |
| 3-month momentum | 63 |
| 6-month momentum | 126 |
| 12–1 month momentum | 252 to 21 |
| Relative strength index (RSI) | 14 |
| Realized volatility | 21 |
| Market beta (relative to SPY) | 252 |
| Idiosyncratic volatility | 252 |

Daily features are aligned to month-end, with next-month realized returns as the response. Rows with insufficient historical data or invalid inputs are excluded.

## Methodology

```mermaid
flowchart TD
    A[Daily adjusted prices] --> B[Technical and risk features]
    B --> C[Monthly stock panel]
    C --> D[Expanding-window validation]
    D --> E[Historical mean / Ridge / Lasso / Elastic Net / LSTM]
    E --> F[Next-month return forecasts]
    F --> H[Constrained Markowitz optimizer]
    A --> G[Rolling Ledoit-Wolf covariance]
    G --> H
    H --> I[Monthly portfolio backtest]
    F --> J[RMSE, MAE, R-squared]
    I --> K[Return, volatility, Sharpe, drawdown, turnover]
```

### Forecasting models

| Model | Selected configuration |
|---|---|
| Historical mean | 36-month rolling average |
| Ridge regression | Alpha = 100 |
| Lasso regression | Alpha = 0.01 |
| Elastic Net | Alpha = 0.01, L1 ratio = 0.8 |
| LSTM | 12-month input sequence, 8 units, dropout = 0.5 |

The three linear models use StandardScaler pipelines fitted on each outer training fold. Regression tuning evaluated 21 configurations across eight annual folds (168 fits). The LSTM uses a single recurrent layer, dropout, and a linear output; six architecture configurations were evaluated. Its training procedure selects an epoch count using an inner chronological holdout before refitting on the full outer training set.

### Chronological evaluation

- Initial training window: target months in 2016–2017.
- Validation: eight expanding annual folds, 2018–2025 (2,304 predictions per model).
- Held-out testing: January–October 2026 (240 predictions per model). Tuned regression and LSTM models were fitted on pre-2026 targets once; the historical-mean baseline updates with returns available at each forecast date.

The use of target months and chronological splits is intended to prevent training on future return labels. The original evaluation cutoff is fixed to October 2026.

### Portfolio construction

Forecasted next-month returns are passed into a common Markowitz optimizer. A 252-trading-day rolling Ledoit-Wolf shrinkage covariance estimate is converted to monthly units using a factor of 21.

The SLSQP optimization maximizes estimated return divided by volatility, with a zero risk-free rate and the following constraints:

- Fully invested portfolio: weights sum to 1.
- Long-only: no negative weights.
- Maximum position: 20% per stock.
- If all predicted returns are non-positive, use the minimum-variance objective instead.

Portfolios are rebalanced monthly and compared with an equal-weight portfolio of the same 24 stocks and SPY. Simulated performance excludes transaction costs.

## Forecasting results

Reported results from Table VII of the final team report:

| Model | Validation RMSE | Test RMSE | Test MAE | Test R² |
|---|---:|---:|---:|---:|
| Historical mean (36m) | 7.9964% | 10.497% | 8.049% | -0.0672 |
| Ridge | 7.9706% | 10.301% | 7.856% | -0.0275 |
| Lasso | 7.9029% | **10.209%** | **7.740%** | -0.0094 |
| Elastic Net | **7.9005%** | 10.212% | 7.754% | -0.0100 |
| LSTM | 8.1294% | 10.410% | 7.886% | -0.0495 |

Elastic Net recorded the lowest validation RMSE, while Lasso recorded the lowest test RMSE and MAE. Differences between the two were very small. Lasso reduced all eight predictor coefficients to zero, leaving an intercept-only forecast. Elastic Net retained only realized volatility, while Ridge retained all predictors.

Every model had negative held-out R², indicating greater squared prediction error than the constant observed test-mean reference. This result suggests limited out-of-sample forecasting power in this experiment.

## Portfolio performance

### Validation (2018–2025, 96 months)

| Strategy | Annualized return | Annualized volatility | Sharpe ratio | Maximum drawdown | Avg. monthly turnover |
|---|---:|---:|---:|---:|---:|
| SPY | 14.21% | 16.45% | **0.894** | -23.93% | 0.0% |
| Equal weight | 13.25% | 17.11% | 0.815 | -24.83% | 0.0% |
| Historical mean (36m) | 8.82% | 14.98% | 0.639 | -18.97% | 16.4% |
| Ridge | 9.34% | 19.39% | 0.557 | -23.86% | 51.1% |
| Lasso | 10.73% | 13.88% | 0.805 | -14.70% | 15.9% |
| Elastic Net | 11.13% | 14.17% | 0.817 | -14.70% | 23.9% |
| LSTM | 8.01% | 16.21% | 0.557 | -23.10% | 30.9% |

### Held-out test (January–October 2026, 10 months)

| Strategy | Annualized return | Annualized volatility | Sharpe ratio | Maximum drawdown | Avg. monthly turnover |
|---|---:|---:|---:|---:|---:|
| SPY | 14.18% | 14.62% | 0.976 | -5.76% | 0.0% |
| Equal weight | 30.28% | 12.73% | **2.157** | -4.27% | 0.0% |
| Historical mean (36m) | 17.41% | 10.19% | 1.632 | -3.77% | 14.6% |
| Ridge | 32.42% | 18.22% | 1.639 | -5.81% | 47.8% |
| Lasso | 26.88% | 14.18% | 1.759 | -4.68% | 9.5% |
| Elastic Net | 27.34% | 13.89% | 1.819 | -4.47% | 10.6% |
| LSTM | 14.37% | 15.91% | 0.919 | -5.37% | 44.8% |

These values are historical backtest estimates from Tables VIII and IX of the final report. Annualized test returns extrapolate from just ten months and are not the actual cumulative returns over the ten-month period.

## Key findings

- Additional forecasting complexity did not yield better out-of-sample predictive accuracy or higher risk-adjusted performance in this study.
- Elastic Net had the highest Sharpe ratio among forecast-driven portfolios in both evaluation periods (0.817 and 1.819), but no forecast-driven portfolio exceeded SPY in validation Sharpe or equal weight in held-out Sharpe.
- Lasso and Elastic Net had the smallest validation drawdowns (-14.70%), compared with -23.93% for SPY.
- Similar forecast RMSE did not imply similar portfolio outcomes. For instance, Ridge and Elastic Net had close validation prediction errors but materially different Sharpe ratios.

## Technologies

Python, pandas, NumPy, scikit-learn, TensorFlow/Keras, SciPy, Matplotlib, yfinance, and Jupyter Notebook.

## Repository contents

- [portfolio_optimization.ipynb](portfolio_optimization.ipynb): end-to-end data preparation, feature engineering, model tuning, walk-forward validation, portfolio construction, and evaluation.
- [requirements.txt](requirements.txt): Python packages used to run the notebook (a suggested environment, not a pinned reproduction of the original environment).

The notebook retains the original saved results where applicable. The public copy removes user-specific execution paths and replaces two legacy poster charts' hard-coded figures with values derived from the computed validation results. The updated charts are generated when rerun.

## How to run

1. Set up a Python 3.11 environment and install dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

2. Obtain adjusted daily closing prices for the specified tickers from an authorized data source. Place the original or equivalent `prices_snapshot.csv` in the same directory as the notebook. The file must contain a `Date` column and one column per ticker (including SPY).
3. If a local snapshot is absent, the notebook attempts a yfinance download for January 2015 through October 2026 and caches it locally. Use this option only where permitted by the underlying data provider's terms. Downloaded prices may be revised, so they may not reproduce the original results exactly.
4. Open the notebook in Jupyter or Google Colab and run the cells in order. The LSTM tuning stage took approximately 30 minutes in the original environment, and actual runtime will vary.

The original price snapshot is not redistributed in this repository. Review the [yfinance documentation](https://github.com/ranaroussi/yfinance) and underlying provider's terms of use before accessing or sharing market data. The original report's results use a previously saved price snapshot and the fixed evaluation cutoff.

## Limitations

- The 24-stock sample is comparatively small and was selected using company characteristics; retrospective stock selection may introduce survivorship or selection bias.
- The eight features rely on historical prices and omit fundamental, macroeconomic, and alternative data.
- The test period spans only ten months. Results are sensitive to market conditions and should not be generalized to other periods or stock universes.
- Trading costs, slippage, and taxes are omitted. Turnover uses changes in target weights rather than realized pre-rebalance holdings; equal weight is reported as zero turnover under that convention.
- LSTM performance may vary across software and hardware environments even with fixed seeds.
- The optimizer implementation does not independently verify all numerical solver convergence conditions.
- These are research backtests, not live trading results. The public notebook was partially rerun using the supplied local snapshot: feature engineering and the linear-regression evaluation reproduced the reported 3,096 observations, 240 test observations, and rounded regression RMSE results. The LSTM and complete portfolio backtests were not independently rerun.

## Contributors

Andrew Karnbad, Matthew Muller, and Mauro Alvarado. The results above represent the team's joint academic project.
