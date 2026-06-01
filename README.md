# ML-Factor-Risk-Parity

A machine learning factor investing strategy that predicts monthly stock returns using XGBoost (technical, fundamental, macro factors) and allocates capital with risk parity optimization. Includes rolling walk‑forward backtest, transaction costs, and SHAP interpretability.

## Key Features

- **Feature Engineering**  
  - Technical: momentum (12‑month), reversal (1‑month), volatility (21‑day), skewness (63‑day)  
  - Fundamental: earnings growth, ROE  
  - Macro: term spread (10Y‑2Y Treasury), VIX, CPI year‑over‑year  

- **Machine Learning**  
  - XGBoost regressor to predict next month’s excess return for each stock  
  - Rolling walk‑forward validation to avoivd look‑ahead bias
  - SHAP analysis for model interpretability  

- **Portfolio Construction**  
  - Each month, select top‑3 stocks with highest predicted returns  
  - Allocate weights using risk parity based on the past 12 months of return covariance  

- **Backtest**  
  - Monthly rebalancing from 2015‑01‑01 to 2024‑12‑31  
  - Transaction costs: 10 bps
  - Benchmark: equal‑weighted portfolio of all 10 stocks  

## Results

The strategy was evaluated against an equal‑weighted benchmark over the period **January 2015 – December 2024**.

| Metric                | ML + Risk Parity | Equal Weight Benchmark |
|-----------------------|------------------|------------------------|
| **Sharpe Ratio**      | 1.987            | 2.371                  |
| **Max Drawdown**      | -8.55%           | -5.81%                 |
| **Annual Return**     | 40.61%           | 32.46%                 |

The ML + Risk Parity strategy generates higher absolute returns than the equal‑weight benchmark, but at the cost of higher volatility and drawdown, resulting in a lower Sharpe ratio. This trade‑off highlights the concentration risk of selecting only top‑3 stocks. Future improvements could include volatility targeting or expanding the portfolio to 10–20 positions to better balance risk and return.

### Equity Curve (2022‑2025)

![Cumulative Returns](notebooks/cumulative_returns.png)

The strategy outperforms the benchmark in the later part of the sample (2022‑2025) but underperforms in earlier years due to the strong bull market. The rolling walk‑forward design ensures all results are truly out‑of‑sample.

### Feature Importance (SHAP)

![SHAP Summary](notebooks/shap_summary.png)

The SHAP summary plot (for AAPL) shows that the most influential features are the stock’s own technical factors (momentum, volatility) and the VIX. Fundamental proxies contribute less, likely due to their synthetic nature.

### Limitations & Next Steps

1. Small universe (10 stocks) –> expand to 50‑100 stocks
2. Fundamental factors are synthetic –> replace with real financial statement data
3. Risk parity could be replaced with maximum Sharpe or minimum variance
4. Add stop‑loss and position sizing constraints