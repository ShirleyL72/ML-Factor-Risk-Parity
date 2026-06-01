import pandas as pd
import numpy as np
from data.data_fetcher import fetch_stock_prices, fetch_macro
from features.technical import add_technical_features
from features.fundamental import mock_fundamental
from features.macro import add_macro_features
from models.train_model import train_rolling, predict_next_month
from optimization.risk_parity import risk_parity_weights
from optimization.mean_variance import max_sharpe_weights
from backtest.backtest_engine import BacktestEngine
import matplotlib.pyplot as plt
import shap

def main():
    # Parameters
    symbols = ['AAPL','MSFT','GOOGL','AMZN','META','JPM','JNJ','PG','XOM','CVX']
    start = '2010-01-01'
    end = '2024-12-31'
    train_window = 60
    test_window = 12
    n_splits = 3

    # Fetch data
    print("Fetching stock prices...")
    prices = fetch_stock_prices(symbols, start, end)
    monthly_prices = prices.resample('M').last()
    monthly_returns = monthly_prices.pct_change().fillna(0)
    target = monthly_returns.shift(-1).iloc[:-1]

    print("Fetching macro data...")
    macro = fetch_macro(start, end)
    macro_monthly = macro.resample('M').last()

    # Feature engineering
    print("Building features...")
    tech = add_technical_features(monthly_prices)
    fund = mock_fundamental(monthly_prices)
    macro_feat = add_macro_features(monthly_returns, macro_monthly)
    features = pd.concat([tech, fund, macro_feat], axis=1)
    features = features.dropna()
    target = target.reindex(features.index)
    common = features.index.intersection(target.index)
    features = features.loc[common]
    target = target.loc[common]

    # For each stock, train a model and predict next month returns
    predictions = pd.DataFrame(index=features.index, columns=symbols)
    models = {}
    for sym in symbols:
        cols = [c for c in features.columns if sym in c or c in ['term_spread','vix','cpi_yoy']]
        X = features[cols]
        y = target[sym].dropna()
        idx = X.index.intersection(y.index)
        X = X.loc[idx]
        y = y.loc[idx]
        if len(X) < 100:
            continue
        # Train rolling models
        models_dict = {}
        for i in range(n_splits):
            train_end = int(0.8 * len(X))
            test_start = train_end
            X_train = X.iloc[:train_end]
            y_train = y.iloc[:train_end]
            X_test = X.iloc[test_start:]
            # Train simple XGBoost
            from xgboost import XGBRegressor
            model = XGBRegressor(n_estimators=50, max_depth=3, learning_rate=0.05, random_state=42)
            model.fit(X_train, y_train)
            pred = model.predict(X_test)
            predictions.loc[X_test.index, sym] = pred
            models_dict[sym] = model
        models[sym] = models_dict

    # Signal synthesis: rank-based weights top decile
    weights_ml = pd.DataFrame(index=predictions.index, columns=symbols)
    for date in predictions.index:
        pred_series = predictions.loc[date]
        rank = pred_series.rank(ascending=False)
        selected = rank <= 3  # top 3 stocks
        n_selected = selected.sum()
        if n_selected > 0:
            w = selected.astype(float) / n_selected
        else:
            w = pd.Series(1/len(symbols), index=symbols)
        weights_ml.loc[date] = w

    # Risk Parity on selected portfolio
    # compute covariance of returns of selected stocks for each month and apply risk parity weights
    weights_rp = weights_ml.copy()
    for date in weights_ml.index[12:]:
        # get past 12 months returns
        past_returns = monthly_returns.loc[:date].iloc[-12:]
        selected = weights_ml.loc[date] > 0
        selected_symbols = selected[selected].index.tolist()
        if len(selected_symbols) < 2:
            continue
        rets_sub = past_returns[selected_symbols].dropna()
        cov = rets_sub.cov().values
        if np.any(np.isnan(cov)):
            continue
        w_sub = risk_parity_weights(cov)
        w_full = pd.Series(0, index=symbols)
        for i, sym in enumerate(selected_symbols):
            w_full[sym] = w_sub[i]
        weights_rp.loc[date] = w_full

    # Backtest
    bt = BacktestEngine(initial_capital=1e6, transaction_cost=0.001)
    print("\nBacktesting ML+Risk Parity...")
    res_rp = bt.run(monthly_prices, weights_rp)
    print(res_rp)

    # Compare with equal weight
    weights_eq = pd.DataFrame(1/len(symbols), index=weights_rp.index, columns=symbols)
    bt_eq = BacktestEngine(initial_capital=1e6, transaction_cost=0.001)
    res_eq = bt_eq.run(monthly_prices, weights_eq)
    print("\nEqual-weight benchmark:")
    print(res_eq)

    # SHAP analysis on the last model
    last_sym = symbols[0]
    last_model = list(models[last_sym].values())[-1]
    X_last = features[[c for c in features.columns if last_sym in c or c in ['term_spread','vix','cpi_yoy']]]
    X_last = X_last.dropna()
    explainer = shap.TreeExplainer(last_model)
    shap_values = explainer.shap_values(X_last.iloc[-100:])
    shap.summary_plot(shap_values, X_last.iloc[-100:], show=False)
    plt.savefig('results/shap_summary.png')
    plt.close()

    # equity curves
    plt.figure(figsize=(10,5))
    plt.plot(bt.portfolio_value, label='ML+RParity')
    plt.plot(bt_eq.portfolio_value, label='Equal Weight')
    plt.title('Equity Curves')
    plt.legend()
    plt.savefig('results/equity_curves.png')

    print("Pipeline complete. Results saved in results/")

if __name__ == "__main__":
    import os
    os.makedirs('results', exist_ok=True)
    main()