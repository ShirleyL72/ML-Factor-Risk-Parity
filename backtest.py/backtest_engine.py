# rolling backtest with transaction costs

import pandas as pd
import numpy as np

class BacktestEngine:
    def __init__(self, initial_capital=1e6, transaction_cost=0.001):
        self.capital = initial_capital
        self.tc = transaction_cost
        self.portfolio_value = []
        self.returns = []

    def run(self, prices: pd.DataFrame, weights: pd.DataFrame, freq='M'):
        # weights: date x stock, sum to 1
        dates = weights.index
        port_val = self.capital
        prev_weights = None
        daily_returns = prices.pct_change().fillna(0).reindex(dates, method='ffill')
        for t, date in enumerate(dates):
            current_weights = weights.loc[date]
            if t == 0:
                cost = self.tc * self.capital
                port_val -= cost
            else:
                # rebalancing cost
                if prev_weights is not None:
                    turnover = np.abs(current_weights - prev_weights).sum() / 2
                    cost = turnover * self.tc * port_val
                    port_val -= cost
            # apply returns
            ret_t = (current_weights * daily_returns.loc[date]).sum()
            port_val *= (1 + ret_t)
            self.portfolio_value.append(port_val)
            prev_weights = current_weights
        self.portfolio_value = pd.Series(self.portfolio_value, index=dates)
        self.returns = self.portfolio_value.pct_change().dropna()
        return self.compute_metrics()

    def compute_metrics(self):
        eq = self.portfolio_value
        rets = self.returns
        sharpe = rets.mean() / rets.std() * np.sqrt(12) if rets.std() > 0 else 0
        max_dd = (eq / eq.expanding().max() - 1).min()
        annual_return = (eq.iloc[-1] / eq.iloc[0]) ** (12/len(eq)) - 1
        return {
            'sharpe': sharpe,
            'max_drawdown': max_dd,
            'annual_return': annual_return,
            'final_value': eq.iloc[-1]
        }

if __name__ == "__main__":
    dates = pd.date_range('2020-01-31', periods=24, freq='M')
    prices = pd.DataFrame(np.random.randn(24,5).cumsum(axis=0) + 100, index=dates, columns=[f'stock{i}' for i in range(5)])
    weights = pd.DataFrame(1/5, index=dates, columns=prices.columns)
    bt = BacktestEngine()
    res = bt.run(prices, weights)
    print(res)