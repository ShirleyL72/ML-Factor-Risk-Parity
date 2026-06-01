# load and preprocess data for ML factor investing

import pandas as pd
import numpy as np
from data.data_fetcher import fetch_stock_prices, fetch_macro

class DataLoader:
    def __init__(self, symbols, start, end):
        self.symbols = symbols
        self.start = start
        self.end = end
        self.prices = None
        self.macro = None
        self.monthly_prices = None
        self.monthly_returns = None

    def load_prices(self):
        self.prices = fetch_stock_prices(self.symbols, self.start, self.end)
        return self.prices

    def load_macro(self):
        self.macro = fetch_macro(self.start, self.end)
        return self.macro

    def resample_monthly(self):
        self.monthly_prices = self.prices.resample('ME').last()
        self.monthly_returns = self.monthly_prices.pct_change().fillna(0)
        return self.monthly_prices, self.monthly_returns

    def prepare_target(self, horizon=1):
        target = self.monthly_returns.shift(-horizon).iloc[:-horizon]
        return target

    def align_features_target(self, features_df, target_df):
        common = features_df.index.intersection(target_df.index)
        features = features_df.loc[common]
        target = target_df.loc[common]
        return features, target

if __name__ == "__main__":
    symbols = ['AAPL','MSFT','GOOGL']
    dl = DataLoader(symbols, '2015-01-01', '2020-01-01')
    prices = dl.load_prices()
    macro = dl.load_macro()
    print(prices.head())
    print(macro.head())
    dl.resample_monthly()
    target = dl.prepare_target()
    print(target.head())