# fetch stock prices and macro data

import yfinance as yf
import pandas as pd
import pandas_datareader.data as web
import numpy as np
from typing import List

def fetch_stock_prices(symbols: List[str], start: str, end: str) -> pd.DataFrame:
    df = yf.download(symbols, start=start, end=end, group_by='ticker', auto_adjust=True, threads=True, progress=False)
    if len(symbols) == 1:
        return df[['Close']].rename(columns={'Close': symbols[0]})
    else:
        close = pd.DataFrame({ticker: df[ticker]['Close'] for ticker in symbols})
    return close

def fetch_macro(start: str, end: str) -> pd.DataFrame:
    try:
        dgs10 = web.DataReader('DGS10', 'fred', start, end).squeeze()
        dgs2 = web.DataReader('DGS2', 'fred', start, end).squeeze()
        cpi = web.DataReader('CPIAUCSL', 'fred', start, end).squeeze()
        vix = yf.download('^VIX', start=start, end=end, progress=False, auto_adjust=True)['Close'].squeeze()
        df_daily = pd.DataFrame({
            'dgs10': dgs10,
            'dgs2': dgs2,
            'cpi': cpi,
            'vix': vix
        }).dropna()
    except Exception as e:
        print(f"Macro data fetch failed ({e}), using mock data")
        dates = pd.date_range(start, end, freq='D')
        n = len(dates)
        df_daily = pd.DataFrame({
            'dgs10': 0.02 + 0.0001 * np.random.randn(n),
            'dgs2': 0.015 + 0.0001 * np.random.randn(n),
            'cpi': 250 + np.cumsum(0.1 * np.random.randn(n)),
            'vix': 15 + 5 * np.abs(np.random.randn(n))
        }, index=dates)
    df_monthly = df_daily.resample('ME').last().dropna()
    df_monthly['term_spread'] = df_monthly['dgs10'] - df_monthly['dgs2']
    df_monthly['cpi_mom'] = df_monthly['cpi'].pct_change(12)
    return df_monthly

if __name__ == "__main__":
    symbols = ['AAPL', 'MSFT', 'GOOGL']
    prices = fetch_stock_prices(symbols, '2015-01-01', '2025-01-01')
    macro = fetch_macro('2015-01-01', '2025-01-01')
    print(prices.head())
    print(macro.head())