import pandas as pd
import numpy as np

def momentum(price: pd.Series, period: int = 12) -> pd.Series:
    return price.pct_change(period).shift(1)

def reversal(price: pd.Series, period: int = 1) -> pd.Series:
    return -price.pct_change(period).shift(1)

def volatility(price: pd.Series, window: int = 21) -> pd.Series:
    return price.pct_change().rolling(window).std().shift(1)

def skewness(price: pd.Series, window: int = 63) -> pd.Series:
    ret = price.pct_change()
    return ret.rolling(window).skew().shift(1)

def trading_volume_avg(volume: pd.Series, window: int = 21) -> pd.Series:
    return volume.rolling(window).mean().shift(1)

def add_technical_features(prices: pd.DataFrame, volumes: pd.DataFrame = None) -> pd.DataFrame:
    features = pd.DataFrame(index=prices.index)
    for col in prices.columns:
        features[f'{col}_mom12'] = momentum(prices[col], 12)
        features[f'{col}_rev1'] = reversal(prices[col], 1)
        features[f'{col}_vol21'] = volatility(prices[col], 21)
        features[f'{col}_skew63'] = skewness(prices[col], 63)
        if volumes is not None and col in volumes.columns:
            features[f'{col}_volume_avg'] = trading_volume_avg(volumes[col])
    return features

if __name__ == "__main__":
    from data_fetcher import fetch_stock_prices
    prices = fetch_stock_prices(['AAPL','MSFT'], '2015-01-01','2020-01-01')
    tech = add_technical_features(prices)
    print(tech.head())