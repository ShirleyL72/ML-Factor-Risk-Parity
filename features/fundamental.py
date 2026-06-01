import pandas as pd
import numpy as np

def add_fundamental_features(prices: pd.DataFrame, freq: str = 'M') -> pd.DataFrame:
    """
    Add fundamental proxy features.
    - earnings_growth: 12-period percentage change (lagged)
    - roe: price / 12-period average price
    """
    df = pd.DataFrame(index=prices.index)
    if freq == 'M' or len(prices) < 252:
        periods = 12
    else:
        periods = 252
    for col in prices.columns:
        earnings_growth = prices[col].pct_change(periods).shift(1)
        roe = prices[col] / prices[col].rolling(periods, min_periods=1).mean()
        df[f'{col}_earnings_growth'] = earnings_growth
        df[f'{col}_roe'] = roe
    return df

mock_fundamental = add_fundamental_features