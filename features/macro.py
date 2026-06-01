import pandas as pd

def align_macro_to_monthly(macro_df: pd.DataFrame, stock_dates: pd.DatetimeIndex) -> pd.DataFrame:
    macro = macro_df.reindex(stock_dates, method='ffill')
    return macro

def add_macro_features(returns: pd.DataFrame, macro: pd.DataFrame) -> pd.DataFrame:
    aligned = macro.reindex(returns.index, method='ffill')
    features = pd.DataFrame(index=returns.index)
    features['term_spread'] = aligned['term_spread']
    features['vix'] = aligned['vix']
    features['cpi_yoy'] = aligned['cpi_mom']
    return features

if __name__ == "__main__":
    from data_fetcher import fetch_macro
    macro = fetch_macro('2015-01-01', '2020-01-01')
    print(macro.head())