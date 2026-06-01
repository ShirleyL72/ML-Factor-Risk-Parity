# generate monthly predictions for each stock

import pandas as pd
import numpy as np

def generate_predictions(features_dict, target_returns, model, lookback=60):
    predictions = pd.DataFrame(index=target_returns.index, columns=target_returns.columns)
    for symbol, feats in features_dict.items():
        common = feats.index.intersection(target_returns.index)
        for i in range(lookback, len(common)):
            date = common[i]
            X = feats.loc[:date].iloc[-lookback:].values
            if X.shape[0] >= lookback:
                pred = model.predict(X[-1:])[0]   # predict next month using last row
                predictions.loc[date, symbol] = pred
    return predictions