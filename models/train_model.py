# train XGBoost with rolling cross-validation

import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error
import joblib

def train_rolling(features: pd.DataFrame, target: pd.Series, train_window: int = 60, test_window: int = 12, n_splits: int = 3):
    models = []
    dates = []
    tscv = TimeSeriesSplit(n_splits=n_splits, test_size=test_window)
    for train_idx, test_idx in tscv.split(features):
        X_train = features.iloc[train_idx]
        y_train = target.iloc[train_idx]
        X_test = features.iloc[test_idx]
        y_test = target.iloc[test_idx]
        model = XGBRegressor(n_estimators=100, max_depth=5, learning_rate=0.05, random_state=42)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        print(f"Test RMSE: {rmse:.4f}")
        models.append(model)
        dates.append(features.index[test_idx[0]])
    return models, dates

def predict_next_month(models, latest_features):
    # average predictions from last model
    pred = models[-1].predict(latest_features.reshape(1, -1))[0]
    return pred

if __name__ == "__main__":
    from sklearn.datasets import make_regression
    X, y = make_regression(n_samples=200, n_features=10, random_state=42)
    X = pd.DataFrame(X)
    y = pd.Series(y)
    models, _ = train_rolling(X, y, train_window=100, test_window=20, n_splits=2)