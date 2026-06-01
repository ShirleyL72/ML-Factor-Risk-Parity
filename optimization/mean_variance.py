# maximum Sharpe ratio

import numpy as np
from scipy.optimize import minimize

def max_sharpe_weights(returns: np.ndarray, cov: np.ndarray, risk_free=0) -> np.ndarray:
    n = len(returns)
    def neg_sharpe(w):
        port_ret = w @ returns
        port_vol = np.sqrt(w @ cov @ w)
        return -(port_ret - risk_free) / port_vol if port_vol > 0 else 1e6
    constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}]
    bounds = [(0, 1) for _ in range(n)]
    w0 = np.ones(n) / n
    result = minimize(neg_sharpe, w0, method='SLSQP', bounds=bounds, constraints=constraints)
    if not result.success:
        print("Max Sharpe failed, using equal weights")
        return w0
    return result.x / result.x.sum()