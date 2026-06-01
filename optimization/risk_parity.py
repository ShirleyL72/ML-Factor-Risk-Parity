# risk parity portfolio optimization

import numpy as np
from scipy.optimize import minimize

def risk_parity_weights(cov: np.ndarray, target_risk=None, max_iter=1000) -> np.ndarray:
    n = cov.shape[0]
    def risk_budget_objective(w):
        port_var = w @ cov @ w
        if port_var < 1e-8:
            return 1e6
        marginal = cov @ w / np.sqrt(port_var)
        risk_contrib = w * marginal
        if target_risk is None:
            target = np.ones(n) / n
        else:
            target = np.array(target_risk) / np.sum(target_risk)
        return np.sum((risk_contrib / np.sum(risk_contrib) - target)**2)
    constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}]
    bounds = [(0.01, 0.5) for _ in range(n)]
    w0 = np.ones(n) / n
    result = minimize(risk_budget_objective, w0, method='SLSQP', bounds=bounds, constraints=constraints, options={'maxiter': max_iter})
    if not result.success:
        print("Risk parity optimization failed, using equal weights")
        return w0
    return result.x / result.x.sum()

if __name__ == "__main__":
    from sklearn.datasets import make_spd_matrix
    cov = make_spd_matrix(5)
    w = risk_parity_weights(cov)
    print(w)