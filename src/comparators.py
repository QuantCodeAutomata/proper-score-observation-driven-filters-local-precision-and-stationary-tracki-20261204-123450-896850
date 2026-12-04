"""GARCH(1,1) and EWMA variance comparators (paper Appendix B.2)."""

import numpy as np
from numba import njit
from scipy import optimize

from src import config
from src.scores import q_pdf


@njit(cache=True)
def _garch_variances(y: np.ndarray, w: float, a: float, b: float, v0: float) -> np.ndarray:
    v = np.empty(len(y))
    v[0] = v0
    for t in range(1, len(y)):
        v[t] = w + a * y[t - 1] ** 2 + b * v[t - 1]
    return v


def garch_path(y: np.ndarray, params: np.ndarray, v0: float) -> np.ndarray:
    """Conditional variances v_t of GARCH(1,1) v_{t+1} = w + a y_t^2 + b v_t, v_1 = v0; params = (w, a, b)."""
    return _garch_variances(np.asarray(y, dtype=float), *params, v0)


def _neg_loglik(theta: np.ndarray, y: np.ndarray, nu: float | None, v0: float) -> float:
    w, a, b = np.exp(theta[0]), theta[1], theta[2]
    v = _garch_variances(y, w, a, b, v0)
    if nu is None:
        return float(0.5 * np.mean(np.log(2 * np.pi * v) + y ** 2 / v))
    return float(-np.mean(np.log(q_pdf(y / np.sqrt(v), nu)) - 0.5 * np.log(v)))


def fit_garch(y_train: np.ndarray, nu: float | None) -> dict:
    """Zero-mean (training-demeaned) GARCH(1,1) by (quasi-)ML, Gaussian (nu=None) or variance-standardised t_nu.

    Restrictions 0 <= a < 0.3, 0 <= b < 0.98, a + b < 0.999; two starts; v_1 = training variance.
    """
    y = np.asarray(y_train, dtype=float)
    s2 = float(np.var(y))
    cons = [{"type": "ineq", "fun": lambda th: config.EXP4_GARCH_SUM_MAX - th[1] - th[2]}]
    bounds = [(np.log(1e-8), np.log(10 * s2)), (0.0, config.EXP4_GARCH_A_MAX), (0.0, config.EXP4_GARCH_B_MAX)]
    runs = []
    for a0, b0 in [(0.05, 0.90), (0.10, 0.80)]:
        x0 = np.array([np.log(s2 * (1 - a0 - b0)), a0, b0])
        runs.append(optimize.minimize(_neg_loglik, x0, args=(y, nu, s2), method="SLSQP", bounds=bounds,
                                      constraints=cons, options={"maxiter": 500, "ftol": 1e-12}))
    best = min(runs, key=lambda r: r.fun)
    w, a, b = np.exp(best.x[0]), best.x[1], best.x[2]
    return {"params": np.array([w, a, b]), "v0": s2, "negloglik": float(best.fun)}


def ewma_path(y: np.ndarray, y_train_demeaned: np.ndarray, decay: float = config.EXP4_EWMA_DECAY,
              n_init: int = config.EXP4_EWMA_INIT_OBS) -> np.ndarray:
    """RiskMetrics variances v_{t+1} = decay v_t + (1-decay) y_t^2, v_1 = variance of the first n_init training observations."""
    y = np.asarray(y, dtype=float)
    v = np.empty(len(y))
    v[0] = np.var(np.asarray(y_train_demeaned)[:n_init])
    for t in range(1, len(y)):
        v[t] = decay * v[t - 1] + (1 - decay) * y[t - 1] ** 2
    return v
