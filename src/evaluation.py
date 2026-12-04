"""Return construction, range proxies, QLIKE, VaR hit tests, Holm correction and PIT (paper Appendix B)."""

import numpy as np
import pandas as pd
from scipy.stats import binom, norm
from statsmodels.stats.multitest import multipletests

from src import config
from src.scores import q_cdf, q_ppf


def log_returns_pct(close: pd.Series) -> pd.Series:
    """Close-to-close log returns in per cent; the first quote date carries no return."""
    return 100.0 * np.log(close).diff().dropna()


def split_sizes(n: int, train_fraction: float = config.EXP4_TRAIN_FRACTION) -> tuple[int, int]:
    """Number of training and test observations (first 70% / last 30%)."""
    n_train = int(np.floor(train_fraction * n))
    return n_train, n - n_train


def parkinson_proxy(high: np.ndarray, low: np.ndarray) -> np.ndarray:
    """Parkinson (1980) variance proxy in per-cent^2: (ln H/L)^2 / (4 ln 2)."""
    return 1e4 * np.log(high / low) ** 2 / (4.0 * np.log(2.0))


def garman_klass_proxy(open_: np.ndarray, high: np.ndarray, low: np.ndarray, close: np.ndarray) -> np.ndarray:
    """Garman-Klass (1980) variance proxy in per-cent^2: 0.5 (ln H/L)^2 - (2 ln 2 - 1)(ln C/O)^2."""
    return 1e4 * (0.5 * np.log(high / low) ** 2 - (2.0 * np.log(2.0) - 1.0) * np.log(close / open_) ** 2)


def qlike_fd(q: np.ndarray, lam: np.ndarray) -> float:
    """Forecast-dependent QLIKE component (B.1): mean of log v_t + q_t / v_t with v_t = exp(lam_t)."""
    return float(np.mean(lam + q * np.exp(-lam)))


def working_quantile(p: float, nu: float | None) -> float:
    """Lower-tail quantile of the unit-variance working law (Gaussian when nu is None)."""
    return float(norm.ppf(p)) if nu is None else float(q_ppf(p, nu))


def var_hits(y: np.ndarray, lam: np.ndarray, p: float, nu: float | None) -> int:
    """Number of exceedances y_t < VaR_t(p) = q_Phi(p) sqrt(exp(lam_t))."""
    return int(np.sum(y < working_quantile(p, nu) * np.exp(lam / 2.0)))


def exact_binomial_pvalue(hits: int, n: int, p: float) -> float:
    """Exact two-sided binomial p-value: sum of masses of counts with mass <= the observed mass."""
    k = np.arange(n + 1)
    mass = binom.pmf(k, n, p)
    obs = binom.pmf(hits, n, p)
    return float(min(1.0, mass[mass <= obs * (1.0 + 1e-7)].sum()))


def holm_reject(pvals: np.ndarray, alpha: float = config.EXP4_HOLM_ALPHA) -> tuple[np.ndarray, np.ndarray]:
    """Holm step-down rejections and adjusted p-values over a single family."""
    reject, adj, _, _ = multipletests(pvals, alpha=alpha, method="holm")
    return reject, adj


def pit_values(y: np.ndarray, lam: np.ndarray, nu: float | None) -> np.ndarray:
    """Probability integral transform u_t = F_Phi(y_t / sqrt(exp(lam_t))) under the unit-variance working law."""
    z = y * np.exp(-lam / 2.0)
    return norm.cdf(z) if nu is None else q_cdf(z, nu)


def equal_market_pit_histogram(pits: list[np.ndarray], n_bins: int = 10) -> np.ndarray:
    """Histogram density of PIT values with weight 1/M per market (flat = 1)."""
    h = [np.histogram(u, bins=n_bins, range=(0.0, 1.0))[0] / len(u) * n_bins for u in pits]
    return np.mean(h, axis=0)


def mmd_bandwidth(y_train: np.ndarray, max_obs: int = config.EXP4_MMD_MAX_SUBSAMPLE) -> float:
    """Median pairwise absolute distance on a deterministic evenly spaced subsample of <= max_obs returns."""
    y = np.asarray(y_train)
    if len(y) > max_obs:
        y = y[np.linspace(0, len(y) - 1, max_obs).astype(int)]
    d = np.abs(y[:, None] - y[None, :])
    return float(np.median(d[np.triu_indices(len(y), k=1)]))
