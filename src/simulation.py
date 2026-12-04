"""Monte Carlo kernels: excursion recovery (paper S6.1, eq. 3.1), finite-horizon gain comparison (Prop. 5.2, Table 4)
and the permanent-break design (Appendix B.2)."""

from __future__ import annotations

import numpy as np
from numba import njit

from src import config
from src.scores import c_beta


def draw_student(rng: np.random.Generator, nu: float, size: tuple[int, ...]) -> np.ndarray:
    """Variance-standardised Student-t draws Z = sqrt((nu-2)/nu) T_nu (unit variance)."""
    return np.sqrt((nu - 2.0) / nu) * rng.standard_t(nu, size=size)


# --------------------------------------------------------------- exp_2
@njit(cache=True)
def _first_passage(eps: np.ndarray, phi: float, gain: float, h0: float) -> np.ndarray:
    """First k >= 1 with E_k <= H/2 for E_{n+1} = phi E_n + gain (e^{-E_n} eps^2 - 1), E_0 = H (s = 0).

    Returns -1 for paths that do not cross within the available steps.
    """
    n_paths, n_steps = eps.shape
    out = np.full(n_paths, -1, dtype=np.int64)
    for i in range(n_paths):
        e = h0
        for k in range(n_steps):
            e = phi * e + gain * (np.exp(-e) * eps[i, k] ** 2 - 1.0)
            if e <= 0.5 * h0:
                out[i] = k + 1
                break
    return out


def recovery_times(eps: np.ndarray, phi: float, gain: float, h0: float) -> np.ndarray:
    """Recovery times of the matched Gaussian-log error chain on the innovation array ``eps`` (paths x steps)."""
    assert eps.ndim == 2 and h0 > 0.0
    return _first_passage(eps, float(phi), float(gain), float(h0))


# --------------------------------------------------------------- exp_3
@njit(cache=True)
def _gain_paths(eps: np.ndarray, eta: np.ndarray, rho: np.ndarray, h: float, w: float, sigma: float) -> np.ndarray:
    """Terminal errors e_N of e_{k+1} = e_k + rho sqrt(h) g(w e^{-e_k/2} eps) - sqrt(h) sigma eta (Gaussian CRPS g).

    eps, eta: (paths, steps); rho: (gains,). Returns (gains, paths).
    """
    n_paths, n_steps = eps.shape
    sq = np.sqrt(h)
    c0 = 1.0 / np.sqrt(np.pi)
    c1 = np.sqrt(2.0 / np.pi)
    out = np.empty((rho.shape[0], n_paths))
    for j in range(rho.shape[0]):
        for i in range(n_paths):
            e = 0.0
            for k in range(n_steps):
                z = w * np.exp(-0.5 * e) * eps[i, k]
                e = e + rho[j] * sq * (c0 - c1 * np.exp(-0.5 * z * z)) - sq * sigma * eta[i, k]
            out[j, i] = e
    return out


def simulate_gain_comparison(rho: np.ndarray, h: float, w: float, sigma: float, n_steps: int, n_paths: int,
                             nu: float, rng: np.random.Generator, chunk: int = 256) -> np.ndarray:
    """Terminal errors (gains x paths) on common (eps, eta) draws across gains, simulated in path chunks."""
    out = np.empty((len(rho), n_paths))
    for s in range(0, n_paths, chunk):
        m = min(chunk, n_paths - s)
        eps = draw_student(rng, nu, (m, n_steps))
        eta = rng.standard_normal((m, n_steps))
        out[:, s:s + m] = _gain_paths(eps, eta, np.asarray(rho, dtype=float), h, w, sigma)
    return out


# --------------------------------------------------------------- exp_7
def density_power_curvature_ref(beta: float = config.BETA) -> float:
    """J_beta(0) = E_{P_0}[d^2 S_beta / d lambda^2] of the Gaussian density-power score at unit variance (closed form).

    The state dependence is J_beta(lambda) = e^{-beta lambda/2} J_beta(0).
    """
    c = c_beta(beta)
    return (1 + beta) * c / 2.0 * ((1 + beta / 2.0) * (1 + beta) ** -1.5 - 1.5 * beta * (1 + beta) ** -2.5)


@njit(cache=True)
def _break_paths(y: np.ndarray, gain: float, beta: float, c: float, j0: float, a_const: float, n_pre: int,
                 window: int, level: float, filtered: bool, loss_start: int):
    """Run the log and density-power pure integrators on every row of ``y``; return delays and cumulative losses."""
    n_rep, n_t = y.shape
    new_logvar = np.log(9.0)
    delays = np.full((2, n_rep), -1, dtype=np.int64)
    losses = np.zeros((2, n_rep))
    lam_hist = np.zeros((2, n_t))
    for r in range(n_rep):
        for f in range(2):
            lam = 0.0
            for t in range(n_t):
                vstar = 1.0 if t < n_pre else 9.0
                s = y[r, t] ** 2 * np.exp(-lam)
                lam_pred = lam
                if f == 0:
                    lam = lam + gain * (s - 1.0)
                else:
                    psi = 0.5 * beta * c * a_const * np.exp(-0.5 * beta * lam) \
                        + 0.5 * (1.0 + beta) * c * np.exp(-0.5 * beta * lam) * np.exp(-0.5 * beta * s) * (s - 1.0)
                    lam = lam + gain * psi / (np.exp(-0.5 * beta * lam) * j0)
                lam_used = lam if filtered else lam_pred
                lam_hist[f, t] = lam_used
                if t >= loss_start:
                    losses[f, r] += vstar * np.exp(-lam_used) + lam_used - 1.0 - np.log(vstar)
            for t in range(n_pre, n_t):
                if t - window + 1 < 0:
                    continue
                acc = 0.0
                for u in range(t - window + 1, t + 1):
                    acc += lam_hist[f, u]
                if acc / window >= level * new_logvar:
                    delays[f, r] = t - n_pre + 1
                    break
    return delays, losses


def break_experiment(n_rep: int, rng: np.random.Generator, gain: float = config.EXP7_GAIN,
                     beta: float = config.BETA, filtered: bool = config.EXP7_FILTERED,
                     loss_post_break_only: bool = config.EXP7_LOSS_POST_BREAK_ONLY) -> dict[str, np.ndarray]:
    """Permanent variance break 1 -> 9 with N(0, v*) observations, filters [Gaussian log, Gaussian density-power].

    Delay is the 1-based post-break date at which the ten-date trailing mean of lambda reaches 0.9 log 9
    ``filtered`` uses the state after the update with y_t (else the predictive state lambda_t); the loss is summed
    over the post-break dates only or over all dates. Returns arrays (2, n_rep) 'delay' and 'loss'.
    """
    n_t = config.EXP7_N_PRE + config.EXP7_N_POST
    y = np.sqrt(np.where(np.arange(n_t) < config.EXP7_N_PRE, config.EXP7_V_PRE, config.EXP7_V_POST)) \
        * rng.standard_normal((n_rep, n_t))
    delays, losses = _break_paths(y, gain, beta, c_beta(beta), density_power_curvature_ref(beta),
                                  (1 + beta) ** -0.5, config.EXP7_N_PRE, config.EXP7_DELAY_WINDOW,
                                  config.EXP7_DELAY_LEVEL, filtered,
                                  config.EXP7_N_PRE if loss_post_break_only else 0)
    return {"delay": delays, "loss": losses}
