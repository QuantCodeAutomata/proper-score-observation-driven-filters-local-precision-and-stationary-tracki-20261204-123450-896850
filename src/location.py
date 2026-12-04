"""Gaussian location filters mu_{t+1} = omega + phi mu_t + alpha u_S(y_t, mu_t) (paper Appendix B.8).

Working density N(mu, sigma^2) with sigma fixed. Updates are -d score / d mu, expressed in flow units
(multiplied by sigma, a constant absorbed by alpha): log: y - mu; CRPS: sigma (2 Phi(z) - 1);
density-power: sigma z exp(-beta z^2 / 2), with z = (y - mu)/sigma.
"""

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import ndtr
from scipy import optimize

from src import config

jax.config.update("jax_enable_x64", True)

CRITERIA = ("log", "crps", "dp")


def score(criterion: str, mu, y, sigma, beta: float = config.BETA):
    """Proper score of N(mu, sigma^2) at y."""
    z = (y - mu) / sigma
    if criterion == "log":
        return jnp.log(sigma) + 0.5 * jnp.log(2 * jnp.pi) + 0.5 * z ** 2
    if criterion == "crps":
        return sigma * (z * (2 * ndtr(z) - 1) + 2 * jnp.exp(-z ** 2 / 2) / jnp.sqrt(2 * jnp.pi) - 1 / jnp.sqrt(jnp.pi))
    if criterion == "dp":  # density-power score: int p^(1+beta) - (1 + 1/beta) p(y)^beta
        p = jnp.exp(-z ** 2 / 2) / (sigma * jnp.sqrt(2 * jnp.pi))
        integral = sigma ** (-beta) * (2 * jnp.pi) ** (-beta / 2) * (1 + beta) ** (-0.5)
        return integral - (1 + 1 / beta) * p ** beta
    raise ValueError(criterion)


def update(criterion: str, mu, y, sigma, beta: float = config.BETA):
    """Scaled location update u_S(y, mu) in flow units."""
    z = (y - mu) / sigma
    if criterion == "log":
        return y - mu
    if criterion == "crps":
        return sigma * (2 * ndtr(z) - 1)
    if criterion == "dp":
        return sigma * z * jnp.exp(-beta * z ** 2 / 2)
    raise ValueError(criterion)


def filter_path(criterion: str, theta, y, sigma: float):
    """mu_1..mu_T with mu_1 = mubar = omega/(1-phi); theta = (mubar, phi, alpha)."""
    mubar, phi, alpha = theta[0], theta[1], theta[2]
    omega = mubar * (1 - phi)

    def step(mu, yt):
        return omega + phi * mu + alpha * update(criterion, mu, yt, sigma), mu

    return jax.lax.scan(step, mubar, jnp.asarray(y))[1]


def _fit(criterion: str, y: np.ndarray, sigma: float | None, phi_fixed: float | None = None) -> dict:
    """Minimise the training mean score from fixed starts; sigma is estimated when None (log criterion)."""
    y = jnp.asarray(y)

    def objective(par):
        sig = jnp.exp(par[3]) if sigma is None else sigma
        mu = filter_path(criterion, par[:3], y, sig)
        return jnp.mean(score(criterion, mu, y, sig))

    vg = jax.jit(jax.value_and_grad(objective))

    def f(par):
        v, g = vg(jnp.asarray(par))
        return float(v), np.asarray(g, dtype=float)

    mean, sd = float(np.mean(y)), float(np.std(y))
    phi_bounds = (-config.EXP4_PHI_MAX, config.EXP4_PHI_MAX) if phi_fixed is None else (phi_fixed, phi_fixed)
    bounds = [(float(np.min(y)), float(np.max(y))), phi_bounds,
              (config.EXP4_ALPHA_MIN, config.EXP9_ALPHA_MAX), (np.log(sd) - 3, np.log(sd) + 3)]
    best = None
    for phi0, a0 in zip((0.9, 0.5, 0.0, 0.8, 0.95, 0.3, 0.7, -0.3), (0.3, 0.5, 0.8, 0.1, 0.2, 0.6, 0.4, 0.5)):
        phi0 = phi0 if phi_fixed is None else phi_fixed
        res = optimize.minimize(f, [mean, phi0, a0, np.log(sd)], jac=True, method="L-BFGS-B",
                                bounds=bounds if sigma is None else bounds[:3] + [(0.0, 0.0)],
                                options={"maxiter": 500, "ftol": 1e-12, "gtol": 1e-9})
        if best is None or res.fun < best.fun:
            best = res
    x = best.x
    return {"theta": x[:3], "sigma": float(np.exp(x[3])) if sigma is None else sigma, "objective": float(best.fun)}


def fit_location_cells(y_train: np.ndarray, phi_fixed: float | None = None) -> dict:
    """Fit the log cell with sigma estimated (sigma_log), then the CRPS and density-power cells at that sigma.

    phi_fixed pins the persistence (profile fit) for the sensitivity analysis; None estimates it.
    """
    fits = {"log": _fit("log", y_train, None, phi_fixed)}
    sigma_log = fits["log"]["sigma"]
    for crit in ("crps", "dp"):
        fits[crit] = _fit(crit, y_train, sigma_log, phi_fixed)
    return fits
