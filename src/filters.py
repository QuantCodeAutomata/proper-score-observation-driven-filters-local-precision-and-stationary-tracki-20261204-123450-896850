"""Score-driven log-variance filters lambda_{t+1} = omega + phi lambda_t + alpha u_S(y_t, lambda_t) (paper S2, App. B).

JAX (float64) implementation of the eight density x criterion cells (Gaussian / variance-standardised
Student-t_nu working density; log, density-power, CRPS, MMD-RBF criteria), with
automatic-differentiation gradients of the training objective for L-BFGS-B fitting.

Public signatures
-----------------
make_cell(density, criterion, nu=6.0, beta=0.15, ell=None) -> Cell
Cell.score(lam, y) -> predictive score S(P_lam, y)          (jax, scalar or array)
Cell.update(lam, y) -> scaled update u_S(y, lam)            (jax)
filter_path(cell, theta, y) -> lam array (T,) with lam[t] the state used to predict y[t]
mean_score(cell, theta, y) -> training objective Q_T(theta)
fit_cell(cell, y_train, n_starts=8) -> dict(theta=(lbar, phi, alpha), omega, phi, alpha, objective, ...)
path_derivative(cell, theta, y) -> A_t = d lam_{t+1}/d lam_t along the path
theta = (lbar, phi, alpha) with omega = lbar (1 - phi), so that lam_1 = lbar = omega/(1-phi).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import betainc, betaln, gammaln, ndtr
from scipy import optimize

from src import config
from src.scores import C_nu_beta, c_nu, c_beta, kappa_beta, q_ppf

jax.config.update("jax_enable_x64", True)

LAMBDA_TABLE = np.linspace(-14.0, 14.0, 2801)  # lambda grid of the Student-MMD self-term table


@dataclass(frozen=True)
class Cell:
    """A density x criterion cell: callables for the predictive score and the scaled update."""

    name: str
    density: str
    criterion: str
    score: Callable
    update: Callable


# ------------------------------------------------------------ Student helpers
def _q_pdf(z, nu):
    d = nu - 2.0
    logc = gammaln((nu + 1.0) / 2.0) - gammaln(nu / 2.0) - 0.5 * jnp.log(jnp.pi * d)
    return jnp.exp(logc - 0.5 * (nu + 1.0) * jnp.log1p(z ** 2 / d))


def _q_cdf(z, nu):
    x = z / jnp.sqrt((nu - 2.0) / nu)
    tail = 0.5 * betainc(nu / 2.0, 0.5, nu / (nu + x ** 2))
    return jnp.where(x > 0, 1.0 - tail, tail)


@lru_cache(maxsize=None)
def _student_mmd_tables(nu: float, ell: float, n_nodes: int = config.EXP4_MMD_GL_NODES):
    """Nodes/weights (PIT + Gauss-Legendre) and the self-term table h(lam), h'(lam) of the Student MMD."""
    x, w = np.polynomial.legendre.leggauss(n_nodes)
    u, w = 0.5 * (x + 1.0), 0.5 * w
    z = q_ppf(u, nu)
    n2 = 128
    x2, w2 = np.polynomial.legendre.leggauss(n2)
    u2, w2 = 0.5 * (x2 + 1.0), 0.5 * w2
    z2 = q_ppf(u2, nu)
    d2 = (z2[:, None] - z2[None, :]) ** 2 / (2.0 * ell ** 2)
    ww = w2[:, None] * w2[None, :]
    h = np.empty_like(LAMBDA_TABLE)
    dh = np.empty_like(LAMBDA_TABLE)
    for i, lam in enumerate(LAMBDA_TABLE):
        e = np.exp(lam) * d2
        k = np.exp(-e)
        h[i] = np.sum(ww * k)
        dh[i] = -np.sum(ww * k * e)
    return z, w, h, dh


# ---------------------------------------------------------------- the cells
def make_cell(density: str, criterion: str, nu: float = config.NU_WORK,
              beta: float = config.BETA, ell: float | None = None) -> Cell:
    """Build a cell. density in {gauss, t}; criterion in {log, dp, crps, mmd}; ell required for mmd."""
    sq2pi = float(np.sqrt(2.0 / np.pi))
    ipi = float(1.0 / np.sqrt(np.pi))
    cb, kb = c_beta(beta), kappa_beta(beta)
    name = f"{density}_{criterion}"

    if density == "gauss":
        if criterion == "log":
            score = lambda lam, y: 0.5 * jnp.log(2 * jnp.pi) + 0.5 * lam + 0.5 * jnp.exp(-lam) * y ** 2
            update = lambda lam, y: (y * jnp.exp(-lam / 2.0)) ** 2 - 1.0
        elif criterion == "dp":
            def score(lam, y):
                z = y * jnp.exp(-lam / 2.0)
                return cb * jnp.exp(-beta * lam / 2.0) * ((1 + beta) ** -0.5
                                                         - (1 + 1 / beta) * jnp.exp(-beta * z ** 2 / 2.0))

            def update(lam, y):
                z = y * jnp.exp(-lam / 2.0)
                return (1 + beta) * cb * jnp.exp(-beta * z ** 2 / 2.0) * (z ** 2 - 1.0) + kb
        elif criterion == "crps":
            def score(lam, y):
                z = y * jnp.exp(-lam / 2.0)
                return jnp.exp(lam / 2.0) * (z * (2 * ndtr(z) - 1) + 2 * jnp.exp(-z ** 2 / 2) / jnp.sqrt(2 * jnp.pi) - ipi)

            update = lambda lam, y: ipi - sq2pi * jnp.exp(-(y * jnp.exp(-lam / 2.0)) ** 2 / 2.0)
        elif criterion == "mmd":
            assert ell is not None
            def score(lam, y):
                v = jnp.exp(lam)
                return (1.0 - 2.0 * ell / jnp.sqrt(ell ** 2 + v) * jnp.exp(-y ** 2 / (2 * (ell ** 2 + v)))
                        + ell / jnp.sqrt(ell ** 2 + 2 * v))

            def update(lam, y):
                z = y * jnp.exp(-lam / 2.0)
                r = ell * jnp.exp(-lam / 2.0)
                D = r ** 2 + 1.0
                return (2.0 * (r / jnp.sqrt(D)) * jnp.exp(-z ** 2 / (2 * D)) * (z ** 2 / D ** 2 - 1.0 / D)
                        + 2.0 * r / (r ** 2 + 2.0) ** 1.5)
        else:
            raise ValueError(criterion)
    elif density == "t":
        d = nu - 2.0
        if criterion == "log":
            lc = float(np.log(np.sqrt(d)) + betaln(0.5, nu / 2.0))
            score = lambda lam, y: lc + 0.5 * lam + 0.5 * (nu + 1.0) * jnp.log1p(y ** 2 * jnp.exp(-lam) / d)
            update = lambda lam, y: (nu + 1.0) * z2(lam, y) / (d + z2(lam, y)) - 1.0
        elif criterion == "dp":
            C = C_nu_beta(nu, beta)

            def score(lam, y):
                z = y * jnp.exp(-lam / 2.0)
                dens = jnp.exp(-lam / 2.0) * _q_pdf(z, nu)
                return C * jnp.exp(-beta * lam / 2.0) - (1 + 1 / beta) * dens ** beta

            def update(lam, y):
                z = y * jnp.exp(-lam / 2.0)
                return beta * C - (1 + beta) * _q_pdf(z, nu) ** beta * (d - nu * z ** 2) / (d + z ** 2)
        elif criterion == "crps":
            cn = c_nu(nu)

            def score(lam, y):
                z = y * jnp.exp(-lam / 2.0)
                return jnp.exp(lam / 2.0) * (z * (2 * _q_cdf(z, nu) - 1)
                                             + 2 * _q_pdf(z, nu) * (d + z ** 2) / (nu - 1.0) - cn)

            def update(lam, y):
                z = y * jnp.exp(-lam / 2.0)
                return cn - 2.0 * (d + z ** 2) * _q_pdf(z, nu) / (nu - 1.0)
        elif criterion == "mmd":
            assert ell is not None
            zn, wn, h, dh = _student_mmd_tables(float(nu), float(ell))
            zn, wn, h_t, dh_t = map(jnp.asarray, (zn, wn, h, dh))
            lam_t = jnp.asarray(LAMBDA_TABLE)

            def _A(lam, y):
                x = jnp.exp(lam / 2.0) * zn
                return jnp.sum(wn * jnp.exp(-(x - y) ** 2 / (2 * ell ** 2))), x

            def score(lam, y):
                A, _ = _A(lam, y)
                return 1.0 - 2.0 * A + jnp.interp(lam, lam_t, h_t)

            def update(lam, y):
                x = jnp.exp(lam / 2.0) * zn
                k = jnp.exp(-(x - y) ** 2 / (2 * ell ** 2))
                dA = jnp.sum(wn * k * (y - x) / ell ** 2 * 0.5 * x)
                return 2.0 * (2.0 * dA - jnp.interp(lam, lam_t, dh_t))
        else:
            raise ValueError(criterion)
    else:
        raise ValueError(density)
    return Cell(name, density, criterion, score, update)


def z2(lam, y):
    """Squared standardised residual (y e^{-lam/2})^2."""
    return y ** 2 * jnp.exp(-lam)


# ---------------------------------------------------------------- recursion
def filter_path(cell: Cell, theta, y) -> jnp.ndarray:
    """States lam_1..lam_T (lam_t predicts y_t); lam_1 = lbar = omega/(1-phi)."""
    lbar, phi, alpha = theta[0], theta[1], theta[2]
    omega = lbar * (1.0 - phi)

    def step(lam, yt):
        return omega + phi * lam + alpha * cell.update(lam, yt), lam

    _, lams = jax.lax.scan(step, lbar, jnp.asarray(y))
    return lams


def mean_score(cell: Cell, theta, y) -> jnp.ndarray:
    """Training objective Q_T(theta) = T^-1 sum_t S(P_{lam_t}, y_t)."""
    y = jnp.asarray(y)
    return jnp.mean(jax.vmap(cell.score)(filter_path(cell, theta, y), y))


def path_derivative(cell: Cell, theta, y) -> jnp.ndarray:
    """A_t = d lam_{t+1} / d lam_t = phi + alpha du/dlam along the path."""
    y = jnp.asarray(y)
    lams = filter_path(cell, theta, y)
    du = jax.vmap(jax.grad(cell.update, argnums=0))(lams, y)
    return theta[1] + theta[2] * du


def default_starts(n_starts: int = config.EXP4_N_STARTS) -> np.ndarray:
    """Deterministic start grid of (lbar, phi, alpha): n_starts points (not reported in the paper)."""
    phis = [0.90, 0.95, 0.98, 0.99, 0.80, 0.97, 0.93, 0.985]
    alphas = [0.02, 0.05, 0.10, 0.03, 0.15, 0.08, 0.04, 0.06]
    return np.array([[0.0, p, a] for p, a in zip(phis[:n_starts], alphas[:n_starts])])


def fit_cell(cell: Cell, y_train, n_starts: int = config.EXP4_N_STARTS,
             lbar_start: float | None = None) -> dict:
    """Minimise the training mean score by L-BFGS-B (AD gradients) from fixed starts; keep the best.

    Restrictions: |phi| <= EXP4_PHI_MAX, alpha in [EXP4_ALPHA_MIN, EXP4_ALPHA_MAX],
    |lbar| <= EXP4_LAMBDA_BAR_BOUND. Starts' lbar is the log of the training variance.
    """
    y = jnp.asarray(np.asarray(y_train, dtype=float))
    obj = jax.jit(jax.value_and_grad(lambda th: mean_score(cell, th, y)))
    hess = jax.jit(jax.hessian(lambda th: mean_score(cell, th, y)))

    def f(th):
        v, g = obj(jnp.asarray(th))
        v, g = float(v), np.asarray(g, dtype=float)
        if not np.isfinite(v) or not np.all(np.isfinite(g)):
            return 1e10, np.zeros(3)
        return v, g

    l0 = float(np.log(np.var(np.asarray(y_train)))) if lbar_start is None else lbar_start
    bounds = [(-config.EXP4_LAMBDA_BAR_BOUND, config.EXP4_LAMBDA_BAR_BOUND),
              (-config.EXP4_PHI_MAX, config.EXP4_PHI_MAX),
              (config.EXP4_ALPHA_MIN, config.EXP4_ALPHA_MAX)]
    runs = []
    for s in default_starts(n_starts):
        x0 = np.array([l0, s[1], s[2]])
        res = optimize.minimize(f, x0, jac=True, method="L-BFGS-B", bounds=bounds,
                                options={"maxiter": 500, "maxfun": 1000, "ftol": 1e-12, "gtol": 1e-8})
        runs.append(res)
    runs.sort(key=lambda r: r.fun)
    best = runs[0]
    th = best.x
    grad = np.asarray(obj(jnp.asarray(th))[1])
    H = np.asarray(hess(jnp.asarray(th)))
    eig = np.linalg.eigvalsh(0.5 * (H + H.T))
    return {"theta": th, "lbar": th[0], "omega": th[0] * (1 - th[1]), "phi": th[1], "alpha": th[2],
            "objective": float(best.fun),
            "objective_gap": float(runs[1].fun - runs[0].fun) if len(runs) > 1 else 0.0,
            "grad_norm": float(np.linalg.norm(grad)),
            "hess_min_eig": float(eig.min()), "hess_cond": float(eig.max() / max(abs(eig.min()), 1e-300))}
