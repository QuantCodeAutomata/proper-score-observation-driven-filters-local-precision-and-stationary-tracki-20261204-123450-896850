"""Scale-family proper scores, scaled drivers g_S(z) and their derivatives (paper S9).

Conventions: z = y * exp(-lambda/2); the scaled driver g_S(z) satisfies
u_S(y, lambda) = G_S(lambda) * psi_S(y, lambda) with psi_S = -d S / d lambda.
Working laws are unit-variance Gaussian or variance-standardised Student-t_nu.
All functions are vectorised numpy/scipy implementations used for population
(quadrature) computations; the JAX counterparts used for fitting live in
src/filters.py and are checked against these in the tests.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from scipy import integrate
from scipy.special import beta as beta_fn
from scipy.special import gammaln
from scipy.stats import norm
from scipy.stats import t as student_t

from src import config

SQRT_PI_INV = 1.0 / np.sqrt(np.pi)


# ----------------------------------------------------------------- densities
def t_scale(nu: float) -> float:
    """Scale sqrt((nu-2)/nu) turning a standard t_nu into a unit-variance law."""
    assert nu > 2.0
    return float(np.sqrt((nu - 2.0) / nu))


def q_pdf(z: np.ndarray, nu: float) -> np.ndarray:
    """Variance-standardised Student-t_nu density q_nu(z)."""
    d = nu - 2.0
    logc = gammaln((nu + 1.0) / 2.0) - gammaln(nu / 2.0) - 0.5 * np.log(np.pi * d)
    return np.exp(logc - 0.5 * (nu + 1.0) * np.log1p(np.asarray(z) ** 2 / d))


def q_cdf(z: np.ndarray, nu: float) -> np.ndarray:
    """Variance-standardised Student-t_nu distribution function."""
    return student_t.cdf(np.asarray(z) / t_scale(nu), df=nu)


def q_ppf(u: np.ndarray, nu: float) -> np.ndarray:
    """Variance-standardised Student-t_nu quantile function."""
    return student_t.ppf(u, df=nu) * t_scale(nu)


def innovation_pdf(nu: float | None) -> Callable[[np.ndarray], np.ndarray]:
    """Density of the unit-variance innovation law; ``nu=None`` is the Gaussian."""
    if nu is None:
        return norm.pdf
    return lambda x: q_pdf(x, nu)


# ------------------------------------------------------------ constants
def c_beta(beta: float = config.BETA) -> float:
    """c_beta = (2 pi)^(-beta/2)."""
    return float((2.0 * np.pi) ** (-beta / 2.0))


def kappa_beta(beta: float = config.BETA) -> float:
    """kappa_beta = beta c_beta (1+beta)^(-1/2)."""
    return float(beta * c_beta(beta) / np.sqrt(1.0 + beta))


def c_nu(nu: float) -> float:
    """CRPS constant c_nu = 2 sqrt(nu-2)/(nu-1) B(1/2, nu-1/2)/B(1/2, nu/2)^2 (S9.1)."""
    return float(2.0 * np.sqrt(nu - 2.0) / (nu - 1.0)
                 * beta_fn(0.5, nu - 0.5) / beta_fn(0.5, nu / 2.0) ** 2)


def C_nu_beta(nu: float = config.NU_WORK, beta: float = config.BETA) -> float:
    """C_{nu,beta} = int q_nu^(1+beta) dx by adaptive quadrature."""
    val, _ = integrate.quad(lambda x: q_pdf(x, nu) ** (1.0 + beta), 0.0, np.inf,
                            epsabs=1e-13, epsrel=1e-13, limit=500)
    return 2.0 * val


# ---------------------------------------------------------------- drivers
def g_gauss_log(z):
    """Gaussian log driver g(z) = z^2 - 1 (G = 2)."""
    z = np.asarray(z, dtype=float)
    return z ** 2 - 1.0


def dg_gauss_log(z):
    return 2.0 * np.asarray(z, dtype=float)


def g_t_log(z, nu: float = config.NU_WORK):
    """Student-t_nu log driver (nu+1) z^2/((nu-2)+z^2) - 1 (G = 2)."""
    z = np.asarray(z, dtype=float)
    return (nu + 1.0) * z ** 2 / ((nu - 2.0) + z ** 2) - 1.0


def dg_t_log(z, nu: float = config.NU_WORK):
    z = np.asarray(z, dtype=float)
    d = nu - 2.0
    return 2.0 * (nu + 1.0) * z * d / (d + z ** 2) ** 2


def g_gauss_dp(z, beta: float = config.BETA):
    """Gaussian density-power driver (1+beta) c e^{-beta z^2/2}(z^2-1) + kappa (G = 2 e^{beta lam/2})."""
    z = np.asarray(z, dtype=float)
    return ((1.0 + beta) * c_beta(beta) * np.exp(-beta * z ** 2 / 2.0) * (z ** 2 - 1.0)
            + kappa_beta(beta))


def dg_gauss_dp(z, beta: float = config.BETA):
    z = np.asarray(z, dtype=float)
    return ((1.0 + beta) * c_beta(beta) * np.exp(-beta * z ** 2 / 2.0)
            * (2.0 * z - beta * z * (z ** 2 - 1.0)))


def g_gauss_crps(z):
    """Gaussian CRPS driver pi^(-1/2) - sqrt(2/pi) e^{-z^2/2} (G = 2 e^{-lam/2})."""
    z = np.asarray(z, dtype=float)
    return SQRT_PI_INV - np.sqrt(2.0 / np.pi) * np.exp(-z ** 2 / 2.0)


def dg_gauss_crps(z):
    z = np.asarray(z, dtype=float)
    return np.sqrt(2.0 / np.pi) * z * np.exp(-z ** 2 / 2.0)


def g_t_crps(z, nu: float = config.NU_WORK):
    """Student-t_nu CRPS driver c_nu - 2 (d+z^2) q_nu(z)/(nu-1) (G = 2 e^{-lam/2})."""
    z = np.asarray(z, dtype=float)
    return c_nu(nu) - 2.0 * ((nu - 2.0) + z ** 2) * q_pdf(z, nu) / (nu - 1.0)


def dg_t_crps(z, nu: float = config.NU_WORK):
    z = np.asarray(z, dtype=float)
    return 2.0 * z * q_pdf(z, nu)


def g_t_dp(z, nu: float = config.NU_WORK, beta: float = config.BETA,
           C: float | None = None):
    """Student-t_nu density-power driver beta C - (1+beta) q^beta (d - nu z^2)/(d + z^2)."""
    z = np.asarray(z, dtype=float)
    C = C_nu_beta(nu, beta) if C is None else C
    d = nu - 2.0
    return beta * C - (1.0 + beta) * q_pdf(z, nu) ** beta * (d - nu * z ** 2) / (d + z ** 2)


def dg_t_dp(z, nu: float = config.NU_WORK, beta: float = config.BETA):
    z = np.asarray(z, dtype=float)
    d = nu - 2.0
    r = (d - nu * z ** 2) / (d + z ** 2)
    dr = -2.0 * z * d * (nu + 1.0) / (d + z ** 2) ** 2
    dqb = -beta * (nu + 1.0) * z / (d + z ** 2) * q_pdf(z, nu) ** beta
    return -(1.0 + beta) * (dqb * r + q_pdf(z, nu) ** beta * dr)


# Registry of the six scale-equivariant cells of Table 3 (name -> (g, g')).
def get_cell(name: str, beta: float = config.BETA, nu_work: float = config.NU_WORK):
    """Return (g, dg) callables for a named cell.

    Names: gauss_log, t_log, gauss_dp, gauss_crps, t_crps, t_dp.
    """
    if name == "gauss_log":
        return g_gauss_log, dg_gauss_log
    if name == "t_log":
        return (lambda z: g_t_log(z, nu_work)), (lambda z: dg_t_log(z, nu_work))
    if name == "gauss_dp":
        return (lambda z: g_gauss_dp(z, beta)), (lambda z: dg_gauss_dp(z, beta))
    if name == "gauss_crps":
        return g_gauss_crps, dg_gauss_crps
    if name == "t_crps":
        return (lambda z: g_t_crps(z, nu_work)), (lambda z: dg_t_crps(z, nu_work))
    if name == "t_dp":
        C = C_nu_beta(nu_work, beta)
        return ((lambda z: g_t_dp(z, nu_work, beta, C)),
                (lambda z: dg_t_dp(z, nu_work, beta)))
    raise ValueError(f"unknown cell {name!r}")


def m_function(dg: Callable) -> Callable:
    """Scale-derivative function m_S(z) = z g_S'(z) / 2 (paper Corollary 4.7)."""
    return lambda z: 0.5 * np.asarray(z, dtype=float) * dg(z)


# --------------------------------------------------------------- raw scores
def score_gauss_log(lam, y):
    return 0.5 * np.log(2 * np.pi) + 0.5 * lam + 0.5 * np.exp(-lam) * np.asarray(y) ** 2


def score_t_log(lam, y, nu: float = config.NU_WORK):
    z = np.asarray(y) * np.exp(-lam / 2.0)
    return (np.log(np.sqrt(nu - 2.0) * beta_fn(0.5, nu / 2.0)) + 0.5 * lam
            + 0.5 * (nu + 1.0) * np.log1p(z ** 2 / (nu - 2.0)))


def score_gauss_dp(lam, y, beta: float = config.BETA):
    z = np.asarray(y) * np.exp(-lam / 2.0)
    return c_beta(beta) * np.exp(-beta * lam / 2.0) * (
        (1.0 + beta) ** -0.5 - (1.0 + 1.0 / beta) * np.exp(-beta * z ** 2 / 2.0))


def score_gauss_crps(lam, y):
    z = np.asarray(y) * np.exp(-lam / 2.0)
    return np.exp(lam / 2.0) * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - SQRT_PI_INV)


def score_t_crps(lam, y, nu: float = config.NU_WORK):
    z = np.asarray(y) * np.exp(-lam / 2.0)
    return np.exp(lam / 2.0) * (z * (2 * q_cdf(z, nu) - 1)
                                + 2 * q_pdf(z, nu) * ((nu - 2.0) + z ** 2) / (nu - 1.0)
                                - c_nu(nu))


def score_t_dp(lam, y, nu: float = config.NU_WORK, beta: float = config.BETA):
    """Density-power score of the working t_nu law with variance e^lam."""
    z = np.asarray(y) * np.exp(-lam / 2.0)
    dens = np.exp(-lam / 2.0) * q_pdf(z, nu)
    return C_nu_beta(nu, beta) * np.exp(-beta * lam / 2.0) - (1.0 + 1.0 / beta) * dens ** beta


def score_gauss_mmd(lam, y, ell: float = config.MMD_ELL):
    v = np.exp(lam)
    return (1.0 - 2.0 * ell / np.sqrt(ell ** 2 + v)
            * np.exp(-np.asarray(y) ** 2 / (2.0 * (ell ** 2 + v)))
            + ell / np.sqrt(ell ** 2 + 2.0 * v))


def u_gauss_mmd(lam, z, ell: float = config.MMD_ELL):
    """MMD-RBF current-state update u_S(lambda, z) (paper S9); G_MMD = 2."""
    r = ell * np.exp(-lam / 2.0)
    D = r ** 2 + 1.0
    z = np.asarray(z, dtype=float)
    return (2.0 * (r / np.sqrt(D)) * np.exp(-z ** 2 / (2.0 * D)) * (z ** 2 / D ** 2 - 1.0 / D)
            + 2.0 * r / (r ** 2 + 2.0) ** 1.5)


def gauss_mmd_driver_at_reference(z, ell: float = config.MMD_ELL):
    """MMD update at lambda = 0 as a function of z (the display a_0 (z^2/D^2 - 1/D) + b_ell)."""
    return u_gauss_mmd(0.0, z, ell)
