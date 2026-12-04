"""Population tracking constants of scale-equivariant proper-score cells (paper S4.4, S6.1, Table 3).

For a scaled driver g_S and an innovation law F with unit variance:
  M_S(delta) = E_F[g_S(e^{-delta/2} eps)] = 0           -> target shift delta_S(F)
  b_S        = E_F[m_S(w eps)],  w = e^{-delta_S/2}, m_S(z) = z g_S'(z)/2
  Xi_S       = E_F[g_S(w eps)^2]
  kappa_S    = Xi_S / b_S^2,  eff_S = 1/(I_F kappa_S),  multiplier = eff_S^{-1/2}
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy import integrate, optimize
from scipy.stats import norm

from src import config
from src.scores import get_cell, innovation_pdf, m_function, score_gauss_crps


def fisher_information_closed_form(nu: float | None) -> float:
    """Innovation Fisher information of the scale: 1/2 (Gaussian), nu/(2(nu+3)) (standardised t_nu)."""
    return 0.5 if nu is None else nu / (2.0 * (nu + 3.0))


def expectation(f: Callable[[np.ndarray], np.ndarray], nu: float | None,
                eps: float = config.EXP1_QUAD_EPS) -> float:
    """E_F[f(eps)] for an even function f by adaptive quadrature on [0, inf) (doubled)."""
    pdf = innovation_pdf(nu)
    val, _ = integrate.quad(lambda x: float(f(x) * pdf(x)), 0.0, np.inf,
                            epsabs=eps, epsrel=eps, limit=1000)
    return 2.0 * val


def fisher_information_quadrature(nu: float | None) -> float:
    """I_F = E[s_F(eps)^2] with s_F(y) = -1/2 - y f'(y)/(2 f(y)), by quadrature."""
    if nu is None:
        score = lambda y: -0.5 + 0.5 * y ** 2
    else:
        d = nu - 2.0
        score = lambda y: -0.5 + 0.5 * (nu + 1.0) * y ** 2 / (d + y ** 2)
    return expectation(lambda y: score(y) ** 2, nu)


def target_shift(g: Callable, nu: float | None) -> float:
    """Root delta_S(F) of E_F[g(e^{-delta/2} eps)] = 0 by bracketing and Brent's method."""
    mean_driver = lambda delta: expectation(lambda e: g(np.exp(-delta / 2.0) * e), nu)
    lo, hi = -0.5, 0.5
    flo, fhi = mean_driver(lo), mean_driver(hi)
    n = 0
    while flo * fhi > 0.0 and n < 40:
        lo, hi = 2.0 * lo, 2.0 * hi
        flo, fhi = mean_driver(lo), mean_driver(hi)
        n += 1
    if flo * fhi > 0.0:
        raise RuntimeError("target shift not bracketed")
    return float(optimize.brentq(mean_driver, lo, hi, xtol=config.EXP1_ROOT_XTOL, rtol=1e-14))


@dataclass
class CellConstants:
    """Population constants of one (cell, innovation law) pair."""

    delta: float
    b: float
    xi: float
    kappa: float
    fisher: float
    eff: float
    multiplier: float
    mean_driver_at_target: float


def cell_constants(name: str, nu: float | None, beta: float = config.BETA,
                   nu_work: float = config.NU_WORK) -> CellConstants:
    """Population constants of cell ``name`` under innovation law F (None = Gaussian, else t_nu).

    The Gaussian log rule has infinite curvature variability when E eps^4 = infinity
    (nu <= 4): efficiency 0 and multiplier inf are reported as conventions (Table 3).
    """
    g, dg = get_cell(name, beta=beta, nu_work=nu_work)
    m = m_function(dg)
    fisher = fisher_information_closed_form(nu)
    if name == "gauss_log" and nu is not None and nu <= 4.0:
        return CellConstants(0.0, 1.0, np.inf, np.inf, fisher, 0.0, np.inf, 0.0)
    delta = target_shift(g, nu)
    w = np.exp(-delta / 2.0)
    b = expectation(lambda e: m(w * e), nu)
    xi = expectation(lambda e: g(w * e) ** 2, nu)
    kappa = xi / b ** 2
    eff = 1.0 / (fisher * kappa)
    return CellConstants(delta, b, xi, kappa, fisher, eff, eff ** -0.5,
                         expectation(lambda e: g(w * e), nu))


def optimal_gain(sigma: float, xi: float) -> float:
    """Risk-minimising gain rho* = sigma / sqrt(Xi_S) of the bounded-driver reference recursion (Prop. 5.2)."""
    return sigma / np.sqrt(xi)


def ou_variance(rho: np.ndarray | float, b: float, xi: float, sigma: float):
    """Local Ornstein-Uhlenbeck variance V*(rho b) = (rho^2 Xi + sigma^2) / (2 rho b)."""
    return (np.asarray(rho) ** 2 * xi + sigma ** 2) / (2.0 * np.asarray(rho) * b)


def gaussian_crps_risk(delta: np.ndarray | float, nu: float | None) -> np.ndarray:
    """R_F(delta) = E_F[S_CRPS(P_delta, eps)] for the Gaussian CRPS working family (Prop. 5.2 reference frame)."""
    pdf = innovation_pdf(nu)
    out = []
    for d in np.atleast_1d(delta):
        val, _ = integrate.quad(lambda x: float(score_gauss_crps(d, x) * pdf(x)),
                                0.0, np.inf, epsabs=1e-13, epsrel=1e-13, limit=1000)
        out.append(2.0 * val)
    return np.array(out)
