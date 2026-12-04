"""Reference-state catalogue of scoring rules (paper S9: Tables S1, S2, S4; Figure S1).

All quantities are evaluated at the Gaussian unit-variance reference state lambda = 0
under y ~ N(0, 1).  psi_S(lambda, y) = u_S(lambda, z)/G_S(lambda) is the raw score
derivative -dS/dlambda, J_S = R_S''(0) = -E[d psi/d lambda] and K_S = Var(psi_S).
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from scipy import integrate, optimize

from src import config
from src.scores import (dg_gauss_crps, dg_t_crps, dg_t_log, g_gauss_crps, g_gauss_dp,
                        g_gauss_log, g_t_crps, g_t_log, q_pdf, u_gauss_mmd)

RULES = ["gauss_log", "gauss_dp", "gauss_crps", "gauss_mmd", "t_log"]


def update_and_scaling(rule: str) -> tuple[Callable, Callable]:
    """Return (u(lam, z), G(lam)) for a rule: finite-step update and scaling (paper S9)."""
    b = config.BETA
    if rule == "gauss_log":
        return (lambda lam, z: g_gauss_log(z)), (lambda lam: 2.0 + 0.0 * lam)
    if rule == "t_log":
        return (lambda lam, z: g_t_log(z)), (lambda lam: 2.0 + 0.0 * lam)
    if rule == "gauss_dp":
        return (lambda lam, z: g_gauss_dp(z, b)), (lambda lam: 2.0 * np.exp(b * lam / 2.0))
    if rule == "gauss_crps":
        return (lambda lam, z: g_gauss_crps(z)), (lambda lam: 2.0 * np.exp(-lam / 2.0))
    if rule == "gauss_mmd":
        return (lambda lam, z: u_gauss_mmd(lam, z, config.MMD_ELL)), (lambda lam: 2.0 + 0.0 * lam)
    raise ValueError(rule)


def psi_raw(rule: str, lam: float, y: np.ndarray | float) -> np.ndarray:
    """Raw score derivative psi_S(lambda, y) = -dS/dlambda."""
    u, G = update_and_scaling(rule)
    return u(lam, np.asarray(y) * np.exp(-lam / 2.0)) / G(lam)


def _gauss_expect(f: Callable[[float], float]) -> float:
    """E[f(Z)], Z ~ N(0,1), f even, adaptive quadrature."""
    from scipy.stats import norm

    val, _ = integrate.quad(lambda x: f(x) * norm.pdf(x), 0.0, np.inf,
                            epsabs=1e-13, epsrel=1e-13, limit=500)
    return 2.0 * val


def curvature_J(rule: str, h: float = 1e-3) -> float:
    """J_S = -E[d psi_S/d lambda] at lambda = 0, 4th-order central difference in lambda."""
    def dpsi(y: float) -> float:
        f = lambda l: float(psi_raw(rule, l, y))
        return (-f(2 * h) + 8 * f(h) - 8 * f(-h) + f(-2 * h)) / (12 * h)

    return -_gauss_expect(dpsi)


def innovation_variance_K(rule: str) -> float:
    """K_S = Var(psi_S(0, Z)) under N(0,1)."""
    mean = _gauss_expect(lambda y: float(psi_raw(rule, 0.0, y)))
    second = _gauss_expect(lambda y: float(psi_raw(rule, 0.0, y)) ** 2)
    return second - mean ** 2


def table_s1() -> list[dict]:
    """Table S1 rows: J_S, K_S and sqrt(K_S)/|J_S| for the four Gaussian-working rules."""
    rows = []
    for rule in RULES[:4]:
        J, K = curvature_J(rule), innovation_variance_K(rule)
        rows.append({"rule": rule, "J_S": J, "K_S": K, "sqrtK_over_absJ": np.sqrt(K) / abs(J)})
    return rows


def normalised_driver(rule: str, J: float, z: np.ndarray) -> np.ndarray:
    """Curvature-normalised driver g_S^o(z) = psi_S(0, z)/J_S (Figure S1)."""
    return psi_raw(rule, 0.0, z) / J


def sup_abs_driver(rule: str, J: float) -> float:
    """M = sup_z |g_S^o(z)| over a wide grid plus the tail limit (infinite for the Gaussian log rule)."""
    if rule == "gauss_log":
        return np.inf
    z = np.concatenate([np.linspace(0.0, 60.0, 600001), [1e6]])
    return float(np.max(np.abs(normalised_driver(rule, J, z))))


def table_s2(J_by_rule: dict[str, float], alpha: float = config.EXP10_ALPHA,
             phi: float = config.EXP10_PHI, B: float = config.EXP10_B) -> list[dict]:
    """Table S2: g^o(B), initial response alpha |g^o(B)-g^o(0)| and bound 2 alpha M/(1-|phi|)."""
    rows = []
    for rule in ["gauss_log", "gauss_dp", "gauss_crps", "gauss_mmd", "t_log"]:
        J = J_by_rule[rule]
        gB = float(normalised_driver(rule, J, np.array(B)))
        g0 = float(normalised_driver(rule, J, np.array(0.0)))
        M = sup_abs_driver(rule, J)
        rows.append({"rule": rule, "g_o_B": gB, "initial_response": alpha * abs(gB - g0),
                     "cumulative_bound": 2.0 * alpha * M / (1.0 - abs(phi))})
    return rows


def table_s4() -> list[dict]:
    """Table S4: analytic maxima M+ of m_S(z) = z g_S'(z)/2 for the bounded monotone cells."""
    out = []
    m_crps = lambda z: 0.5 * z * dg_gauss_crps(z)
    m_tlog = lambda z: 0.5 * z * dg_t_log(z)
    m_tcrps = lambda z: 0.5 * z * dg_t_crps(z)
    for name, m, closed in [("gauss_crps", m_crps, np.sqrt(2 / np.pi) / np.e),
                            ("t_log", m_tlog, 7.0 / 4.0),
                            ("t_crps", m_tcrps, None)]:
        res = optimize.minimize_scalar(lambda z: -float(m(z)), bounds=(0.0, 20.0),
                                       method="bounded", options={"xatol": 1e-12})
        out.append({"cell": name, "M_plus_numeric": float(-res.fun), "argmax_z2": float(res.x ** 2),
                    "M_plus_closed_form": closed})
    return out
