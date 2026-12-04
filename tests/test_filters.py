"""Tests of the JAX score-driven cells: update = -G d S/d lambda, agreement with numpy scores, fitting."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from src import config, scores
from src.filters import fit_cell, filter_path, make_cell, mean_score, path_derivative

ELL = 1.7
CELLS = [(d, c) for d in ("gauss", "t") for c in ("log", "dp", "crps", "mmd")]


def scaling(criterion: str, lam: float) -> float:
    if criterion == "dp":
        return 2.0 * np.exp(config.BETA * lam / 2.0)
    if criterion == "crps":
        return 2.0 * np.exp(-lam / 2.0)
    return 2.0


@pytest.mark.parametrize("density,criterion", CELLS)
def test_update_equals_scaled_negative_score_derivative(density, criterion):
    cell = make_cell(density, criterion, ell=ELL)
    for lam in (-1.0, 0.3, 1.2):
        for y in (-2.5, -0.4, 0.1, 1.3, 4.0):
            dS = jax.grad(cell.score, argnums=0)(lam, y)
            u = cell.update(lam, y)
            np.testing.assert_allclose(float(u), -scaling(criterion, lam) * float(dS), rtol=5e-3, atol=1e-3)


def test_scores_match_numpy_reference():
    lam, y = 0.4, 1.1
    refs = {("gauss", "log"): scores.score_gauss_log, ("t", "log"): scores.score_t_log,
            ("gauss", "dp"): scores.score_gauss_dp, ("t", "dp"): scores.score_t_dp,
            ("gauss", "crps"): scores.score_gauss_crps, ("t", "crps"): scores.score_t_crps,
            ("gauss", "mmd"): lambda l, yy: scores.score_gauss_mmd(l, yy, ELL)}
    for (d, c), ref in refs.items():
        cell = make_cell(d, c, ell=ELL)
        np.testing.assert_allclose(float(cell.score(lam, y)), float(ref(lam, y)), rtol=1e-9)


def test_gaussian_mmd_update_matches_paper_formula():
    cell = make_cell("gauss", "mmd", ell=2.0)
    z = 1.3
    np.testing.assert_allclose(float(cell.update(0.0, z)), float(scores.u_gauss_mmd(0.0, z, 2.0)), rtol=1e-12)


def test_scores_are_proper_in_expectation():
    # E_{N(0,1)} S(P_lambda, y) is minimised at lambda = 0 for every Gaussian-working proper score.
    rng = np.random.default_rng(1)
    y = rng.standard_normal(200000)
    for c in ("log", "dp", "crps", "mmd"):
        cell = make_cell("gauss", c, ell=ELL)
        vals = {l: float(jnp.mean(jax.vmap(cell.score, (None, 0))(l, jnp.asarray(y)))) for l in (-0.3, 0.0, 0.3)}
        assert vals[0.0] < vals[-0.3] and vals[0.0] < vals[0.3]


def test_student_mmd_is_proper_in_expectation():
    rng = np.random.default_rng(2)
    y = rng.standard_t(6, 100000) * np.sqrt(4 / 6)
    cell = make_cell("t", "mmd", ell=ELL)
    vals = {l: float(jnp.mean(jax.vmap(cell.score, (None, 0))(l, jnp.asarray(y)))) for l in (-0.3, 0.0, 0.3)}
    assert vals[0.0] < vals[-0.3] and vals[0.0] < vals[0.3]


def test_filter_start_and_path_derivative_shape():
    cell = make_cell("gauss", "log")
    y = np.random.default_rng(0).standard_normal(50)
    th = jnp.array([0.2, 0.9, 0.05])
    lams = filter_path(cell, th, y)
    assert lams.shape == (50,) and float(lams[0]) == pytest.approx(0.2)
    A = path_derivative(cell, th, y)
    assert A.shape == (50,)


def simulate_gauss_log(n, omega=0.0, phi=0.97, alpha=0.05, seed=0):
    rng = np.random.default_rng(seed)
    y = np.empty(n)
    lam = omega / (1 - phi)
    for t in range(n):
        y[t] = np.exp(lam / 2) * rng.standard_normal()
        lam = omega + phi * lam + alpha * (y[t] ** 2 * np.exp(-lam) - 1)
    return y


def test_fit_recovers_parameters_gauss_log():
    y = simulate_gauss_log(6000, omega=0.03 * 0.0 + 0.0, phi=0.95, alpha=0.08)
    cell = make_cell("gauss", "log")
    fit = fit_cell(cell, y, n_starts=3)
    assert 0.85 < fit["phi"] < 0.9999 and fit["alpha"] > 0.0
    assert np.isfinite(fit["objective"]) and fit["grad_norm"] < 1e-3
    q0 = float(mean_score(cell, jnp.array([np.log(np.var(y)), 0.9, 1e-6]), y))
    assert fit["objective"] <= q0
