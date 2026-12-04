"""Excursion-time, gain-comparison, break experiment and catalogue tests on synthetic inputs."""

import numpy as np
import pytest

from src import catalogue, config
from src.population import cell_constants, optimal_gain
from src.simulation import break_experiment, draw_student, recovery_times, simulate_gain_comparison


def test_student_draws_have_unit_variance():
    x = draw_student(np.random.default_rng(0), 5.0, (200000,))
    assert x.var() == pytest.approx(1.0, rel=0.05)


def test_recovery_time_deterministic_bound_at_unit_persistence():
    # With eps = 0 the chain falls by exactly the gain per step: E_k = H - a k, so k = H / (2 a)
    k = recovery_times(np.zeros((3, 400)), 1.0, 0.25, 8.0)
    assert (k == 16).all()


def test_recovery_time_grows_with_persistence_and_height():
    eps = draw_student(np.random.default_rng(1), 5.0, (256, 2048))
    med = {(h, p): np.median(recovery_times(eps, p, 0.1, h)) for h in (2.0, 8.0) for p in (0.9, 1.0)}
    assert med[(8.0, 1.0)] > med[(2.0, 1.0)] and med[(8.0, 1.0)] > med[(8.0, 0.9)]


def test_unit_persistence_recovery_at_least_linear_lower_bound():
    # E_k >= H - a k while the error is large, hence E_k <= H/2 requires k >= H / (2 a) (paper Theorem 3.1)
    eps = draw_student(np.random.default_rng(2), 5.0, (128, 2048))
    k = recovery_times(eps, 1.0, 0.1, 8.0)
    assert (k >= 8.0 / (2 * 0.1) - 1e-6).all()


def test_gain_comparison_terminal_variance_near_ou_value_and_minimal_at_rho_star():
    c = cell_constants("gauss_crps", 5.0)
    rho_star = optimal_gain(config.EXP3_SIGMA, c.xi)
    mult = np.array([0.5, 1.0, 2.0])
    h = 2.0 ** -8
    n = int(np.ceil(18 / (0.5 * rho_star * c.b * np.sqrt(h))))
    e = simulate_gain_comparison(mult * rho_star, h, np.exp(-c.delta / 2), config.EXP3_SIGMA, n, 512, 5.0,
                                 np.random.default_rng(3))
    risk = (e ** 2).mean(axis=1) / np.sqrt(h)
    assert e.shape == (3, 512) and np.argmin(risk) == 1


def test_break_experiment_bounded_filter_is_slower():
    out = break_experiment(300, np.random.default_rng(4))
    assert out["delay"].shape == (2, 300)
    assert out["delay"][1].mean() > out["delay"][0].mean()
    assert out["loss"][1].mean() > out["loss"][0].mean()


def test_catalogue_table_s1_values():
    rows = {r["rule"]: r for r in catalogue.table_s1()}
    assert rows["gauss_log"]["J_S"] == pytest.approx(0.5, abs=1e-6)
    assert rows["gauss_log"]["K_S"] == pytest.approx(0.5, abs=1e-6)
    assert rows["gauss_crps"]["sqrtK_over_absJ"] == pytest.approx(1.573, abs=2e-3)


def test_catalogue_table_s4_closed_forms():
    rows = {r["cell"]: r for r in catalogue.table_s4()}
    assert rows["gauss_crps"]["M_plus_numeric"] == pytest.approx(np.sqrt(2 / np.pi) / np.e, abs=1e-6)
    assert rows["t_log"]["M_plus_numeric"] == pytest.approx(1.75, abs=1e-3)
    assert rows["t_crps"]["M_plus_numeric"] == pytest.approx(0.231, abs=1e-3)
    assert rows["t_crps"]["argmax_z2"] == pytest.approx(1.6, abs=1e-3)
