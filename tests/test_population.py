"""Population constants of Table 3, closed-form identities and the Table 4 / Proposition 5.2 constants."""

import numpy as np
import pytest

from src import config
from src.population import (cell_constants, fisher_information_closed_form, fisher_information_quadrature,
                            optimal_gain, ou_variance)


@pytest.mark.parametrize("nu", [10.0, 6.0, 5.0])
def test_gaussian_log_efficiency_closed_form(nu):
    c = cell_constants("gauss_log", nu)
    assert c.eff == pytest.approx((nu - 4) * (nu + 3) / (nu * (nu - 1)), abs=1e-7)
    assert c.kappa == pytest.approx(2 + 6 / (nu - 4), abs=1e-7)
    assert c.delta == pytest.approx(0.0, abs=1e-9)


def test_correctly_specified_cells_have_unit_efficiency_and_zero_shift():
    for name, nu in [("gauss_log", None), ("t_log", 6.0)]:
        c = cell_constants(name, nu)
        assert c.eff == pytest.approx(1.0, abs=1e-8) and c.delta == pytest.approx(0.0, abs=1e-8)


def test_gaussian_log_conventions_for_infinite_fourth_moment():
    for nu in (4.0, 3.0):
        c = cell_constants("gauss_log", nu)
        assert c.eff == 0.0 and np.isinf(c.multiplier)


def test_student_log_target_shift_under_gaussian_innovations():
    c = cell_constants("t_log", None)
    assert c.delta == pytest.approx(0.139128390, abs=1e-8)


def test_student_log_diagnostics_at_nu6_reference():
    c = cell_constants("t_log", 6.0)
    assert c.mean_driver_at_target == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("nu", [None, 10.0, 6.0, 3.0])
def test_fisher_information_quadrature_matches_closed_form(nu):
    assert fisher_information_quadrature(nu) == pytest.approx(fisher_information_closed_form(nu), rel=1e-7)


def test_efficiency_in_unit_interval_and_multiplier_consistent():
    for name in config.EXP1_CELLS:
        for nu in config.EXP1_INNOVATION_NU:
            c = cell_constants(name, nu)
            assert 0.0 <= c.eff <= 1.0 + 1e-9
            if c.eff > 0:
                assert c.multiplier == pytest.approx(c.eff ** -0.5)


def test_crps_t5_constants_of_proposition_5_2():
    c = cell_constants("gauss_crps", 5.0)
    assert c.delta == pytest.approx(-0.249230, abs=1e-6)
    assert c.b == pytest.approx(0.129757, abs=1e-6)
    assert c.xi == pytest.approx(0.0556134, abs=1e-7)
    rho = optimal_gain(config.EXP3_SIGMA, c.xi)
    assert rho == pytest.approx(2.120217, abs=1e-5)
    assert ou_variance(rho, c.b, c.xi, config.EXP3_SIGMA) == pytest.approx(0.909, abs=5e-4)


def test_ou_variance_minimised_at_optimal_gain():
    xi, b, s = 0.0556, 0.13, 0.5
    rho = optimal_gain(s, xi)
    grid = rho * np.array([0.5, 0.75, 1.0, 1.25, 1.5, 2.0])
    assert np.argmin(ou_variance(grid, b, xi, s)) == 2
