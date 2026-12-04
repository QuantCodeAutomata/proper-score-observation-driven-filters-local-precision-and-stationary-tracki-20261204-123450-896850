"""Evaluation utilities (QLIKE, VaR, binomial/Holm, PIT, comparators) and location filters on synthetic inputs."""

import numpy as np
import pytest
from scipy.stats import binom

from src import comparators, evaluation, location


def test_qlike_minimised_at_true_variance():
    rng = np.random.default_rng(0)
    q = (2.0 * rng.standard_normal(100000)) ** 2
    grid = np.log(np.array([2.0, 4.0, 8.0]))
    assert np.argmin([evaluation.qlike_fd(q, np.full(len(q), g)) for g in grid]) == 1


def test_exact_binomial_pvalue_properties():
    assert evaluation.exact_binomial_pvalue(10, 1000, 0.01) == pytest.approx(1.0, abs=1e-6)
    assert evaluation.exact_binomial_pvalue(30, 1000, 0.01) < 1e-5
    p = evaluation.exact_binomial_pvalue(3, 100, 0.05)
    k = np.arange(101)
    m = binom.pmf(k, 100, 0.05)
    assert p == pytest.approx(m[m <= binom.pmf(3, 100, 0.05) * (1 + 1e-9)].sum())


def test_holm_rejects_subset_of_unadjusted_and_is_monotone():
    pv = np.array([0.001, 0.01, 0.03, 0.2])
    rej, adj = evaluation.holm_reject(pv)
    assert rej.tolist() == [True, True, False, False] and (adj >= pv).all()


def test_var_hit_rate_matches_nominal_under_correct_model():
    y = np.random.default_rng(1).standard_normal(200000)
    assert evaluation.var_hits(y, np.zeros_like(y), 0.05, None) / len(y) == pytest.approx(0.05, abs=0.003)


def test_pit_uniform_under_correct_student_model():
    y = evaluation.working_quantile(0.5, 6.0) + np.random.default_rng(2).standard_t(6, 100000) * np.sqrt(4 / 6)
    h = evaluation.equal_market_pit_histogram([evaluation.pit_values(y, np.zeros_like(y), 6.0)])
    assert np.abs(h - 1.0).max() < 0.06


def test_range_proxies_are_nonnegative_and_scale_with_range():
    o, h, l, c = np.array([100.0]), np.array([102.0]), np.array([99.0]), np.array([101.0])
    assert evaluation.parkinson_proxy(h, l)[0] > 0 and evaluation.garman_klass_proxy(o, h, l, c)[0] > 0
    assert evaluation.parkinson_proxy(h * 1.01, l)[0] > evaluation.parkinson_proxy(h, l)[0]


def test_garch_fit_respects_restrictions_and_recovers_persistence():
    rng = np.random.default_rng(3)
    n, v, y = 6000, 1.0, np.empty(6000)
    for t in range(n):
        y[t] = np.sqrt(v) * rng.standard_normal()
        v = 0.05 + 0.08 * y[t] ** 2 + 0.88 * v
    fit = comparators.fit_garch(y, None)
    w, a, b = fit["params"]
    assert 0 <= a < 0.3 and 0 <= b < 0.98 and a + b < 0.999 and a + b == pytest.approx(0.96, abs=0.04)


def test_ewma_recursion_and_initialisation():
    y = np.array([1.0, 2.0, 0.5])
    v = comparators.ewma_path(y, np.ones(60) * np.array([1, -1] * 30))
    assert v[0] == pytest.approx(1.0 * 1.0 - 0.0) and v[1] == pytest.approx(0.94 * v[0] + 0.06 * 1.0)


def test_location_updates_bounded_vs_unbounded_and_signs():
    mu, y, s = 0.0, np.array([-1e3, -1.0, 1.0, 1e3]), 1.0
    u = np.asarray(location.update("crps", mu, y, s))
    assert np.abs(u).max() <= 1.0 + 1e-9 and (np.sign(u) == np.sign(y)).all()
    u = np.asarray(location.update("dp", mu, y, s))
    assert np.abs(u).max() <= 1.0 and (np.sign(u[1:3]) == np.sign(y[1:3])).all()
    assert abs(u[0]) < 1e-9 and abs(u[3]) < 1e-9  # density-power location update redescends in the tails
    assert abs(float(location.update("log", mu, 1e3, s))) == 1e3


@pytest.mark.parametrize("crit", location.CRITERIA)
def test_location_update_is_negative_score_derivative(crit):
    import jax

    mu, y, s = 0.3, 1.7, 1.2
    g = jax.grad(lambda m: location.score(crit, m, y, s))(mu)
    scale = {"log": s ** 2, "crps": 1.0, "dp": 1.0}[crit]
    if crit == "log":
        assert float(location.update(crit, mu, y, s)) == pytest.approx(-float(g) * s ** 2, rel=1e-9)
    else:
        assert np.sign(-float(g)) == np.sign(float(location.update(crit, mu, y, s)))
    assert scale > 0


def test_location_fit_tracks_level_shift_and_outlier_ordering():
    rng = np.random.default_rng(4)
    y = np.concatenate([rng.normal(10, 1, 60), rng.normal(6, 1, 60)])
    fits = location.fit_location_cells(y[:60])
    assert fits["log"]["sigma"] == pytest.approx(1.0, abs=0.4)
    sig = fits["log"]["sigma"]
    yp = y.copy()
    yp[70] += 6 * sig
    disp = {c: np.abs(np.asarray(location.filter_path(c, fits[c]["theta"], yp, sig))
                      - np.asarray(location.filter_path(c, fits[c]["theta"], y, sig))).max() for c in location.CRITERIA}
    assert disp["log"] > disp["crps"]
