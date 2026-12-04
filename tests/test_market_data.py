"""Integration tests of the empirical pipeline on a reduced S&P 500 slice (2015-2016)."""

import numpy as np
import pytest

from src import evaluation
from src.empirical import fit_frozen
from src.filters import filter_path

pytestmark = pytest.mark.market_data


def test_slice_is_valid_ohlc(spx_slice):
    assert 480 < len(spx_slice) < 520
    assert (spx_slice["high"] >= spx_slice[["open", "close"]].max(axis=1) - 1e-9).all()


def test_fitted_filter_has_stable_parameters_and_no_lookahead(spx_slice):
    r = evaluation.log_returns_pct(spx_slice["close"]).to_numpy()
    r = r - r[:350].mean()
    cell, fit = fit_frozen("t", "log", r[:350])
    assert 0 < fit["phi"] < 1 and fit["alpha"] > 0
    lam = np.asarray(filter_path(cell, fit["theta"], r))
    r2 = r.copy()
    r2[400] += 5.0
    lam2 = np.asarray(filter_path(cell, fit["theta"], r2))
    assert np.allclose(lam[:401], lam2[:401]) and not np.allclose(lam[401], lam2[401])
