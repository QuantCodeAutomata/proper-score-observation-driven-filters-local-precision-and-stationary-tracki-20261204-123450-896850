"""Fixed-fit pipeline of Appendix B: fit a cell on the training sample, freeze, evaluate out of sample."""

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from data.data_loader import load_market_ohlc
from src import comparators, config, evaluation as ev
from src.filters import filter_path, fit_cell, make_cell, path_derivative

CRITERIA = ["log", "dp", "crps", "mmd"]
DENSITIES = {"gauss": None, "t": config.NU_WORK}  # density -> degrees of freedom (None = Gaussian)
M_PLUS = {("gauss", "crps"): float(np.sqrt(2.0 / np.pi) / np.e), ("t", "log"): 7.0 / 4.0,
          ("t", "crps"): 0.2312}  # analytic bounds on m(z) for the bounded monotone cells; paper B.6 / Table S4


def prepare_market(symbol: str, start: str, end: str) -> dict:
    """Demeaned per-cent log returns, 70/30 split and range proxies for one index."""
    ohlc = load_market_ohlc(symbol, start, end)
    r = ev.log_returns_pct(ohlc["close"])
    n_train, n_test = ev.split_sizes(len(r))
    day = ohlc.loc[r.index]
    mean_train = float(r.values[:n_train].mean())
    y = r.values - mean_train
    return {"symbol": symbol, "dates": r.index, "y": y, "n_train": n_train, "n_test": n_test,
            "mean_train": mean_train,
            "q_r2": y ** 2,
            "q_pk": ev.parkinson_proxy(day["high"].values, day["low"].values),
            "q_gk": ev.garman_klass_proxy(day["open"].values, day["high"].values, day["low"].values,
                                          day["close"].values),
            "ell": ev.mmd_bandwidth(y[:n_train])}


def _mean_score(cell, lam: np.ndarray, y: np.ndarray) -> float:
    return float(jnp.mean(jax.vmap(cell.score)(jnp.asarray(lam), jnp.asarray(y))))


def evaluation_scores(density: str, lam_test: np.ndarray, y_test: np.ndarray, ell: float,
                      nu: float | None) -> dict:
    """Mean realised predictive log, CRPS, density-power and MMD scores of the working density along lam."""
    kw = {} if nu is None else {"nu": nu}
    return {f"score_{c}": _mean_score(make_cell(density, c, ell=ell, **kw), lam_test, y_test) for c in CRITERIA}


def fit_row(density: str, criterion: str, data: dict, nu: float | None = None, ell: float | None = None,
            with_scores: bool = True, with_pit: bool = False) -> dict:
    """Fit one cell on the training sample and evaluate it out of sample; one result row."""
    nu_w = DENSITIES[density] if nu is None else nu
    ell = data["ell"] if ell is None else ell
    kw = {} if nu_w is None else {"nu": nu_w}
    cell = make_cell(density, criterion, ell=ell, **kw)
    y, n_tr = data["y"], data["n_train"]
    fit = fit_cell(cell, y[:n_tr])
    lam = np.asarray(filter_path(cell, fit["theta"], y))
    A = np.asarray(path_derivative(cell, fit["theta"], y))
    te = slice(n_tr, None)
    row = {"symbol": data["symbol"], "density": density, "criterion": criterion, "nu": nu_w, "ell": ell,
           "lbar": fit["lbar"], "omega": fit["omega"], "phi": fit["phi"], "alpha": fit["alpha"],
           "objective": fit["objective"], "objective_gap": fit["objective_gap"], "grad_norm": fit["grad_norm"],
           "hess_min_eig": fit["hess_min_eig"], "hess_cond": fit["hess_cond"],
           "mean_log_absA": float(np.mean(np.log(np.abs(A) + 1e-300))), "max_absA": float(np.max(np.abs(A))),
           "n_test": data["n_test"], "lam_max": float(lam.max()), "lam_min": float(lam.min())}
    m_plus = M_PLUS.get((density, criterion))
    if m_plus is not None:
        row["alpha_Mplus_over_2phi"] = fit["alpha"] * m_plus / (2.0 * fit["phi"])
    row.update(var_qlike_columns(lam[te], data, te, nu_w))
    if with_scores:
        row.update(evaluation_scores(density, lam[te], y[te], ell, nu_w))
    if with_pit:
        pit = ev.pit_values(y[te], lam[te], nu_w)
        row.update({f"pit_{i}": c for i, c in enumerate(np.histogram(pit, bins=10, range=(0, 1))[0])})
    return row


def var_qlike_columns(lam_test: np.ndarray, data: dict, te: slice, nu: float | None) -> dict:
    """QLIKE^fd against the three proxies and VaR exceedance counts for a test-sample log-variance path."""
    out = {"qlike_r2": ev.qlike_fd(data["q_r2"][te], lam_test), "qlike_pk": ev.qlike_fd(data["q_pk"][te], lam_test),
           "qlike_gk": ev.qlike_fd(data["q_gk"][te], lam_test)}
    for p in config.EXP4_VAR_LEVELS:
        out[f"hits_{int(round(100 * p))}"] = ev.var_hits(data["y"][te], lam_test, p, nu)
    return out


def comparator_rows(data: dict) -> list[dict]:
    """Gaussian GARCH(1,1), Student-t6 GARCH and EWMA evaluated on the test sample."""
    y, n_tr = data["y"], data["n_train"]
    te = slice(n_tr, None)
    rows = []
    for name, nu in (("garch_gauss", None), ("garch_t6", config.NU_WORK)):
        fit = comparators.fit_garch(y[:n_tr], nu)
        lam = np.log(comparators.garch_path(y, fit["params"], fit["v0"]))
        rows.append({"symbol": data["symbol"], "comparator": name, "w": fit["params"][0], "a": fit["params"][1],
                     "b": fit["params"][2], "n_test": data["n_test"], **var_qlike_columns(lam[te], data, te, nu)})
    lam = np.log(comparators.ewma_path(y, y[:n_tr]))
    rows.append({"symbol": data["symbol"], "comparator": "ewma", "n_test": data["n_test"],
                 **var_qlike_columns(lam[te], data, te, None)})
    return rows


def fit_frozen(density: str, criterion: str, y_train: np.ndarray, ell: float | None = None):
    """Fit a cell on training returns; return (cell, fit) with the parameters frozen for later use."""
    nu = DENSITIES[density]
    cell = make_cell(density, criterion, ell=ell, **({} if nu is None else {"nu": nu}))
    return cell, fit_cell(cell, y_train)


def shock_response(cell, theta: np.ndarray, y: np.ndarray, t_event: int, shifts: np.ndarray) -> np.ndarray:
    """Perturbation lam_pert - lam_clean (rows: shifts, columns: dates) when y[t_event] is increased by each shift."""
    clean = np.asarray(filter_path(cell, theta, y))
    out = np.empty((len(shifts), len(y)))
    for i, s in enumerate(shifts):
        yp = np.array(y, dtype=float)
        yp[t_event] += s
        out[i] = np.asarray(filter_path(cell, theta, yp)) - clean
    return out
