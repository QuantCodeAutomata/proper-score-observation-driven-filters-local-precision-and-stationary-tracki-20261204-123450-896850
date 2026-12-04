"""Pre-event fixed-fit volatility paths around the 2 July 1997 baht float and 29 Sep 2008 S&P 500 (Figure B.4)."""

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data.data_loader import load_fred_series, load_market_ohlc
from src import config, evaluation as ev
from src.empirical import fit_frozen
from src.filters import filter_path

RES = "results"
CELLS = [("gauss", "log"), ("gauss", "dp"), ("t", "log"), ("t", "dp")]


def annualised_log10_vol(lam: np.ndarray) -> np.ndarray:
    """log10 of the annualised volatility in per cent, sqrt(252 e^lambda), taken directly from lambda."""
    return 0.5 * (np.log10(config.TRADING_DAYS) + lam / np.log(10.0))


def run_event(name: str, close: pd.Series, event: str, window: tuple[int, int]) -> tuple[list[dict], dict]:
    """Fit the four cells on the five years before the event, freeze, and filter through the event."""
    r = ev.log_returns_pct(close)
    t_event = int(r.index.get_loc(pd.Timestamp(event)))
    start = pd.Timestamp(event) - pd.DateOffset(years=config.EXP6_TRAIN_YEARS)
    train = np.flatnonzero((r.index >= start) & (r.index < pd.Timestamp(event)))
    assert train[-1] == t_event - 1
    y = r.values - r.values[train].mean()
    y_tr = y[train]
    ell = ev.mmd_bandwidth(y_tr)
    rows, paths = [], {}
    for dens, crit in CELLS:
        cell, fit = fit_frozen(dens, crit, y_tr, ell=ell)
        lam = np.asarray(filter_path(cell, fit["theta"], y))
        w = slice(max(t_event + window[0], 0), min(t_event + window[1] + 1, len(y)))
        v = annualised_log10_vol(lam[w])
        sessions = np.arange(w.start, w.stop) - t_event
        paths[f"{dens}_{crit}"] = (sessions, v)
        rows.append({"event": name, "cell": f"{dens}_{crit}", "event_return_pct": float(r.values[t_event]),
                     "peak_log10_ann_vol": float(v.max()), "peak_session": int(sessions[v.argmax()]),
                     "omega": fit["omega"], "phi": fit["phi"], "alpha": fit["alpha"],
                     "n_train": len(train), "train_start": str(r.index[train[0]].date()),
                     "train_end": str(r.index[train[-1]].date())})
    return rows, paths


def main() -> None:
    fx = load_fred_series("DEXTHUS", "1990-01-01", "1999-12-31")
    sp = load_market_ohlc("^GSPC", "2003-01-01", "2009-06-30")["close"]
    rows_b, paths_b = run_event("baht", fx, config.EXP6_BAHT_EVENT, config.EXP6_BAHT_WINDOW)
    rows_s, paths_s = run_event("sp500", sp, config.EXP6_SP_EVENT, config.EXP6_SP_WINDOW)
    df = pd.DataFrame(rows_b + rows_s)
    df.to_csv(f"{RES}/exp6_peaks.csv", index=False)
    print(df.to_string())
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for a, paths, title in zip(ax, (paths_b, paths_s), ("Thai baht float, 2 July 1997", "S&P 500, 29 Sep 2008")):
        for k, (s, v) in paths.items():
            a.plot(s, v, label=k)
        a.axvline(0, c="k", ls=":")
        a.set_xlabel("sessions relative to event")
        a.set_ylabel("log10 annualised volatility (%)")
        a.set_title(title)
        a.legend()
    fig.tight_layout()
    fig.savefig(f"{RES}/exp6_figure_b4.png", dpi=130)


if __name__ == "__main__":
    main()
