"""Controlled single-observation shock propagation on the S&P 500 (Appendix B.2, B.6; Figure B.2)."""

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data.data_loader import load_market_ohlc
from src import config, evaluation as ev
from src.empirical import fit_frozen, shock_response

RES = "results"
CELLS = [("gauss", "log"), ("t", "log"), ("t", "dp"), ("t", "mmd")]
PAPER_PEAK_B100 = {"gauss_log": 541.64, "t_log": 1.29, "t_dp": 0.25, "t_mmd": 0.42}  # Appendix B.6 text


def main() -> None:
    ohlc = load_market_ohlc("^GSPC", config.EXP5_TRAIN_START, config.EXP5_TEST_END)
    r = ev.log_returns_pct(ohlc["close"])
    n_train = int((r.index <= config.EXP5_TRAIN_END).sum())
    y = r.values - r.values[:n_train].mean()
    t_event = int(r.index.get_loc(pd.Timestamp(config.EXP5_EVENT_DATE)))
    sigma_ref = float(np.sqrt(np.mean(y[t_event - config.EXP5_REF_WINDOW:t_event] ** 2)))
    ell = ev.mmd_bandwidth(y[:n_train])
    print(f"train {n_train}, event index {t_event}, sigma_ref {sigma_ref:.4f}, ell {ell:.4f}")
    bs = np.array(config.EXP5_B_GRID)
    rows, fits, decay = [], [], {}
    for dens, crit in CELLS:
        name = f"{dens}_{crit}"
        cell, fit = fit_frozen(dens, crit, y[:n_train], ell=ell)
        fits.append({"cell": name, "omega": fit["omega"], "phi": fit["phi"], "alpha": fit["alpha"],
                     "objective": fit["objective"]})
        post = shock_response(cell, fit["theta"], y, t_event, bs * sigma_ref)[:, t_event:]
        peaks = np.abs(post).max(axis=1)
        signs = np.sign(post[np.arange(len(bs)), np.abs(post).argmax(axis=1)])
        rows += [{"cell": name, "B": b, "peak": pk, "sign": sg} for b, pk, sg in zip(bs, peaks, signs)]
        decay[name] = post[list(bs).index(100.0), :60]
    peaks_df = pd.DataFrame(rows)
    peaks_df.to_csv(f"{RES}/exp5_peaks.csv", index=False)
    pd.DataFrame(fits).to_csv(f"{RES}/exp5_fits.csv", index=False)
    slopes = []
    for name, g in peaks_df.groupby("cell"):
        g = g.set_index("B")["peak"].loc[config.EXP5_SLOPE_B]
        slope = np.polyfit(np.log(g.index.values), np.log(g.values), 1)[0]
        slopes.append({"cell": name, "peak_B100": g.loc[100.0], "paper_peak_B100": PAPER_PEAK_B100[name],
                       "loglog_slope_35_60_100": slope, "sigma_ref": sigma_ref})
    sl = pd.DataFrame(slopes)
    sl.to_csv(f"{RES}/exp5_summary.csv", index=False)
    print(sl.to_string())
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for name, g in peaks_df.groupby("cell"):
        ax[0].loglog(g["B"], g["peak"], marker="o", label=name)
    ax[0].set_xlabel("shock size B (multiples of sigma_ref)")
    ax[0].set_ylabel("peak log-variance perturbation")
    ax[0].set_title("Peak response vs B")
    ax[0].legend()
    for name, d in decay.items():
        ax[1].semilogy(np.abs(d) + 1e-12, label=name)
    ax[1].set_xlabel("sessions after the shock (0 = shock date)")
    ax[1].set_ylabel("|perturbation| at B = 100")
    ax[1].set_title("Decay profile")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(f"{RES}/exp5_figure_b2.png", dpi=130)


if __name__ == "__main__":
    main()
