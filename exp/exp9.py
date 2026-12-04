"""Criterion-only Gaussian location filtering on the Nile series: 1899 shift and 1945 outlier (Figure B.6)."""

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data.data_loader import load_nile
from src import config
from src.location import CRITERIA, filter_path, fit_location_cells

RES = "results"
PAPER = {"log": (1.615, 1949), "crps": (0.465, 1948), "dp": (0.066, 1949)}  # Appendix B.8: peak (sigma_log), half-decay year


def half_decay_year(years: np.ndarray, disp: np.ndarray, peak_year: int) -> int | None:
    """First year after the peak with |displacement| at most half the peak."""
    peak = np.abs(disp[years == peak_year])[0]
    after = (years > peak_year) & (np.abs(disp) <= 0.5 * peak)
    return int(years[after][0]) if after.any() else None


def analyse(years: np.ndarray, y: np.ndarray, phi_fixed: float | None) -> tuple[list[dict], dict, dict, float]:
    """Fit the three cells on 1871-1944, run clean and perturbed paths; phi_fixed pins the persistence."""
    train = years <= config.EXP9_TRAIN_END_YEAR
    fits = fit_location_cells(y[train], phi_fixed)
    sigma = fits["log"]["sigma"]
    y_pert = y.copy()
    y_pert[years == config.EXP9_SHOCK_YEAR] += config.EXP9_SHOCK_SIZE * sigma
    rows, clean_paths, disp_paths = [], {}, {}
    for crit in CRITERIA:
        th = fits[crit]["theta"]
        clean = np.asarray(filter_path(crit, th, y, sigma))
        pert = np.asarray(filter_path(crit, th, y_pert, sigma))
        disp = pert - clean
        win = (years >= 1940) & (years <= 1965)
        py = int(years[win][np.abs(disp[win]).argmax()])
        peak = float(np.abs(disp[win]).max() / sigma)
        clean_paths[crit], disp_paths[crit] = clean, disp
        rows.append({"fit": "estimated" if phi_fixed is None else f"phi fixed at {phi_fixed}", "cell": crit,
                     "peak_year": py, "peak_displacement_sigma_log": peak,
                     "paper_peak": PAPER[crit][0], "half_decay_year": half_decay_year(years[win], disp[win], py),
                     "paper_half_decay_year": PAPER[crit][1], "mubar": th[0], "phi": th[1], "alpha": th[2],
                     "sigma_log": sigma, "n_train": int(train.sum()), "objective": fits[crit]["objective"]})
    return rows, clean_paths, disp_paths, sigma


def main() -> None:
    nile = load_nile()
    years, y = nile.index.values, nile.values.astype(float)
    rows, clean_paths, disp_paths, sigma = analyse(years, y, None)
    rows += analyse(years, y, config.EXP9_PHI_SENSITIVITY)[0]
    df = pd.DataFrame(rows)
    df.to_csv(f"{RES}/exp9_summary.csv", index=False)
    print(df.to_string())
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(years, y, "k.", ms=4, label="Nile flow")
    for crit, p in clean_paths.items():
        ax[0].plot(years, p, label=f"{crit} filter")
    ax[0].axvline(1899, c="gray", ls=":")
    ax[0].set_xlabel("year")
    ax[0].set_ylabel("flow (10^8 m^3)")
    ax[0].set_title("Clean location paths")
    ax[0].legend()
    w = (years >= 1940) & (years <= 1965)
    for crit, d in disp_paths.items():
        ax[1].plot(years[w], d[w] / sigma, label=crit)
    ax[1].set_xlabel("year")
    ax[1].set_ylabel("displacement (sigma_log)")
    ax[1].set_title("Response to +6 sigma_log outlier in 1945")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(f"{RES}/exp9_figure_b6.png", dpi=130)


if __name__ == "__main__":
    main()
