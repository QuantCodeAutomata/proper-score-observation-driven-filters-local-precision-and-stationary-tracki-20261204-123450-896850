"""Paired jump-contamination experiment: frozen-fit versus refitted arms (Appendix B.2, B.5)."""

import argparse

import numpy as np
import pandas as pd

from src import config
from src.empirical import fit_frozen
from src.filters import filter_path

RES = "results"
CELLS = [("gauss", "log"), ("gauss", "dp"), ("t", "log"), ("t", "dp")]
PAPER_RMSE = {"gauss_dp": (0.016, 0.016), "t_log": (0.047, 0.049), "t_dp": (0.023, 0.025)}  # (frozen, refit), B.5


def simulate(rng: np.random.Generator) -> dict:
    """Latent AR(1) log variance x_t, clean observations and observations with additive negative jumps.

    The paper does not specify the latent law; AR(1) with persistence EXP8_X_PHI and shock scale
    EXP8_X_SIGMA and Gaussian innovations are assumed. The jump leaves x_t unchanged.
    """
    n = config.EXP8_N
    eta = rng.standard_normal(n)
    x = np.empty(n)
    x[0] = config.EXP8_X_SIGMA / np.sqrt(1 - config.EXP8_X_PHI ** 2) * eta[0]
    for t in range(1, n):
        x[t] = config.EXP8_X_PHI * x[t - 1] + config.EXP8_X_SIGMA * eta[t]
    eps = rng.standard_normal(n)
    y = np.exp(x / 2) * eps
    jump = rng.random(n) < config.EXP8_JUMP_PROB
    z = rng.standard_normal(n)
    y_jump = y - config.EXP8_JUMP_SCALE * np.exp(x / 2) * np.abs(z) * jump
    return {"x": x, "y": y, "y_jump": y_jump, "jump": jump}


def rmse(lam: np.ndarray, x: np.ndarray) -> float:
    return float(np.sqrt(np.mean((lam - x) ** 2)))


def crossings(lam: np.ndarray, bound: float) -> tuple[int, int]:
    """Number of dates with |lam| above the bound and number of upward entries into the region."""
    out = np.abs(lam) > bound
    return int(out.sum()), int((out[1:] & ~out[:-1]).sum() + out[0])


def run_seed(seed: int) -> list[dict]:
    d = simulate(np.random.default_rng(seed))
    n_tr = int(config.EXP8_TRAIN_FRACTION * config.EXP8_N)
    te = slice(n_tr, None)
    rows = []
    for dens, crit in CELLS:
        for arm, y_fit in (("frozen", d["y"]), ("refit", d["y_jump"])):
            cell, fit = fit_frozen(dens, crit, y_fit[:n_tr])
            lam_c = np.asarray(filter_path(cell, fit["theta"], d["y"]))
            lam_j = np.asarray(filter_path(cell, fit["theta"], d["y_jump"]))
            rc, rj = rmse(lam_c[te], d["x"][te]), rmse(lam_j[te], d["x"][te])
            n_dates, n_entries = crossings(lam_j, config.EXP8_BOUND)
            rows.append({"seed": seed, "cell": f"{dens}_{crit}", "arm": arm, "rmse_clean": rc, "rmse_jump": rj,
                         "rmse_change": rj - rc, "bound_dates_jump_path": n_dates,
                         "bound_entries_jump_path": n_entries, "bound_dates_clean_path": crossings(lam_c, config.EXP8_BOUND)[0],
                         "omega": fit["omega"], "phi": fit["phi"], "alpha": fit["alpha"], "n_jumps": int(d["jump"].sum())})
    return rows


def main(n_extra: int) -> None:
    rows = run_seed(config.EXP8_SEED)
    main_df = pd.DataFrame(rows)
    main_df.to_csv(f"{RES}/exp8_main_seed.csv", index=False)
    piv = main_df.pivot(index="cell", columns="arm", values="rmse_change")
    print(piv.round(4).to_string())
    print(main_df[main_df.cell == "gauss_log"][["arm", "bound_dates_jump_path", "bound_entries_jump_path"]])
    extra = pd.DataFrame([r for s in range(1, n_extra + 1) for r in run_seed(config.EXP8_SEED + s)])
    allr = pd.concat([main_df, extra])
    summ = allr.groupby(["cell", "arm"]).agg(rmse_change_mean=("rmse_change", "mean"), rmse_change_sd=("rmse_change", "std"),
                                            bound_entries_mean=("bound_entries_jump_path", "mean"),
                                            bound_dates_mean=("bound_dates_jump_path", "mean"), n_seeds=("seed", "nunique"))
    summ.to_csv(f"{RES}/exp8_seed_summary.csv")
    print(summ.round(4).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra-seeds", type=int, default=config.EXP8_N_EXTRA_SEEDS)
    main(ap.parse_args().extra_seeds)
