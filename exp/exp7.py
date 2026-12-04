"""Permanent variance break: adaptation delay and cumulative oracle excess QLIKE, Gaussian log vs density power (B.2/B.5)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src import config
from src.simulation import break_experiment

PAPER = {"delay": (29.425, 42.817, 13.392, 0.117), "loss": (26.234, 41.600, 15.366, 0.100)}


def run(n_rep: int = config.EXP7_N_REPS, seed: int = config.EXP7_SEED,
        filtered: bool = config.EXP7_FILTERED, loss_post_break_only: bool = config.EXP7_LOSS_POST_BREAK_ONLY
        ) -> pd.DataFrame:
    """Means, Monte Carlo SEs and paired differences (density power minus Gaussian log) over n_rep replications."""
    out = break_experiment(n_rep, np.random.default_rng(seed), filtered=filtered,
                          loss_post_break_only=loss_post_break_only)
    assert (out["delay"] > 0).all(), "right-censored path"
    rows = []
    for metric in ("delay", "loss"):
        x = out[metric].astype(float)
        d = x[1] - x[0]
        rows.append({"metric": metric, "gauss_log": x[0].mean(), "gauss_log_se": x[0].std(ddof=1) / np.sqrt(n_rep),
                     "density_power": x[1].mean(), "density_power_se": x[1].std(ddof=1) / np.sqrt(n_rep),
                     "diff": d.mean(), "diff_se": d.std(ddof=1) / np.sqrt(n_rep),
                     "paper_gauss_log": PAPER[metric][0], "paper_density_power": PAPER[metric][1],
                     "paper_diff": PAPER[metric][2], "paper_diff_se": PAPER[metric][3]})
    df = pd.DataFrame(rows)
    df["gauss_log_risk_excess"] = df["gauss_log"] / 2.0 * (df["metric"] == "loss")
    df["density_power_risk_excess"] = df["density_power"] / 2.0 * (df["metric"] == "loss")
    df.insert(0, "filtered_state", filtered)
    df.insert(1, "loss_post_break_only", loss_post_break_only)
    return df


def main() -> None:
    df = run()
    df.to_csv("results/exp7_break.csv", index=False)
    print(df.T.to_string())
    sens = pd.concat([run(filtered=f, loss_post_break_only=p) for f in (True, False) for p in (True, False)])
    sens.to_csv("results/exp7_break_timing_sensitivity.csv", index=False)


if __name__ == "__main__":
    main()
