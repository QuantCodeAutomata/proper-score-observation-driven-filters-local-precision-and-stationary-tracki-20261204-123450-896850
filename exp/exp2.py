"""Recovery time from a large upward error: matched Gaussian log-variance filter under Student-t5 innovations (S6.1)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src import config
from src.simulation import draw_student, recovery_times

PAPER_MEDIANS = {2.0: (5, 11, 13, 13), 8.0: (6, 26, 38, 41), 32.0: (7, 48, 130, 161)}


def run(n_paths: int = config.EXP2_N_PATHS, max_steps: int = config.EXP2_MAX_STEPS,
        seed: int = config.SEED) -> pd.DataFrame:
    """Median first-passage time to H/2 per (H, phi) on common innovations; also the share of paths that cross."""
    rng = np.random.default_rng(seed)
    eps = draw_student(rng, config.EXP2_NU, (n_paths, max_steps))
    rows = []
    for h0 in config.EXP2_H_GRID:
        for j, phi in enumerate(config.EXP2_PHI_GRID):
            t = recovery_times(eps, phi, config.EXP2_GAIN, h0)
            crossed = t > 0
            rows.append({"H": h0, "phi": phi, "median": float(np.median(t[crossed])) if crossed.any() else np.nan,
                         "share_crossed": float(crossed.mean()),
                         "paper_median": PAPER_MEDIANS[h0][j]})
    return pd.DataFrame(rows)


def main() -> None:
    df = run()
    df.to_csv("results/exp2_recovery.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
