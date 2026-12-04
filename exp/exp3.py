"""Finite-horizon gain comparison for the bounded Gaussian-CRPS tracking recursion under Student-t5 (Prop. 5.2, Table 4)."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline

from src import config
from src.population import cell_constants, gaussian_crps_risk, optimal_gain, ou_variance
from src.simulation import simulate_gain_comparison

PAPER_TABLE4 = {0.5: (1.115, 1.136, 0.2180, 0.0146, 0.00623, 0.00042),
                0.75: (0.929, 0.947, 0.0329, 0.0057, 0.00094, 0.00016),
                1.0: (0.897, 0.909, 0.0, 0.0, 0.0, 0.0),
                1.25: (0.924, 0.931, 0.0277, 0.0044, 0.00080, 0.00013),
                1.5: (0.982, 0.984, 0.0853, 0.0082, 0.00246, 0.00024),
                2.0: (1.141, 1.136, 0.2446, 0.0149, 0.00704, 0.00043)}
PAPER_RHO_STAR_ROW = {6: (0.949, 0.021), 10: (0.928, 0.020), 14: (0.897, 0.020)}


def reference_risk_gap(delta_s: float, half_width: float, step: float = 0.005):
    """Delta(e) = R_F(delta_S + e) - R_F(delta_S) as a cubic spline on a fine e-grid (quadrature of the CRPS risk)."""
    e = np.linspace(-half_width, half_width, int(round(2 * half_width / step)) + 1)
    risk = gaussian_crps_risk(delta_s + e, config.EXP3_NU)
    r0 = gaussian_crps_risk(delta_s, config.EXP3_NU)[0]
    return CubicSpline(e, risk - r0)


def run(n_paths: int = config.EXP3_N_PATHS, mesh_exponents: list[int] = config.EXP3_MESH_EXPONENTS,
        seed: int = config.EXP3_SEED) -> tuple[pd.DataFrame, pd.Series]:
    """Per-mesh, per-gain terminal-error statistics and the population constants."""
    cc = cell_constants("gauss_crps", config.EXP3_NU)
    sigma = config.EXP3_SIGMA
    rho_star = optimal_gain(sigma, cc.xi)
    w = np.exp(-cc.delta / 2.0)
    consts = pd.Series({"delta_S": cc.delta, "b_S": cc.b, "Xi_S": cc.xi, "kappa_S": cc.kappa, "rho_star": rho_star,
                        "V_star": float(ou_variance(rho_star, cc.b, cc.xi, sigma))})
    mult = np.array(config.EXP3_GAIN_MULTIPLIERS)
    rho = mult * rho_star
    i_star = int(np.argmin(np.abs(mult - 1.0)))
    rng = np.random.default_rng(seed)
    rows = []
    for k in mesh_exponents:
        h = 2.0 ** -k
        n_steps = int(np.ceil(config.EXP3_HORIZON_EFOLDS / (rho.min() * cc.b * np.sqrt(h))))
        t0 = time.time()
        e = simulate_gain_comparison(rho, h, w, sigma, n_steps, n_paths, config.EXP3_NU, rng)
        spline = reference_risk_gap(cc.delta, float(np.ceil(1.05 * np.abs(e).max() * 20) / 20))
        sq = np.sqrt(h)
        mse = e ** 2 / sq
        dlt = spline(e) / sq
        for j, m in enumerate(mult):
            gap_mse = mse[j] - mse[i_star]
            gap_risk = dlt[j] - dlt[i_star]
            rows.append({"mesh_exponent": k, "n_steps": n_steps, "rho_over_rho_star": m,
                         "mean_e2_over_sqrt_h": mse[j].mean(), "mc_se": mse[j].std(ddof=1) / np.sqrt(n_paths),
                         "ou_variance": float(ou_variance(rho[j], cc.b, cc.xi, sigma)),
                         "paired_mse_gap": gap_mse.mean(), "paired_mse_gap_se": gap_mse.std(ddof=1) / np.sqrt(n_paths),
                         "paired_risk_gap": gap_risk.mean(),
                         "paired_risk_gap_se": gap_risk.std(ddof=1) / np.sqrt(n_paths)})
        print(f"mesh 2^-{k}: {n_steps} steps, {time.time() - t0:.1f}s", flush=True)
    return pd.DataFrame(rows), consts


def main() -> None:
    df, consts = run()
    df.to_csv("results/exp3_gain_comparison.csv", index=False)
    consts.to_frame("value").to_csv("results/exp3_constants.csv")
    print(consts.to_string())
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
