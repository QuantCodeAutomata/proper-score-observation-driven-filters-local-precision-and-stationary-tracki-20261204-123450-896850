"""Tables S1, S2, S4 and Figure S1: reference-state catalogue of scoring rules and impulse-response calibration."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.catalogue import RULES, curvature_J, normalised_driver, table_s1, table_s2, table_s4

LABELS = {"gauss_log": "Gaussian log", "gauss_dp": "Gaussian density-power", "gauss_crps": "Gaussian CRPS",
          "gauss_mmd": "Gaussian MMD-RBF", "t_log": "Student-t6 log"}


def run() -> dict[str, pd.DataFrame]:
    """Compute Tables S1, S2 and S4 with the paper's values alongside."""
    s1 = pd.DataFrame(table_s1()).set_index("rule")
    s1 = s1.join(pd.DataFrame(config.EXP10_PAPER_S1, index=["J_paper", "K_paper", "ratio_paper"]).T)
    J = {r: float(s1.loc[r, "J_S"]) for r in s1.index}
    J["t_log"] = curvature_J("t_log")
    s2 = pd.DataFrame(table_s2(J)).set_index("rule")
    s2 = s2.join(pd.DataFrame(config.EXP10_PAPER_S2, index=["g_o_B_paper", "init_paper", "bound_paper"]).T)
    s4 = pd.DataFrame(table_s4()).set_index("cell")
    return {"s1": s1, "s2": s2, "s4": s4, "J": pd.Series(J, name="J_S").to_frame()}


def plot_figure_s1(J: dict[str, float], path: str) -> None:
    """Figure S1: curvature-normalised drivers g_S^o(z) = psi_S(z)/J_S on z in [-5, 5]."""
    z = np.linspace(*config.EXP10_Z_GRID)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for rule in RULES:
        ax.plot(z, normalised_driver(rule, J[rule], z), label=LABELS[rule])
    ax.set_ylim(-3, 30)
    ax.set_xlabel("standardised residual z")
    ax.set_ylabel("curvature-normalised driver")
    ax.set_title("Figure S1: curvature-normalised drivers at the reference state")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    tables = run()
    for name, df in tables.items():
        df.to_csv(f"results/exp10_{name}.csv")
    plot_figure_s1(tables["J"]["J_S"].to_dict(), "results/exp10_figure_s1.png")
    with pd.option_context("display.width", 200, "display.float_format", "{:.4f}".format):
        for name in ["s1", "s2", "s4"]:
            print(name, tables[name], sep="\n")


if __name__ == "__main__":
    main()
