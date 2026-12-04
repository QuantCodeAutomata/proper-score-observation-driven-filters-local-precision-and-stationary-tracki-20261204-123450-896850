"""Table 3: tracking efficiency, minimal-risk multipliers and target shifts of six scale-equivariant cells."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src import config
from src.population import cell_constants, expectation, fisher_information_closed_form, fisher_information_quadrature
from src.scores import get_cell, m_function

LAW_LABELS = ["Gaussian", "t10", "t6", "t5", "t4", "t3"]


def run() -> dict[str, pd.DataFrame]:
    """Compute the 6 x 6 grid of efficiencies, multipliers, shifts and the I_F row."""
    eff, mult, delta, kappa = {}, {}, {}, {}
    for cell in config.EXP1_CELLS:
        consts = [cell_constants(cell, nu) for nu in config.EXP1_INNOVATION_NU]
        eff[cell] = [c.eff for c in consts]
        mult[cell] = [c.multiplier for c in consts]
        delta[cell] = [c.delta for c in consts]
        kappa[cell] = [c.kappa for c in consts]
    tables = {"eff": pd.DataFrame(eff, index=LAW_LABELS).T,
              "multiplier": pd.DataFrame(mult, index=LAW_LABELS).T,
              "delta": pd.DataFrame(delta, index=LAW_LABELS).T,
              "kappa": pd.DataFrame(kappa, index=LAW_LABELS).T}
    tables["fisher"] = pd.DataFrame({
        "closed_form": [fisher_information_closed_form(nu) for nu in config.EXP1_INNOVATION_NU],
        "quadrature": [fisher_information_quadrature(nu) for nu in config.EXP1_INNOVATION_NU],
        "paper": config.EXP1_PAPER_FISHER}, index=LAW_LABELS)
    tables["eff_paper"] = pd.DataFrame(config.EXP1_PAPER_EFF, index=LAW_LABELS).T
    tables["delta_paper"] = pd.DataFrame(config.EXP1_PAPER_DELTA, index=LAW_LABELS).T
    return tables


def checks() -> pd.DataFrame:
    """Closed-form checks of the paper: kappa_log = kurt - 1, eff_log(t_nu), high-precision constants."""
    rows = []
    for nu in [10.0, 6.0, 5.0]:
        c = cell_constants("gauss_log", nu)
        kurt = 3.0 + 6.0 / (nu - 4.0)
        rows.append({"check": f"kappa_log(t{nu:g}) - (kurt-1)", "value": c.kappa - (kurt - 1.0)})
        rows.append({"check": f"eff_log(t{nu:g}) - (nu-4)(nu+3)/(nu(nu-1))",
                     "value": c.eff - (nu - 4.0) * (nu + 3.0) / (nu * (nu - 1.0))})
    c = cell_constants("t_log", None)
    rows.append({"check": "delta_tlog(N) (paper 0.139128390)", "value": c.delta})
    g, dg = get_cell("t_log")
    rows.append({"check": "E_N[g] at delta=0, Student-t6 log (paper 0.100830790)", "value": expectation(g, None)})
    rows.append({"check": "E_N[m] at delta=0, Student-t6 log (paper 0.747923025)", "value": expectation(m_function(dg), None)})
    c6 = cell_constants("t_log", 6.0)
    rows.append({"check": "eff_tlog(t6) - 1", "value": c6.eff - 1.0})
    rows.append({"check": "eff_gausslog(N) - 1", "value": cell_constants("gauss_log", None).eff - 1.0})
    return pd.DataFrame(rows)


def main() -> None:
    tables = run()
    for name, df in tables.items():
        df.round(6).to_csv(f"results/exp1_{name}.csv")
    checks().to_csv("results/exp1_checks.csv", index=False)
    with pd.option_context("display.width", 200):
        for name in ["eff", "multiplier", "delta", "fisher"]:
            print(name, tables[name].round(3), sep="\n")
        print(checks())


if __name__ == "__main__":
    main()
