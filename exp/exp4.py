"""Twelve-market fixed-fit density x criterion factorial (Appendix B; Tables B.1, B.3-B.11, Figure B.1)."""

import argparse
import multiprocessing as mp

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src import config, evaluation as ev
from src.empirical import CRITERIA, DENSITIES, comparator_rows, fit_row, prepare_market

RES = "results"


def run_market(i: int) -> dict:
    """All fits and comparators of market i (one worker task)."""
    name, symbol = config.MARKET_NAMES[i], config.MARKET_INDEX_SYMBOLS[i]
    data = prepare_market(symbol, config.MARKET_START[i], config.MARKET_END)
    main = [fit_row(d, c, data, with_pit=True) for d in DENSITIES for c in CRITERIA]
    comp = comparator_rows(data)
    sens_nu = [dict(fit_row("t", c, data, nu=nu), sensitivity=f"nu={nu:g}")
               for c in ("log", "crps") for nu in config.EXP4_SENS_NU]
    sens_bw = [dict(fit_row(d, "mmd", data, ell=data["ell"] * m), sensitivity=f"bw={m:g}x")
               for d in DENSITIES for m in config.EXP4_MMD_BW_MULTIPLIERS]
    for rows in (main, comp, sens_nu, sens_bw):
        for r in rows:
            r["market"] = name
            r["n_returns"] = len(data["y"])
            r["n_train"] = data["n_train"]
    return {"main": main, "comp": comp, "sens": sens_nu + sens_bw}


def holm_tables(main: pd.DataFrame, exclude: str | None = None) -> pd.DataFrame:
    """Exact binomial tests of the total exceedance count with a single Holm correction over all hypotheses."""
    d = main if exclude is None else main[main["market"] != exclude]
    recs = []
    for p in config.EXP4_VAR_LEVELS:
        lvl = int(round(100 * p))
        for _, r in d.iterrows():
            recs.append({"market": r["market"], "density": r["density"], "criterion": r["criterion"], "level": lvl,
                         "hits": int(r[f"hits_{lvl}"]), "n": int(r["n_test"]),
                         "expected": p * r["n_test"],
                         "pvalue": ev.exact_binomial_pvalue(int(r[f"hits_{lvl}"]), int(r["n_test"]), p)})
    t = pd.DataFrame(recs)
    t["reject"], t["p_holm"] = ev.holm_reject(t["pvalue"].values)
    t["more_hits"] = t["hits"] > t["expected"]
    return t


def summarise_holm(t: pd.DataFrame) -> dict:
    rej = t[t["reject"]]
    out = {"n_hypotheses": len(t), "n_reject": len(rej), "n_reject_more_hits": int(rej["more_hits"].sum())}
    for lvl in (1, 5):
        for dens in DENSITIES:
            out[f"reject_{lvl}pct_{dens}"] = int(((rej["level"] == lvl) & (rej["density"] == dens)).sum())
    ps = np.sort(t["p_holm"].values)
    below = ps[ps <= config.EXP4_HOLM_ALPHA]
    above = ps[ps > config.EXP4_HOLM_ALPHA]
    out["boundary_p_below"] = float(below.max()) if len(below) else np.nan
    out["boundary_p_above"] = float(above.min()) if len(above) else np.nan
    return out


def summary_tables(main: pd.DataFrame, comp: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Equal-market means (market means first, then equally across markets)."""
    main = main.assign(cell=main["density"] + "_" + main["criterion"])
    for lvl in (1, 5):
        main[f"rate_{lvl}"] = 100.0 * main[f"hits_{lvl}"] / main["n_test"]
    cols = ["qlike_r2", "qlike_pk", "qlike_gk", "rate_1", "rate_5", "score_log", "score_crps", "score_dp", "score_mmd"]
    cell_tab = main.groupby("cell")[cols].mean().loc[[f"{d}_{c}" for d in DENSITIES for c in CRITERIA]]
    comp = comp.copy()
    for lvl in (1, 5):
        comp[f"rate_{lvl}"] = 100.0 * comp[f"hits_{lvl}"] / comp["n_test"]
    comp_tab = comp.groupby("comparator")[["qlike_r2", "qlike_pk", "qlike_gk", "rate_1", "rate_5"]].mean()
    return {"exp4_cell_means": cell_tab, "exp4_comparator_means": comp_tab}


def plot_figures(main: pd.DataFrame, cell_tab: pd.DataFrame) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].bar(range(len(cell_tab)), cell_tab["rate_1"])
    ax[0].axhline(1.0, ls="--", c="k")
    ax[0].set_xticks(range(len(cell_tab)), cell_tab.index, rotation=60)
    ax[0].set_ylabel("equal-market 1% exceedance frequency (%)")
    ax[0].set_title("(a) 1% VaR exceedances")
    ax[1].scatter(cell_tab["qlike_r2"], (cell_tab["rate_1"] - 1.0).abs() / 100)
    for k, v in cell_tab.iterrows():
        ax[1].annotate(k, (v["qlike_r2"], abs(v["rate_1"] - 1) / 100), fontsize=7)
    ax[1].set_xlabel("equal-market squared-return QLIKE")
    ax[1].set_ylabel("|coverage - 0.01|")
    ax[1].set_title("(b) QLIKE vs coverage gap")
    fig.tight_layout()
    fig.savefig(f"{RES}/exp4_figure_b1.png", dpi=130)
    plt.close(fig)
    cells = [f"{d}_{c}" for d in DENSITIES for c in CRITERIA]
    fig, axes = plt.subplots(2, 4, figsize=(14, 6), sharey=True)
    pit_cols = [f"pit_{i}" for i in range(10)]
    for ax, cell in zip(axes.ravel(), cells):
        s = main[(main["density"] + "_" + main["criterion"]) == cell]
        h = (s[pit_cols].div(s[pit_cols].sum(axis=1), axis=0) * 10).mean()
        ax.bar(np.arange(10) / 10 + 0.05, h.values, width=0.1)
        ax.axhline(1.0, ls="--", c="k")
        ax.set_title(cell)
        ax.set_xlabel("PIT")
    axes[0, 0].set_ylabel("equal-market density")
    fig.tight_layout()
    fig.savefig(f"{RES}/exp4_pit_histograms.png", dpi=130)
    plt.close(fig)


def main(n_markets: int, workers: int) -> None:
    idx = list(range(n_markets))
    with mp.get_context("spawn").Pool(workers) as pool:
        outs = pool.map(run_market, idx)
    main_df = pd.DataFrame([r for o in outs for r in o["main"]])
    comp_df = pd.DataFrame([r for o in outs for r in o["comp"]])
    sens_df = pd.DataFrame([r for o in outs for r in o["sens"]])
    main_df.drop(columns=[c for c in main_df if c.startswith("pit_")]).to_csv(f"{RES}/exp4_fits.csv", index=False)
    comp_df.to_csv(f"{RES}/exp4_comparators.csv", index=False)
    tabs = summary_tables(main_df, comp_df)
    for k, v in tabs.items():
        v.to_csv(f"{RES}/{k}.csv")
    plot_figures(main_df, tabs["exp4_cell_means"])
    holm_all = holm_tables(main_df)
    holm_all.to_csv(f"{RES}/exp4_holm_tests.csv", index=False)
    summ = {"all_markets": summarise_holm(holm_all)}
    if "NDX" in set(main_df["market"]):
        summ["excluding_NDX"] = summarise_holm(holm_tables(main_df, exclude="NDX"))
    pd.DataFrame(summ).T.to_csv(f"{RES}/exp4_holm_summary.csv")
    s = sens_df.assign(rate_1=100.0 * sens_df["hits_1"] / sens_df["n_test"])
    s.groupby(["criterion", "density", "sensitivity"])[["qlike_r2", "rate_1", "score_log", "score_crps"]].mean() \
        .to_csv(f"{RES}/exp4_sensitivity.csv")
    diag = main_df.assign(cell=main_df["density"] + "_" + main_df["criterion"]).groupby("cell").agg(
        min_mean_log_absA=("mean_log_absA", "min"), max_mean_log_absA=("mean_log_absA", "max"),
        max_absA=("max_absA", "max"), min_objective_gap=("objective_gap", "min"),
        max_objective_gap=("objective_gap", "max"), worst_grad_norm=("grad_norm", "max"),
        min_hess_eig=("hess_min_eig", "min"), max_hess_cond=("hess_cond", "max"),
        max_alpha_Mplus_over_2phi=("alpha_Mplus_over_2phi", "max"))
    diag.to_csv(f"{RES}/exp4_diagnostics.csv")
    print(tabs["exp4_cell_means"].round(4).to_string())
    print(tabs["exp4_comparator_means"].round(4).to_string())
    print(pd.DataFrame(summ).T.to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--markets", type=int, default=len(config.MARKET_NAMES))
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    main(a.markets, a.workers)
