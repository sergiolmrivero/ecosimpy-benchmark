"""Aggregate series of the model: nominal and real GDP, unemployment,
consumption and investment, and the growth rates of prices and income.

Definitions (sums over the agents, by scenario/run/period):
    nominal GDP       value of the production of the firms at current prices,
                      sum p_ct y_ct (CG firms) + sum p_kt y_kt (KG firms)
    real GDP          production of the firms in units, sum y_ct + sum y_kt
                      (as in Caiani et al., 2016)
    unemployment      share of the households without a labor contract
    consumption       consumption goods bought by the households (units)
    investment        capital goods bought by the CG firms (units)
    CG price          average price of the trades in the CG market
    capital price     average price of the trades in the KG market
    net income        disposable income of the households (5.4), total
"""
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from utils.benchmark_utils import KEYS, observer_files

INK = "#3d3d3d"
SERIES_COLORS = ["#257de0", "#f47230", "#00b894"]   # categorical slots 1-3
CI_LEVEL = 0.95

LEVELS = {
    "nominal_gdp": "Nominal GDP",
    "real_gdp": "Real GDP (units)",
    "unemployment": "Unemployment rate",
    "consumption": "Total consumption (units)",
    "investment": "Total investment (units)",
}
GROWTH = {
    "cg_price": "CG market price",
    "capital_price": "Capital price",
    "net_income": "Net income (households)",
}


def _sum_by_step(runs_dir, entity, columns, sim=None):
    """Sum over the agents of an observer, by scenario/run/period"""
    files = observer_files(runs_dir, entity, sim)
    data = pd.concat([pd.read_parquet(f, columns=KEYS + columns) for f in files], ignore_index=True)
    return data, data.groupby(KEYS)


def build_aggregates(results_dir="results", runs_dir="runs", sim=None):
    """Aggregate series by scenario/run/period (columns: LEVELS and GROWTH keys)"""
    r = Path(results_dir)
    cg, cg_groups = _sum_by_step(runs_dir, "CGFirm", ["p_ct", "desired_output"], sim)
    kg, kg_groups = _sum_by_step(runs_dir, "KGFirm", ["p_kt", "desired_output"], sim)
    cg["value"] = cg["p_ct"] * cg["desired_output"]
    kg["value"] = kg["p_kt"] * kg["desired_output"]
    hh, hh_groups = _sum_by_step(runs_dir, "Household", ["yd_ht"], sim)
    cgm = pd.read_csv(r / "cg_market.csv").set_index(KEYS).sort_index()
    kgm = pd.read_csv(r / "kg_market.csv").set_index(KEYS).sort_index()
    lab = pd.read_csv(r / "labor_market.csv").set_index(KEYS).sort_index()

    out = pd.DataFrame(index=cgm.index)
    out["nominal_gdp"] = cg.groupby(KEYS)["value"].sum() + kg.groupby(KEYS)["value"].sum()
    out["real_gdp"] = (cg.groupby(KEYS)["desired_output"].sum()
                       + kg.groupby(KEYS)["desired_output"].sum())
    out["unemployment"] = lab["unemployment_rate"]
    out["consumption"] = cgm["traded_qnt"]
    out["investment"] = kgm["traded_qnt"]
    out["cg_price"] = cgm["avg_price"]
    out["capital_price"] = kgm["avg_price"]
    out["net_income"] = hh.groupby(KEYS)["yd_ht"].sum()
    return out


def _style(ax, percent=False):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c4c4c4")
    ax.tick_params(colors=INK, labelsize=8)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.grid(axis="x", visible=False)
    if percent:
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.1%}"))


def _mean_ci(wide, ci_level=CI_LEVEL):
    mean = wide.mean(axis=1)
    n = wide.notna().sum(axis=1)
    sem = wide.std(axis=1, ddof=1) / np.sqrt(n)
    t = stats.t.ppf(0.5 + ci_level / 2, np.maximum(n - 1, 1))
    return mean, mean - t * sem, mean + t * sem


def plot_levels(data, ncol=3, ci_level=CI_LEVEL):
    """One panel per variable: runs (thin), mean across runs (thick) and CI.
    One figure per scenario."""
    figs = {}
    for scenario, sc in data.groupby(level="scenario"):
        sc = sc.droplevel("scenario")
        nrow = math.ceil(len(LEVELS) / ncol)
        fig, axes = plt.subplots(nrow, ncol, figsize=(5 * ncol, 3.2 * nrow), squeeze=False)
        n_runs = sc.index.get_level_values("run").nunique()
        for ax, (var, label) in zip(axes.flat, LEVELS.items()):
            wide = sc[var].unstack("run")
            _style(ax, percent=(var == "unemployment"))
            for run in wide.columns:
                ax.plot(wide.index, wide[run], color=SERIES_COLORS[0], alpha=0.2, lw=0.8)
            mean, low, high = _mean_ci(wide, ci_level)
            ax.fill_between(wide.index, low, high, color=SERIES_COLORS[0], alpha=0.25, lw=0)
            ax.plot(wide.index, mean, color=SERIES_COLORS[0], lw=2)
            ax.set_title(label, fontsize=10, color=INK, loc="left")
            ax.set_xlabel("Period", fontsize=8, color=INK)
        for ax in list(axes.flat)[len(LEVELS):]:
            fig.delaxes(ax)
        fig.suptitle(f"Aggregate series — {scenario}: thin lines = {n_runs} runs, "
                     f"thick line = mean, band = CI {ci_level:.0%}", fontsize=10, color=INK)
        fig.tight_layout()
        figs[scenario] = fig
    return figs


def growth_rates(data):
    """Growth rate per period of the GROWTH series, by scenario/run/period"""
    return data[list(GROWTH)].groupby(level=["scenario", "run"]).pct_change()


def plot_growth(data, g_ss=None, ci_level=CI_LEVEL):
    """Growth rates of the CG price, capital price and net income in one
    chart: mean across runs (lines) and CI (bands); the dashed line is the
    nominal growth of the steady state of the calibration (g_ss)."""
    rates = growth_rates(data)
    figs = {}
    for scenario, sc in rates.groupby(level="scenario"):
        sc = sc.droplevel("scenario")
        fig, ax = plt.subplots(figsize=(10, 4.2))
        _style(ax, percent=True)
        ax.axhline(0, color="#9c9c9c", lw=0.8, zorder=1)
        if g_ss:
            ax.axhline(g_ss, color="#9c9c9c", lw=1, ls="--", zorder=1)
            ax.annotate(f"gSS = {g_ss:.2%}", xy=(1, g_ss), xycoords=("axes fraction", "data"),
                        xytext=(4, 0), textcoords="offset points", va="center",
                        fontsize=8, color=INK)
        for color, (var, label) in zip(SERIES_COLORS, GROWTH.items()):
            wide = sc[var].unstack("run")
            mean, low, high = _mean_ci(wide, ci_level)
            avg = np.nanmean(wide.to_numpy())
            ax.fill_between(wide.index, low, high, color=color, alpha=0.15, lw=0)
            ax.plot(wide.index, mean, color=color, lw=2, label=f"{label} (mean {avg:.2%})")
        ax.set_xlabel("Period", fontsize=8, color=INK)
        ax.set_ylabel("Growth rate per period", fontsize=8, color=INK)
        ax.legend(fontsize=8, frameon=False, loc="upper left", ncol=3)
        n_runs = sc.index.get_level_values("run").nunique()
        ax.set_title(f"Growth rates — {scenario}: mean of {n_runs} runs, band = CI {ci_level:.0%}",
                     fontsize=10, color=INK, loc="left")
        fig.tight_layout()
        figs[scenario] = fig
    return figs


def macro_plots(results_dir="results", runs_dir="runs", out_dir="analisys", sim=None,
                g_ss=None, show=False):
    """Builds the aggregates and saves the two figures (PNG) of each scenario
    in out_dir. Returns the aggregate series."""
    out_dir = Path(out_dir)
    out_dir.mkdir(exist_ok=True)
    data = build_aggregates(results_dir, runs_dir, sim)
    for name, figs in (("macro_levels", plot_levels(data)),
                       ("macro_growth_rates", plot_growth(data, g_ss))):
        for scenario, fig in figs.items():
            path = out_dir / f"{name}_{scenario}.png"
            fig.savefig(path, dpi=150, bbox_inches="tight")
            print(path)
            plt.show() if show else plt.close(fig)
    return data


if __name__ == "__main__":
    # run from the benchmark folder: python -m utils.macro_plots
    macro_plots(g_ss=0.0075)
