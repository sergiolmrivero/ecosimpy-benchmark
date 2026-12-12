"""Macro stylized facts of Caiani et al. (2016, Section 5.2.1, Figs. 4-7).

The series are built from the means saved by benchmark_utils.process_outputs
(results/*.csv) and from the National_Accounts observer (runs/*.parquet).
Each run is de-trended with the Hodrick-Prescott filter (lambda = 1600,
quarterly data); the auto- and cross-correlations are computed run by run and
plotted as the Monte Carlo mean (line) with +/- one standard deviation across
runs (bars), as in the paper.

Cross-correlation at lag k: corr(Y_t, X_{t+k}), Y = real output. A peak at
k > 0 means that X lags output, at k < 0 that X leads output.
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from statsmodels.tsa.filters.hp_filter import hpfilter

from utils.benchmark_utils import KEYS, load_accounts

HP_LAMBDA = 1600
N_AGENTS = {"CGFirm": 100, "KGFirm": 20}   # models/model.json
LINE_COLOR = "#257de0"                     # categorical slot 1
INK = "#3d3d3d"

# name: (label, transformation before the HP filter)
#   "log": cyclical component of the log (percent deviation from trend)
#   "level": cyclical component of the level (rates, ratios that can be <= 0)
SERIES = {
    "gdp": ("Real output", "log"),
    "unemployment": ("Unemployment", "log"),
    "investment": ("Real investment", "log"),
    "consumption": ("Real consumption", "log"),
    "inflation": ("Inflation", "level"),
    "markup": ("Mark-up (CG firms)", "level"),
    "cg_leverage_debt_nw": ("CG firms' leverage (debt / net worth)", "log"),
    "cg_leverage_assets_debt": ("CG firms' leverage (assets / debt)", "log"),
    "bank_leverage": ("Banks' leverage (loans / net worth)", "log"),
    "firms_debt": ("Firms' total debt", "log"),
    "delta_inventories": ("Change in inventories (CG, real)", "level"),
    "inventories_sales": ("Inventories / sales (CG)", "level"),
}

# Figures of the paper: (file name, title, variables)
FIG_ACF = ("fig5_autocorrelations", "Auto-correlations of the de-trended series (Caiani et al., 2016, Fig. 5 left)",
           ["gdp", "unemployment", "investment", "consumption"])
FIG_XCORR = [
    ("fig5_crosscorr_output", "Cross-correlations with real output (Caiani et al., 2016, Fig. 5 right)",
     ["gdp", "unemployment", "investment", "consumption"]),
    ("fig6_crosscorr_prices_leverage",
     "Cross-correlations with real output: prices and leverage (Caiani et al., 2016, Fig. 6)",
     ["inflation", "markup", "cg_leverage_debt_nw", "cg_leverage_assets_debt", "bank_leverage", "firms_debt"]),
    ("fig7_crosscorr_inventories", "Cross-correlations with real output: inventories (Caiani et al., 2016, Fig. 7)",
     ["delta_inventories", "inventories_sales"]),
]


def build_macro_series(results_dir="results", runs_dir="runs", sim=None):
    """Aggregate series by scenario/run/period (one column per SERIES key)."""
    r = Path(results_dir)
    cg = pd.read_csv(r / "cg_means.csv").set_index(KEYS).sort_index()
    kg = pd.read_csv(r / "kg_means.csv").set_index(KEYS).sort_index()
    cgm = pd.read_csv(r / "cg_market.csv").set_index(KEYS).sort_index()
    kgm = pd.read_csv(r / "kg_market.csv").set_index(KEYS).sort_index()
    lab = pd.read_csv(r / "labor_market.csv").set_index(KEYS).sort_index()
    crd = pd.read_csv(r / "credit_market.csv").set_index(KEYS).sort_index()
    acc = load_accounts(runs_dir, sim).set_index(KEYS).sort_index()

    n_cg, n_kg = N_AGENTS["CGFirm"], N_AGENTS["KGFirm"]
    out = pd.DataFrame(index=cg.index)
    # production = desired output (agents/cgfirm.py and kgfirm.py, produce)
    out["gdp"] = n_cg * cg["desired_output"] + n_kg * kg["desired_output"]
    out["unemployment"] = lab["unemployment_rate"]
    out["investment"] = kgm["traded_qnt"]
    out["consumption"] = cgm["traded_qnt"]
    price = cgm["avg_price"]
    out["inflation"] = price.groupby(level=["scenario", "run"]).pct_change()
    out["markup"] = cg["mu_ct"]

    # CG firms' balance sheet (National_Accounts, assets +, liabilities -)
    cg_assets = acc["bs__deposits__cg"] + acc["bs__cons_goods__cg"] + acc["bs__cap_goods__cg"]
    cg_debt = -acc["bs__loans__cg"]
    cg_nw = cg_assets - cg_debt
    out["cg_leverage_debt_nw"] = cg_debt / cg_nw
    out["cg_leverage_assets_debt"] = cg_assets / cg_debt
    out["bank_leverage"] = crd["loans"] / crd["net_worth_banks"]
    out["firms_debt"] = -(acc["bs__loans__cg"] + acc["bs__loans__kg"])

    inv = n_cg * cg["invq_ct"]
    out["delta_inventories"] = inv.groupby(level=["scenario", "run"]).diff()
    out["inventories_sales"] = cg["invq_ct"] / cg["Sq_ct"]
    return out.replace([np.inf, -np.inf], np.nan)


def hp_cycle(series, transform, lamb=HP_LAMBDA):
    """Cyclical component of one run's series (NaN at the ends are dropped)."""
    s = series.dropna()
    if transform == "log":
        s = np.log(s[s > 0])
    if len(s) < 8 or s.std() == 0:
        return pd.Series(np.nan, index=series.index)
    cycle, _ = hpfilter(s, lamb=lamb)
    return cycle.reindex(series.index)


def cycles(data, burn_in=0, lamb=HP_LAMBDA):
    """HP cyclical components by scenario/run, after dropping burn_in periods."""
    data = data[data.index.get_level_values("step") >= burn_in]
    parts = []
    for (scenario, run), d in data.groupby(level=["scenario", "run"]):
        d = d.droplevel(["scenario", "run"])
        c = pd.DataFrame({v: hp_cycle(d[v], SERIES[v][1], lamb) for v in SERIES})
        c["scenario"], c["run"] = scenario, run
        parts.append(c.reset_index())
    return pd.concat(parts, ignore_index=True)


def _corr(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 4 or np.std(x[ok]) == 0 or np.std(y[ok]) == 0:
        return np.nan
    return np.corrcoef(x[ok], y[ok])[0, 1]


def autocorr(x, max_lag):
    x = np.asarray(x, float)
    return np.array([_corr(x[:len(x) - k] if k else x, x[k:]) for k in range(max_lag + 1)])


def crosscorr(y, x, max_lag):
    """corr(y_t, x_{t+k}) for k = -max_lag..max_lag"""
    y, x = np.asarray(y, float), np.asarray(x, float)
    n = len(y)
    out = []
    for k in range(-max_lag, max_lag + 1):
        if k >= 0:
            out.append(_corr(y[:n - k], x[k:]))
        else:
            out.append(_corr(y[-k:], x[:n + k]))
    return np.array(out)


def monte_carlo(cyc, func, variables, max_lag):
    """{scenario: {var: (lags, mean, sd, n_runs)}} of func across runs."""
    result = {}
    for scenario, sc in cyc.groupby("scenario"):
        result[scenario] = {}
        for var in variables:
            stats = []
            for _, d in sc.groupby("run"):
                d = d.sort_values("step")
                stats.append(func(d, var, max_lag))
            stats = np.vstack(stats)
            lags = np.arange(-max_lag, max_lag + 1) if stats.shape[1] == 2 * max_lag + 1 else np.arange(max_lag + 1)
            result[scenario][var] = (lags, np.nanmean(stats, 0), np.nanstd(stats, 0, ddof=1),
                                     int(np.isfinite(stats).all(1).sum()))
    return result


def _acf(d, var, max_lag):
    return autocorr(d[var], max_lag)


def _xcorr(d, var, max_lag):
    return crosscorr(d["gdp"], d[var], max_lag)


def relative_volatility(cyc):
    """Standard deviation of each cyclical component relative to real output
    (only the log series), mean across runs; cf. Caiani et al. (2016, p. 392)."""
    logs = [v for v, (_, t) in SERIES.items() if t == "log"]
    sd = cyc.groupby(["scenario", "run"])[logs].std()
    rel = sd.div(sd["gdp"], axis=0)
    return rel.groupby("scenario").mean().T.rename_axis("variable")


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c4c4c4")
    ax.tick_params(colors=INK, labelsize=8)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.grid(axis="x", visible=False)
    ax.axhline(0, color="#9c9c9c", lw=0.8, zorder=1)
    ax.set_ylim(-1.05, 1.05)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))


def plot_correlations(stats, variables, title, xlabel, ncol=2, lag0_line=False):
    """Small multiples: Monte Carlo mean (line) and +/- 1 SD (bars). One figure per scenario."""
    figs = {}
    for scenario, by_var in stats.items():
        nrow = int(np.ceil(len(variables) / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(5.2 * ncol, 3.0 * nrow), squeeze=False)
        for ax, var in zip(axes.flat, variables):
            lags, mean, sd, n = by_var[var]
            _style(ax)
            if lag0_line:
                ax.axvline(0, color="#c4c4c4", lw=0.8, ls="--", zorder=1)
            ax.errorbar(lags, mean, yerr=sd, color=LINE_COLOR, ecolor=LINE_COLOR, elinewidth=1,
                        capsize=2.5, lw=2, marker="o", ms=4, mec="white", mew=0.8, zorder=3)
            ax.set_xlim(lags.min() - 0.5, lags.max() + 0.5)
            ax.set_title(SERIES[var][0], fontsize=10, color=INK, loc="left")
            ax.set_xlabel(xlabel, fontsize=8, color=INK)
        for ax in list(axes.flat)[len(variables):]:
            fig.delaxes(ax)
        n_runs = max(v[3] for v in by_var.values())
        fig.suptitle(f"{title}\n{scenario}: mean of {n_runs} runs, bars = ±1 SD across runs; "
                     f"HP filter λ = {HP_LAMBDA}", fontsize=10, color=INK)
        fig.tight_layout()
        figs[scenario] = fig
    return figs


def plot_cycles(cyc, run=None, variables=("gdp", "unemployment", "investment", "consumption")):
    """Cyclical components of one run (Caiani et al., 2016, Fig. 4)."""
    figs = {}
    for scenario, sc in cyc.groupby("scenario"):
        r = sc["run"].min() if run is None else run
        d = sc[sc["run"] == r].sort_values("step")
        fig, axes = plt.subplots(len(variables), 1, figsize=(9, 1.9 * len(variables)), sharex=True)
        for ax, var in zip(axes, variables):
            _style(ax)
            ax.set_ylim(auto=True)
            ax.plot(d["step"], d[var], color=LINE_COLOR, lw=1.6)
            ax.set_title(SERIES[var][0], fontsize=10, color=INK, loc="left")
        axes[-1].set_xlabel("Period", fontsize=8, color=INK)
        fig.suptitle(f"Cyclical components (Caiani et al., 2016, Fig. 4) — {scenario}, run {r}",
                     fontsize=10, color=INK)
        fig.tight_layout()
        figs[scenario] = fig
    return figs


def stylized_facts(results_dir="results", runs_dir="runs", out_dir="analisys", sim=None,
                   burn_in=0, max_lag_acf=20, max_lag_xcorr=10, show=False):
    """Builds the series, computes the correlations and saves the figures
    (PNG) in out_dir. Returns (cycles, acf stats, {fig: xcorr stats}, relative volatility)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(exist_ok=True)
    cyc = cycles(build_macro_series(results_dir, runs_dir, sim), burn_in)
    n_obs = cyc.groupby(["scenario", "run"]).size().min()
    max_lag_acf = min(max_lag_acf, n_obs // 2)
    max_lag_xcorr = min(max_lag_xcorr, n_obs // 3)

    saved = []

    def save(figs, name):
        for scenario, fig in figs.items():
            path = out_dir / f"{name}_{scenario}.png"
            fig.savefig(path, dpi=150, bbox_inches="tight")
            saved.append(path)
            plt.show() if show else plt.close(fig)

    save(plot_cycles(cyc), "fig4_cycles")
    name, title, variables = FIG_ACF
    acf = monte_carlo(cyc, _acf, variables, max_lag_acf)
    save(plot_correlations(acf, variables, title, "Lag"), name)
    xcorr = {}
    for name, title, variables in FIG_XCORR:
        xcorr[name] = monte_carlo(cyc, _xcorr, variables, max_lag_xcorr)
        save(plot_correlations(xcorr[name], variables, title,
                               "Lag k: corr(output$_t$, x$_{t+k}$)", lag0_line=True), name)

    vol = relative_volatility(cyc)
    vol.to_csv(out_dir / "relative_volatility.csv")
    for path in saved:
        print(path)
    return cyc, acf, xcorr, vol


if __name__ == "__main__":
    # run from the benchmark folder: python -m utils.stylized_facts
    import argparse
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--burn-in", type=int, default=0)
    parser.add_argument("--out", default="analisys")
    args = parser.parse_args()
    *_, vol = stylized_facts(out_dir=args.out, burn_in=args.burn_in)
    print(vol.round(2))
