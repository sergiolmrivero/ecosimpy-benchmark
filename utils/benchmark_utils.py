import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

KEYS = ["scenario", "run", "step"]
META_COLS = {"simulation", "observer", "scenario", "run", "step", "time",
             "sim_time", "agent_name", "agent_role", "space_name"}
AGENT_TYPES = ["Household", "CGFirm", "KGFirm", "Bank", "Government", "CentralBank"]
SPACE_NAMES = ["CG_Market", "KG_Market", "Labor_Market", "Credit_Market"]
MEANS_FILES = {"Household": "household_means.csv", "CGFirm": "cg_means.csv", "KGFirm": "kg_means.csv",
               "Bank": "bank_means.csv", "Government": "government.csv",
               "CentralBank": "central_bank.csv",
               "CG_Market": "cg_market.csv", "KG_Market": "kg_market.csv", "Labor_Market": "labor_market.csv",
               "Credit_Market": "credit_market.csv"}

KERNEL_BANDWIDTH = 3.0   # standard deviation of the Gaussian kernel, in periods (None = no smoothing)
CI_LEVEL = 0.95          # level of the confidence interval across runs


def configure_environment():
    sns.set_theme(style="whitegrid")
    pd.options.mode.chained_assignment = None


def observer_files(input_dir, entity, sim=None, kind="agent"):
    """Parquet files of the observer of an agent type or of a space.

    If sim (the executed Simulation) is given, the files of its observers are
    used; otherwise, the most recent file of the entity in input_dir.
    """
    if sim is not None and getattr(sim, "observers", None):
        files = [Path(obs.filename) for obs in sim.observers.values()
                 if obs.entity_kind == kind and obs.observable_entity == entity
                 and getattr(obs, "filename", None)]
        if files:
            return files
    files = sorted(Path(input_dir).glob(f"*_{entity}_obs*.parquet"),
                   key=lambda f: f.stat().st_mtime)
    return files[-1:]


def load_observer_data(input_dir, entity, sim=None, kind="agent"):
    """Reads the parquet files of an agent type (kind="agent") or of a space
    (kind="space") and validates the keys."""
    files = observer_files(input_dir, entity, sim, kind)
    if not files:
        print(f"No parquet file of {entity} in {input_dir}.")
        return pd.DataFrame()
    print(f"{entity}: {[f.name for f in files]}")
    data = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    required = KEYS + [f"{kind}_name"]
    missing = set(required) - set(data.columns)
    if missing:
        raise ValueError(f"Missing identification columns in {entity}: {sorted(missing)}")
    if data.duplicated(required).any():
        raise ValueError(f"Duplicated observations by scenario/run/period in {entity}.")
    return data


def observed_vars(data):
    """Observed variables: the columns that are not identification columns."""
    return [c for c in data.columns if c not in META_COLS]


def compute_means_by_step(data, selected_vars):
    """Means across agents by scenario/run/period.

    Boolean variables (e.g. unemployed) become proportions (mean of True).
    """
    if data.empty:
        return pd.DataFrame(columns=KEYS)
    numeric = data[KEYS + selected_vars].copy()
    for col in selected_vars:
        if pd.api.types.is_bool_dtype(numeric[col]):
            numeric[col] = numeric[col].astype(float)
    numeric_vars = [c for c in selected_vars if pd.api.types.is_numeric_dtype(numeric[c])]
    return numeric.groupby(KEYS, as_index=False)[numeric_vars].mean()


def process_outputs(input_dir, output_dir, sim=None):
    """Reads the parquet files of the observers and saves in output_dir the
    means across agents (by agent type) and the series of the markets (spaces).

    Returns {agent_type or space_name: data by scenario/run/period}.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)
    print(input_dir)

    means = {}
    for agent_type in AGENT_TYPES:
        data = load_observer_data(input_dir, agent_type, sim)
        if data.empty:
            print(f"No {agent_type} data found.")
            continue
        means[agent_type] = compute_means_by_step(data, observed_vars(data))
        means[agent_type].to_csv(output_dir / MEANS_FILES[agent_type], index=False)

    for space_name in SPACE_NAMES:
        data = load_observer_data(input_dir, space_name, sim, kind="space")
        if data.empty:
            continue
        # a space has one row per scenario/run/period
        means[space_name] = compute_means_by_step(data, observed_vars(data))
        means[space_name].to_csv(output_dir / MEANS_FILES[space_name], index=False)

    print("Processing finished.")
    return means


def load_means(output_dir):
    """Reads the means saved by process_outputs: {agent_type: df}.
    The series of the markets are read by load_market_series."""
    loaded = {}
    for agent_type in AGENT_TYPES:
        path = Path(output_dir) / MEANS_FILES[agent_type]
        if path.exists():
            loaded[agent_type] = pd.read_csv(path)
        else:
            print(f"File {path.name} not found.")
    return loaded


def load_market_series(output_dir):
    """Reads the series of the markets saved by process_outputs: {space_name: df}"""
    series = {}
    for space_name in SPACE_NAMES:
        path = Path(output_dir) / MEANS_FILES[space_name]
        if path.exists():
            series[space_name] = pd.read_csv(path)
    return series


def kernel_smooth(steps, values, bandwidth=KERNEL_BANDWIDTH):
    """Nadaraya–Watson with a Gaussian kernel; ignores NaN and renormalizes at the edges."""
    x = np.asarray(steps, dtype=float)
    y = np.asarray(values, dtype=float)
    if not bandwidth:
        return y
    ok = np.isfinite(y)
    if not ok.any():
        return np.full_like(x, np.nan)
    w = np.exp(-0.5 * ((x[:, None] - x[None, ok]) / bandwidth) ** 2)
    return (w @ y[ok]) / w.sum(axis=1)


def smooth_replicas(scenario_data, var, bandwidth=KERNEL_BANDWIDTH):
    """Period × run matrix with the smoothed series of each run."""
    wide = scenario_data.pivot(index="step", columns="run", values=var).sort_index()
    smoothed = {run: kernel_smooth(wide.index, wide[run], bandwidth) for run in wide.columns}
    return pd.DataFrame(smoothed, index=wide.index)


def plot_grid(df, title_prefix, ncol=4, bandwidth=KERNEL_BANDWIDTH,
              ci_level=CI_LEVEL, show_runs=True):
    """One panel per variable: each run (thin line), mean across runs
    (thick line) and confidence interval; one figure per scenario."""
    if df is None or df.empty:
        return
    cols = [c for c in df.columns if c not in KEYS and pd.api.types.is_numeric_dtype(df[c])]
    if not cols:
        return
    ncol = min(ncol, len(cols))
    smooth_txt = f"Gaussian kernel, h = {bandwidth:g}" if bandwidth else "no smoothing"
    for scenario, scenario_data in df.groupby("scenario"):
        nrow = math.ceil(len(cols) / ncol)
        fig, axes = plt.subplots(nrow, ncol, figsize=(5 * ncol, 3 * nrow), squeeze=False)
        n_runs = scenario_data["run"].nunique()
        for ax, var in zip(axes.flat, cols):
            smoothed = smooth_replicas(scenario_data, var, bandwidth)
            steps = smoothed.index.to_numpy()
            if show_runs:
                for i, run in enumerate(smoothed.columns):
                    ax.plot(steps, smoothed[run], color="C0", alpha=0.25, lw=0.8,
                            label="runs" if i == 0 else None)
            mean = smoothed.mean(axis=1)
            n = smoothed.notna().sum(axis=1)
            ax.plot(steps, mean, color="C0", lw=2, label="mean")
            if n.max() > 1:
                sem = smoothed.std(axis=1, ddof=1) / np.sqrt(n)
                t = stats.t.ppf(0.5 + ci_level / 2, np.maximum(n - 1, 1))
                ax.fill_between(steps, mean - t * sem, mean + t * sem, color="C0",
                                alpha=0.25, lw=0, label=f"CI {ci_level:.0%}")
            ax.set_title(var)
            ax.set_xlabel("Period")
            ax.legend(fontsize=8)
        for ax in list(axes.flat)[len(cols):]:
            fig.delaxes(ax)
        fig.suptitle(f"{title_prefix} — {scenario} ({smooth_txt}; {n_runs} runs)")
        fig.tight_layout()
        plt.show()


# ---------------------------------------------------------------------------
# National accounts: aggregate balance sheet and transaction flow matrix
# (Caiani et al., 2016, Appendix B, Tables 1 and 2)
# ---------------------------------------------------------------------------

ACCOUNTS_SPACE = "National_Accounts"


def _accounting_scheme():
    """Accounting scheme (spaces/accounting_scheme.py), read without importing
    the spaces package (that imports ABMEcoSim)"""
    import importlib.util
    # This module is in utils/; spaces/ is in the parent directory
    path = Path(__file__).resolve().parent.parent / "spaces" / "accounting_scheme.py"
    spec = importlib.util.spec_from_file_location("_accounting_scheme", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_accounts(input_dir, sim=None):
    """Observations of the National_Accounts space (one row per
    scenario/run/period)"""
    return load_observer_data(input_dir, ACCOUNTS_SPACE, sim, kind="space")


def _mean_over_runs(accounts, scenario, step):
    rows = accounts[(accounts["scenario"] == scenario) & (accounts["step"] == step)]
    if rows.empty:
        raise ValueError(f"No observations of {ACCOUNTS_SPACE} in period {step} ({scenario}).")
    return rows.mean(numeric_only=True)


def balance_sheet_table(accounts, scenario, step):
    """Aggregate balance sheet at the beginning of period `step`, mean across
    runs: assets (+), liabilities (-); the Net worth row is the sum of each
    column and the Total column the sum of each row (only the real goods do
    not cancel out)."""
    scheme = _accounting_scheme()
    values = _mean_over_runs(accounts, scenario, step)
    sectors = [label for _, label in scheme.SECTORS]
    table = pd.DataFrame(0.0, index=[label for _, label, _ in scheme.BS_ROWS], columns=sectors)
    for (sector, sector_label) in scheme.SECTORS:
        for row, row_label, holders in scheme.BS_ROWS:
            if sector in holders:
                table.loc[row_label, sector_label] = values[scheme.bs_var(row, sector)]
    table.loc["Net worth"] = table.sum(axis=0)
    table["Total"] = table.sum(axis=1)
    return table


def transaction_flow_table(accounts, scenario, period):
    """Transaction flow matrix of period `period`, mean across runs:
    sources (+), uses (-); CA = current account, KA = capital account. The
    Σ column sums each row and the Δ Total row each column: both should be
    zero. At period t the observer records the flows of period t-1."""
    scheme = _accounting_scheme()
    values = _mean_over_runs(accounts, scenario, period + 1)
    columns = pd.MultiIndex.from_tuples([(label, account) for _, label, account in scheme.TFM_COLUMNS])
    table = pd.DataFrame(0.0, index=[label for _, label, _ in scheme.TFM_ROWS], columns=columns)
    for key, label, account in scheme.TFM_COLUMNS:
        for row, row_label, used in scheme.TFM_ROWS:
            if key in used:
                table.loc[row_label, (label, account)] = values[scheme.tfm_var(row, key)]
    table[("Σ", "")] = table.sum(axis=1)
    table.loc["Δ Total"] = table.sum(axis=0)
    return table


def style_accounting_table(table, caption, decimals=1):
    """Formatted table (thousands separator, zeros as 0)"""
    clean = table.mask(table.abs() < 0.5 * 10 ** -decimals, 0.0)
    return (clean.style
            .format(lambda v: "0" if v == 0 else f"{v:+,.{decimals}f}")
            .set_caption(caption)
            .set_table_styles([{"selector": "caption",
                                "props": [("font-weight", "bold"), ("font-size", "110%"),
                                          ("text-align", "left")]}]))


def accounting_tables(input_dir, sim=None, period=0):
    """The tables of each scenario: initial balance sheet (period 0), final
    balance sheet (beginning of the last period), flow matrix of `period`
    (initial: 0) and final flow matrix. The flows of a period are closed when
    the next period starts: the final matrix is that of the last complete
    period (the second-to-last step of the scenario).
    Returns {scenario: {name: DataFrame}}."""
    accounts = load_accounts(input_dir, sim)
    if accounts.empty:
        return {}
    tables = {}
    for scenario in accounts["scenario"].unique():
        last = int(accounts.loc[accounts["scenario"] == scenario, "step"].max())
        tables[scenario] = {
            "Aggregate balance sheet (initial situation).": balance_sheet_table(accounts, scenario, 0),
            "Aggregate balance sheet (final situation).": balance_sheet_table(accounts, scenario, last),
            "Aggregate transaction flow matrix (initial situation).":
                transaction_flow_table(accounts, scenario, period),
            f"Aggregate transaction flow matrix (final situation, period {last - 1}).":
                transaction_flow_table(accounts, scenario, last - 1),
        }
    return tables
