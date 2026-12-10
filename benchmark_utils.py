import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

KEYS = ["scenario", "run", "step"]
META_COLS = {"simulation", "observer", "scenario", "run", "step", "time",
             "agent_name", "agent_role", "space_name"}
AGENT_TYPES = ["Household", "CGFirm", "KGFirm", "Bank", "Government", "CentralBank"]
SPACE_NAMES = ["CG_Market", "KG_Market", "Labor_Market", "Credit_Market"]
MEANS_FILES = {"Household": "household_means.csv", "CGFirm": "cg_means.csv", "KGFirm": "kg_means.csv",
               "Bank": "bank_means.csv", "Government": "government.csv",
               "CentralBank": "central_bank.csv",
               "CG_Market": "cg_market.csv", "KG_Market": "kg_market.csv", "Labor_Market": "labor_market.csv",
               "Credit_Market": "credit_market.csv"}

KERNEL_BANDWIDTH = 3.0   # desvio-padrão do kernel gaussiano, em períodos (None = sem suavização)
CI_LEVEL = 0.95          # nível do intervalo de confiança entre réplicas


def configure_environment():
    sns.set_theme(style="whitegrid")
    pd.options.mode.chained_assignment = None


def observer_files(input_dir, entity, sim=None, kind="agent"):
    """Arquivos parquet do observador de um tipo de agente ou de um espaço.

    Se sim (a Simulation executada) for informada, usa os arquivos dos próprios
    observadores; senão, o arquivo mais recente da entidade em input_dir.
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
    """Lê os parquets de um tipo de agente (kind="agent") ou de um espaço
    (kind="space") e valida as chaves."""
    files = observer_files(input_dir, entity, sim, kind)
    if not files:
        print(f"Nenhum arquivo parquet de {entity} em {input_dir}.")
        return pd.DataFrame()
    print(f"{entity}: {[f.name for f in files]}")
    data = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    required = KEYS + [f"{kind}_name"]
    missing = set(required) - set(data.columns)
    if missing:
        raise ValueError(f"Colunas de identificação ausentes em {entity}: {sorted(missing)}")
    if data.duplicated(required).any():
        raise ValueError(f"Observações duplicadas por cenário/réplica/período em {entity}.")
    return data


def observed_vars(data):
    """Variáveis observadas: as colunas que não são de identificação."""
    return [c for c in data.columns if c not in META_COLS]


def compute_means_by_step(data, selected_vars):
    """Médias entre agentes por cenário/réplica/período.

    Variáveis booleanas (ex.: unemployed) viram proporção (média de True).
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
    """Lê os parquets dos observadores e grava em output_dir as médias entre
    agentes (por tipo de agente) e as séries dos mercados (espaços).

    Retorna {agent_type ou space_name: dados por cenário/réplica/período}.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)
    print(input_dir)

    means = {}
    for agent_type in AGENT_TYPES:
        data = load_observer_data(input_dir, agent_type, sim)
        if data.empty:
            print(f"Nenhum dado {agent_type} encontrado.")
            continue
        means[agent_type] = compute_means_by_step(data, observed_vars(data))
        means[agent_type].to_csv(output_dir / MEANS_FILES[agent_type], index=False)

    for space_name in SPACE_NAMES:
        data = load_observer_data(input_dir, space_name, sim, kind="space")
        if data.empty:
            continue
        # um espaço tem uma linha por cenário/réplica/período
        means[space_name] = compute_means_by_step(data, observed_vars(data))
        means[space_name].to_csv(output_dir / MEANS_FILES[space_name], index=False)

    print("Processamento concluído.")
    return means


def load_means(output_dir):
    """Lê as médias gravadas por process_outputs: {agent_type: df}.
    As séries dos mercados são lidas por load_market_series."""
    loaded = {}
    for agent_type in AGENT_TYPES:
        path = Path(output_dir) / MEANS_FILES[agent_type]
        if path.exists():
            loaded[agent_type] = pd.read_csv(path)
        else:
            print(f"Arquivo {path.name} não encontrado.")
    return loaded


def load_market_series(output_dir):
    """Lê as séries dos mercados gravadas por process_outputs: {space_name: df}"""
    series = {}
    for space_name in SPACE_NAMES:
        path = Path(output_dir) / MEANS_FILES[space_name]
        if path.exists():
            series[space_name] = pd.read_csv(path)
    return series


def kernel_smooth(steps, values, bandwidth=KERNEL_BANDWIDTH):
    """Nadaraya–Watson com kernel gaussiano; ignora NaN e renormaliza nas bordas."""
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
    """Matriz período × réplica com a série suavizada de cada réplica."""
    wide = scenario_data.pivot(index="step", columns="run", values=var).sort_index()
    smoothed = {run: kernel_smooth(wide.index, wide[run], bandwidth) for run in wide.columns}
    return pd.DataFrame(smoothed, index=wide.index)


def plot_grid(df, title_prefix, ncol=4, bandwidth=KERNEL_BANDWIDTH,
              ci_level=CI_LEVEL, show_runs=True):
    """Um painel por variável: cada réplica (linha fina), média entre réplicas
    (linha grossa) e intervalo de confiança; uma figura por cenário."""
    if df is None or df.empty:
        return
    cols = [c for c in df.columns if c not in KEYS and pd.api.types.is_numeric_dtype(df[c])]
    if not cols:
        return
    ncol = min(ncol, len(cols))
    smooth_txt = f"kernel gaussiano, h = {bandwidth:g}" if bandwidth else "sem suavização"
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
                            label="réplicas" if i == 0 else None)
            mean = smoothed.mean(axis=1)
            n = smoothed.notna().sum(axis=1)
            ax.plot(steps, mean, color="C0", lw=2, label="média")
            if n.max() > 1:
                sem = smoothed.std(axis=1, ddof=1) / np.sqrt(n)
                t = stats.t.ppf(0.5 + ci_level / 2, np.maximum(n - 1, 1))
                ax.fill_between(steps, mean - t * sem, mean + t * sem, color="C0",
                                alpha=0.25, lw=0, label=f"IC {ci_level:.0%}")
            ax.set_title(var)
            ax.set_xlabel("Período")
            ax.legend(fontsize=8)
        for ax in list(axes.flat)[len(cols):]:
            fig.delaxes(ax)
        fig.suptitle(f"{title_prefix} — {scenario} ({smooth_txt}; {n_runs} réplicas)")
        fig.tight_layout()
        plt.show()


# ---------------------------------------------------------------------------
# Contas nacionais: balanço agregado e matriz de fluxos de transações
# (Caiani et al., 2016, Apêndice B, tabelas 1 e 2)
# ---------------------------------------------------------------------------

ACCOUNTS_SPACE = "National_Accounts"


def _accounting_scheme():
    """Esquema contábil (spaces/accounting_scheme.py), lido sem importar
    o pacote spaces (que importa o EcoSimpy)"""
    import importlib.util
    path = Path(__file__).resolve().parent / "spaces" / "accounting_scheme.py"
    spec = importlib.util.spec_from_file_location("_accounting_scheme", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_accounts(input_dir, sim=None):
    """Observações do espaço National_Accounts (uma linha por
    cenário/réplica/período)"""
    return load_observer_data(input_dir, ACCOUNTS_SPACE, sim, kind="space")


def _mean_over_runs(accounts, scenario, step):
    rows = accounts[(accounts["scenario"] == scenario) & (accounts["step"] == step)]
    if rows.empty:
        raise ValueError(f"Sem observações de {ACCOUNTS_SPACE} no período {step} ({scenario}).")
    return rows.mean(numeric_only=True)


def balance_sheet_table(accounts, scenario, step):
    """Balanço agregado no início do período `step`, média entre as
    réplicas: ativos (+), passivos (-); a linha Net worth é a soma de cada
    coluna e a coluna Total a soma de cada linha (só os bens reais não se
    anulam)."""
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
    """Matriz de fluxos de transações do período `period`, média entre as
    réplicas: fontes (+), usos (-); CA = conta corrente, KA = conta de
    capital. A coluna Σ soma cada linha e a linha Δ Total cada coluna:
    ambas devem ser zero. O observador grava, no período t, os fluxos do
    período t-1."""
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
    """Tabela formatada (separador de milhares, zeros como 0)"""
    clean = table.mask(table.abs() < 0.5 * 10 ** -decimals, 0.0)
    return (clean.style
            .format(lambda v: "0" if v == 0 else f"{v:+,.{decimals}f}")
            .set_caption(caption)
            .set_table_styles([{"selector": "caption",
                                "props": [("font-weight", "bold"), ("font-size", "110%"),
                                          ("text-align", "left")]}]))


def accounting_tables(input_dir, sim=None, period=0):
    """As tabelas de cada cenário: balanço inicial (período 0), balanço
    final (início do último período), matriz de fluxos de `period`
    (inicial: 0) e matriz de fluxos final. Os fluxos de um período são
    fechados quando o período seguinte começa: a matriz final é a do último
    período completo (o penúltimo passo do cenário).
    Retorna {cenário: {nome: DataFrame}}."""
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
