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
AGENT_TYPES = ["Household", "CGFirm"]
MEANS_FILES = {"Household": "household_means.csv", "CGFirm": "cg_means.csv"}

KERNEL_BANDWIDTH = 3.0   # desvio-padrão do kernel gaussiano, em períodos (None = sem suavização)
CI_LEVEL = 0.95          # nível do intervalo de confiança entre réplicas


def configure_environment():
    sns.set_theme(style="whitegrid")
    pd.options.mode.chained_assignment = None


def observer_files(input_dir, agent_type, sim=None):
    """Arquivos parquet do observador de agent_type.

    Se sim (a Simulation executada) for informada, usa os arquivos dos próprios
    observadores; senão, o arquivo mais recente de agent_type em input_dir.
    """
    if sim is not None and getattr(sim, "observers", None):
        files = [Path(obs.filename) for obs in sim.observers.values()
                 if obs.entity_kind == "agent" and obs.observable_entity == agent_type
                 and getattr(obs, "filename", None)]
        if files:
            return files
    files = sorted(Path(input_dir).glob(f"*_{agent_type}_obs*.parquet"),
                   key=lambda f: f.stat().st_mtime)
    return files[-1:]


def load_observer_data(input_dir, agent_type, sim=None):
    """Lê os parquets de um tipo de agente e valida as chaves."""
    files = observer_files(input_dir, agent_type, sim)
    if not files:
        print(f"Nenhum arquivo parquet de {agent_type} em {input_dir}.")
        return pd.DataFrame()
    print(f"{agent_type}: {[f.name for f in files]}")
    data = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    required = KEYS + ["agent_name"]
    missing = set(required) - set(data.columns)
    if missing:
        raise ValueError(f"Colunas de identificação ausentes em {agent_type}: {sorted(missing)}")
    if data.duplicated(required).any():
        raise ValueError(f"Observações duplicadas por cenário/réplica/período em {agent_type}.")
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
    """Lê os parquets dos observadores e grava as médias entre agentes em output_dir.

    Retorna {agent_type: médias por cenário/réplica/período}.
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

    print("Processamento concluído.")
    return means


def load_means(output_dir):
    """Lê as médias gravadas por process_outputs: (household_means, cg_means)."""
    loaded = []
    for agent_type in AGENT_TYPES:
        path = Path(output_dir) / MEANS_FILES[agent_type]
        if path.exists():
            loaded.append(pd.read_csv(path))
        else:
            loaded.append(None)
            print(f"Arquivo {path.name} não encontrado.")
    return tuple(loaded)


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
