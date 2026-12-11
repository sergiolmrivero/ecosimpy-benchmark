# Benchmark AB-SFC macroeconomic model (EcoSimpy)

![Python](https://img.shields.io/badge/python-3.15-3776AB?logo=python&logoColor=white)
[![EcoSimpy](https://img.shields.io/badge/EcoSimpy-0.1.1-2E7D32)](https://pypi.org/project/EcoSimpy/)
![pandas](https://img.shields.io/badge/pandas-3.1.1-150458?logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/numpy-2.5.5-013243?logo=numpy&logoColor=white)
![SciPy](https://img.shields.io/badge/scipy-1.18.1-8CAAE6?logo=scipy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/matplotlib-3.11.2-11557C)
![seaborn](https://img.shields.io/badge/seaborn-0.13.2-4C72B0)
![PyArrow](https://img.shields.io/badge/pyarrow-26.0.1-D22128)
![License](https://img.shields.io/badge/license-GPL--3.0-blue)

An agent-based stock-flow consistent (AB-SFC) macroeconomic model built with
[EcoSimpy](https://pypi.org/project/EcoSimpy/), the agent-based simulation
engine in Python where models are defined in JSON, agents and spaces in Python,
and observations are written to parquet files.

The model follows the benchmark model of

> Caiani, A., Godin, A., Caverzasi, E., Gallegati, M., Kinsella, S. and
> Stiglitz, J. E. (2016). Agent based-stock flow consistent macroeconomics:
> Towards a benchmark model. *Journal of Economic Dynamics and Control*, 69,
> 375–408. <https://doi.org/10.1016/j.jedc.2016.06.001>

The economy has households, consumption goods firms, capital goods firms,
commercial banks, a government and a central bank, which interact in
decentralized markets for consumption goods, capital goods, labor, credit and
deposits. Every transaction is recorded in a national accounts ledger, so that
the aggregate balance sheet and the transaction flow matrix of Caiani et al.
(2016, Appendix B, Tables 1 and 2) can be computed in each period and the
stock-flow consistency of the model can be checked.

## Example output

The notebook [benchmark.ipynb](benchmark.ipynb) runs the simulation and plots
the observed variables of each agent type and market. Thin lines are the runs
(smoothed by a Gaussian kernel), the thick line is the mean across runs and the
band is the 95% confidence interval. Labor market, 8000 households, 60 periods,
3 runs:

![Labor market: one panel per observed variable](docs/images/labor_market.png)

At the end the notebook shows the aggregate balance sheets and transaction
flow matrices in the format of Caiani et al. (2016). The initial balance sheet
(mean across runs, assets +, liabilities −):

| | Households | Cons. firms | Cap. firms | Banks | Govt. | Central bank | Total |
|---|---:|---:|---:|---:|---:|---:|---:|
| Deposits | +80,126.1 | +57,846.6 | +10,391.9 | -148,364.6 | 0 | 0 | 0 |
| Loans | 0 | -54,688.5 | -1,298.0 | +55,986.5 | 0 | 0 | 0 |
| Cons. goods | 0 | +2,502.9 | 0 | 0 | 0 | 0 | +2,502.9 |
| Cap. goods | 0 | +56,560.6 | +495.7 | 0 | 0 | 0 | +57,056.3 |
| Bonds | 0 | 0 | 0 | +67,707.9 | -105,989.9 | +38,282.0 | 0 |
| Reserves | 0 | 0 | 0 | +38,282.0 | 0 | -38,282.0 | 0 |
| Advances | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Gov. account at CB | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Net worth | +80,126.1 | +62,221.6 | +9,589.6 | +13,611.9 | -105,989.9 | 0 | +59,559.2 |

Compare with Caiani et al. (2016, Table 1): loans of the consumption firms
52,194.4, loans of the capital firms 1,298, household deposits 79,830, bank
bonds 66,838.

## Requirements and installation

- Python 3.15
- [EcoSimpy](https://pypi.org/project/EcoSimpy/) 0.1.1
- pandas, numpy, scipy, matplotlib, seaborn, pyarrow (versions in the badges)
- Jupyter, to run the notebook

```bash
python -m venv venv
source venv/bin/activate
pip install EcoSimpy
pip install pandas numpy scipy matplotlib seaborn pyarrow jupyter
```

`config.json` holds the absolute paths of the application (`app`, `runs`,
`results`, `models`, `scenarios`): change them to the folder where the model is
installed.

## Running the model

**Notebook** (recommended): open [benchmark.ipynb](benchmark.ipynb) and run all
cells. It

1. computes the stationary state of the calibration (set `RECALIBRATE = True`
   to rewrite `scenarios/scenarios.json`);
2. runs the simulation;
3. reads the parquet files of the observers and saves the means across agents
   by scenario, run and period in `results/`;
4. plots every observed variable of the agents and markets;
5. shows the aggregate balance sheets and transaction flow matrices.

**Script**:

```bash
python benchmark.py
```

runs the simulation, processes the outputs and plots the means.

**Calibration only**:

```bash
python calibration/calibration.py                  # updates scenarios/scenarios.json
python calibration/calibration.py --cv 0.1         # more heterogeneity in the initial values
python calibration/calibration.py --balance-budget # g calibrated for a balanced budget
python calibration/calibration.py --keep-scenario  # keep the scenario parameters (not Table 3)
```

> The simulation is created with `clean_run=True`, which clears the `runs/`
> folder before running.

## Model structure

### Agents (`agents/`, numbers in `models/model.json`)

| Agent | Number | File | Behavior |
|---|---:|---|---|
| Household | 8000 | `household.py` | Supplies one unit of labor; adaptive expectations on prices; consumption out of disposable income and wealth (α₁, α₂); receives wages, dole, interest and dividends; pays taxes; chooses a deposit bank. |
| CGFirm (consumption goods) | 100 | `cgfirm.py` | Adaptive sales expectations; desired output with inventories target ν; labor demand from capital and utilization; mark-up pricing with adaptive mark-up; capital stock as vintages lasting κ periods; investment from profit rate and capacity utilization (γ₁, γ₂); credit demand; taxes and dividends. |
| KGFirm (capital goods) | 20 | `kgfirm.py` | Produces capital goods with labor only (productivity μ_N); mark-up pricing; credit demand; taxes and dividends. |
| Bank | 10 | `bank.py` | Deposits, loans (η constant principal instalments), government bonds and central bank reserves and advances; interest rates on loans and deposits; credit rationing by the expected return of each loan (probability of default with risk aversion ζ_c, ζ_k); capital and liquidity ratio targets; taxes and dividends. |
| Government | 1 | `government.py` | Hires public servants (share g of households), pays the dole (ω of the average wage), collects taxes, issues bonds to finance the deficit. |
| CentralBank | 1 | `government.py` | Holds the government account and bonds not bought by banks, holds reserves, grants advances to banks, transfers its profits to the government. |

The behavioral equations are in `agents/equations.py`; balance sheets and
contracts are kept by the bookkeepers in `agents/bookkeeper.py`.

### Spaces (`spaces/`)

| Space | Class | Role |
|---|---|---|
| CG_Market | `CGMarket` | Households buy consumption goods from CG firms; dividends are distributed through it. |
| KG_Market | `KGMarket` | CG firms buy capital goods from KG firms. |
| Labor_Market | `LaborMarket` | Firms and government hire households; wage revision with unemployment threshold u_w. |
| Credit_Market | `CreditMarket` | Initial allocation of deposits, loans and bonds; statistics of banks and the stock-flow consistency gap (`sfc_gap`, should be 0). |
| National_Accounts | `NationalAccounts` | Ledger of all transactions; aggregate balance sheet and transaction flow matrix of each period (`spaces/accounts.py`, `spaces/accounting_scheme.py`). |

The model runs on an `EventSchedule` (discrete-event scheduler) with step
ticks: in each period the agents act in random order (agents tick) and then the
spaces update (spaces tick), as with `MixedSchedule`. The observers also record
the simulation time (`sim_time` column). Flows are recorded by period, so the accounts do not depend
on the order of the agents.

### Calibration (`calibration/calibration.py`)

The initial values of all variables (`agents_init` and `spaces_init` in
`scenarios/scenarios.json`) are computed for a stationary state of the model:

- the parameters are those of Caiani et al. (2016, Appendix B, Table 3);
- the parameters the paper derives from its steady state ("SS-given") are
  computed for the stationary state of this model: the target profit rate
  r̄ and the banks' risk aversion ζ_c, ζ_k (probability of default of 1%,
  Eqs. A.49–A.50);
- firms start with loans, as in Table 1: each firm holds η − 1 loans of
  different ages and takes a new loan each period equal to its principal
  repayments, so the stock of loans is constant in the stationary state;
- the heterogeneous variables are lognormal with mean equal to the stationary
  value and coefficient of variation `cv`.

Unlike the paper, the stationary state has no growth (Caiani et al. calibrate a
steady state with nominal growth 0.75% per period).

### Scenarios

`scenarios/scenarios.json` defines the scenarios: parameters
(`scenario_variables`), number of runs (3) and periods (60), and the initial
values written by the calibration.

## Outputs

| Location | Content |
|---|---|
| `runs/*.parquet` | One file per observer (agent type or space): one row per agent, scenario, run and period. |
| `results/*.csv` | Means across agents by scenario, run and period (`utils.benchmark_utils.process_outputs`). |

`utils/benchmark_utils.py` reads the outputs (`process_outputs`, `load_means`,
`load_market_series`), plots them (`plot_grid`) and builds the accounting
tables (`accounting_tables`, `balance_sheet_table`, `transaction_flow_table`).

## Project layout

```
benchmark/
├── agents/              agents, equations, bookkeepers and goods
├── spaces/              markets and national accounts
├── models/model.json    agents, spaces and schedule
├── scenarios/           scenarios and initial values
├── calibration/         calibration.py: stationary state and initial values
├── utils/               benchmark_utils.py: outputs, plots and accounting tables
├── benchmark.ipynb      simulation and analysis notebook
├── benchmark.py         simulation and analysis script
├── config.json          paths of the application
├── docs/images/         figures of this documentation
├── runs/                parquet files of the observers
└── results/             means across agents (csv)
```

## License

GPL-3.0 (see `config.json`).
