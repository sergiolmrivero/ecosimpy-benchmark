# Benchmark AB-SFC macroeconomic model (ABMEcoSim)

![Python](https://img.shields.io/badge/python-3.15-3776AB?logo=python&logoColor=white)
[![ABMEcoSim](https://img.shields.io/badge/ABMEcoSim-0.1.1-2E7D32)](https://pypi.org/project/ABMEcoSim/)
![pandas](https://img.shields.io/badge/pandas-3.1.1-150458?logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/numpy-2.5.5-013243?logo=numpy&logoColor=white)
![SciPy](https://img.shields.io/badge/scipy-1.18.1-8CAAE6?logo=scipy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/matplotlib-3.11.2-11557C)
![seaborn](https://img.shields.io/badge/seaborn-0.13.2-4C72B0)
![PyArrow](https://img.shields.io/badge/pyarrow-26.0.1-D22128)
![License](https://img.shields.io/badge/license-GPL--3.0-blue)

An agent-based stock-flow consistent (AB-SFC) macroeconomic model built with
[ABMEcoSim](https://pypi.org/project/ABMEcoSim/), the agent-based simulation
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
| Deposits | +57,075.9 | +57,348.1 | +10,252.5 | -124,676.6 | 0 | 0 | 0 |
| Loans | 0 | -53,203.9 | -1,564.8 | +54,768.6 | 0 | 0 | 0 |
| Cons. goods | 0 | +2,490.5 | 0 | 0 | 0 | 0 | +2,490.5 |
| Cap. goods | 0 | +53,158.5 | +498.1 | 0 | 0 | 0 | +53,656.6 |
| Bonds | 0 | 0 | 0 | +49,202.7 | -81,372.5 | +32,169.8 | 0 |
| Reserves | 0 | 0 | 0 | +32,169.8 | 0 | -32,169.8 | 0 |
| Advances | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Gov. account at CB | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Net worth | +57,075.9 | +59,793.2 | +9,185.9 | +11,464.6 | -81,372.5 | 0 | +56,147.1 |

Compare with Caiani et al. (2016, Table 1): loans of the consumption firms
52,194.4, loans of the capital firms 1,298, capital 53,863.6, household
deposits 79,830, bank net worth 9,626.4, bank bonds 66,838. The loans are not
targets of the calibration: they follow from the firms' credit demand in the
steady state with growth.

## Requirements and installation

- Python 3.15
- [ABMEcoSim](https://pypi.org/project/ABMEcoSim/) 0.1.1
- pandas, numpy, scipy, matplotlib, seaborn, pyarrow (versions in the badges)
- Jupyter, to run the notebook

```bash
python -m venv venv
source venv/bin/activate
pip install ABMEcoSim
pip install pandas numpy scipy matplotlib seaborn pyarrow jupyter
```

`config.json` holds the absolute paths of the application (`app`, `runs`,
`results`, `models`, `scenarios`): change them to the folder where the model is
installed.

## Running the model

**Notebook** (recommended): open [benchmark.ipynb](benchmark.ipynb) and run all
cells. It

1. computes the steady state of the calibration (set `RECALIBRATE = True`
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
python calibration/calibration.py --fixed-g-share  # keep the share of public servants of Table 3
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
`scenarios/scenarios.json`) are computed for a steady state of the model with
nominal growth, as in Caiani et al. (2016): real variables are constant and
nominal variables (wages, prices, deposits, loans, bonds) grow at
gSS = 0.75% per period. gSS is the mean of the adjustment shocks,
E|N(0, σ_FN)| = 0.0094·√(2/π), by which the reservation wages of the employed
rise each period.

- the parameters are those of Caiani et al. (2016, Appendix B, Table 3),
  including gSS (`g_ss`);
- the parameters the paper derives from its steady state ("SS-given") are
  computed for the steady state of this model: the target profit rate r̄, the
  banks' risk aversion ζ_c, ζ_k (probability of default of 1%,
  Eqs. A.49–A.50) and the share g of public servants (the deficit finances
  the growth of the bonds; 0.168, Table 3: 0.17);
- the firms distribute a share ρ of their profits (Eqs. 2.21, 3.19): the
  retained profits and the new loans finance the growth of the nominal
  capital and deposits. Without growth there is no steady state with ρ < 1;
- the loans of the firms follow from their credit demand (Eq. 2.28): each
  firm holds η − 1 loans of different ages, taken at the nominal values of
  past periods; the capital vintages were bought at past prices, and the
  labor contracts keep the wage of their hiring (geometric ages, turnover υ);
- the net worth of the banks grows with their retained profits;
- the timing is that of the model: revenues are the sales of the last
  period, the expectations (prices, wages, dividends, operating cash flow)
  are values of the last period, and the households, who act in random
  order, demand with the income already received in the period;
- the heterogeneous variables are lognormal with mean equal to the steady
  state value and coefficient of variation `cv`.

In the simulation the nominal wages and prices grow ~0.5% per period (the new
contracts come from the unemployed, whose reservation wages fall), below gSS;
the ratios between nominal stocks and flows stay close to the steady state
over 60 periods.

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
├── calibration/         calibration.py: steady state and initial values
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
