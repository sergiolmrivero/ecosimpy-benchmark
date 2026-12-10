"""Calibration of the initial values of the benchmark model.

The initial values of the agents' and spaces' variables are set in
scenarios.json (agents_init and spaces_init). This module computes them for a
stationary state of the model, from:

- the parameters of the scenario (scenario_variables: l_k, mu_k, nu, u_bar,
  r_bar, kappa, mu_ct, u_w, alpha_1, alpha_2, firm_cash_periods);
- the number of agents in model.json (households and consumer goods firms);
- the calibration targets below (CalibrationTargets).

Stationary state (per firm, F firms and H households):

    labor employed       N  = (1 - u_w) * H * labor_capacity / F
    capital              K  = N * l_k / u_bar          (so that ud = u_bar)
    output = sales       Y  = u_bar * mu_k * K         (Se = Y, inventories = nu * Y)
    unit labor cost      uc = W * N / Y
    price                p  = (1 + mu) * uc
    wage bill            WB = W * N
    profits              pi = mu * WB - K * pK / kappa = r_bar * K * pK
                         (pK is the price of capital that makes r = r_bar)
    dividends            Div = p * Y - WB = pi + amortization
                         (rho * pi plus the cash above the liquidity buffer:
                         in the stationary state all the cash flow is paid)
    firm cash            firm_cash_periods * WB + p * Y (buffer + sales of
                         the last period, received before the first step)
    household income     (WB + Div) * F / H
    household wealth     alpha_1 * income + alpha_2 * cash = sales
                         => cash = (1 - alpha_1) * sales * F / (alpha_2 * H)

The heterogeneous variables are stochastic (lognormal with mean equal to the
stationary value and coefficient of variation cv); the others are
deterministic. The variables calculated by the model in each step start with
the stationary value and have a "description".

Usage:
    python calibration.py                  # updates scenarios/scenarios.json
    python calibration.py --cv 0.1         # more heterogeneity
"""

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
MODEL_FILE = APP_DIR / "models" / "model.json"
SCENARIOS_FILE = APP_DIR / "scenarios" / "scenarios.json"

# Parameters added to the scenario when absent (Caiani et al., 2016)
DEFAULT_PARAMETERS = {
    "alpha_1": 0.9,     # propensity to consume out of income
    "alpha_2": 0.025,   # propensity to consume out of wealth (cash)
    "rho": 0.9,         # share of profits distributed as dividends
    "firm_cash_periods": 1.0,  # liquidity buffer of firms (periods of wage bill)
    "sigma_fn": 0.01,   # standard deviation of the adjustment shocks
}

DERIVED = "calculada pelo modelo a cada período; o valor inicial é o do estado estacionário"


@dataclass
class CalibrationTargets:
    """Free targets of the calibration"""
    wage: float = 1.0             # wage by unit of labor (numeraire)
    labor_capacity: float = 1.0   # units of labor of each household
    cv: float = 0.05              # coefficient of variation of the stochastic variables


def lognormal(mean, cv):
    """var_dist of a lognormal with the given mean and coefficient of variation"""
    if cv <= 0 or mean <= 0:
        return None
    sigma = math.sqrt(math.log(1 + cv ** 2))
    mu = math.log(mean) - sigma ** 2 / 2
    return f"np.random.lognormal({mu:.6f}, {sigma:.6f})"


def stochastic(mean, cv, observed=True, description=None):
    dist = lognormal(mean, cv)
    var = ({"var_type": "stochastic", "var_dist": dist} if dist
           else {"var_type": "deterministic", "var_value": round(mean, 6)})
    var["observed"] = observed
    if description:
        var["description"] = description
    return var


def deterministic(value, observed=True, description=None):
    var = {"var_type": "deterministic",
           "var_value": round(value, 6) if isinstance(value, float) else value,
           "observed": observed}
    if description:
        var["description"] = description
    return var


def scenario_parameters(scenario):
    """Values of the scenario variables (deterministic)"""
    variables = scenario["scenario_variables"]["Scenario"]
    return {name: var.get("var_value") for name, var in variables.items()}


def number_of_agents(model, agent_type):
    return sum(agent["no_of_agents"] for agent in model["agents"].values()
               if agent["agent_type"] == agent_type)


def stationary_state(par, n_households, n_firms, targets):
    """Stationary values per firm and per household"""
    W = targets.wage
    mu = par["mu_ct"]
    N = (1 - par["u_w"]) * n_households * targets.labor_capacity / n_firms
    K = N * par["l_k"] / par["u_bar"]
    Y = par["u_bar"] * par["mu_k"] * K
    uc = W * N / Y
    p = (1 + mu) * uc
    WB = W * N
    pK = mu * WB / (K * (par["r_bar"] + 1 / par["kappa"]))
    pi = par["r_bar"] * K * pK
    capital_costs = K * pK / par["kappa"]
    sales = p * Y
    div = sales - WB
    income_total = (WB + div) * n_firms
    cash_total = (sales * n_firms - par["alpha_1"] * income_total) / par["alpha_2"]
    if cash_total < 0:
        print("Warning: the stationary household wealth is negative; using 0")
        cash_total = 0.0
    employed = 1 - par["u_w"]
    return {
        "N": N, "K": K, "Y": Y, "uc": uc, "p": p, "WB": WB, "pK": pK,
        "pi": pi, "C": WB + capital_costs, "R": sales, "div": div,
        "inventory": par["nu"] * Y,
        "firm_cash": par["firm_cash_periods"] * WB + sales,
        "hh_div": div * n_firms / n_households,
        "hh_income_employed": W * targets.labor_capacity + div * n_firms / n_households,
        "hh_income": employed * W * targets.labor_capacity + div * n_firms / n_households,
        "hh_cash": cash_total / n_households,
    }


def household_init(s, par, targets):
    cv = targets.cv
    demand = (par["alpha_1"] * s["hh_income"] + par["alpha_2"] * s["hh_cash"]) / s["p"]
    return {
        "unemployed": {
            "var_type": "stochastic",
            "var_dist": f"bool(np.random.random() < {par['u_w']})",
            "observed": True,
            "description": "situação inicial; desempregado = sem contrato de trabalho"},
        "labor_capacity": deterministic(targets.labor_capacity, observed=False),
        "labor_qnt": deterministic(0.0, description="trabalho contratado (alocação inicial no período 0)"),
        "hourly_wage": deterministic(0.0, description="salário do último contrato (alocação inicial no período 0)"),
        "wd_ht": stochastic(targets.wage, cv),
        "wd_ht_1": stochastic(targets.wage, cv),
        "u_ht_n": deterministic(0.0),
        "pe_ht": stochastic(s["p"], cv),
        "pe_ht_1": stochastic(s["p"], cv),
        "cash": stochastic(s["hh_cash"], cv),
        "shares": deterministic(1.0, observed=False,
                                description="participação nos dividendos (proporcional às ações)"),
        "div_ht": deterministic(s["hh_div"], description="dividendos recebidos no período anterior"),
        "income": deterministic(s["hh_income"], description=DERIVED),
        "demand_qnt": deterministic(demand, description=DERIVED),
        "c_ht": deterministic(demand, description="bens comprados no período anterior"),
    }


def firm_init(s, par, targets):
    cv = targets.cv
    return {
        "Se_ct": stochastic(s["Y"], cv),
        "kc_t": stochastic(s["K"], cv),
        "pk_ct": stochastic(s["pK"], cv),
        "W_ct": stochastic(targets.wage, cv),
        "mu_ct": stochastic(par["mu_ct"], cv),
        "cash": stochastic(s["firm_cash"], cv),
        "ud_ct": deterministic(par["u_bar"], description=DERIVED),
        "desired_output": deterministic(s["Y"], description=DERIVED),
        "Ndc_t": deterministic(s["N"], description=DERIVED),
        "N_ct": deterministic(s["N"] / targets.labor_capacity, description=DERIVED),
        "p_ct": deterministic(s["p"], description=DERIVED),
        "uc_ct": deterministic(s["uc"], description=DERIVED),
        "Sq_ct": deterministic(s["Y"], description=DERIVED),
        "invq_ct": deterministic(s["inventory"], description=DERIVED),
        "R_ct": deterministic(s["R"], description=DERIVED),
        "C_ct": deterministic(s["C"], description=DERIVED),
        "pi_ct": deterministic(s["pi"], description=DERIVED),
        "r_ct": deterministic(par["r_bar"], description=DERIVED),
        "g_ct": deterministic(0.0, description=DERIVED),
        "div_ct": deterministic(s["div"], description=DERIVED),
    }


def market_init(s, n_households, n_firms, u_w, labor=False):
    stats = {
        "intensity_of_choice": deterministic(0.0, observed=False),
        "market_type": deterministic("random", observed=False),
        "market_demand": deterministic(0.0, description="quantidade demandada no período"),
        "market_supply": deterministic(0.0, description="quantidade ofertada no período"),
        "traded_qnt": deterministic(0.0, description="quantidade negociada no período"),
        "traded_value": deterministic(0.0, description="valor negociado no período"),
        "avg_price": deterministic(0.0, description="preço médio dos negócios do período"),
    }
    if labor:
        stats["employment"] = deterministic(s["N"] * n_firms, description="trabalho contratado (total)")
        stats["unemployment_rate"] = deterministic(u_w, description="proporção de famílias sem contrato")
    else:
        stats["dividends"] = deterministic(s["div"] * n_firms, description="dividendos distribuídos às famílias")
    return stats


def calibrate(targets=CalibrationTargets(), model_file=MODEL_FILE,
              scenarios_file=SCENARIOS_FILE, write=True):
    """Computes the initial values and (if write) updates scenarios.json"""
    model = json.loads(Path(model_file).read_text(encoding="utf-8"))
    scenarios = json.loads(Path(scenarios_file).read_text(encoding="utf-8"))
    n_households = number_of_agents(model, "Household")
    n_firms = number_of_agents(model, "CGFirm")

    results = {}
    for name, scenario in scenarios["scenarios"].items():
        variables = scenario["scenario_variables"]["Scenario"]
        for par_name, value in DEFAULT_PARAMETERS.items():
            variables.setdefault(par_name, {"var_type": "deterministic", "var_value": value})
        par = scenario_parameters(scenario)
        s = stationary_state(par, n_households, n_firms, targets)
        scenario["agents_init"] = {
            "Household": household_init(s, par, targets),
            "CGFirm": firm_init(s, par, targets),
        }
        scenario["spaces_init"] = {
            "CG_Market": market_init(s, n_households, n_firms, par["u_w"]),
            "Labor_Market": market_init(s, n_households, n_firms, par["u_w"], labor=True),
        }
        results[name] = s

    if write:
        Path(scenarios_file).write_text(json.dumps(scenarios, indent=2, ensure_ascii=False) + "\n",
                                        encoding="utf-8")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--wage", type=float, default=CalibrationTargets.wage)
    parser.add_argument("--labor-capacity", type=float, default=CalibrationTargets.labor_capacity)
    parser.add_argument("--cv", type=float, default=CalibrationTargets.cv)
    args = parser.parse_args()
    targets = CalibrationTargets(args.wage, args.labor_capacity, args.cv)
    for name, s in calibrate(targets).items():
        print(f"{name}: " + ", ".join(f"{k}={v:.4g}" for k, v in s.items()))
    print(f"Updated {SCENARIOS_FILE}")


if __name__ == "__main__":
    main()
