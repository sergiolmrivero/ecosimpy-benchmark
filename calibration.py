"""Calibration of the initial values of the benchmark model.

The initial values of the agents' and spaces' variables are set in
scenarios.json (agents_init and spaces_init). This module computes them for a
stationary state of the model, from:

- the parameters of the scenario (scenario_variables: l_k, mu_k, nu, u_bar,
  r_bar, kappa, mu_ct, u_w, alpha_1, alpha_2, firm_cash_periods);
- the number of agents in model.json (households and consumer goods firms);
- the calibration targets below (CalibrationTargets).

Stationary state (per firm, F CG firms, FK KG firms, H households and NB
banks), with u = u_w unemployed and a share g of the households working for
the government:

    CG firms
    labor employed       N  (households employed by CG and KG firms:
                         (1 - u_w - g) * H * labor_capacity = F N + FK N_k)
    capital              K  = N * l_k / u_bar          (so that ud = u_bar)
                         kappa vintages of K / kappa, ages 0 ... kappa-1
    output = sales       Y  = u_bar * mu_k * K         (Se = Y, inventories = nu * Y)
    unit labor cost      uc = W * N / Y
    price                p  = (1 + mu) * uc
    wage bill            WB = W * N
    profits              pi = mu * WB - K * pK / kappa + i_d * firm cash
    rate of return       r  = OCF / (K pK (kappa + 1) / (2 kappa)) = r_bar (2.24)
                         => K pK = (mu WB + i_d cash) (1 - tau_c) /
                                   (r_bar (kappa + 1) / (2 kappa) - tau_c / kappa)
    investment           I  = K / kappa units (the capital that ends its life)
    taxes                T  = tau_c * pi
    dividends            Div = p * Y + i_d * firm cash - WB - T - pK K / kappa
                         = pi (1 - tau_c) (all the cash flow is paid)
    firm cash            firm_cash_periods * WB + p * Y (buffer + sales of
                         the last period, received before the first step)

    KG firms
    price of capital     pK = (1 + mu_kt) W / mu_n  (3.9)
                         => mu_n is calibrated: mu_n = (1 + mu_kt) W / pK
    output = sales       Y_k = F K / (kappa FK), N_k = Y_k / mu_n
    profits              pi_k = mu_kt W N_k + i_d * firm cash, Div_k = pi_k (1 - tau_k)
    banks                deposits D (cash of households and firms), net worth
                         NW = bank_capital * D, reserves R = lr_target * D,
                         bonds B_b = D + NW - R, no loans;
                         profits pi_b = i_b * B_b - i_d * D
    central bank         bonds B_CB = R (government account 0)
    household income     y  = wages + i_d * cash + dividends (firms and banks)
                         yd = (1 - tau_h) * y + omega * W * u
    household wealth     alpha_1 * yd + alpha_2 * cash = sales / household
    government budget    taxes + i_b * B_CB = W g H + omega W u H + i_b B
                         (g is calibrated to balance the budget)

g and the household cash are computed by fixed point iteration.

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

def _public_and_bank_defaults():
    """Defaults of taxes, government and banks (agents/equations.py), read
    without importing the agents package (that needs EcoSimpy)"""
    import importlib.util
    spec = importlib.util.spec_from_file_location("_equations", APP_DIR / "agents" / "equations.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return dict(module.PUBLIC_AND_BANK_DEFAULTS)


def _accounting_variables():
    """Observed variables of the National_Accounts space
    (spaces/accounting_scheme.py, read without importing EcoSimpy)"""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "_accounting_scheme", APP_DIR / "spaces" / "accounting_scheme.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.observed_variables()


def accounts_init():
    """Balance sheet (bs__*) and transaction flows (tfm__*): computed by
    the National_Accounts space at the beginning of each period"""
    return {name: deterministic(0.0) for name in _accounting_variables()}


# Parameters added to the scenario when absent (Caiani et al., 2016)
DEFAULT_PARAMETERS = {
    "alpha_1": 0.9,     # propensity to consume out of income
    "alpha_2": 0.025,   # propensity to consume out of wealth (cash)
    "rho": 0.9,         # share of profits distributed as dividends
    "firm_cash_periods": 1.0,  # liquidity buffer of firms (periods of wage bill)
    "sigma_fn": 0.01,   # standard deviation of the adjustment shocks
    "mu_kt": 0.2,       # initial mark-up of the KG firms
    **_public_and_bank_defaults(),
}

DERIVED = "calculada pelo modelo a cada período; o valor inicial é o do estado estacionário"


@dataclass
class CalibrationTargets:
    """Free targets of the calibration"""
    wage: float = 1.0             # wage by unit of labor (numeraire)
    labor_capacity: float = 1.0   # units of labor of each household
    cv: float = 0.05              # coefficient of variation of the stochastic variables
    bank_capital: float = 0.1     # net worth of the banks / deposits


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


def capital_price(par, W):
    """Price of capital that gives the rate of return r_bar (2.24) in the
    stationary state (it does not depend on the size of the firm)"""
    mu, kappa, tau = par["mu_ct"], par["kappa"], par["tau_c"]
    N = 1.0
    K = N * par["l_k"] / par["u_bar"]
    Y = par["u_bar"] * par["mu_k"] * K
    WB = W * N
    sales = (1 + mu) * WB
    interest = par["i_d"] * (par["firm_cash_periods"] * WB + sales)
    book = par["r_bar"] * (kappa + 1) / (2 * kappa) - tau / kappa
    if book <= 0:
        raise ValueError("r_bar is too low for a positive price of capital")
    return (mu * WB + interest) * (1 - tau) / book / K


def firm_state(par, N, W, pK):
    """Stationary values of a CG firm with N units of labor"""
    mu, kappa = par["mu_ct"], par["kappa"]
    K = N * par["l_k"] / par["u_bar"]
    Y = par["u_bar"] * par["mu_k"] * K
    uc = W * N / Y
    p = (1 + mu) * uc
    WB = W * N
    capital_costs = K * pK / kappa
    sales = p * Y
    firm_cash = par["firm_cash_periods"] * WB + sales
    interest = par["i_d"] * firm_cash
    pi = mu * WB - capital_costs + interest
    taxes = par["tau_c"] * max(pi, 0.0)
    investment = capital_costs
    div = sales + interest - WB - taxes - investment
    OCF = pi * (1 - par["tau_c"]) + capital_costs
    return {"N": N, "K": K, "Y": Y, "uc": uc, "p": p, "WB": WB, "pK": pK,
            "pi": pi, "C": WB + capital_costs, "R": sales + interest,
            "T": taxes, "div": div, "OCF": OCF,
            "r": OCF / (K * pK * (kappa + 1) / (2 * kappa)),
            "i": K / kappa, "I": investment, "age": (kappa - 1) / 2,
            "inventory": par["nu"] * Y, "firm_cash": firm_cash, "Id": interest}


def kg_firm_state(par, Y_k, W, mu_n):
    """Stationary values of a KG firm that sells Y_k units"""
    N = Y_k / mu_n
    WB = W * N
    p = (1 + par["mu_kt"]) * W / mu_n
    sales = p * Y_k
    firm_cash = par["firm_cash_periods"] * WB + sales
    interest = par["i_d"] * firm_cash
    pi = par["mu_kt"] * WB + interest
    taxes = par["tau_k"] * max(pi, 0.0)
    return {"N": N, "Y": Y_k, "WB": WB, "p": p, "uc": W / mu_n, "pi": pi,
            "C": WB, "R": sales + interest, "T": taxes,
            "div": sales + interest - WB - taxes,
            "OCF": pi * (1 - par["tau_k"]), "inventory": par["nu"] * Y_k,
            "firm_cash": firm_cash, "Id": interest}


def stationary_state(par, n_households, n_firms, n_kg_firms, n_banks, targets,
                     iterations=500):
    """Stationary values per firm, household and bank, and of the
    government and central bank (fixed point on g and household cash)"""
    W = targets.wage
    cap = targets.labor_capacity
    H, F, FK = n_households, n_firms, max(n_kg_firms, 1)
    u = par["u_w"]
    g = par.get("g_share", 0.2)
    hh_cash = 0.0
    pK = capital_price(par, W)
    mu_n = (1 + par["mu_kt"]) * W / pK
    # KG labor per unit of CG labor: (l_k / u_bar) / (kappa mu_n)
    kg_labor_ratio = par["l_k"] / par["u_bar"] / (par["kappa"] * mu_n) if n_kg_firms else 0.0
    for _ in range(iterations):
        N = (1 - u - g) * H * cap / (F * (1 + kg_labor_ratio))
        f = firm_state(par, N, W, pK)
        k = kg_firm_state(par, F * f["i"] / FK, W, mu_n) if n_kg_firms else None
        kg_cash = FK * k["firm_cash"] if k else 0.0
        kg_div = FK * k["div"] if k else 0.0
        kg_taxes = FK * k["T"] if k else 0.0
        deposits = H * hh_cash + F * f["firm_cash"] + kg_cash
        nw = targets.bank_capital * deposits
        reserves = par["lr_target"] * deposits
        bonds_banks = deposits + nw - reserves
        bonds_cb = reserves
        pi_b = par["i_b"] * bonds_banks - par["i_d"] * deposits
        taxes_b = par["tau_b"] * max(pi_b, 0.0)
        div_b = max(0.0, par["rho_b"] * pi_b * (1 - par["tau_b"]))
        hh_div = (f["div"] * F + kg_div + div_b) / H
        y = (1 - u) * W * cap + par["i_d"] * hh_cash + hh_div
        dole = par["omega"] * W * u
        yd = (1 - par["tau_h"]) * y + dole
        sales_per_household = f["p"] * f["Y"] * F / H
        new_cash = max(0.0, (sales_per_household - par["alpha_1"] * yd) / par["alpha_2"])
        taxes = par["tau_h"] * y * H + f["T"] * F + kg_taxes + taxes_b
        revenue = taxes + par["i_b"] * bonds_cb
        spending_without_wages = dole * H + par["i_b"] * (bonds_banks + bonds_cb)
        new_g = min(max((revenue - spending_without_wages) / (W * cap * H), 0.0), 1 - u)
        if abs(new_g - g) < 1e-12 and abs(new_cash - hh_cash) < 1e-10:
            break
        g = 0.5 * g + 0.5 * new_g
        hh_cash = 0.5 * hh_cash + 0.5 * new_cash
    else:
        print("Warning: the calibration did not converge")

    f.update({
        "g_share": g, "hh_cash": hh_cash, "hh_div": hh_div,
        "hh_int": par["i_d"] * hh_cash, "hh_dole": dole,
        "hh_income": y, "hh_yd": yd, "hh_tax": par["tau_h"] * y,
        "deposits": deposits, "bank_nw": nw / n_banks, "bank_D": deposits / n_banks,
        "bank_R": reserves / n_banks, "bank_B": bonds_banks / n_banks,
        "bank_pi": pi_b / n_banks, "bank_T": taxes_b / n_banks, "bank_div": div_b / n_banks,
        "B": bonds_banks + bonds_cb, "B_CB": bonds_cb, "taxes": taxes,
        "gov_wages": W * cap * g * H, "gov_labor": cap * g * H, "dole_total": dole * H, "pi_CB": par["i_b"] * bonds_cb,
        "dividends": f["div"] * F + kg_div + div_b,
        "mu_n": mu_n, "kg": k, "nu": par["nu"], "kg_labor": FK * k["N"] if k else 0.0,
    })
    return f


def household_init(s, par, targets):
    cv = targets.cv
    demand = (par["alpha_1"] * s["hh_yd"] + par["alpha_2"] * s["hh_cash"]) / s["p"]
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
        "int_ht": deterministic(s["hh_int"], description="juros sobre depósitos recebidos no período anterior"),
        "dole_ht": deterministic(s["hh_dole"], description="seguro-desemprego recebido no período anterior (média no estado estacionário)"),
        "income": deterministic(s["hh_income"], description="renda bruta (5.3); " + DERIVED),
        "yd_ht": deterministic(s["hh_yd"], description="renda disponível (5.4); " + DERIVED),
        "T_ht": deterministic(s["hh_tax"], description="impostos pagos; " + DERIVED),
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
        "i_ct": deterministic(s["i"], description="capital comprado no período anterior (unidades)"),
        "I_ct": deterministic(s["I"], description="investimento do período anterior (valor)"),
        "id_ct": deterministic(s["i"], description="demanda real de capital (2.26); " + DERIVED),
        "Id_ct_e": deterministic(s["I"], description="demanda nominal de capital (2.27); " + DERIVED),
        "age_kt": deterministic(s["age"], description="idade média do capital"),
        "T_ct": deterministic(s["T"], description="impostos sobre lucros (2.20); " + DERIVED),
        "OCF_ct": deterministic(s["OCF"], description="fluxo de caixa operacional (2.23); " + DERIVED),
        "Id_ct": deterministic(s["Id"], description="juros sobre depósitos (2.17); " + DERIVED),
        "LD_ct": deterministic(0.0, description="demanda de crédito (2.28); " + DERIVED),
        "new_loans": deterministic(0.0, description="empréstimos obtidos no período"),
        "L_ct": deterministic(0.0, description="estoque de empréstimos"),
    }


def kg_firm_init(s, par, targets):
    k, cv = s["kg"], targets.cv
    return {
        "Se_kt": stochastic(k["Y"], cv),
        "W_kt": stochastic(targets.wage, cv),
        "mu_kt": stochastic(par["mu_kt"], cv),
        "cash": stochastic(k["firm_cash"], cv),
        "desired_output": deterministic(k["Y"], description=DERIVED),
        "Ndc_t": deterministic(k["N"], description="demanda de trabalho (3.3); " + DERIVED),
        "N_kt": deterministic(k["N"] / targets.labor_capacity, description=DERIVED),
        "p_kt": deterministic(k["p"], description="preço do bem de capital (3.9); " + DERIVED),
        "uc_kt": deterministic(k["uc"], description=DERIVED),
        "Sq_kt": deterministic(k["Y"], description=DERIVED),
        "invq_kt": deterministic(k["inventory"], description=DERIVED),
        "R_kt": deterministic(k["R"], description="receitas (3.13); " + DERIVED),
        "C_kt": deterministic(k["C"], description="custos (3.10); " + DERIVED),
        "pi_kt": deterministic(k["pi"], description="lucros (3.17); " + DERIVED),
        "T_kt": deterministic(k["T"], description="impostos (3.18); " + DERIVED),
        "div_kt": deterministic(k["div"], description="dividendos (3.19); " + DERIVED),
        "OCF_kt": deterministic(k["OCF"], description="fluxo de caixa operacional (3.21); " + DERIVED),
        "Id_kt": deterministic(k["Id"], description="juros sobre depósitos (3.15); " + DERIVED),
        "LD_kt": deterministic(0.0, description="demanda de crédito (3.22); " + DERIVED),
        "new_loans": deterministic(0.0, description="empréstimos obtidos no período"),
        "L_kt": deterministic(0.0, description="estoque de empréstimos"),
    }


def bank_init(s, par, targets):
    return {
        "NW_bt": stochastic(s["bank_nw"], targets.cv,
                            description="patrimônio líquido (L + B + R - D - CA)"),
        "il_bt": deterministic(par["i_l"], description="taxa de juros dos empréstimos (4.2)"),
        "id_bt": deterministic(par["i_d"], description="taxa de juros dos depósitos (4.6)"),
        "L_bt": deterministic(0.0, description="empréstimos"),
        "D_bt": deterministic(s["bank_D"], description="depósitos"),
        "R_bt": deterministic(s["bank_R"], description="reservas no banco central"),
        "B_bt": deterministic(s["bank_B"], description="títulos do governo"),
        "CA_bt": deterministic(0.0, description="adiantamentos do banco central"),
        "CR_bt": deterministic(0.0, description="razão de capital NW/L (4.1); NaN sem empréstimos"),
        "LR_bt": deterministic(par["lr_target"], description="razão de liquidez R/D"),
        "pi_bt": deterministic(s["bank_pi"], description=DERIVED),
        "T_bt": deterministic(s["bank_T"], description=DERIVED),
        "div_bt": deterministic(s["bank_div"], description=DERIVED),
        "n_clients": deterministic(0.0, description="número de depositantes"),
        "loans_granted": deterministic(0.0, description="empréstimos concedidos no período"),
    }


def government_init(s, par, n_households, targets):
    labor = s["g_share"] * n_households * targets.labor_capacity
    return {
        "account": deterministic(0.0, description="conta do governo no banco central"),
        "T_t": deterministic(s["taxes"], description="impostos (6.1)"),
        "pi_CB": deterministic(s["pi_CB"], description="lucros do banco central (7.1)"),
        "yg_t": deterministic(s["taxes"] + s["pi_CB"], description="receita (6.3)"),
        "W_gt": deterministic(s["gov_wages"], description="salários do governo (6.6)"),
        "U_t": deterministic(par["u_w"] * n_households, description="desempregados"),
        "UD_t": deterministic(s["dole_total"], description="seguro-desemprego (6.7)"),
        "G_t": deterministic(s["taxes"] + s["pi_CB"], description="despesa (6.9)"),
        "Gb_t": deterministic(0.0, description="saldo orçamentário (6.10)"),
        "B_t": deterministic(s["B"], description="estoque de títulos (6.8)"),
        "delta_B_t": deterministic(0.0, description="variação dos títulos (6.11)"),
        "Ndc_t": deterministic(labor, description="demanda de trabalho g*N (6.4)"),
        "N_gt": deterministic(labor / targets.labor_capacity, description="funcionários públicos"),
        "labor_qnt": deterministic(labor, description="trabalho contratado"),
    }


def central_bank_init(s):
    return {
        "B_CB_t": deterministic(s["B_CB"], description="títulos do governo no banco central"),
        "CA_t": deterministic(0.0, description="adiantamentos aos bancos"),
        "R_t": deterministic(s["B_CB"], description="reservas dos bancos"),
        "gov_account": deterministic(0.0, description="conta do governo"),
        "pi_CB": deterministic(s["pi_CB"], description="lucros (7.1)"),
    }


def credit_market_init(s, par):
    return {
        "avg_il": deterministic(par["i_l"], description="taxa média dos empréstimos (4.3)"),
        "avg_id": deterministic(par["i_d"], description="taxa média dos depósitos"),
        "loans": deterministic(0.0, description="empréstimos (total)"),
        "deposits": deterministic(s["deposits"], description="depósitos (total)"),
        "reserves": deterministic(s["B_CB"], description="reservas (total)"),
        "bonds_banks": deterministic(s["B"] - s["B_CB"], description="títulos dos bancos"),
        "bonds_cb": deterministic(s["B_CB"], description="títulos do banco central"),
        "net_worth_banks": deterministic(s["bank_nw"], description="patrimônio dos bancos (total)"),
        "cash_advances": deterministic(0.0, description="adiantamentos do banco central"),
        "sfc_gap": deterministic(0.0, description="erro de consistência estoque-fluxo (deve ser 0)"),
    }


def market_init(s, n_households, n_firms, u_w, labor=False, capital=False):
    stats = {
        "intensity_of_choice": deterministic(0.0, observed=False),
        "market_type": deterministic("random", observed=False),
        "market_demand": deterministic(0.0, description="quantidade demandada no período"),
        "market_supply": deterministic(0.0, description="quantidade ofertada no período"),
        "traded_qnt": deterministic(0.0, description="quantidade negociada no período"),
        "traded_value": deterministic(0.0, description="valor negociado no período"),
        "avg_price": deterministic(0.0, description="preço médio dos negócios do período"),
    }
    if capital:
        stats["market_demand"]["var_value"] = round(s["i"] * n_firms, 6)
        # the KG firms offer production + inventories: (1 + nu) * demand
        stats["market_supply"]["var_value"] = round((1 + s["nu"]) * s["i"] * n_firms, 6)
        stats["traded_qnt"]["var_value"] = round(s["i"] * n_firms, 6)
        stats["traded_value"]["var_value"] = round(s["I"] * n_firms, 6)
        stats["avg_price"]["var_value"] = round(s["pK"], 6)
    elif labor:
        stats["employment"] = deterministic(s["N"] * n_firms + s["kg_labor"] + s["gov_labor"],
                                            description="trabalho contratado (total)")
        stats["unemployment_rate"] = deterministic(u_w, description="proporção de famílias sem contrato")
        stats["avg_wage"] = deterministic(s["WB"] / s["N"], description="salário médio dos contratos")
    else:
        stats["dividends"] = deterministic(s["dividends"], description="dividendos distribuídos às famílias")
    return stats


def calibrate(targets=CalibrationTargets(), model_file=MODEL_FILE,
              scenarios_file=SCENARIOS_FILE, write=True):
    """Computes the initial values and (if write) updates scenarios.json"""
    model = json.loads(Path(model_file).read_text(encoding="utf-8"))
    scenarios = json.loads(Path(scenarios_file).read_text(encoding="utf-8"))
    n_households = number_of_agents(model, "Household")
    n_firms = number_of_agents(model, "CGFirm")
    n_banks = max(number_of_agents(model, "Bank"), 1)
    n_kg_firms = number_of_agents(model, "KGFirm")

    results = {}
    for name, scenario in scenarios["scenarios"].items():
        variables = scenario["scenario_variables"]["Scenario"]
        for par_name, value in DEFAULT_PARAMETERS.items():
            variables.setdefault(par_name, {"var_type": "deterministic", "var_value": value})
        par = scenario_parameters(scenario)
        s = stationary_state(par, n_households, n_firms, n_kg_firms, n_banks, targets)
        # the share of the labor force hired by the government balances the
        # budget; the labor productivity of the KG firms gives the price of
        # capital of the rate of return r_bar
        variables["g_share"] = {"var_type": "deterministic", "var_value": round(s["g_share"], 6)}
        variables["mu_n"] = {"var_type": "deterministic", "var_value": round(s["mu_n"], 6)}
        par["g_share"] = s["g_share"]
        par["mu_n"] = s["mu_n"]
        scenario["agents_init"] = {
            "Household": household_init(s, par, targets),
            "CGFirm": firm_init(s, par, targets),
            **({"KGFirm": kg_firm_init(s, par, targets)} if n_kg_firms else {}),
            "Bank": bank_init(s, par, targets),
            "Government": government_init(s, par, n_households, targets),
            "CentralBank": central_bank_init(s),
        }
        scenario["spaces_init"] = {
            "CG_Market": market_init(s, n_households, n_firms, par["u_w"]),
            "Labor_Market": market_init(s, n_households, n_firms, par["u_w"], labor=True),
            **({"KG_Market": market_init(s, n_households, n_firms, par["u_w"], capital=True)}
               if n_kg_firms else {}),
            "Credit_Market": credit_market_init(s, par),
            "National_Accounts": accounts_init(),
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
    parser.add_argument("--bank-capital", type=float, default=CalibrationTargets.bank_capital)
    args = parser.parse_args()
    targets = CalibrationTargets(args.wage, args.labor_capacity, args.cv, args.bank_capital)
    for name, s in calibrate(targets).items():
        print(f"{name}: " + ", ".join(f"{k}={v:.4g}" for k, v in s.items()
                                      if isinstance(v, (int, float))))
        if s.get("kg"):
            print("  KG firm: " + ", ".join(f"{k}={v:.4g}" for k, v in s["kg"].items()))
    print(f"Updated {SCENARIOS_FILE}")


if __name__ == "__main__":
    main()
