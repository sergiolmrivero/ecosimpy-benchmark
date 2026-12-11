"""Calibration of the initial values of the benchmark model.

The initial values of the agents' and spaces' variables are set in
scenarios.json (agents_init and spaces_init). This module computes them for a
stationary state of the model, from:

- the parameters of Caiani et al. (2016), Appendix B, Table 3 (CAIANI_2016),
  written in the scenario variables; the parameters that the paper derives
  from its steady state ("SS-given") are computed for the stationary state
  of this model (r_bar; g when balance_budget is set);
- the number of agents in model.json (households, CG and KG firms, banks);
- the calibration targets below (CalibrationTargets).

This model has no growth (Caiani et al. calibrate a steady state with nominal
growth gSS = 0.0075), so the stationary state is not the steady state of the
paper. As in its Table 1, the firms start with loans: in the stationary
state each firm took a loan of principal P in each of the last eta - 1
periods and takes a new one in each period, equal to the principal
repayments (P), so that the stock of loans L = P (eta - 1) / 2 is constant.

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
    loans                L  = cg_leverage * K pK (kappa + 1) / (2 kappa)
                         (Table 1: 52194.4 of loans / 53863.6 of capital),
                         new loans P = 2 L / (eta - 1) = principal repayments
    profits              pi = mu * WB - K * pK / kappa + i_d * firm cash
                         - i_l * (L + P) (the new loan pays its first
                         instalment in the period)
    rate of return       r  = OCF / (K pK (kappa + 1) / (2 kappa))  (2.24)
                         r_bar = r (SS-given: the investment function gives
                         g = 0 in the stationary state)
    investment           I  = K / kappa units (the capital that ends its life)
    taxes                T  = tau_c * pi
    dividends            Div = p * Y + i_d * firm cash - WB - T - pK K / kappa
                         - interest + P - P = pi (1 - tau_c)
    operating cash flow  OCF = pi (1 - tau_c) + pK K / kappa - P (2.23)
    credit demand        LD = I + Div + sigma WB - OCF - D = P (2.28), with
                         the deposits at the end of the last period
                         D = sigma WB
    firm cash            firm_cash_periods * WB + p * Y (buffer + sales of
                         the last period, received before the first step)

    KG firms
    price of capital     pK = (1 + mu_kt) W / mu_n  (3.9)
    output = sales       Y_k = F K / (kappa FK), N_k = Y_k / mu_n
    loans                L_k = kg_loans_to_wages * W N_k (Table 1 and 2:
                         1298 of loans / 5000 of wages), P_k = 2 L_k / (eta - 1)
    profits              pi_k = mu_kt W N_k + i_d * firm cash - i_l (L_k + P_k),
                         Div_k = pi_k (1 - tau_k), OCF_k = pi_k (1 - tau_k) - P_k
    banks                deposits D (cash of households and firms), loans L
                         (CG and KG firms), net worth
                         NW = max(bank_capital * D, loan_headroom * cr_target * (L + P))
                         (the capacity NW / cr_target - L must fit the new loans),
                         reserves R = lr_target * D, bonds B_b = D + NW - R - L;
                         profits pi_b = i_l (L + P) + i_b * B_b - i_d * D
    central bank         bonds B_CB = R (government account 0)
    household income     y  = wages + i_d * cash + dividends (firms and banks)
                         yd = (1 - tau_h) * y + omega * W * u
    household wealth     alpha_1 * yd + alpha_2 * cash = sales / household
    government budget    Gb = taxes + i_b * B_CB - (W g H + omega W u H + i_b B)
                         g = N_g / H (Table 3: 1360 public servants); with
                         balance_budget, g is calibrated so that Gb = 0

The household cash (and g, with balance_budget) are computed by fixed point
iteration.

The heterogeneous variables are stochastic (lognormal with mean equal to the
stationary value and coefficient of variation cv); the others are
deterministic. The variables calculated by the model in each step start with
the stationary value and have a "description".

Usage:
    python calibration/calibration.py       # updates scenarios/scenarios.json
    python calibration/calibration.py --cv 0.1  # more heterogeneity
"""

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

# This module is in calibration/; the model files are in the parent directory
APP_DIR = Path(__file__).resolve().parent.parent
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


# Parameters added to the scenario when absent
DEFAULT_PARAMETERS = {
    "alpha_1": 0.38581,  # propensity to consume out of income
    "alpha_2": 0.25,     # propensity to consume out of wealth (cash)
    "rho": 0.9,          # share of profits distributed as dividends
    "firm_cash_periods": 1.0,  # liquidity buffer of firms (periods of wage bill)
    "sigma_fn": 0.0094,  # standard deviation of the adjustment shocks
    "mu_kt": 0.075,      # initial mark-up of the KG firms
    **_public_and_bank_defaults(),
}

# Caiani et al. (2016), Appendix B, Table 3 (baseline). They are written in
# the scenario variables by calibrate(use_table3=True).
#   - (mu_FN, sigma2_FN) = (0, 0.0094): 0.0094 is used as the standard
#     deviation of the folded normal shocks;
#   - r_bar is "SS-given": the table value (0.04345) is replaced by the
#     rate of return of the stationary state of this model;
#   - zeta_c and zeta_k are "SS-given" (A.49, A.50): replaced by the values
#     that give a probability of default of 1% to the loans of the
#     stationary state of this model;
#   - the number of agents (8000 households, 100 CG firms, 20 KG firms,
#     10 banks) is in models/model.json; the initial wage (5) and the
#     net worth of banks (Table 1: 9626.4 / 110 704 of deposits) are in
#     CalibrationTargets;
#   - not used by this model: gSS (growth), chi and epsilon of the goods and
#     labor markets (the matching is random), Nc0 and Nk0 (the split of the
#     employment between CG and KG firms follows from l_k, kappa and mu_n:
#     5000 and 1000 workers, as in Table 2).
CAIANI_2016 = {
    "expect_lambda": 0.25,   # adaptive expectations
    "nu": 0.1,               # inventories target share
    "l_k": 6.4,              # capital/labor ratio
    "mu_k": 1,               # productivity of capital
    "mu_n": 2,               # productivity of labor in the K sector
    "r_bar": 0.04345,        # target profit rate (SS-given)
    "u_bar": 0.8,            # target capacity utilization
    "gamma_1": 0.01,         # profit rate weight (investment function)
    "gamma_2": 0.02,         # capacity utilization weight
    "upsilon": 0.05,         # labor turnover ratio
    "mu_ct": 0.318857,       # initial mark-up of CG firms
    "mu_kt": 0.075,          # initial mark-up of KG firms
    "u_w": 0.08,             # initial unemployment and threshold of the wage revision
    "eta": 20,               # loans duration
    "kappa": 20,             # capital duration
    "sigma_fn": 0.0094,      # folded normal shocks
    "alpha_1": 0.38581,      # propensity to consume out of income
    "alpha_2": 0.25,         # propensity to consume out of wealth
    "rho": 0.9,              # dividends share of firms
    "firm_cash_periods": 1,  # sigma: precautionary deposits as share of the wage bill
    "tau_h": 0.18, "tau_c": 0.18, "tau_k": 0.18, "tau_b": 0.18,  # tax rates
    "omega": 0.4,            # dole (share of average wages)
    "g_share": 1360 / 8000,  # public servants (1360) / households (8000)
    "i_b": 0.0025,           # bonds interest rate
    "i_a": 0.005,            # CB interest rate on advances
    "i_l": 0.0075,           # initial interest rate on loans
    "i_d": 0.0025,           # initial interest rate on deposits
    "cr_target": 0.17996,    # initial target capital ratio of banks
    "lr_target": 0.258026342,  # initial target liquidity ratio of banks
    "zeta_c": 3.92245,       # risk aversion towards CG firms
    "zeta_k": 21.51335,      # risk aversion towards KG firms
    "delta": 0.5,            # recovered share of defaulted loans (haircut 0.5)
    "rho_b": 0.6,            # dividends share of banks
    "eps_d": 4.62098,        # intensity of choice in deposit and credit markets
    "credit_sample": 3,      # potential partners in the credit market (chi_l)
}

DERIVED = "calculada pelo modelo a cada período; o valor inicial é o do estado estacionário"


@dataclass
class CalibrationTargets:
    """Free targets of the calibration"""
    wage: float = 5.0             # initial wage by unit of labor (Table 3: w_n0 = 5)
    labor_capacity: float = 1.0   # units of labor of each household
    cv: float = 0.05              # coefficient of variation of the stochastic variables
    bank_capital: float = 9626.4 / 110704  # net worth of the banks / deposits (Table 1)
    balance_budget: bool = False  # calibrate g for a balanced government budget
    cg_leverage: float = 52194.4 / 53863.6  # CG loans / capital (Table 1)
    kg_loans_to_wages: float = 1298 / 5000   # KG loans / KG wage bill (Tables 1 and 2)
    loan_headroom: float = 1.25   # bank capital: margin over cr_target * (L + new loans)
    pr_default: float = 0.01      # probability of default of the stationary state (A.49, A.50)


def lognormal(mean, cv):
    """var_dist of a lognormal with the given mean and coefficient of variation,
    in the format of EcoSimpy's probDistributions (mean and sigma of the
    underlying normal)"""
    if cv <= 0 or mean <= 0:
        return None
    sigma = math.sqrt(math.log(1 + cv ** 2))
    mu = math.log(mean) - sigma ** 2 / 2
    return {"distribution": "lognormal",
            "parameters": {"mean": round(mu, 6), "sigma": round(sigma, 6)}}


def bernoulli(p):
    """var_dist of a Bernoulli (True with probability p), in the format of
    EcoSimpy's probDistributions"""
    return {"distribution": "bernoulli", "parameters": {"p": p}}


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


def loan_flows(par, L):
    """New loans (= principal repayments) and interest of a stock of loans L
    in the stationary state"""
    P = 2 * L / (par["eta"] - 1)
    return P, par["i_l"] * (L + P)


def firm_state(par, N, W, pK, leverage=0.0):
    """Stationary values of a CG firm with N units of labor and loans
    leverage * (book value of capital)"""
    mu, kappa = par["mu_ct"], par["kappa"]
    K = N * par["l_k"] / par["u_bar"]
    Y = par["u_bar"] * par["mu_k"] * K
    uc = W * N / Y
    p = (1 + mu) * uc
    WB = W * N
    capital_costs = K * pK / kappa
    book = K * pK * (kappa + 1) / (2 * kappa)
    L = leverage * book
    P, loan_interest = loan_flows(par, L)
    sales = p * Y
    firm_cash = par["firm_cash_periods"] * WB + sales
    interest = par["i_d"] * firm_cash
    pi = mu * WB - capital_costs + interest - loan_interest
    taxes = par["tau_c"] * max(pi, 0.0)
    investment = capital_costs
    div = sales + interest - WB - taxes - investment - loan_interest
    OCF = pi * (1 - par["tau_c"]) + capital_costs - P
    return {"N": N, "K": K, "Y": Y, "uc": uc, "p": p, "WB": WB, "pK": pK,
            "pi": pi, "C": WB + capital_costs + loan_interest, "R": sales + interest,
            "T": taxes, "div": div, "OCF": OCF, "r": OCF / book,
            "i": K / kappa, "I": investment, "age": (kappa - 1) / 2,
            "inventory": par["nu"] * Y, "firm_cash": firm_cash, "Id": interest,
            "L": L, "P": P, "loan_interest": loan_interest}


def kg_firm_state(par, Y_k, W, mu_n, loans_to_wages=0.0):
    """Stationary values of a KG firm that sells Y_k units, with loans
    loans_to_wages * (wage bill)"""
    N = Y_k / mu_n
    WB = W * N
    p = (1 + par["mu_kt"]) * W / mu_n
    L = loans_to_wages * WB
    P, loan_interest = loan_flows(par, L)
    sales = p * Y_k
    firm_cash = par["firm_cash_periods"] * WB + sales
    interest = par["i_d"] * firm_cash
    pi = par["mu_kt"] * WB + interest - loan_interest
    taxes = par["tau_k"] * max(pi, 0.0)
    return {"N": N, "Y": Y_k, "WB": WB, "p": p, "uc": W / mu_n, "pi": pi,
            "C": WB + loan_interest, "R": sales + interest, "T": taxes,
            "div": sales + interest - WB - taxes - loan_interest,
            "OCF": pi * (1 - par["tau_k"]) - P, "inventory": par["nu"] * Y_k,
            "firm_cash": firm_cash, "Id": interest,
            "L": L, "P": P, "loan_interest": loan_interest}


def risk_aversion(par, OCF, P, pr_default):
    """Risk aversion zeta (A.49, A.50, SS-given): the probability of
    default (4.5) of the loan P of the stationary state is pr_default"""
    ds = (par["i_l"] + 1 / par["eta"]) * P
    return OCF / ds - math.log(1 / pr_default - 1)


def default_probability(par, OCF, P, zeta):
    """Probability of default (4.5) that a bank assigns to a loan P of a
    firm with operating cash flow OCF"""
    ds = (par["i_l"] + 1 / par["eta"]) * P
    if ds <= 0:
        return 0.0
    x = min(max((OCF - zeta * ds) / ds, -50.0), 50.0)
    return 1.0 / (1.0 + math.exp(x))


def stationary_state(par, n_households, n_firms, n_kg_firms, n_banks, targets,
                     iterations=500):
    """Stationary values per firm, household and bank, and of the
    government and central bank (fixed point on g and household cash)"""
    W = targets.wage
    cap = targets.labor_capacity
    H, F, FK = n_households, n_firms, max(n_kg_firms, 1)
    u = par["u_w"]
    g = par.get("g_share", 0.17)
    hh_cash = 0.0
    mu_n = par["mu_n"]
    pK = (1 + par["mu_kt"]) * W / mu_n
    # KG labor per unit of CG labor: (l_k / u_bar) / (kappa mu_n)
    kg_labor_ratio = par["l_k"] / par["u_bar"] / (par["kappa"] * mu_n) if n_kg_firms else 0.0
    for _ in range(iterations):
        N = (1 - u - g) * H * cap / (F * (1 + kg_labor_ratio))
        f = firm_state(par, N, W, pK, targets.cg_leverage)
        k = (kg_firm_state(par, F * f["i"] / FK, W, mu_n, targets.kg_loans_to_wages)
             if n_kg_firms else None)
        kg_cash = FK * k["firm_cash"] if k else 0.0
        kg_div = FK * k["div"] if k else 0.0
        kg_taxes = FK * k["T"] if k else 0.0
        loans = F * f["L"] + (FK * k["L"] if k else 0.0)
        new_loans = F * f["P"] + (FK * k["P"] if k else 0.0)
        loan_interest = F * f["loan_interest"] + (FK * k["loan_interest"] if k else 0.0)
        deposits = H * hh_cash + F * f["firm_cash"] + kg_cash
        nw = max(targets.bank_capital * deposits,
                 targets.loan_headroom * par["cr_target"] * (loans + new_loans))
        reserves = par["lr_target"] * deposits
        bonds_banks = deposits + nw - reserves - loans
        bonds_cb = reserves
        pi_b = loan_interest + par["i_b"] * bonds_banks - par["i_d"] * deposits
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
        budget = revenue - spending_without_wages - W * cap * g * H
        new_g = g
        if targets.balance_budget:
            new_g = min(max((revenue - spending_without_wages) / (W * cap * H), 0.0), 1 - u)
        if abs(new_g - g) < 1e-12 and abs(new_cash - hh_cash) < 1e-10 * max(1.0, hh_cash):
            break
        g = 0.5 * g + 0.5 * new_g
        hh_cash = 0.5 * hh_cash + 0.5 * new_cash
    else:
        print("Warning: the calibration did not converge")

    f.update({
        "g_share": g, "Gb": budget, "hh_cash": hh_cash, "hh_div": hh_div,
        "hh_int": par["i_d"] * hh_cash, "hh_dole": dole,
        "hh_income": y, "hh_yd": yd, "hh_tax": par["tau_h"] * y,
        "deposits": deposits, "bank_nw": nw / n_banks, "bank_D": deposits / n_banks,
        "bank_R": reserves / n_banks, "bank_B": bonds_banks / n_banks,
        "bank_pi": pi_b / n_banks, "bank_T": taxes_b / n_banks, "bank_div": div_b / n_banks,
        "B": bonds_banks + bonds_cb, "B_CB": bonds_cb, "taxes": taxes,
        "gov_wages": W * cap * g * H, "gov_labor": cap * g * H, "dole_total": dole * H, "pi_CB": par["i_b"] * bonds_cb,
        "dividends": f["div"] * F + kg_div + div_b,
        "mu_n": mu_n, "kg": k, "nu": par["nu"], "kg_labor": FK * k["N"] if k else 0.0,
        "loans": loans, "new_loans_total": new_loans, "bank_L": loans / n_banks,
        "zeta_c": risk_aversion(par, f["OCF"], f["P"], targets.pr_default),
        "zeta_k": (risk_aversion(par, k["OCF"], k["P"], targets.pr_default)
                   if k else par["zeta_k"]),
        # with the risk aversion of Table 3
        "pr_default_cg_table": default_probability(par, f["OCF"], f["P"], par["zeta_c"]),
        "pr_default_kg_table": (default_probability(par, k["OCF"], k["P"], par["zeta_k"])
                                if k else 0.0),
    })
    return f


def len_banks(s):
    """Number of banks of the stationary state"""
    return s["loans"] / s["bank_L"] if s["bank_L"] else 1


def household_init(s, par, targets):
    cv = targets.cv
    demand = (par["alpha_1"] * s["hh_yd"] + par["alpha_2"] * s["hh_cash"]) / s["p"]
    return {
        "unemployed": {
            "var_type": "stochastic",
            "var_dist": bernoulli(par["u_w"]),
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
        "LD_ct": deterministic(s["P"], description="demanda de crédito (2.28); " + DERIVED),
        "new_loans": deterministic(s["P"], description="empréstimos obtidos no período"),
        "L_ct": deterministic(s["L"], description="estoque de empréstimos (eta - 1 empréstimos "
                                                  "do estado estacionário, dados pelo mercado de crédito)"),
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
        "LD_kt": deterministic(k["P"], description="demanda de crédito (3.22); " + DERIVED),
        "new_loans": deterministic(k["P"], description="empréstimos obtidos no período"),
        "L_kt": deterministic(k["L"], description="estoque de empréstimos (eta - 1 empréstimos "
                                                  "do estado estacionário, dados pelo mercado de crédito)"),
    }


def bank_init(s, par, targets):
    return {
        "NW_bt": stochastic(s["bank_nw"], targets.cv,
                            description="patrimônio líquido (L + B + R - D - CA)"),
        "il_bt": deterministic(par["i_l"], description="taxa de juros dos empréstimos (4.2)"),
        "id_bt": deterministic(par["i_d"], description="taxa de juros dos depósitos (4.6)"),
        "L_bt": deterministic(0.0, description="empréstimos (dados pelo mercado de crédito: "
                                               "os empréstimos iniciais das firmas)"),
        "D_bt": deterministic(s["bank_D"], description="depósitos"),
        "R_bt": deterministic(s["bank_R"], description="reservas no banco central"),
        "B_bt": deterministic(s["bank_B"], description="títulos do governo"),
        "CA_bt": deterministic(0.0, description="adiantamentos do banco central"),
        "CR_bt": deterministic(s["bank_nw"] / s["bank_L"] if s["bank_L"] else 0.0,
                               description="razão de capital NW/L (4.1)"),
        "LR_bt": deterministic(par["lr_target"], description="razão de liquidez R/D"),
        "pi_bt": deterministic(s["bank_pi"], description=DERIVED),
        "T_bt": deterministic(s["bank_T"], description=DERIVED),
        "div_bt": deterministic(s["bank_div"], description=DERIVED),
        "n_clients": deterministic(0.0, description="número de depositantes"),
        "loans_granted": deterministic(s["new_loans_total"] / len_banks(s),
                                       description="empréstimos concedidos no período"),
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
        "loans": deterministic(s["loans"], description="empréstimos (total)"),
        "deposits": deterministic(s["deposits"], description="depósitos (total)"),
        "reserves": deterministic(s["B_CB"], description="reservas (total)"),
        "bonds_banks": deterministic(s["B"] - s["B_CB"], description="títulos dos bancos"),
        "bonds_cb": deterministic(s["B_CB"], description="títulos do banco central"),
        "net_worth_banks": deterministic(s["bank_nw"] * len_banks(s), description="patrimônio dos bancos (total)"),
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
              scenarios_file=SCENARIOS_FILE, write=True, use_table3=True):
    """Computes the initial values and (if write) updates scenarios.json.
    With use_table3 the parameters of Caiani et al. (2016, Table 3)
    replace the scenario variables."""
    model = json.loads(Path(model_file).read_text(encoding="utf-8"))
    scenarios = json.loads(Path(scenarios_file).read_text(encoding="utf-8"))
    n_households = number_of_agents(model, "Household")
    n_firms = number_of_agents(model, "CGFirm")
    n_banks = max(number_of_agents(model, "Bank"), 1)
    n_kg_firms = number_of_agents(model, "KGFirm")

    results = {}
    for name, scenario in scenarios["scenarios"].items():
        variables = scenario["scenario_variables"]["Scenario"]
        if use_table3:
            for par_name, value in CAIANI_2016.items():
                variables[par_name] = {"var_type": "deterministic", "var_value": value}
        for par_name, value in DEFAULT_PARAMETERS.items():
            variables.setdefault(par_name, {"var_type": "deterministic", "var_value": value})
        par = scenario_parameters(scenario)
        s = stationary_state(par, n_households, n_firms, n_kg_firms, n_banks, targets)
        # SS-given: the target profit rate is the rate of return of the
        # stationary state (no desired growth); g balances the budget only
        # with balance_budget
        s["r_bar_table"] = par["r_bar"]
        variables["r_bar"] = {"var_type": "deterministic", "var_value": round(s["r"], 6)}
        variables["g_share"] = {"var_type": "deterministic", "var_value": round(s["g_share"], 6)}
        par["r_bar"] = s["r"]
        par["g_share"] = s["g_share"]
        # SS-given: the risk aversion of the banks gives the probability of
        # default targets.pr_default to the loans of the stationary state
        if s["L"] > 0:
            for zeta in ("zeta_c", "zeta_k"):
                s[zeta + "_table"] = par[zeta]
                variables[zeta] = {"var_type": "deterministic", "var_value": round(s[zeta], 6)}
                par[zeta] = s[zeta]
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
    parser.add_argument("--balance-budget", action="store_true",
                        help="calibrate g for a balanced government budget")
    parser.add_argument("--keep-scenario", action="store_true",
                        help="keep the parameters of scenarios.json (do not use Table 3)")
    args = parser.parse_args()
    targets = CalibrationTargets(args.wage, args.labor_capacity, args.cv, args.bank_capital,
                                 args.balance_budget)
    for name, s in calibrate(targets, use_table3=not args.keep_scenario).items():
        print(f"{name}: " + ", ".join(f"{k}={v:.4g}" for k, v in s.items()
                                      if isinstance(v, (int, float))))
        if s.get("kg"):
            print("  KG firm: " + ", ".join(f"{k}={v:.4g}" for k, v in s["kg"].items()))
    print(f"Updated {SCENARIOS_FILE}")


if __name__ == "__main__":
    main()
