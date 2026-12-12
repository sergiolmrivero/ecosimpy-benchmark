"""Calibration of the initial values of the benchmark model.

The initial values of the agents' and spaces' variables are set in
scenarios.json (agents_init and spaces_init). This module computes them for a
steady state of the model with nominal growth, from:

- the parameters of Caiani et al. (2016), Appendix B, Table 3 (CAIANI_2016),
  written in the scenario variables; the parameters that the paper derives
  from its steady state ("SS-given") are computed for the steady state of
  this model (r_bar, zeta_c, zeta_k and the share g of public servants);
- the number of agents in model.json (households, CG and KG firms, banks);
- the calibration targets below (CalibrationTargets).

Steady state. As in Caiani et al. (2016), real variables are constant and
nominal variables grow at gSS = 0.0075 per period (g_ss; G = 1 + g_ss).
gSS is the mean of the adjustment shocks, E|N(0, sigma_fn)| =
sigma_fn sqrt(2 / pi): the reservation wage of the employed rises by FN each
period (with unemployment at or below u_w), and prices follow the wages.
With growth, the firms keep a share 1 - rho of their profits (2.21, 3.19):
the retained profits and the new loans finance the growth of the nominal
capital and deposits. Without growth there is no steady state with rho < 1
(the retained profits accumulate as deposits).

The values below are those of period t; a value of t - k is the value of t
divided by G^k. The timing is that of the model: a firm's revenues are the
sales of the last period (received after its step), the loans are taken in
the step and pay their first instalment in it, the capital goods bought in
the period are used from the next one, and the dividends, interest and dole
are income of the next period for the households.

    wages                W  = average wage of the contracts (target wage);
                         a contract keeps the wage of its hiring and lasts
                         until the worker leaves by turnover (geometric age
                         a, P(a) = upsilon (1 - upsilon)^a), so the
                         reservation wage of the employed is
                         W_res = W (g + upsilon) / upsilon; the firms expect
                         the average wage of the last period, W / G

    CG firms (per firm)
    labor employed       N  (households employed by CG and KG firms:
                         (1 - u_w - g) * H * labor_capacity = F N + FK N_k)
    capital              K  = N * l_k / u_bar          (so that ud = u_bar)
                         kappa vintages of K / kappa, ages a = 0 ... kappa-1,
                         bought at pK / G^(a+1)
    output = sales       Y  = u_bar * mu_k * K         (Se = Y, inventories = nu * Y)
    price                p  = (1 + mu) * (W / G) N / Y
    amortization         A  = sum_a (K / kappa) (pK / G^(a+1)) / kappa
    book value           BV = sum_a (K / kappa) (pK / G^(a+1)) (1 - a / kappa)
    investment           I  = (K / kappa) pK (replacement; expected:
                         (K / kappa) pK / G, the price of the last period)
    loans                new loan P (grows at G); at the start of the period
                         the loan of age k = 1 ... eta-1 has principal P / G^k
                         and k / eta repaid: L = P sum_k G^-k (1 - k / eta);
                         principal repayments P sum_{k=0}^{eta-1} G^-k / eta
    profits              pi = p Y / G + i_d * cash / G - W N - A
                         - i_l * (L + P)
    taxes, dividends     T = tau_c pi, Div = rho (1 - tau_c) pi
    operating cash flow  OCF = (1 - tau_c) pi + A - principal repayments (2.23)
    rate of return       r = OCF / BV (2.24); r_bar = r (SS-given: the
                         investment function gives g^D = 0)
    cash                 C (at the start of the step: deposits of the end
                         of the last step + sales of the last period)
    The cash C and the new loan P solve two linear conditions:
      credit demand (2.28) with the values of the last period,
        P = I^e + Div / G + sigma (W / G) N - OCF / G - D_end / G,
        D_end = C + P - repayments - interest - W N - T - Div - I^e;
      cash growth, G C = D_end + I^e - I + p Y + i_d C.
    The loans (and the leverage) follow from the model's credit demand: with
    the parameters of Table 3 they are close to Table 1 of the paper.

    KG firms (per firm)
    output = sales       Y_k = F K / (kappa FK), N_k = Y_k / mu_n
    price of capital     pK = (1 + mu_kt) (W / G) / mu_n  (3.9)
    profits              pi_k = pK Y_k / G + i_d * cash / G - W N_k
                         - i_l * (L_k + P_k)
    cash and new loan    as for the CG firms (3.22), without investment

    banks                deposits D (cash of households and firms), loans L,
                         reserves R = lr_target * D, bonds B_b = D + NW - R - L;
                         profits pi_b = (interest on loans and bonds) / G
                         - i_d * D (received in the last period, paid now);
                         the net worth grows at G:
                         (1 - rho_b)(1 - tau_b) pi_b = g NW
    central bank         bonds B_CB = R (government account 0)
    household income     y  = wages + i_d * cash / G + dividends / G
                         yd = (1 - tau_h) * y + omega * W * u / G
    household wealth     the households expect the price
                         pe = p lambda / (lambda + g) (adaptive
                         expectations) and buy at p:
                         (alpha_1 * yd + alpha_2 * cash_d) p / pe = sales / household,
                         where cash_d = cash + 1/2 (wage + dole + interest)
                         is the cash when the household demands (the agents
                         act in random order: half of the payers have paid)
    government           one-period bonds; the deficit finances the growth
                         of the bonds: g B / G = i_b B / G + W g H + dole
                         - taxes - i_b B_CB / G; g (share of public
                         servants, SS-given) solves it, unless
                         fixed_g_share (Table 3: 1360 / 8000)

The household cash and g are computed by fixed point iteration.

The heterogeneous variables are stochastic (lognormal with mean equal to the
steady state value and coefficient of variation cv); the others are
deterministic. The variables calculated by the model in each step start with
the steady state value and have a "description".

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
    without importing the agents package (that needs ABMEcoSim)"""
    import importlib.util
    spec = importlib.util.spec_from_file_location("_equations", APP_DIR / "agents" / "equations.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return dict(module.PUBLIC_AND_BANK_DEFAULTS)


def _accounting_variables():
    """Observed variables of the National_Accounts space
    (spaces/accounting_scheme.py, read without importing ABMEcoSim)"""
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
    "g_ss": 0.0075,      # nominal growth of the steady state (gSS)
    **_public_and_bank_defaults(),
}

# Caiani et al. (2016), Appendix B, Table 3 (baseline). They are written in
# the scenario variables by calibrate(use_table3=True).
#   - (mu_FN, sigma2_FN) = (0, 0.0094): 0.0094 is used as the standard
#     deviation of the folded normal shocks;
#   - gSS = 0.0075, the nominal growth of the steady state, is the mean of
#     the adjustment shocks: E|N(0, 0.0094)| = 0.0094 sqrt(2 / pi);
#   - r_bar is "SS-given": the table value (0.04345) is replaced by the
#     rate of return of the steady state of this model;
#   - zeta_c and zeta_k are "SS-given" (A.49, A.50): replaced by the values
#     that give a probability of default of 1% to the loans of the
#     steady state of this model;
#   - g_share (1360 / 8000) is replaced by the share of public servants
#     whose wages make the deficit finance the growth of the bonds (unless
#     CalibrationTargets.fixed_g_share);
#   - the number of agents (8000 households, 100 CG firms, 20 KG firms,
#     10 banks) is in models/model.json; the initial wage (5) and the
#     loans of the firms and the net worth of the banks follow from the
#     steady state (Table 1 for comparison: 52194.4 and 1298 of loans,
#     9626.4 of net worth);
#   - not used by this model: chi and epsilon of the goods and
#     labor markets (the matching is random), Nc0 and Nk0 (the split of the
#     employment between CG and KG firms follows from l_k, kappa and mu_n:
#     5000 and 1000 workers, as in Table 2).
CAIANI_2016 = {
    "g_ss": 0.0075,          # nominal growth of the steady state (gSS)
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

# The agents act in random order: when a household computes its demand,
# each of the agents that pay it (firms, government, banks) has already
# acted with probability 1/2, so the cash of the consumption function is the
# cash at the start of the period plus half of the income of the period
PAID_BEFORE_DEMAND = 0.5

DERIVED = "computed by the model in each period; the initial value is the steady state value"


@dataclass
class CalibrationTargets:
    """Free targets of the calibration"""
    wage: float = 5.0             # average wage by unit of labor (Table 3: w_n0 = 5)
    labor_capacity: float = 1.0   # units of labor of each household
    cv: float = 0.05              # coefficient of variation of the stochastic variables
    fixed_g_share: bool = False   # keep the share of public servants of the scenario
    pr_default: float = 0.01      # probability of default of the steady state (A.49, A.50)


def lognormal(mean, cv):
    """var_dist of a lognormal with the given mean and coefficient of variation,
    in the format of ABMEcoSim's probDistributions (mean and sigma of the
    underlying normal)"""
    if cv <= 0 or mean <= 0:
        return None
    sigma = math.sqrt(math.log(1 + cv ** 2))
    mu = math.log(mean) - sigma ** 2 / 2
    return {"distribution": "lognormal",
            "parameters": {"mean": round(mu, 6), "sigma": round(sigma, 6)}}


def bernoulli(p):
    """var_dist of a Bernoulli (True with probability p), in the format of
    ABMEcoSim's probDistributions"""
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


def growth_factors(par, g):
    """Ratios of the steady state with nominal growth g (G = 1 + g)"""
    G = 1 + g
    kappa, eta, upsilon = int(par["kappa"]), int(par["eta"]), par["upsilon"]
    # price of the capital vintage of age a relative to the current price
    vintage = [G ** -(a + 1) for a in range(kappa)]
    loans = sum(G ** -k * (1 - k / eta) for k in range(1, eta))
    return {
        "g": g, "G": G,
        "amortization": sum(vintage) / kappa,            # A / (K pK / kappa)
        "book": sum(v * (1 - a / kappa) for a, v in enumerate(vintage)),  # BV / (K pK / kappa)
        "loans": loans,                                   # L (start of the period) / P
        "interest_base": 1 + loans,                       # outstanding when the interest is paid / P
        "principal": sum(G ** -k for k in range(eta)) / eta,  # principal repaid / P
        "pe": par["expect_lambda"] / (par["expect_lambda"] + g),  # expected / current price
        "wage_res": (g + upsilon) / upsilon,             # reservation wage of the employed / W
    }


def _solve_cash_and_loans(residuals):
    """Cash C and new loan P that make the two (linear) conditions of a firm
    zero: residuals(C, P) -> ((cash growth, credit demand), flows)"""
    (a0, b0), _ = residuals(0.0, 0.0)
    (a1, b1), _ = residuals(1.0, 0.0)
    (a2, b2), _ = residuals(0.0, 1.0)
    j11, j12, j21, j22 = a1 - a0, a2 - a0, b1 - b0, b2 - b0
    det = j11 * j22 - j12 * j21
    cash = (-a0 * j22 + b0 * j12) / det
    new_loan = (-b0 * j11 + a0 * j21) / det
    return cash, new_loan, residuals(cash, new_loan)[1]


def firm_state(par, N, W, gf):
    """Steady state values of a CG firm with N units of labor"""
    G = gf["G"]
    mu, kappa = par["mu_ct"], par["kappa"]
    tau, rho, sigma = par["tau_c"], par["rho"], par["firm_cash_periods"]
    i_d, i_l = par["i_d"], par["i_l"]
    We = W / G
    K = N * par["l_k"] / par["u_bar"]
    Y = par["u_bar"] * par["mu_k"] * K
    uc = We * N / Y
    p = (1 + mu) * uc
    pK = (1 + par["mu_kt"]) * We / par["mu_n"]
    WB = W * N
    capital_costs = K * pK / kappa * gf["amortization"]
    book = K * pK / kappa * gf["book"]
    investment = K * pK / kappa
    investment_e = investment / G
    sales_last = p * Y / G

    def residuals(cash, new_loan):
        interest = i_d * cash / G
        loan_interest = i_l * gf["interest_base"] * new_loan
        principal = gf["principal"] * new_loan
        pi = sales_last + interest - WB - capital_costs - loan_interest
        taxes, div = tau * pi, rho * (1 - tau) * pi
        OCF = (1 - tau) * pi + capital_costs - principal
        d_end = cash + new_loan - principal - loan_interest - WB - taxes - div - investment_e
        growth = G * cash - (d_end + investment_e - investment + p * Y + i_d * cash)
        credit = new_loan - (investment_e + div / G + sigma * We * N - OCF / G - d_end / G)
        return (growth, credit), {"pi": pi, "T": taxes, "div": div, "OCF": OCF, "Id": interest,
                                  "loan_interest": loan_interest, "principal": principal,
                                  "D_end": d_end}

    cash, P, flows = _solve_cash_and_loans(residuals)
    return {"N": N, "K": K, "Y": Y, "uc": uc, "p": p, "WB": WB, "pK": pK, "We": We,
            "C": WB + capital_costs + flows["loan_interest"], "R": sales_last + flows["Id"],
            **flows, "r": flows["OCF"] / book, "book": book, "A": capital_costs,
            "i": K / kappa, "I": investment, "Ie": investment_e, "age": (kappa - 1) / 2,
            "inventory": par["nu"] * Y, "firm_cash": cash, "L": P * gf["loans"], "P": P}


def kg_firm_state(par, Y_k, W, mu_n, gf):
    """Steady state values of a KG firm that sells Y_k units"""
    G = gf["G"]
    tau, rho, sigma = par["tau_k"], par["rho"], par["firm_cash_periods"]
    i_d, i_l = par["i_d"], par["i_l"]
    We = W / G
    N = Y_k / mu_n
    WB = W * N
    p = (1 + par["mu_kt"]) * We / mu_n
    sales_last = p * Y_k / G

    def residuals(cash, new_loan):
        interest = i_d * cash / G
        loan_interest = i_l * gf["interest_base"] * new_loan
        principal = gf["principal"] * new_loan
        pi = sales_last + interest - WB - loan_interest
        taxes, div = tau * pi, rho * (1 - tau) * pi
        OCF = (1 - tau) * pi - principal
        d_end = cash + new_loan - principal - loan_interest - WB - taxes - div
        growth = G * cash - (d_end + p * Y_k + i_d * cash)
        credit = new_loan - (div / G + sigma * We * N - OCF / G - d_end / G)
        return (growth, credit), {"pi": pi, "T": taxes, "div": div, "OCF": OCF, "Id": interest,
                                  "loan_interest": loan_interest, "principal": principal,
                                  "D_end": d_end}

    cash, P, flows = _solve_cash_and_loans(residuals)
    return {"N": N, "Y": Y_k, "WB": WB, "p": p, "uc": We / mu_n, "We": We,
            "C": WB + flows["loan_interest"], "R": sales_last + flows["Id"], **flows,
            "inventory": par["nu"] * Y_k, "firm_cash": cash, "L": P * gf["loans"], "P": P}


def risk_aversion(par, OCF, P, pr_default):
    """Risk aversion zeta (A.49, A.50, SS-given): the probability of
    default (4.5) of the loan P of the steady state is pr_default"""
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
                     iterations=1000):
    """Steady state values per firm, household and bank, and of the
    government and central bank, with nominal growth g_ss (fixed point on
    the household cash and the share of public servants g)"""
    g_ss = par.get("g_ss", 0.0)
    if g_ss <= 0:
        raise ValueError("The calibration needs nominal growth (g_ss > 0): without growth "
                         "there is no steady state with retained profits (rho < 1).")
    gf = growth_factors(par, g_ss)
    G = gf["G"]
    W = targets.wage
    cap = targets.labor_capacity
    H, F, FK = n_households, n_firms, max(n_kg_firms, 1)
    u = par["u_w"]
    g = par.get("g_share", 0.17)
    hh_cash = 0.0
    mu_n = par["mu_n"]
    # retained share of the profits of the banks
    retained_b = (1 - par["rho_b"]) * (1 - par["tau_b"])
    # KG labor per unit of CG labor: (l_k / u_bar) / (kappa mu_n)
    kg_labor_ratio = par["l_k"] / par["u_bar"] / (par["kappa"] * mu_n) if n_kg_firms else 0.0
    for _ in range(iterations):
        N = (1 - u - g) * H * cap / (F * (1 + kg_labor_ratio))
        f = firm_state(par, N, W, gf)
        k = kg_firm_state(par, F * f["i"] / FK, W, mu_n, gf) if n_kg_firms else None
        kg = (lambda key: FK * k[key] if k else 0.0)
        loans = F * f["L"] + kg("L")
        new_loans = F * f["P"] + kg("P")
        loan_interest = F * f["loan_interest"] + kg("loan_interest")
        deposits = H * hh_cash + F * f["firm_cash"] + kg("firm_cash")
        reserves = par["lr_target"] * deposits
        # banks: interest received in the last period, paid on the deposits
        # now; the retained profits make the net worth grow at G
        base = (loan_interest + par["i_b"] * (deposits - loans - reserves)) / G - par["i_d"] * deposits
        nw = retained_b * base / (g_ss - retained_b * par["i_b"] / G)
        bonds_banks = deposits + nw - reserves - loans
        bonds_cb = reserves
        bonds = bonds_banks + bonds_cb
        pi_b = (loan_interest + par["i_b"] * bonds_banks) / G - par["i_d"] * deposits
        taxes_b = par["tau_b"] * max(pi_b, 0.0)
        div_b = max(0.0, par["rho_b"] * pi_b * (1 - par["tau_b"]))
        # households: dividends, interest and dole of the last period
        hh_div = (f["div"] * F + kg("div") + div_b) / G / H
        dole = par["omega"] * W * u        # mean per household, paid in the period
        y = (1 - u) * W * cap + par["i_d"] * hh_cash / G + hh_div
        yd = (1 - par["tau_h"]) * y + dole / G
        sales_per_household = f["p"] * f["Y"] * F / H
        # cash when the household demands (start of the period + income
        # already received), then the cash at the start of the period
        cash_demand = (gf["pe"] * sales_per_household - par["alpha_1"] * yd) / par["alpha_2"]
        paid_in_period = (1 - u) * W * cap + dole + par["i_d"] * hh_cash
        new_cash = max(0.0, cash_demand - PAID_BEFORE_DEMAND * paid_in_period)
        taxes = par["tau_h"] * y * H + f["T"] * F + kg("T") + taxes_b
        # government: B = (1 + i_b) B / G + wages + dole - taxes - CB profits
        revenue = taxes + par["i_b"] * bonds_cb / G
        spending_without_wages = dole * H + (1 + par["i_b"]) * bonds / G
        budget = revenue - spending_without_wages - W * cap * g * H + bonds   # 0 in the steady state
        new_g = g
        if not targets.fixed_g_share:
            new_g = min(max((revenue - spending_without_wages + bonds) / (W * cap * H), 0.0), 1 - u)
        if abs(new_g - g) < 1e-12 and abs(new_cash - hh_cash) < 1e-10 * max(1.0, hh_cash):
            break
        g = 0.5 * g + 0.5 * new_g
        hh_cash = 0.5 * hh_cash + 0.5 * new_cash
    else:
        print("Warning: the calibration did not converge")
    if f["pi"] <= 0 or (k and k["pi"] <= 0):
        print("Warning: negative profits in the steady state")
    if nw / par["cr_target"] - loans < new_loans:
        print("Warning: the net worth of the banks does not cover the new loans "
              f"(capital ratio {nw / loans:.4f}, target {par['cr_target']})")

    f.update({
        "g_ss": g_ss, "G": G, "wage": W, "wage_res": W * gf["wage_res"], "pe": gf["pe"] * f["p"],
        "g_share": g, "Gb": -(bonds - bonds / G) + budget, "hh_cash": hh_cash, "hh_div": hh_div,
        "hh_int": par["i_d"] * hh_cash / G, "hh_dole": dole / G,
        "hh_income": y, "hh_yd": yd, "hh_tax": par["tau_h"] * y,
        "deposits": deposits, "bank_nw": nw / n_banks, "bank_D": deposits / n_banks,
        "bank_R": reserves / n_banks, "bank_B": bonds_banks / n_banks,
        "bank_pi": pi_b / n_banks, "bank_T": taxes_b / n_banks, "bank_div": div_b / n_banks,
        "B": bonds, "B_CB": bonds_cb, "taxes": taxes,
        "gov_wages": W * cap * g * H, "gov_labor": cap * g * H, "dole_total": dole * H,
        "pi_CB": par["i_b"] * bonds_cb / G,
        "dividends": f["div"] * F + kg("div") + div_b,
        "mu_n": mu_n, "kg": k, "nu": par["nu"], "kg_labor": FK * k["N"] if k else 0.0,
        "loans": loans, "new_loans_total": new_loans, "bank_L": loans / n_banks,
        "capital_ratio": nw / loans if loans else float("nan"),
        # the banks evaluate the new loan with the OCF of the last period
        "zeta_c": risk_aversion(par, f["OCF"] / G, f["P"], targets.pr_default),
        "zeta_k": (risk_aversion(par, k["OCF"] / G, k["P"], targets.pr_default)
                   if k else par["zeta_k"]),
        # with the risk aversion of Table 3
        "pr_default_cg_table": default_probability(par, f["OCF"] / G, f["P"], par["zeta_c"]),
        "pr_default_kg_table": (default_probability(par, k["OCF"] / G, k["P"], par["zeta_k"])
                                if k else 0.0),
    })
    return f


def len_banks(s):
    """Number of banks of the steady state"""
    return s["loans"] / s["bank_L"] if s["bank_L"] else 1


def household_init(s, par, targets):
    cv, G = targets.cv, s["G"]
    # demand of the steady state: the output of the CG firms per household
    demand = s["Y"] * s["n_firms"] / s["n_households"]
    return {
        "unemployed": {
            "var_type": "stochastic",
            "var_dist": bernoulli(par["u_w"]),
            "observed": True,
            "description": "initial status; unemployed = no labor contract"},
        "labor_capacity": deterministic(targets.labor_capacity, observed=False),
        "labor_qnt": deterministic(0.0, description="hired labor (initial allocation in period 0)"),
        "hourly_wage": deterministic(0.0, description="wage of the last contract (initial allocation in period 0)"),
        "wd_ht": stochastic(s["wage_res"], cv, description="reservation wage; the contracts "
                            "have the wages of their hiring (average: the target wage)"),
        "wd_ht_1": stochastic(s["wage_res"] / G, cv),
        "u_ht_n": deterministic(0.0),
        "pe_ht": stochastic(s["pe"], cv, description="expected price (adaptive, below the "
                            "price when prices grow)"),
        "pe_ht_1": stochastic(s["p"] / G, cv, description="price paid in the last period"),
        "cash": stochastic(s["hh_cash"], cv),
        "shares": deterministic(1.0, observed=False,
                                description="share of the dividends (proportional to the shares held)"),
        "div_ht": deterministic(s["hh_div"], description="dividends received in the previous period"),
        "int_ht": deterministic(s["hh_int"], description="interest on deposits received in the previous period"),
        "dole_ht": deterministic(s["hh_dole"], description="unemployment benefit received in the previous period (mean in the steady state)"),
        "income": deterministic(s["hh_income"], description="gross income (5.3); " + DERIVED),
        "yd_ht": deterministic(s["hh_yd"], description="disposable income (5.4); " + DERIVED),
        "T_ht": deterministic(s["hh_tax"], description="taxes paid; " + DERIVED),
        "demand_qnt": deterministic(demand, description=DERIVED),
        "c_ht": deterministic(s["Y"] * s["n_firms"] / s["n_households"],
                              description="goods bought in the previous period"),
    }


def firm_init(s, par, targets):
    cv, G = targets.cv, s["G"]
    return {
        "Se_ct": stochastic(s["Y"], cv),
        "kc_t": stochastic(s["K"], cv),
        "pk_ct": stochastic(s["pK"], cv, description="price of the capital goods of the period "
                            "(the vintage of age a was bought at pk_ct / (1 + g_ss)^(a+1))"),
        "W_ct": stochastic(s["We"], cv, description="expected wage: the average wage of the "
                           "last period"),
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
        "div_ct": deterministic(s["div"] / G, description="dividends of the last period "
                                "(expected dividends of the credit demand, 2.28); " + DERIVED),
        "i_ct": deterministic(s["i"], description="capital bought in the previous period (units)"),
        "I_ct": deterministic(s["I"] / G, description="investment of the previous period (value)"),
        "id_ct": deterministic(s["i"], description="real demand for capital (2.26); " + DERIVED),
        "Id_ct_e": deterministic(s["Ie"], description="nominal demand for capital (2.27); " + DERIVED),
        "age_kt": deterministic(s["age"], description="average age of the capital"),
        "T_ct": deterministic(s["T"], description="taxes on profits (2.20); " + DERIVED),
        "OCF_ct": deterministic(s["OCF"] / G, description="operating cash flow of the last "
                                "period (2.23); " + DERIVED),
        "Id_ct": deterministic(s["Id"], description="interest on deposits (2.17); " + DERIVED),
        "LD_ct": deterministic(s["P"], description="credit demand (2.28); " + DERIVED),
        "new_loans": deterministic(s["P"], description="loans obtained in the period"),
        "L_ct": deterministic(s["L"], description="stock of loans (eta - 1 loans "
                                                  "of the steady state, granted by the credit market)"),
    }


def kg_firm_init(s, par, targets):
    k, cv, G = s["kg"], targets.cv, s["G"]
    return {
        "Se_kt": stochastic(k["Y"], cv),
        "W_kt": stochastic(k["We"], cv, description="expected wage: the average wage of the "
                           "last period"),
        "mu_kt": stochastic(par["mu_kt"], cv),
        "cash": stochastic(k["firm_cash"], cv),
        "desired_output": deterministic(k["Y"], description=DERIVED),
        "Ndc_t": deterministic(k["N"], description="labor demand (3.3); " + DERIVED),
        "N_kt": deterministic(k["N"] / targets.labor_capacity, description=DERIVED),
        "p_kt": deterministic(k["p"], description="price of the capital good (3.9); " + DERIVED),
        "uc_kt": deterministic(k["uc"], description=DERIVED),
        "Sq_kt": deterministic(k["Y"], description=DERIVED),
        "invq_kt": deterministic(k["inventory"], description=DERIVED),
        "R_kt": deterministic(k["R"], description="revenues (3.13); " + DERIVED),
        "C_kt": deterministic(k["C"], description="costs (3.10); " + DERIVED),
        "pi_kt": deterministic(k["pi"], description="profits (3.17); " + DERIVED),
        "T_kt": deterministic(k["T"], description="taxes (3.18); " + DERIVED),
        "div_kt": deterministic(k["div"] / G, description="dividends of the last period (3.19); "
                                + DERIVED),
        "OCF_kt": deterministic(k["OCF"] / G, description="operating cash flow of the last "
                                "period (3.21); " + DERIVED),
        "Id_kt": deterministic(k["Id"], description="interest on deposits (3.15); " + DERIVED),
        "LD_kt": deterministic(k["P"], description="credit demand (3.22); " + DERIVED),
        "new_loans": deterministic(k["P"], description="loans obtained in the period"),
        "L_kt": deterministic(k["L"], description="stock of loans (eta - 1 loans "
                                                  "of the steady state, granted by the credit market)"),
    }


def bank_init(s, par, targets):
    return {
        "NW_bt": stochastic(s["bank_nw"], targets.cv,
                            description="net worth (L + B + R - D - CA)"),
        "il_bt": deterministic(par["i_l"], description="interest rate on loans (4.2)"),
        "id_bt": deterministic(par["i_d"], description="interest rate on deposits (4.6)"),
        "L_bt": deterministic(0.0, description="loans (granted by the credit market: "
                                               "the initial loans of the firms)"),
        "D_bt": deterministic(s["bank_D"], description="deposits"),
        "R_bt": deterministic(s["bank_R"], description="reserves at the central bank"),
        "B_bt": deterministic(s["bank_B"], description="government bonds"),
        "CA_bt": deterministic(0.0, description="cash advances from the central bank"),
        "CR_bt": deterministic(s["bank_nw"] / s["bank_L"] if s["bank_L"] else 0.0,
                               description="capital ratio NW/L (4.1)"),
        "LR_bt": deterministic(par["lr_target"], description="liquidity ratio R/D"),
        "pi_bt": deterministic(s["bank_pi"], description=DERIVED),
        "T_bt": deterministic(s["bank_T"], description=DERIVED),
        "div_bt": deterministic(s["bank_div"], description=DERIVED),
        "n_clients": deterministic(0.0, description="number of depositors"),
        "loans_granted": deterministic(s["new_loans_total"] / len_banks(s),
                                       description="loans granted in the period"),
    }


def government_init(s, par, n_households, targets):
    labor = s["g_share"] * n_households * targets.labor_capacity
    return {
        "account": deterministic(0.0, description="government account at the central bank"),
        "T_t": deterministic(s["taxes"], description="taxes (6.1)"),
        "pi_CB": deterministic(s["pi_CB"], description="central bank profits (7.1)"),
        "yg_t": deterministic(s["taxes"] + s["pi_CB"], description="revenue (6.3)"),
        "W_gt": deterministic(s["gov_wages"], description="government wages (6.6)"),
        "U_t": deterministic(par["u_w"] * n_households, description="unemployed"),
        "UD_t": deterministic(s["dole_total"], description="unemployment benefits (6.7)"),
        "G_t": deterministic(s["taxes"] + s["pi_CB"], description="expenditure (6.9)"),
        "Gb_t": deterministic(s["Gb"], description="budget balance (6.10)"),
        "B_t": deterministic(s["B"], description="stock of bonds (6.8)"),
        "delta_B_t": deterministic(s["B"] - s["B"] / s["G"], description="change in bonds (6.11)"),
        "Ndc_t": deterministic(labor, description="labor demand g*N (6.4)"),
        "N_gt": deterministic(labor / targets.labor_capacity, description="public servants"),
        "labor_qnt": deterministic(labor, description="hired labor"),
    }


def central_bank_init(s):
    return {
        "B_CB_t": deterministic(s["B_CB"], description="government bonds at the central bank"),
        "CA_t": deterministic(0.0, description="cash advances to the banks"),
        "R_t": deterministic(s["B_CB"], description="bank reserves"),
        "gov_account": deterministic(0.0, description="government account"),
        "pi_CB": deterministic(s["pi_CB"], description="profits (7.1)"),
    }


def credit_market_init(s, par):
    return {
        "avg_il": deterministic(par["i_l"], description="average interest rate on loans (4.3)"),
        "avg_id": deterministic(par["i_d"], description="average interest rate on deposits"),
        "loans": deterministic(s["loans"], description="loans (total)"),
        "deposits": deterministic(s["deposits"], description="deposits (total)"),
        "reserves": deterministic(s["B_CB"], description="reserves (total)"),
        "bonds_banks": deterministic(s["B"] - s["B_CB"], description="bonds held by the banks"),
        "bonds_cb": deterministic(s["B_CB"], description="bonds held by the central bank"),
        "net_worth_banks": deterministic(s["bank_nw"] * len_banks(s), description="net worth of the banks (total)"),
        "cash_advances": deterministic(0.0, description="cash advances from the central bank"),
        "sfc_gap": deterministic(0.0, description="stock-flow consistency error (must be 0)"),
    }


def market_init(s, n_households, n_firms, u_w, labor=False, capital=False):
    stats = {
        "intensity_of_choice": deterministic(0.0, observed=False),
        "market_type": deterministic("random", observed=False),
        "market_demand": deterministic(0.0, description="quantity demanded in the period"),
        "market_supply": deterministic(0.0, description="quantity supplied in the period"),
        "traded_qnt": deterministic(0.0, description="quantity traded in the period"),
        "traded_value": deterministic(0.0, description="value traded in the period"),
        "avg_price": deterministic(0.0, description="average price of the trades in the period"),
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
                                            description="hired labor (total)")
        stats["unemployment_rate"] = deterministic(u_w, description="share of households without a contract")
        stats["avg_wage"] = deterministic(s["wage"], description="average wage of the contracts")
    else:
        stats["dividends"] = deterministic(s["dividends"], description="dividends paid to the households")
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
        s["n_households"], s["n_firms"] = n_households, n_firms
        # SS-given: the target profit rate is the rate of return of the
        # steady state (no desired real growth); g makes the deficit finance
        # the growth of the bonds (unless fixed_g_share)
        s["r_bar_table"] = par["r_bar"]
        variables["r_bar"] = {"var_type": "deterministic", "var_value": round(s["r"], 6)}
        variables["g_share"] = {"var_type": "deterministic", "var_value": round(s["g_share"], 6)}
        par["r_bar"] = s["r"]
        par["g_share"] = s["g_share"]
        # SS-given: the risk aversion of the banks gives the probability of
        # default targets.pr_default to the loans of the steady state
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
    parser.add_argument("--fixed-g-share", action="store_true",
                        help="keep the share of public servants of Table 3 (the budget does "
                             "not follow the growth of the bonds)")
    parser.add_argument("--keep-scenario", action="store_true",
                        help="keep the parameters of scenarios.json (do not use Table 3)")
    args = parser.parse_args()
    targets = CalibrationTargets(wage=args.wage, labor_capacity=args.labor_capacity, cv=args.cv,
                                 fixed_g_share=args.fixed_g_share)
    for name, s in calibrate(targets, use_table3=not args.keep_scenario).items():
        print(f"{name}: " + ", ".join(f"{k}={v:.4g}" for k, v in s.items()
                                      if isinstance(v, (int, float))))
        if s.get("kg"):
            print("  KG firm: " + ", ".join(f"{k}={v:.4g}" for k, v in s["kg"].items()))
    print(f"Updated {SCENARIOS_FILE}")


if __name__ == "__main__":
    main()
