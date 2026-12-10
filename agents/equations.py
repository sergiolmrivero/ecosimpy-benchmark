"""Economic Agent Basic Equations

This module implements the economic agent basic equations. 
Each equation is maitained as an independent method inside 
the equations class.
Subclasses will implement specific equations 
for different agents.

Example:

from equations import Equations


Todo:
    * Organize equations calssf

"""

import numpy as np


# Parameters of taxes, government, banks and central bank: values of
# Caiani et al. (2016), Appendix B, Table 3 (used when the parameter is not
# in scenarios.json). Rates are per period.
PUBLIC_AND_BANK_DEFAULTS = {
    "tau_h": 0.18,        # tax rate on household income (5.4)
    "tau_c": 0.18,        # tax rate on the profits of CG firms (2.20)
    "tau_k": 0.18,        # tax rate on the profits of KG firms (3.18)
    "tau_b": 0.18,        # tax rate on the profits of banks (6.2)
    "omega": 0.4,         # dole, as a share of the average wage (6.7)
    "g_share": 0.17,      # share of the labor force hired by the government (6.4): 1360 / 8000
    "i_b": 0.0025,        # interest rate on government bonds (6.8)
    "i_a": 0.005,         # interest rate on cash advances (7.1)
    "i_l": 0.0075,        # initial interest rate on loans (4.2)
    "i_d": 0.0025,        # initial interest rate on deposits (4.6)
    "cr_target": 0.17996,      # target capital ratio of banks, CR^T >= 0.06 (4.1)
    "lr_target": 0.258026342,  # target liquidity ratio of banks, reserves / deposits (4.6)
    "zeta_c": 3.92245,    # risk aversion of banks towards CG firms (4.5)
    "zeta_k": 21.51335,   # risk aversion of banks towards KG firms (4.5)
    "delta": 0.5,         # share of a loan recovered in case of default (1 - haircut)
    "rho_b": 0.6,         # share of bank profits after taxes paid as dividends
    "eps_d": 4.62098,     # intensity of choice in the deposit and credit markets
    "credit_sample": 3,   # banks contacted by a firm asking for credit (chi_l)
}



class Equations():
    """ The equations class for the benchmark model implementation"""
    def __init__(self, active_scenario, agent):
        self.active_scenario = active_scenario
        self.ag = agent


    def get_constants(self, active_scenario):
        """Get the constants of the model
        """
        self.active_scenario = active_scenario

        # lambda - prevision error ajustment
        self.expect_lambda = self.active_scenario.get_scenario_variable("expect_lambda")

        # nu - share of expected sales held in inventories
        self.nu = self.active_scenario.get_scenario_variable("nu") 

        # l_k - capital/labor ratio
        self.l_k = self.active_scenario.get_scenario_variable("l_k")

        # capital productivity
        self.mu_k = self.active_scenario.get_scenario_variable("mu_k")

        # labor productivity
        self.mu_n = self.active_scenario.get_scenario_variable("mu_n")

        # employees turnover
        self.upsilon = self.active_scenario.get_scenario_variable("upsilon")

        # unemployment threshold
        self.u_w = self.active_scenario.get_scenario_variable("u_w")    

        # coefficitent of the profit rate 
        self.gamma_1 = self.active_scenario.get_scenario_variable("gamma_1")

        # coefficitent of the profit rate 
        self.gamma_2 = self.active_scenario.get_scenario_variable("gamma_2")

        # normal profit rate
        self.r_bar = self.active_scenario.get_scenario_variable("r_bar")

        # normal capacity utilization
        self.u_bar = self.active_scenario.get_scenario_variable("u_bar")

        # duration of the loans
        self.eta = self.active_scenario.get_scenario_variable("eta")

        # duration of the capital
        self.kappa = self.active_scenario.get_scenario_variable("kappa")

        # standard deviation of the adjustment shocks (mark-up, reservation wage)
        self.sigma_fn = getattr(self.active_scenario, "sigma_fn", None) or 0.0094

        # propensities to consume out of income and out of wealth (cash)
        self.alpha_1 = getattr(self.active_scenario, "alpha_1", None)
        self.alpha_1 = 0.38581 if self.alpha_1 is None else self.alpha_1
        self.alpha_2 = getattr(self.active_scenario, "alpha_2", None)
        self.alpha_2 = 0.25 if self.alpha_2 is None else self.alpha_2

        # share of profits distributed as dividends
        self.rho = getattr(self.active_scenario, "rho", None)
        self.rho = 0.9 if self.rho is None else self.rho

        # liquidity buffer of the firms, in periods of wage bill
        self.firm_cash_periods = getattr(self.active_scenario, "firm_cash_periods", None)
        self.firm_cash_periods = 1.0 if self.firm_cash_periods is None else self.firm_cash_periods

        # Taxes, government, banks and central bank (nd-09, sections 2.11, 4, 5, 6, 7).
        # The defaults are used when the parameter is not in scenarios.json.
        for name, default in PUBLIC_AND_BANK_DEFAULTS.items():
            setattr(self, name, self.param(name, default))
        # mandatory lower bound of the capital ratio target (nd-09, note 3)
        self.cr_target = max(self.cr_target, 0.06)

    def param(self, name, default):
        """Value of a scenario variable, or the default when it is absent"""
        value = getattr(self.active_scenario, name, None)
        return default if value is None else value


    def fn(self):
        """Adjustment shock: folded normal, FN = |N(0, sigma_fn)|"""

        return abs(np.random.normal(0.0, self.sigma_fn))


    def set_bookkeeper(self, bookkeeper):
        """Set the bookkeeper for equations"""

        self.bookkeeper = bookkeeper



    def zet(self, zt, zet_1):
        """Compute expectations in t

        Args:
            zt (number): Value in t (production, income, revenue)
            zet_1 (number): Value in t - 1 (production, income, revenue)

        Returns:
            number: expectations in T
        """

        return zet_1 + self.expect_lambda*(zt - zet_1) 


    def ydt(self, se_ct, inv_t_1):
        """Compute production in T

        Args:
            s_et (number): Expected sales in t
            inv_t_1 (number): Inventory in t - 1

        Returns:
            number: Production in t
        """
        if inv_t_1 > se_ct:
            self.yd_t = 0
        else:
            self.yd_t =  se_ct * (1 + self.nu) - inv_t_1
    
        return self.yd_t
    
 



    def uvc(self, We_xt, Nd_xt, yd_xt):

        return (We_xt * Nd_xt)/yd_xt
    

    def pt(self, mu_xt, We_xt, Nd_xt, yd_xt):
        """Calculates production prices

        Args:
            mu_xt (number): markup for firms in t
            We_xt (number): unity price of labor in t
            Nd_xt (number): quantity of labor in t
            yd_xt (number): production in t

        Returns:
            number: unitary price of good in t
        """
        if yd_xt == 0:
            self.p_t = 1
        else:
            self.p_t =  (1 + mu_xt)*(We_xt * Nd_xt)/yd_xt
        return self.p_t

    

    def muxt(self, mu_xt, inv_t_1, s_et):
        """Updates mark-up

        Args:
            mu_xt (number): Mark-up
            inv_t_1 (number): Inventories in t
            s_et (number): Sales in t
            self.nu (number): desired inventory proportion

        Returns:
            number: new mark-up
        """

        # mu_t = mu_{t-1} * (1 +/- FN): the mark-up rises when inventories
        # are below the desired share of sales and falls otherwise
        # (without sales the inventories are too high)
        FN_mu = self.fn()
        if s_et > 0 and inv_t_1/s_et <= self.nu:
            return mu_xt * (1 + FN_mu)
        return mu_xt * (1 - FN_mu)
        
    def sales(self, s_ct):
        """Calculate sales value

        Args:
            s_ct (consumerGood): _description_

        Returns:
            number: Total value of sales
        """

        return s_ct.c_quantity * s_ct.c_price
    

    def interest(self, i_d):

        return i_d.c_quantity * i_d.c_price
    

    def inventory(self, inv):

        return inv.c_quantity * inv.c_price
    

    def revenue(self, s_ct, i_d, inv):
        
        sales = self.sales(s_ct)
        interest = self.interest
        inv_costs = self.inventory()

        return sales + interest + inv_costs


    
 

class CGFirmEquations(Equations):
    """Consumer Goods Firm specific equations

    Args:
        Equations (Object): Specific equations for consumer goods firm
    """


    def __init__(self, active_scenario, agent):
        super().__init__(active_scenario, agent)




    def udct(self, yd_ct, kc_t):
        """Calculates rate of utilization of capital stock

        Args:
            yd_t (number): production in t
            kc_t (number): capital stock in t

        Returns:
            float: rate of utilization (0 < udt <= 1)
        """

        return min(1, yd_ct/(kc_t*self.mu_k))
    

    def ndct(self, k_ct, ud_ct):
        """Calculates the labor demmand for CG firms

        Args:
            y_c (number): Expected production of consumer goods
            mu_k (number): Capital Productivity at some technology
            l_k (number): Fixed capital/labor ratio

        Returns:
            N_ct: Number of workers needed
        """
        if k_ct == 0:
            ndct = 0
        else:    
            ndct = ud_ct*(k_ct/self.l_k)
        return ndct
    
    def C_ct(self):  # aqui 
        """Compute total Costs (CGFirms)"""

        return  self.W_ct() + self.Lp_ct() + self.Ck_ct()

    def W_ct(self):
        """Compute Labor Costs"""
        
        W_ct = self.bookkeeper.labor_costs()

        return W_ct

    def Lp_ct(self):
        """Compute Loans costs"""
        
        return self.bookkeeper.loan_costs(self.eta)

    def Ck_ct(self):
        """Compute Capital Costs"""
        
        return self.bookkeeper.capital_costs(self.kappa)

    def R_ct(self, sales_value, interest_on_deposits, delta_inventory_value):
        """Total Revenue: sales + interest on deposits
        + change in the value of inventories (valued at unit cost)"""

        return sales_value + interest_on_deposits + delta_inventory_value

    def g_ct(self, r_ct, ud_ct):
        """Calculates the desired productive capacity growth

        Args:
            r_ct (number): profit rate (of the last period)
            ud_ct (number): rate of capacity utilization
        """

        return self.gamma_1*((r_ct - self.r_bar)/self.r_bar) + self.gamma_2*((ud_ct - self.u_bar)/self.u_bar)

    def r_ct(self, OCF_ct, capital_book_value):
        """Rate of return of capital (2.24): OCF over the value of the
        capital stock of t-1, net of its age (sum of k p_k (1 - age/kappa))"""

        return OCF_ct / capital_book_value if capital_book_value > 0 else 0.0

    def i_ct(self, g_ct, k_ct, k_expiring):
        """Real demand of capital goods (2.26): the capital that reaches the
        end of its life (kappa) plus the desired growth of capacity
        (g * K); never negative"""

        return max(0.0, g_ct * k_ct + k_expiring)

    def I_ct(self, i_ct, pk_e):
        """Nominal investment demand (2.27): i^D * expected price of capital"""

        return i_ct * pk_e

    def T_ct(self, pi_ct):
        """Taxes on profits (2.20): T = max(tau_c * pi, 0)"""

        return max(self.tau_c * pi_ct, 0.0)

    def div_ct(self, pi_ct, cash, cash_buffer):
        """Dividends (2.21): max(0, rho * pi * (1 - tau_c)), plus the cash
        above the liquidity buffer (cash is the cash after taxes). Without
        a capital goods sector the retained profits and amortization are
        not invested; paying out the excess cash keeps the money in
        circulation. The dividends are limited to the cash above the
        buffer."""

        div = max(0.0, self.rho * pi_ct * (1 - self.tau_c))
        excess_cash = cash - div - cash_buffer
        if excess_cash > 0:
            div += excess_cash
        # the dividends do not take the cash below the buffer: the profits
        # include the change in inventories (valued at unit cost), that is
        # not cash
        return min(div, max(cash - cash_buffer, 0.0))

    def OCF_ct(self, pi_ct, Ck_ct, delta_inventory_value, Lp_ct):
        """Operating cash flow (2.23):
        OCF = pi * (1 - tau_c) + Ck - Inv - principal repayments"""

        return pi_ct * (1 - self.tau_c) + Ck_ct - delta_inventory_value - Lp_ct

    def LD_ct(self, I_d, div_e, W_e, N_d, OCF_e, deposits):
        """Credit demand (2.28): L^D = I^D + Div^e + sigma * W^e * N^D - OCF^e.

        The deposits of the firm (D_{t-1}) are subtracted: the firm asks
        for a loan only when its internal funds do not cover the
        precautionary reserve (nd-09, 2.14)."""

        demand = I_d + div_e + self.firm_cash_periods * W_e * N_d - OCF_e - deposits
        return max(demand, 0.0)

    def pi_ct(self, R_ct, C_ct):
        """
        Calculate the profit (pi) given revenue and cost.

        Args:
            R_ct (float): The revenue.
            C_ct (float): The cost.

        Returns:
            float: The profit, calculated as revenue minus cost.
        """

        return R_ct - C_ct




    

class KGFirmEquations(CGFirmEquations):
    """Capital goods firm equations (nd-09, section 3).

    KG firms produce with labor only: costs (3.10) are wages and interest on
    loans (no capital costs), the operating cash flow (3.21) has no
    amortization and the credit demand (3.22) has no investment. Expected
    sales, desired output, mark-up, price and revenues (3.1-3.2, 3.6-3.9,
    3.13-3.17) are the same equations of the CG firms."""

    def __init__(self, active_scenario, agent):
        super().__init__(active_scenario, agent)

    def ndkt(self, y_k):
        """Labor demand (3.3): N^D = y^D / mu_N"""

        return y_k / self.mu_n

    def T_ct(self, pi_kt):
        """Taxes on profits (3.18): max(tau_k * pi, 0)"""

        return max(self.tau_k * pi_kt, 0.0)

    def div_ct(self, pi_kt, cash, cash_buffer):
        """Dividends (3.19): max(0, rho * pi * (1 - tau_k)), plus the cash
        above the liquidity buffer, limited to the cash above the buffer"""

        div = max(0.0, self.rho * pi_kt * (1 - self.tau_k))
        excess_cash = cash - div - cash_buffer
        if excess_cash > 0:
            div += excess_cash
        # the dividends do not take the cash below the buffer: the profits
        # include the change in inventories (valued at unit cost), that is
        # not cash
        return min(div, max(cash - cash_buffer, 0.0))

    def OCF_ct(self, pi_kt, Ck_kt, delta_inventory_value, Lp_kt):
        """Operating cash flow (3.21): pi * (1 - tau_k) - Inv - Lp"""

        return pi_kt * (1 - self.tau_k) - delta_inventory_value - Lp_kt


class HHEquations(Equations):
    """Household  equations

    Args:
        Equations (_type_): _description_
    """


    def __init__(self, active_scenario, agent):
        super().__init__(active_scenario, agent)




    def yd_ht(self, y_ht, dole):
        """Disposable income (5.4): (1 - tau_h) * y + dole"""

        return (1 - self.tau_h) * y_ht + dole

    def T_ht(self, y_ht):
        """Taxes on the gross income: tau_h * y"""

        return max(self.tau_h * y_ht, 0.0)

    def demand(self, income, cash, pe_ht):
        """Consumption demand (quantity): alpha_1 * income + alpha_2 * wealth,
        at the expected price"""

        if pe_ht <= 0:
            return 0.0
        return (self.alpha_1 * income + self.alpha_2 * max(cash, 0.0)) / pe_ht

    def wd_ht(self, wd_ht_1, u_ht_n, u_t=None):
        """Reservation wage (Caiani et al., 2016):
        - unemployed for more than one period: falls by FN;
        - employed, when the unemployment rate of the last period (u_t)
          is not above the threshold u_w: rises by FN;
        - otherwise it is kept.
        """

        FN_w = self.fn()

        if u_ht_n > 1:
            self.wdht = wd_ht_1*(1 - FN_w)
        elif u_ht_n == 0 and u_t is not None and u_t <= self.u_w:
            self.wdht = wd_ht_1*(1 + FN_w)
        else:
            self.wdht = wd_ht_1

        if self.wdht <= 0:
            self.wdht = 0.0001    

        return self.wdht



class BankEquations(Equations):
    """Bank equations (nd-09, section 4)"""

    def __init__(self, active_scenario, agent):
        super().__init__(active_scenario, agent)

    def CR_bt(self, NW_bt, L_tot):
        """Capital ratio (4.1): NW / L (infinite without loans)"""

        return NW_bt / L_tot if L_tot > 0 else float("inf")

    def LR_bt(self, R_bt, D_bt):
        """Liquidity ratio: reserves / deposits (infinite without deposits)"""

        return R_bt / D_bt if D_bt > 0 else float("inf")

    def il_bt(self, il_avg, CR_bt):
        """Interest rate on loans (4.2-4.3): the market average of the last
        period rises by FN when the capital ratio is below the target and
        falls otherwise"""

        if CR_bt < self.cr_target:
            return il_avg * (1 + self.fn())
        return il_avg * (1 - self.fn())

    def id_bt(self, id_bt_1, LR_bt):
        """Interest rate on deposits (4.6): rises by FN when the liquidity
        ratio is below the target and falls otherwise"""

        if LR_bt < self.lr_target:
            return id_bt_1 * (1 + self.fn())
        return id_bt_1 * (1 - self.fn())

    def ds(self, il_bt, L_d):
        """Debt service of a loan (4.4): (i_l + 1/eta) * L^d"""

        return (il_bt + 1 / self.eta) * L_d

    def pr_default(self, OCF, ds, zeta):
        """Probability of default (4.5): 1 / (1 + exp((OCF - zeta*ds) / ds)),
        zeta is the risk aversion towards the type of firm (zeta_c, zeta_k)"""

        if ds <= 0:
            return 0.0
        x = (OCF - zeta * ds) / ds
        x = min(max(x, -50.0), 50.0)
        return 1.0 / (1.0 + np.exp(x))

    def expected_return(self, il_bt, L_d, pr):
        """Expected return of a loan: the interest over the life of the loan
        (constant principal repayments) when it is repaid, and the loss of
        the share not recovered (1 - delta) in case of default, weighted by
        their probabilities"""

        interest = il_bt * L_d * (self.eta + 1) / 2
        return (1 - pr) * interest - pr * (1 - self.delta) * L_d

    def T_bt(self, pi_bt):
        """Taxes on bank profits: max(tau_b * pi, 0)"""

        return max(self.tau_b * pi_bt, 0.0)

    def div_bt(self, pi_bt):
        """Bank dividends: max(0, rho_b * pi * (1 - tau_b))"""

        return max(0.0, self.rho_b * pi_bt * (1 - self.tau_b))

    def bond_demand(self, R_bt, D_bt):
        """Bonds bought by a bank: the reserves above the target liquidity
        ratio (lr_target * deposits)"""

        return max(0.0, R_bt - self.lr_target * D_bt)


class GovernmentEquations(Equations):
    """Government and central bank equations (nd-09, sections 6 and 7)"""

    def __init__(self, active_scenario, agent):
        super().__init__(active_scenario, agent)

    def N_gt(self, N_t):
        """Government workforce (6.4): g * N"""

        return self.g_share * N_t

    def layoff(self, N_gt):
        """Government lay-offs (6.5): upsilon * N_g"""

        return self.upsilon * N_gt

    def dole(self, avg_wage):
        """Unemployment benefit of one unemployed worker: omega * average wage"""

        return self.omega * avg_wage

    def yg_t(self, T_t, pi_CB):
        """Government income (6.3): taxes + central bank profits"""

        return T_t + pi_CB

    def G_t(self, W_gt, UD_t, B_t_1):
        """Government expenditure (6.9): W_g + UD + i_b * B_{t-1}"""

        return W_gt + UD_t + self.i_b * B_t_1

    def Gb_t(self, yg_t, G_t):
        """Government budget balance (6.10)"""

        return yg_t - G_t

    def pi_CB(self, B_CB_1, CA_1):
        """Central bank profits (7.1): i_b * B_CB + i_a * CA"""

        return self.i_b * B_CB_1 + self.i_a * CA_1

