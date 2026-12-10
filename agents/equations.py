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
        self.sigma_fn = getattr(self.active_scenario, "sigma_fn", None) or 0.01

        # propensities to consume out of income and out of wealth (cash)
        self.alpha_1 = getattr(self.active_scenario, "alpha_1", None)
        self.alpha_1 = 0.9 if self.alpha_1 is None else self.alpha_1
        self.alpha_2 = getattr(self.active_scenario, "alpha_2", None)
        self.alpha_2 = 0.025 if self.alpha_2 is None else self.alpha_2

        # share of profits distributed as dividends
        self.rho = getattr(self.active_scenario, "rho", None)
        self.rho = 0.9 if self.rho is None else self.rho

        # liquidity buffer of the firms, in periods of wage bill
        self.firm_cash_periods = getattr(self.active_scenario, "firm_cash_periods", None)
        self.firm_cash_periods = 1.0 if self.firm_cash_periods is None else self.firm_cash_periods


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

    def div_ct(self, pi_ct, cash, cash_buffer):
        """Dividends: share rho of the (positive) profits, plus the cash
        above the liquidity buffer. Without a capital goods sector the
        retained profits and amortization are not invested; paying out the
        excess cash keeps the money in circulation."""

        div = self.rho * max(pi_ct, 0.0)
        excess_cash = cash - div - cash_buffer
        if excess_cash > 0:
            div += excess_cash
        return div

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




    

class KGFirmEquations(Equations):
    """Capital goods firm specific equations

    Args:
        Equations (Object): Equations for capital goods firm
    """

    def __init__(self, active_scenario, agent):
        super().__init__(active_scenario, agent)



    def ndkt(self, y_c):
        """Calculates Labor demand for capital firms

        Args:
            y_c (number): desired output

        Returns:
            ndkt: Labor demand for capital firms
        """

        return y_c/self.mu_n
    
        
    

class HHEquations(Equations):
    """Household  equations

    Args:
        Equations (_type_): _description_
    """


    def __init__(self, active_scenario, agent):
        super().__init__(active_scenario, agent)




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


        

