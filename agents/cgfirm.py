 # -*- coding: utf-8 -*-
""" Consumer Goods Firm Agent from the basic macroeconomic model 


This module implements the Household agent

Example:

The agents are created by the AgentCreator class 
in the AgentCreation muodule
T

      "agents_init": {
        "CGFirm": [
          {
            "var_name": "income",
            "var_type": "stochastic",
            "var_dist": "np.random.lognormal(6.0,1.0)",
            "var_value": 0.0
          }
        ]
        }

Todo:
    * Organize equations cals
"""

from .firm import Firm
from  .bookkeeper import CGFirmBookkeeper
from .equations import CGFirmEquations
from .goods import CapitalGood, ConsumptionGood, Labor
from .bank import choose_banks



class CGFirm(Firm):
    """ Consumers Goods Firm """
    def __init__(self, simulation, scenario, agent_number, agent_def):
        super().__init__(simulation, scenario, agent_number, agent_def)

        self.bookkeeper = CGFirmBookkeeper(self)
        self.eq = CGFirmEquations(self.active_scenario, self)
        self.eq.set_bookkeeper(self.bookkeeper)
        
        self.labor_mkt_name = "Labor_Market"
        self.cg_mkt_name = "CG_Market"
        self.kg_mkt_name = "KG_Market"
        self.first = True

        self.new_run_state()

    def new_run_state(self):
        """Internal state at the start of a run"""
        self.first = True
        self.periods = 0
        # sales in the consumer goods market in the current period
        self.sales_qnt = 0.0
        self.sales_value = 0.0
        # capital goods bought in the KG market in the current period
        self.investment_qnt = 0.0
        self.investment_value = 0.0
        # banks: deposit bank (credit market), interest received on deposits
        self.deposit_bank = None

    def new_run(self):
        """Resets the internal state for a new run"""
        super().new_run()
        self.bookkeeper = CGFirmBookkeeper(self)
        self.eq.set_bookkeeper(self.bookkeeper)
        self.new_run_state()

    def initialize(self):
        """Creates the initial values (once a run). It may be called
        by the labor market before the firm's first step"""
        if self.first:
            self.eq.get_constants(self.active_scenario)
            self.create_initial_values()
            self.first = False
     


    def step(self):
        """ Consumer Goods Firm Step 
        """
   
        self.initialize()
        self.get_a_space(self.labor_mkt_name).initial_allocation()
        self.credit_market_allocation()
        self.open_period()
        if self.periods > 0:
            self.register_sales()
        self.periods += 1
        self.update_capital_stock()

        self.create_expectations()
        self.compute_desired_output()
        self.compute_capacity_utilization()
        self.compute_labor_demand()
        self.demand_labor()
        self.set_output_price()
        self.compute_rate_of_capacity_growth()
        self.compute_demand_of_K_goods()
        self.choose_K_supplier()
        self.compute_credit_demand()
        self.select_lending_bank()
        self.produce()
        self.compute_total_costs()
        self.offer_goods()
        self.compute_total_revenue()
        self.compute_total_profits()
        self.buy_K_goods()
        self.pay_loans()
        self.pay_wages()
        self.pay_taxes()
        self.distribute_dividends()
        self.select_deposit_bank()
        self.update_observed_vars()

    def register_sales(self):
        """Sales (S_ct) are the sales in the consumer goods market
        in the last period"""
        self.S_ct.c_quantity = self.sales_qnt
        if self.sales_qnt > 0:
            self.S_ct.c_price = self.sales_value / self.sales_qnt
        self.sales_qnt = 0.0
        self.sales_value = 0.0
        # investment of the last period (capital goods bought)
        self.i_ct = self.investment_qnt
        self.I_ct = self.investment_value
        self.investment_qnt = 0.0
        self.investment_value = 0.0

    def got_partial_contract(self, a_market, a_contract, buyer):
        """The firm sold a_contract (consumer goods)"""
        if a_market.name == self.cg_mkt_name:
            self.sales_qnt += a_contract.c_quantity
            self.sales_value += a_contract.ammount()

    def update_observed_vars(self):
        """Keeps the observed variables (scenarios.json) in step
        with the objects used by the firm"""
        self.desired_output = self.yd_ct.c_quantity
        self.kc_t = self.K_ct.c_quantity
        self.pk_ct = self.K_ct.c_price
        self.workforce()
        average_wage = self.bookkeeper.average_wage()
        if average_wage is not None:
            self.W_ct = average_wage
        self.Sq_ct = self.S_ct.c_quantity
        self.p_ct = self.y_ct.c_price
        self.invq_ct = self.inv_ct.c_quantity
        self.cash = self.bookkeeper.balance_sheet.assets["cash"].c_quantity
        self.L_ct = self.bookkeeper.outstanding_loans()
        self.age_kt = self.average_capital_age()
        # deposits at the end of the period (2.28), without the investment
        # paid in the capital goods market after the step
        self.D_end = self.cash - self.Id_ct_e
        # the capital is one period older at the end of the period
        self.bookkeeper.age_capital()

    #################################
    ### Capital stock and investment (2.13)
    #################################

    def update_capital_stock(self):
        """The capital used for kappa periods is scrapped; K_ct is the
        total of the vintages (quantity and average price)"""
        self.bookkeeper.remove_expired_capital(self.eq.kappa)
        quantity = self.bookkeeper.capital_quantity()
        self.K_ct.c_quantity = quantity
        if quantity > 0:
            self.K_ct.c_price = self.bookkeeper.capital_value() / quantity

    def average_capital_age(self):
        quantity = self.bookkeeper.capital_quantity()
        if quantity <= 0:
            return 0.0
        return sum(k.c_quantity * k.c_age for k in self.bookkeeper.vintages()) / quantity

    def expected_capital_price(self):
        """Price of capital goods expected: the average price of the capital
        goods market in the last period"""
        space = self.spaces.get(self.kg_mkt_name)
        price = getattr(space, "expected_price", None) if space is not None else None
        return price if price else self.K_ct.c_price

    def compute_demand_of_K_goods(self):
        """Real (2.26) and nominal (2.27) demand of capital goods: the
        capital that ends its life plus the desired growth (g^D * K)"""
        k_expiring = self.bookkeeper.expiring_capital(self.eq.kappa)
        self.id_ct = self.eq.i_ct(self.g_ct, self.K_ct.c_quantity, k_expiring)
        self.Id_ct_e = self.eq.I_ct(self.id_ct, self.expected_capital_price())

    def choose_K_supplier(self):
        """The demand is placed in the capital goods market; the supplier
        is chosen by the market matching (step 5)"""
        space = self.spaces.get(self.kg_mkt_name)
        if space is None:
            return
        self.K_demand.c_quantity = self.id_ct
        self.K_demand.c_price = self.expected_capital_price()
        if self.id_ct > 0:
            space.set_demand(self, self.K_demand)

    def buy_K_goods(self):
        """The capital goods are bought (and paid) in the matching of the
        capital goods market (step 10); they are used from the next period"""

    def got_capital(self, capital_goods):
        """Capital bought in the capital goods market (new vintages)"""
        for k_good in capital_goods:
            self.investment_qnt += k_good.c_quantity
            self.investment_value += k_good.ammount()

    def compute_credit_demand(self):
        """Credit demand (2.28): investment + expected dividends +
        precautionary deposits (sigma * W^e * N^D) - expected operating cash
        flow - deposits of the last period.

        Expected dividends and OCF are those of the last period. The
        deposits D_{t-1} are the cash at the end of the last step of the firm,
        without the investment still to be paid in the capital goods market:
        the sales of the last period, received after that step, are in the
        expected OCF (they are the revenues of the period)."""
        div_e = self.div_ct
        self.LD_ct = self.eq.LD_ct(self.Id_ct_e, div_e, self.W_ct, self.Ndc_t,
                                   self.OCF_ct, self.D_end)

    def select_lending_bank(self):
        """The firm asks for credit to a sample of banks, the lowest
        interest rate first (steps 6 and 7)"""
        self.new_loans = 0.0
        if self.LD_ct <= 0:
            return
        space = self.spaces.get("Credit_Market")
        if space is None or not space.banks:
            return
        remaining = self.LD_ct
        for bank in choose_banks(space.banks, self.eq.credit_sample):
            granted = bank.request_loan(self, remaining)
            remaining -= granted
            if remaining <= 1e-9:
                break

    def got_loan(self, loan):
        """A bank granted a loan: the firm receives the money"""
        self.bookkeeper.add_loan(loan)
        self.bookkeeper.receive(loan.principal)
        self.new_loans += loan.principal

    def pay_loans(self):
        """Interest and principal repayments (step 12)"""
        self.principal_paid = self.bookkeeper.principal_due()
        self.bookkeeper.pay_loans()

    def net_new_credit(self):
        """New loans of the period above the principal repayments: they
        finance the firm and are not distributed as dividends"""
        return max(0.0, self.new_loans - getattr(self, "principal_paid", 0.0))

    def pay_taxes(self):
        """Taxes on profits (2.20), paid to the government (step 14)"""
        self.T_ct = self.pay_tax(self.eq.T_ct(self.pi_ct))

    def distribute_dividends(self):
        """The firm distributes dividends (2.21) to the households, through
        the consumer goods market: a share (rho) of its profits after taxes,
        limited to the cash available. The new loans above the principal
        repayments are not distributed."""
        cash = self.bookkeeper.balance_sheet.assets["cash"].c_quantity - self.net_new_credit()
        self.div_ct = self.eq.div_ct(self.pi_ct, cash)
        if self.div_ct > 0:
            self.bookkeeper.balance_sheet.pay(None, self.div_ct)
            self.get_a_space(self.cg_mkt_name).collect_dividends(self.div_ct)
            self.account_dividends(self.div_ct)


    def create_expectations(self):
        """Agent Creates Expectations
        """
        # Expected sales adapt to the sales of the last period:
        # Se_t = Se_{t-1} + lambda * (S_{t-1} - Se_{t-1})
        self.Se_ct_1 = self.Se_ct
        self.Se_ct = self.eq.zet(self.S_ct.c_quantity,
                                 self.Se_ct_1)

    def compute_desired_output(self):
        """ Firms compute desired input levels 
        """
        self.yd_ct.c_quantity = self.eq.ydt(self.Se_ct, 
                                           self.inv_ct_1.c_quantity
                                           )
        
        self.yd_ct_q = self.yd_ct.c_quantity



    def compute_capacity_utilization(self):
        """CG Firm computes capacity utilization
        """

        self.ud_ct = self.eq.udct(self.yd_ct.c_quantity,
                                self.K_ct.c_quantity
                               )
    
 


    def compute_labor_demand(self):
        """Consumer good firm computes labor demand
        """

        self.lay_off_from_turnover()

        self.Ndc_t_1 = self.Ndc_t
        self.Ndc_t = self.eq.ndct(self.K_ct.c_quantity, self.ud_ct)

        # labor missing (or in excess) in relation to the labor contracted
        self.delta_N_ct = self.Ndc_t - self.bookkeeper.employed_labor()

        if self.delta_N_ct > 0:
            self.labor_demand.c_quantity = self.delta_N_ct
        else:
            self.labor_demand.c_quantity = 0.0
            if self.delta_N_ct < 0:
                self.bookkeeper.lay_off_labor(-self.delta_N_ct)

    def lay_off(self, delta_N_ct):
        """ Lay of the employees"""
        self.bookkeeper.lay_off(delta_N_ct) 

    def lay_off_from_turnover(self):
        """ Lay of the employees"""
        self.bookkeeper.lay_off_from_turnover(self.eq.upsilon)    

        

    def demand_labor(self):
        """
        Sets the labor demand for the firm in the labor market.

        This method sets the labor demand for the firm in the 
        specified labor market.
        
        It calls the `set_demand` method of the labor market 
        object to update the demand.

        Parameters:
        - self: The current instance of the CGFirm class.

        Returns:
        - None
        """


        self.get_a_space(self.labor_mkt_name).set_demand(self, self.labor_demand)


    def set_output_price(self):
        """ Firm sets output price for product """

        ## Compute Markup

        self.mu_ct_1 = self.mu_ct

        self.mu_ct = self.eq.muxt(self.mu_ct_1, 
                                  self.inv_ct_1.c_quantity, 
                                  self.S_ct.c_quantity
                                  )


        ## Compute price: mark-up over the expected unit labor cost
        ## (without desired output the price and unit cost are kept)
        if self.yd_ct.c_quantity > 0:
            self.uc_ct = self.eq.uvc(self.W_ct,
                                     self.Ndc_t,
                                     self.yd_ct.c_quantity)
            self.y_ct.c_price = self.eq.pt(self.mu_ct,
                                           self.W_ct,
                                           self.Ndc_t,
                                           self.yd_ct.c_quantity)
        
    def compute_total_costs(self): # aqui
        """CG Firms compute the total costs:
            The costs include:
                - Labor Costs
                - Cost on Loans
                - Capital Costs
        """
        self.C_ct = self.eq.C_ct()



    def compute_rate_of_capacity_growth(self):
        """CG Firms compute their rate of capacity growth 
        """

        # profit rate of the last period
        self.g_ct = self.eq.g_ct(self.r_ct, self.ud_ct)




    def create_initial_production(self, quantity, price):
        """Firm creates intitial production of goods

        Args:
            quantity (number): Initial quantity
            price (number): Initial price

        Returns:
            ConsumptionGood: A consumer Good Stock
        """

        self.y_ct =  ConsumptionGood(c_quantity=quantity,
                            c_price=price,
                            c_owner=self,
                            c_producer=self)
        return self.y_ct
    

    def produce(self):
        """CG firm produce consumption goods"""
        # NOTE: This method is just to test the market. Needs developing
    
        # the price of the production is the one set in set_output_price
        self.y_ct.c_quantity=self.yd_ct.c_quantity
        self.update_inventory(self.y_ct)
        

    def offer_goods(self):
        """
        Sets the offer of goods for the CG Market.

        This method sets the offer of goods for the CG Market
        by calling the `set_offer` method of the `CG_Market` object.

        Parameters:
        - None

        Returns:
        - None
        """
        self.has_offer = True
        space = self.get_a_space(self.cg_mkt_name)
        self.bookkeeper.set_offer(space, self.inv_ct)


    def update_inventory(self, y):
        """
        The Firm updates its inventory

        Args:
            y (a_good): y is the firm production
        """
        ## NOTE: See if updating inventory is a bookkeeper task

        self.inv_ct_1.c_quantity = self.inv_ct.c_quantity

        # the inventory is offered at the current price
        self.inv_ct.c_price = y.c_price
        self.inv_ct.c_quantity = self.inv_ct.c_quantity + y.c_quantity

    
    def pay_wages(self):

        self.bookkeeper.pay_wages()

    def workforce(self):
        """Return the size of the workforce for the firm"""

        self.N_ct = self.bookkeeper.workforce_size()

    def compute_total_revenue(self):
        """Revenue: sales of the last period + interest on deposits (no banks
        yet: 0) + change in inventories valued at unit cost"""

        sales_value = self.S_ct.c_quantity * self.S_ct.c_price
        self.delta_inventory = self.uc_ct * (self.inv_ct.c_quantity - self.inv_q_last)
        self.inv_q_last = self.inv_ct.c_quantity
        # interest on deposits received in the last period (2.17)
        if self.my_step > 0:
            self.Id_ct = self.flow("interest", self.my_step - 1)
        self.R_ct = self.eq.R_ct(sales_value, self.Id_ct, self.delta_inventory)

    def compute_total_profits(self):
        """Profits, operating cash flow (2.23) and rate of return of the
        capital (2.24)"""

        self.pi_ct = self.eq.pi_ct(self.R_ct, self.C_ct)
        self.OCF_ct = self.eq.OCF_ct(self.pi_ct, self.eq.Ck_ct(),
                                     self.delta_inventory,
                                     self.bookkeeper.principal_due())
        self.r_ct = self.eq.r_ct(self.OCF_ct,
                                 self.bookkeeper.capital_book_value(self.eq.kappa))
        # national accounts: change in inventories and amortization
        self.account_internal_flow("inventories", self.delta_inventory)
        self.account_internal_flow("amortization", -self.eq.Ck_ct())



    
    def create_initial_values(self):
        """
        Creates the initial values for various attributes of the CGFirm class.

        This method initializes the following attributes:
        - inv_ct: Inventory quantity and price
        - yd_ct: Desired production quantity and price
        - y_ct: Actual production quantity and price
        - Se_ct: Expected sales quantity and price
        - K: Capital stock quantity and price
        - S_ct: Sales quantity and price
        - W_ct: Initial salaries
        - labor_demand: Initial labor demand

        Returns:
        None

        TODO: This will be changed to calibration in initialization.
        """
        # Calibration: the initial values come from scenarios.json
        # (agents_init: Se_ct, kc_t, pk_ct, W_ct, mu_ct, cash), generated
        # by calibration/calibration.py for a stationary state. The other initial values
        # follow from them: utilization, labor demand, unit cost and price;
        # inventories are the desired share (nu) of expected sales;
        # production and sales equal expected sales.

        # Expected Sales
        self.Se_ct_1 = self.Se_ct

        # Capital: kappa vintages of equal size, with ages 0 ... kappa-1
        # (the age distribution of the steady state); the vintage of age a
        # was bought a + 1 periods ago, at the price pk_ct / (1 + g_ss)^(a+1)
        # (pk_ct: price of the capital goods in the current period); K_ct is
        # the total
        kappa = int(self.eq.kappa)
        growth = 1 + self.eq.g_ss
        for age in range(kappa):
            vintage = self.create_initial_K_stock(self.kc_t / kappa,
                                                  self.pk_ct * growth ** -(age + 1))
            vintage.c_id = self.bookkeeper.balance_sheet.last_id() + 1
            vintage.c_age = age
            self.bookkeeper.balance_sheet.add_equipment(vintage)
        self.K_ct = self.create_initial_K_stock(self.kc_t, self.pk_ct)
        # demand of capital goods (KG market)
        self.K_demand = self.create_initial_K_stock(0.0, self.pk_ct)
        self.id_ct = 0.0
        self.Id_ct_e = 0.0

        # Cash
        self.bookkeeper.balance_sheet.assets["cash"].c_quantity = self.cash

        # Capacity utilization and labor demand
        self.ud_ct = self.eq.udct(self.Se_ct, self.K_ct.c_quantity)
        self.Ndc_t = self.eq.ndct(self.K_ct.c_quantity, self.ud_ct)
        self.Ndc_t_1 = self.Ndc_t

        # Unit labor cost and price
        self.uc_ct = self.eq.uvc(self.W_ct, self.Ndc_t, self.Se_ct)
        initial_price = self.eq.pt(self.mu_ct, self.W_ct, self.Ndc_t, self.Se_ct)

        # Inventory (inv_ct) and inventory t-1 (inv_ct_1)
        initial_inventory_qnt = self.eq.nu * self.Se_ct
        self.inv_ct = self.create_initial_inventory(initial_inventory_qnt,
                                                    initial_price)
        self.inv_ct_1 = self.create_initial_inventory(initial_inventory_qnt,
                                                      initial_price)
        # inventory after the production of the last period
        self.inv_q_last = (1 + self.eq.nu) * self.Se_ct

        # Desired output (yd_ct) and production (output) (y_ct)
        self.yd_ct = self.create_initial_production(self.Se_ct,
                                                    initial_price)
        self.y_ct = self.create_initial_production(self.Se_ct,
                                                   initial_price)

        # Sales of the last period, at the price of the last period
        self.S_ct = self.create_initial_sales(self.Se_ct,
                                              initial_price / growth)

        # Profit rate (the normal profit rate at the start)
        self.r_ct = self.eq.r_bar
        # credit: the initial loans (L_ct) are given by the credit market;
        # deposits at the end of the last period: the cash without the sales
        # of the last period
        self.LD_ct = 0.0
        self.new_loans = 0.0
        self.D_end = self.cash - self.S_ct.c_quantity * self.S_ct.c_price

        # the labor demand is not an asset: the labor contracted is
        # registered in the workforce
        self.labor_demand = self.create_initial_labor_demand(self.Ndc_t, 
                                                             self.W_ct)
   
    def create_initial_inventory(self, quantity, price):
        """Firm creates intitial production of goods

        Args:
            quantity (number): Initial quantity
            price (number): Initial price

        Returns:
            ConsumptionGood: A consumer Good Stock
        """

        return ConsumptionGood(c_quantity=quantity,
                            c_price=price,
                            c_owner=self,
                            c_producer=self)
    

    def create_initial_K_stock(self, quantity, price):
            """Firm creates intitial Capital Stock

            Args:
                quantity (number): Initial quantity
                price (number): Initial price

            Returns:
                CapitalGood: A Capital Goods Stock
            """

            return CapitalGood(c_quantity=quantity,
                                c_price=price,
                                c_owner=self,
                                c_producer=None)
    

    def create_initial_sales(self, quantity, price):
        """Firm creates intitial sales of goods

        Args:
            quantity (number): Initial quantity
            price (number): Initial price

        Returns:
            ConsumptionGood: A consumption Good (sold)
        """

        return ConsumptionGood(c_quantity=quantity,
                            c_price=price,
                            c_owner=self,
                            c_producer=self)
    

    def create_initial_labor_demand(self, Ndc_t, W_ct):

        return Labor(c_quantity = Ndc_t,
                     c_price=W_ct,
                     c_owner=self,
                     c_producer=self)


       
