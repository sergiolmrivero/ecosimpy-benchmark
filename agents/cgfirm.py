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
import random as rnd



class CGFirm(Firm):
    """ Consumers Goods Firm """
    def __init__(self, simulation, scenario, agent_number, agent_def):
        super().__init__(simulation, scenario, agent_number, agent_def)

        self.bookkeeper = CGFirmBookkeeper(self)
        self.eq = CGFirmEquations(self.active_scenario, self)
        self.eq.set_bookkeeper(self.bookkeeper)
        
        self.labor_mkt_name = "Labor_Market"
        self.cg_mkt_name = "CG_Market"
        self.first = True

        self.new_run_state()

    def new_run_state(self):
        """Internal state at the start of a run"""
        self.first = True
        self.periods = 0
        # sales in the consumer goods market in the current period
        self.sales_qnt = 0.0
        self.sales_value = 0.0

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
        if self.periods > 0:
            self.register_sales()
        self.periods += 1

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

        self.distribute_dividends()
        self.select_deposit_bank()
        self.pay_taxes()
        self.update_observed_vars()

    def register_sales(self):
        """Sales (S_ct) are the sales in the consumer goods market
        in the last period"""
        self.S_ct.c_quantity = self.sales_qnt
        if self.sales_qnt > 0:
            self.S_ct.c_price = self.sales_value / self.sales_qnt
        self.sales_qnt = 0.0
        self.sales_value = 0.0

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
        self.workforce()
        average_wage = self.bookkeeper.average_wage()
        if average_wage is not None:
            self.W_ct = average_wage
        self.Sq_ct = self.S_ct.c_quantity
        self.p_ct = self.y_ct.c_price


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




    def compute_demand_of_K_goods(self):
        """ With the expected rate of capacity growth CG firms
            Compute their demand for K goods 
        """

    def choose_K_supplier(self):
        """ CG firms choose their capital supplier in K market 
        """

    def buy_K_goods(self):
        """ CG Firms buy capital goods
        """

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
        delta_inventory = self.uc_ct * (self.inv_ct.c_quantity - self.inv_q_last)
        self.inv_q_last = self.inv_ct.c_quantity
        self.R_ct = self.eq.R_ct(sales_value, 0.0, delta_inventory)

    def compute_total_profits(self):
        """Profits and profit rate (profits / value of the capital stock)"""

        self.pi_ct = self.eq.pi_ct(self.R_ct, self.C_ct)
        capital_value = self.K_ct.c_quantity * self.K_ct.c_price
        self.r_ct = self.pi_ct / capital_value if capital_value > 0 else 0.0



    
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
        # Calibration: the initial values are consistent with the expected
        # sales (Se_ct), the mark-up (mu_ct) and the wage (W_ct) of the
        # scenario (agents_init): inventories are the desired share (nu) of
        # expected sales, production and sales equal expected sales, labor
        # demand is the labor for full capacity utilization and the price is
        # the mark-up over the unit labor cost.

        # Expected Sales (Se_ct comes from the scenario)
        self.Se_ct_1 = self.Se_ct

        # Capital
        # Capital Stock need to be  actually a dict. 
        # With different machines
        # TODO: Implement capital stock as a dict
        initial_K_stock_qnt = rnd.randint(2,5)
        initial_K_stock_price = rnd.randint(2,5)
        self.K_ct = self.create_initial_K_stock(initial_K_stock_qnt,
                                             initial_K_stock_price)
        self.K_ct.c_id = self.bookkeeper.balance_sheet.last_id() + 1
        self.bookkeeper.balance_sheet.add_equipment(self.K_ct)

        # Labor demand for full capacity utilization
        self.ud_ct = 1.0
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
        self.inv_q_last = self.inv_ct.c_quantity

        # Desired output (yd_ct) and production (output) (y_ct)
        self.yd_ct = self.create_initial_production(self.Se_ct,
                                                    initial_price)
        self.y_ct = self.create_initial_production(self.Se_ct,
                                                   initial_price)

        # Sales
        self.S_ct = self.create_initial_sales(self.Se_ct,
                                              initial_price)

        # Profits and profit rate (the normal profit rate at the start)
        self.pi_ct = 0.0
        self.r_ct = self.eq.r_bar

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


       
