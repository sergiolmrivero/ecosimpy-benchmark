 # -*- coding: utf-8 -*-
from  .bookkeeper import HHBookkeeper
from  .agents import EconomicAgent
from  .goods import Labor, ConsumptionGood
from  .equations import HHEquations
import numpy as np



class Household(EconomicAgent):
    """ Household Agents from the basic macroeconomic model 


    This module implements the Household agent

    Example:

    The agents are created by the AgentCreator class 
    in the AgentCreation module

        "agents_init": {
            "EconomicAgent": [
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

    def __init__(self, simulation, scenario, agent_number, agent_def):
        super().__init__(simulation, scenario, agent_number, agent_def)
    

        self.active_scenario = scenario
        self.bookkeeper = HHBookkeeper(self)
        self.eq = HHEquations(self.active_scenario, self)

        self.labor_mkt_name = "Labor_Market"
        self.cg_mkt_name = "CG_Market"

        self.first_step = True
        self.periods = 0
        self.div_received = 0.0
        self.deposit_bank = None




    def step(self):
        """Household Agent Step method
        """
        self.initialize()
        self.get_a_space(self.labor_mkt_name).initial_allocation()
        self.credit_market_allocation()
        self.open_period()
        self.register_dividends()
        self.create_expectations()
        self.compute_reservation_wages()
        self.check_if_unemployed()
        self.calculate_income()
        self.demand_goods()
        self.consume()
        self.pay_taxes()
        self.select_deposit_bank()
        self.update_observed_vars()


    def new_run(self):
        """Resets the internal state for a new run"""
        super().new_run()
        self.first_step = True
        self.periods = 0
        self.div_received = 0.0
        self.deposit_bank = None
        self.bookkeeper = HHBookkeeper(self)

    def initialize(self):
        """Creates the initial values (once a run). It may be called
        by the labor market before the household's first step"""
        if self.first_step:
            self.eq.get_constants(self.active_scenario)
            self.create_initial_values()
            self.first_step = False

    def create_initial_values(self):

        ## Create Initial consumer demand
        ## Transfer to Balance Sheet??
        self.consumption_good = self.create_consumer_demand(self.pe_ht,
                                                            self.demand_qnt)

        # All initial values come from scenarios.json (agents_init):
        # labor_capacity, cash, shares, wd_ht, pe_ht, div_ht ...
        # The offer, the contracts and the capacity are different objects.
        self.labor_qnt = 0.0
        self.offered_labor = self.create_labor(0.0,
                                               self.wd_ht)
        self.labor_contracted = self.create_labor(0.0,
                                             self.wd_ht)

        # The labor in the balance sheet is the contracted labor (income source)
        self.bookkeeper.create_labor_capacity(self.labor_contracted)

        # Initial wealth (cash)
        self.bookkeeper.balance_sheet.assets["cash"].c_quantity = self.cash

        if self.unemployed:
            self.is_unemployed()


    def create_expectations(self):
        """Agent Creates Expectations
        """
        # price paid in the last period (kept when nothing was bought)
        purchases = self.bookkeeper.consumption
        if self.periods > 1:
            self.c_ht = purchases.c_quantity
        if purchases.c_quantity > 0:
            self.pe_ht_1 = purchases.c_price
        self.bookkeeper.reset_consumption()
        # adaptive expectations: pe_t = pe_{t-1} + lambda * (p_{t-1} - pe_{t-1})
        self.pe_ht = self.eq.zet(self.pe_ht_1,
                               self.pe_ht)
    

    def compute_reservation_wages(self):
        """ Workers Compute their reservation wages

        """

        self.wd_ht_1 = self.wd_ht
        unemployment_rate = getattr(self.get_a_space(self.labor_mkt_name),
                                    "unemployment_rate", None)
        self.wd_ht = self.eq.wd_ht(self.wd_ht_1, self.u_ht_n, unemployment_rate)

        return self.wd_ht

    def check_if_unemployed(self):
        """A household without labor contracts is unemployed. Every household
        with free labor capacity offers it in the labor market."""

        self.unemployed = self.labor_contracted.c_quantity <= 0
        if self.unemployed:
            self.u_ht_n += 1
        self.offer_labor()


    def offer_labor(self):
        """ Worker offer its free labor capacity in labor market
            at the reservation wage
        """
        self.update_labor_quantity()
        free_capacity = self.labor_capacity - self.labor_contracted.c_quantity
        if free_capacity <= 0:
            self.has_offer = False
            return
        self.offered_labor.c_quantity = free_capacity
        self.offered_labor.c_price = self.wd_ht
        self.has_offer = True
        space = self.get_a_space(self.labor_mkt_name)
        self.bookkeeper.set_offer(space, self.offered_labor)

    def receive_dole(self, amount, step):
        """Unemployed worker receives the dole from the government in the
        period (step); the government has already paid it"""
        self.bookkeeper.receive(amount)
        self.record_flow("dole", amount, step)

    def calculate_income(self):
        """Gross income (5.3): wages of the labor contracts (wage x quantity
        of labor) + interest on deposits + dividends of the last period.
        Disposable income (5.4): (1 - tau_h) * income + dole"""

        self.income = self.bookkeeper.calculate_income() + self.int_ht + self.div_ht
        self.yd_ht = self.eq.yd_ht(self.income, self.dole_ht)

    def register_dividends(self):
        """Dividends, interest and dole received in the last period; in the
        first period they are the values of the scenario"""
        if self.periods > 0:
            self.div_ht = self.div_received
            self.int_ht = self.flow("interest", self.my_step - 1)
            self.dole_ht = self.flow("dole", self.my_step - 1)
        self.div_received = 0.0
        self.periods += 1

    def pay_taxes(self):
        """Taxes on the gross income (step 14)"""
        self.T_ht = self.pay_tax(self.eq.T_ht(self.income))

    def receive_dividends(self, amount):
        """The household receives dividends (paid by the CG market)"""
        self.bookkeeper.receive(amount)
        self.div_received += amount
        self.account_transfer("profits", None, self, amount)


    def demand_goods(self):
        """ Household demand goods 
        """
        self.update_consumer_demand()
        ## Make good offer
        self.get_a_space(self.cg_mkt_name).set_demand(self, self.consumption_good)
                     

    def consume(self):
        """ Household consumes 
        """

        # include payment
        self.w_ht = self.income
        #self.consumption_good.c_quantity = 0


  
    def create_consumer_demand(self, expected_price, demand_qnt):
        """Household creates ConsumerGood object

        Args:
            demand_qnt (number): the quantity of demand 

        Returns:
            Consumption (Good): returns a ConsumerGood object
        """

        ## Transfer to Balance Sheet?
        # The demand is not the bookkeeper consumption (the goods bought)
        return ConsumptionGood(c_quantity=demand_qnt,
                               c_price=expected_price,
                               c_owner=self)
    

    def update_consumer_demand(self):
        """The household demands the quantity that its income buys
        at the expected price"""

        self.calculate_income()
        self.demand_qnt = self.eq.demand(self.yd_ht,
                                         self.bookkeeper.balance_sheet.assets["cash"].c_quantity,
                                         self.pe_ht)
        self.consumption_good.c_quantity = self.demand_qnt
        self.consumption_good.c_price = self.pe_ht


    def create_labor(self, labor_qnt, hourly_wage):
        """Household creates labor offer

        Args:
            labor_qnt (number): quantity of available labor
            hourly_wage (number): the minimum hourly wage

        Returns:
            Labor (Good): returns a Labor object
        """
        
        return Labor(c_quantity=labor_qnt, 
                     c_price=hourly_wage, 
                     c_owner=self, 
                     c_producer=self)
    
    def got_contract(self, a_market, an_offer, buyer):

        self.got_job(a_market, an_offer)

    def got_partial_contract(self, a_market, an_offer,  buyer):

        self.got_job(a_market, an_offer)


    def got_job(self, a_market, a_contract):
        """The household got a labor contract (the offer was already
        reduced by the bookkeeper)"""

        if a_market.name == self.labor_mkt_name:
            self.is_employed()
            self.hourly_wage = a_contract.c_price

            contracted = self.labor_contracted
            total = contracted.c_quantity + a_contract.c_quantity
            if total > 0:
                contracted.c_price = (contracted.c_price * contracted.c_quantity +
                                      a_contract.c_price * a_contract.c_quantity) / total
            contracted.c_quantity = total
            self.update_labor_quantity()

    def lost_job(self, a_contract):
        """A firm ended a labor contract with the household"""

        self.labor_contracted.c_quantity -= a_contract.c_quantity
        if self.labor_contracted.c_quantity <= 1e-12:
            self.is_unemployed()
        self.update_labor_quantity()

    def update_labor_quantity(self):
        ## Precisa revisar isso com o bookkeeper

        self.labor_qnt = self.labor_contracted.c_quantity

    def update_observed_vars(self):
        """Keeps the observed variables (scenarios.json) in step
        with the objects used by the household"""

        self.demand_qnt = self.consumption_good.c_quantity
        self.update_labor_quantity()
        self.cash = self.bookkeeper.balance_sheet.assets["cash"].c_quantity




    

    def is_unemployed(self):
        self.unemployed = True
        self.bookkeeper.is_unemployed()

    def is_employed(self):
        self.unemployed = False
        # periods in unemployment restart
        self.u_ht_n = 0
  
    

 


            




        

    



    

