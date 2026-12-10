# -*- coding: utf-8 -*-
from .goods import ConsumptionGood, Cash
from .balance_sheet import BalanceSheet
import random

class Bookkeeper:
    """
    Represents a balance sheet for an agent in an economic simulation.

    Attributes:
        owner (an Agent): The owner of the balance sheet.
        assets (dictionary): dictionary of assets owned by the agent.
        liabilities (dictionary): dictionary of liabilities owed by the agent.
        cash_flow (dictionary): dictionary of cash flows associated with the agent.
        cash (Cash): The amount of cash owned by the agent.

    Methods:
        __init__(self, owner, assets=None, liabilities=None, cash_flow=None, cash=None): 
            Initializes a new instance of the Bookkeeper class.
        include_asset(self, asset): Includes an asset in the balance sheet.
        exclude_asset(self, asset): Excludes an asset from the balance sheet.
        include_liability(self, liability): Includes a liability in the balance sheet.
        exclude_liability(self, liability): Excludes a liability from the balance sheet.
        include_cash_flow(self, cash_flow): Includes a cash flow in the balance sheet.
        exclude_cash_flow(self, cash_flow): Excludes a cash flow from the balance sheet.
        have_money(self, quantity): Checks if the agent has enough money.
        pay(self, an_agent_balance_sheet, quantity): Pays a specified amount to another agent.
        receive(self, quantity): Receives a specified amount of money.
    """


    def __init__(self, owner, assets=None, liabilities=None, cash=None):
        self.owner = owner
        self.balance_sheet = BalanceSheet(self, assets=None, liabilities=None, cash=None)

        
        self.offer = None
        
            

    def include_asset(self, asset):
        """
        Includes an asset in the balance sheet.

        """

        self.balance_sheet.include_asset(asset)
        

    def exclude_asset(self, asset):
        """
        Excludes an asset from the balance sheet.

        Args:
            asset (Good): The asset to be excluded.
        """
        self.balance_sheet.exclude_asset(asset)
 

    def include_liability(self, liability):
        """
        Includes a liability in the balance sheet.
        """

        self.balance_sheet.include_liability(liability)


    def exclude_liability(self, liability):
        """
        Excludes a liability from the balance sheet.
        """
        self.balance_sheet.exclude_liability(liability)


    def have_money(self, quantity):
        """
        Returns True if the agent has enough money, False otherwise.

        Args:
            quantity (float): The amount of money to check.

        Returns:
            bool: True if the agent has enough money, False otherwise.
        """
        if "cash" in self.assets:
            my_cash = self.assets["cash"].c_quantity
            return my_cash >= quantity
        else:
            raise ValueError("Cash not found in Balance Sheet")


    def pay(self, an_agent, quantity):
        """
        Pays a specified amount to another agent.

        Args:
            an_agent_balance_sheet (Bookkeeper): The balance sheet of the agent to pay.
            quantity: The amount of money to pay.

        Returns:
            bool: True if the payment was successful, False otherwise.
        """
        if self.balance_sheet.pay(an_agent, quantity):
            an_agent.bookkeeper.receive(quantity)
            return True
        else:
            return False        

    def receive(self, quantity):
        """
        Receives a specified amount of money.

        Args:
            quantity: The amount of money to receive.
        """
        self.balance_sheet.receive(quantity)
        # TODO: If the agent is a firm, needs to update sales.


    def got_good(self, a_good):
            # TODO: Este métodoo precisa de revisão
            # É ncessário lidar com ativo e passivo para os bens.

            # Labor bought by a firm is registered in the workforce and
            # capital goods in the capital stock
            # (get_accepted_offers -> add_to_workforce, add_to_capital_stock)
            if a_good.c_category in ("w", "kg"):
                return
            self.include_asset(a_good)

      
    def set_offer(self, space, offer):
        self.offer = offer
        space.set_offer(self.owner, self.offer)


    def offer_accepted(self,
                       market, 
                       buyer, 
                       ):
        
        buyer.bookkeeper.pay(self.owner, self.offer.ammount())
        self.offer.c_owner = buyer
        buyer.bookkeeper.got_good(self.offer)
        self.owner.got_contract(market, self.offer, buyer)
        self.owner.release_offer(market, self.offer)

    def offer_partially_accepted(self,
                                 market,  
                                 buyer,
                                 an_offer 
                       ):
        
        """The seller sold an_offer (a contract with the traded quantity)
        from its offer: the offer is reduced by the traded quantity and the
        seller is informed of the contract.
        Labor is paid in the wages (pay_wages), not in the contract."""
        if an_offer.c_category != "w":
            buyer.bookkeeper.pay(self.owner, an_offer.ammount())
            if an_offer.c_category == "kg":
                self.owner.account_transfer("investments", buyer, self.owner,
                                            an_offer.ammount(), payer_account="KA")
            else:
                self.owner.account_transfer("consumption", buyer, self.owner,
                                            an_offer.ammount())
        an_offer.c_owner = buyer
        buyer.bookkeeper.got_good(an_offer)
        self.offer.c_quantity -= an_offer.c_quantity
        if self.offer.c_quantity < 0:
            self.offer.c_quantity = 0.0
        self.owner.got_partial_contract(market, an_offer, buyer)




    def get_accepted_offers(self, accepted_offers):

        first_offer = next(iter(accepted_offers.values()))
        if first_offer.c_category == "kg":
            self.add_to_capital_stock(accepted_offers)
        elif first_offer.c_category == "w":
            self.add_to_workforce(accepted_offers)
        # elif first_offer.c_category == "l":
        #     self.add_to_loans(accepted_offers)


class FirmBookkeeper(Bookkeeper):
    """Bookkeeper for the firms"""


    def __init__(self, owner, assets=None, liabilities=None, cash=None):
            super().__init__(owner, assets, liabilities, cash)

            self.workforce = {}
            self.capital_stock = {}
                

    def add_to_capital_stock(self, accepted_offers):

        id = self.balance_sheet.last_id()

        for k_good in accepted_offers.values():
            id = id+1
            k_good.c_id = id
            k_good.c_age = 0
            k_good.c_owner = self.owner
            self.balance_sheet.add_equipment(k_good)
        if hasattr(self.owner, "got_capital"):
            self.owner.got_capital(accepted_offers.values())

    #################################
    ### Capital stock (vintages)
    #################################

    def vintages(self):
        return self.balance_sheet.capital_stock.values()

    def capital_quantity(self):
        return sum(k.c_quantity for k in self.vintages())

    def capital_value(self):
        return sum(k.c_quantity * k.c_price for k in self.vintages())

    def capital_book_value(self, kappa):
        """Value of the capital net of its age: sum k p (1 - age/kappa)"""
        return sum(k.c_quantity * k.c_price * (1 - k.c_age / kappa)
                   for k in self.vintages())

    def expiring_capital(self, kappa):
        """Capital that will reach the end of its life in the next period"""
        return sum(k.c_quantity for k in self.vintages() if k.c_age >= kappa - 1)

    def remove_expired_capital(self, kappa):
        """The capital used for kappa periods is scrapped"""
        stock = self.balance_sheet.capital_stock
        for c_id in [c_id for c_id, k in stock.items() if k.c_age >= kappa]:
            del stock[c_id]

    def age_capital(self):
        for k in self.vintages():
            k.c_age += 1

    def add_to_workforce(self, accepted_offers):
 
        for labor in accepted_offers.values():
            labor.c_owner = self.owner
            worker = labor.c_producer
            if worker in self.workforce:
                # the worker already works for the firm: the contracts are joined
                contract = self.workforce[worker]
                total = contract.c_quantity + labor.c_quantity
                if total > 0:
                    contract.c_price = (contract.c_price * contract.c_quantity +
                                        labor.c_price * labor.c_quantity) / total
                contract.c_quantity = total
            else:
                self.workforce[worker] = labor
            self.balance_sheet.add_labor(labor)

    def fire(self, worker):
        """Ends the contract of a worker"""
        labor = self.workforce.pop(worker)
        self.balance_sheet.reduce_labor(labor)
        worker.lost_job(labor)

    def lay_off(self, N_ct):
        N_ct = int(N_ct)
        for _ in range(N_ct):
            if len(self.workforce) > 0:
                worker = random.choice(list(self.workforce.keys()))
                self.fire(worker)

    def lay_off_labor(self, excess_labor):
        """Lays off random workers until the excess of labor is removed"""
        while excess_labor > 0 and len(self.workforce) > 0:
            worker = random.choice(list(self.workforce.keys()))
            excess_labor -= self.workforce[worker].c_quantity
            self.fire(worker)

    def employed_labor(self):
        """Total quantity of labor contracted by the firm"""
        return sum(labor.c_quantity for labor in self.workforce.values())

    def average_wage(self):
        """Average wage (by unit of labor) of the workforce; None without workers"""
        quantity = self.employed_labor()
        if quantity <= 0:
            return None
        return self.labor_costs() / quantity
        

    def lay_off_from_turnover(self, upsilon):
        lay_offs = int(len(self.workforce) * upsilon)
        lay_offs = int(lay_offs)
        for _ in range(lay_offs):
            worker = random.choice(list(self.workforce.keys()))
            self.fire(worker)

    
    def pay_wages(self):
        # NOTE: Salários negativos ou zero e muito grandes. Checar.

        for worker, labor in self.workforce.items():
            wage = labor.ammount()
            self.pay(worker, wage)
            self.owner.account_transfer("wages", self.owner, worker, wage)
     
    def labor_costs(self):
        """Calculate labor costs"""
        W_ct = 0
        for worker, labor in self.workforce.items():
            W_ct += labor.ammount()
            
        return W_ct
    
    def workforce_size(self):
        """Size of the workforce in the firm"""

        return len(self.workforce)


class CGFirmBookkeeper(FirmBookkeeper):


    ### Here 17-01-2025
    def __init__(self, owner, assets=None, liabilities=None, 
                 cash=None, consumption=None):
        super().__init__(owner, assets, liabilities, cash)
        # loans of the firm (bank.LoanContract)
        self.loans = []


    def add_loan(self, a_loan):
        """A loan granted by a bank (bank.LoanContract)"""
        self.loans.append(a_loan)


    def loan_costs(self, eta):
        """Interest due on the outstanding loans (2.13)

        Returns:
            float: The sum of the interest of the loans in the period.
        """
        return sum(loan.interest_due() for loan in self.loans)

    def principal_due(self):
        """Principal repayments of the period (2.22)"""
        return sum(loan.principal_due() for loan in self.loans)

    def outstanding_loans(self):
        return sum(loan.outstanding for loan in self.loans)

    def pay_loans(self):
        """Pays interest and principal of the loans to the banks (step 12);
        returns the total paid"""
        paid = 0.0
        for loan in list(self.loans):
            interest = loan.interest_due()
            principal = loan.principal_due()
            self.balance_sheet.pay(loan.lender, interest + principal)
            loan.lender.receive_loan_payment(loan, interest, principal)
            self.owner.account_transfer("loan_interest", self.owner, loan.lender, interest)
            paid += interest + principal
            if loan.is_repaid():
                self.loans.remove(loan)
        return paid


    def capital_costs(self, kappa):
        """
        Calculate the total capital costs.
     
        """
        return self.balance_sheet.capital_costs(kappa)

  
class HHBookkeeper(Bookkeeper):

    def __init__(self, owner, assets=None, liabilities=None, 
                 cash=None, consumption=None):
        super().__init__(owner, assets, liabilities, cash)

        if consumption is not None:
            if isinstance(consumption, dict):
                self.consumption = consumption
            else:
                raise ValueError("consumption must be a dictionary.")
        else:
            self.consumption = ConsumptionGood(c_name=owner.name,
                                               c_owner=self.owner)
        

    def got_good(self, a_good):

        if a_good.c_category == "l":
            self.include_liability(a_good)
        elif a_good.c_category == "cg":
            self.add_consumption_goods(a_good)
        elif a_good.c_category == "w":
            self.add_labor(a_good)
        elif a_good.c_category == "k":
            self.include_asset(a_good)
        else: 
            raise ValueError("Asset must be a Good")
    

    def add_consumption_goods(self, consumption):
        """Adds a purchase to the goods bought in the period
        (the price is the average price paid, weighted by quantity)"""
        total = self.consumption.c_quantity + consumption.c_quantity
        if total > 0:
            self.consumption.c_price = (self.consumption.c_price * self.consumption.c_quantity +
                                        consumption.c_price * consumption.c_quantity) / total
        self.consumption.c_quantity = total

    def reset_consumption(self):
        """Starts a new period of purchases"""
        self.consumption.c_quantity = 0.0
        self.consumption.c_price = 0.0


    def create_labor_capacity(self, labor):

        self.balance_sheet.create_labor_capacity(labor)
        

    def add_labor(self, labor):

        ## Precisa revisar todo o protocolo da classe

        self.balance_sheet.add_labor(labor)
        self.owner.update_labor_quantity(labor)


    def is_unemployed(self):

        self.balance_sheet.set_labor_to_zero()


    def calculate_income(self):

        return self.balance_sheet.calculate_income_from_labor()