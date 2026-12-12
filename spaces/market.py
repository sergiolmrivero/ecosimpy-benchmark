# -*- coding: utf-8 -*-
""" Basic Market Class implementation 

This module implements the generic macthing process 
in an economic market.

Example:


Todo: 
"""

from ABMEcoSim import Space
import math
import random

class Market(Space):
    """ Abstract Market """
    def __init__(self, model, name):
        """ Intialize abstract market """
        super().__init__(model, name)
        self.offers = {}
        self.demand = {}
        self.accepted_offers = {}

    def update(self):
        """ """
        self.matching()

    def new_run(self):
        """A new run starts: the market is emptied"""
        self.offers = {}
        self.demand = {}
        self.accepted_offers = {}

    def reset_statistics(self):
        """Statistics of the period (observed variables of the market)"""
        self.market_demand = sum(d.c_quantity for d in self.demand.values())
        self.market_supply = sum(o.c_quantity for o in self.offers.values())
        self.traded_qnt = 0.0
        self.traded_value = 0.0
        self.avg_price = 0.0


    def matching(self):
        """Matches each demand with the offers in the market.

        Every trade (full or partial) is a new contract with the traded
        quantity, created from a copy of the offer: the seller's offer is
        reduced by the traded quantity (in the seller's bookkeeper) and the
        buyer receives the contract. An offer leaves the market when it is
        sold out; demands and offers with zero quantity do not trade. At the
        end of the matching the offers not sold are released.
        """
        self.reset_statistics()
        while self.has_demand():
            a_demand = self.get_demand()
            buyer = a_demand.c_owner
            remaining_demand = a_demand.c_quantity
            # the contracts of this buyer only
            self.accepted_offers = {}

            while remaining_demand > 0 and self.has_offers():
                an_offer = self.get_offer()
                seller = an_offer.c_producer
                if an_offer.c_quantity <= 0:
                    self.offers.pop(seller.name, None)
                    continue

                contract = self.set_partial_offer(an_offer)
                contract.c_quantity = min(an_offer.c_quantity, remaining_demand)
                remaining_demand -= contract.c_quantity
                self.traded_qnt += contract.c_quantity
                self.traded_value += contract.ammount()
                seller.offer_partially_accepted(self, buyer, contract)
                self.accepted_offers[seller.name] = contract

                if an_offer.c_quantity <= 0:
                    self.offers.pop(seller.name, None)

            if remaining_demand > 0:
                buyer.demand_not_met()
            else:
                buyer.demand_is_met()
            if self.accepted_offers:
                buyer.get_accepted_offers(self.accepted_offers)

        if self.traded_qnt > 0:
            self.avg_price = self.traded_value / self.traded_qnt
        self.release_offers()



    def set_demand(self, an_owner, a_good):
        """
        Set the demand for a good.

        Parameters:
        - an_owner: The owner of the demand.
        - a_good: The good for which the demand is being set.
        """
        self.demand[an_owner.name] = a_good

    def set_offer(self, an_owner, a_good):
        """
        Set the offer for a good.

        Parameters:
        - an_owner (str): The owner of the offer.
        - a_good (str): The good being offered.

        Returns:
        None
        """
        self.offers[an_owner.name] = a_good


    def get_demand(self):
         """ Implements the maching in market """
         if(self.market_type == "random"):
             a_demand = self.random_demand_matching()
         elif(self.market_type == "hop"):
             a_demand = self.hop_demand_matching()
         elif(self.market_type == "lop"):
             a_demand = self.lop_demand_matching()
         elif(self.market_type == "bhop"):
             a_demand = self.bhop_demand_matching()
         elif(self.market_type == "blop"):
             a_demand = self.blop_demand_matching()
         else:
             # Add error treatment here
             raise ValueError("Invalid market matching type")
         return a_demand
    
    def get_offer(self):
         """ Implements the maching in market """
         if(self.market_type == "random"):
             an_offer = self.random_offer_matching()
         elif(self.market_type == "hop"):
             an_offer = self.hop_offer_matching()
         elif(self.market_type == "lop"):
             an_offer = self.lop_offer_matching()
         elif(self.market_type == "bhop"):
             an_offer = self.bhop_offer_matching()
         elif(self.market_type == "blop"):
             an_offer = self.blop__offer_matching()
         else:
             # Add error treatment here
             raise ValueError("Invalid market matching type")
         return an_offer

    def random_demand_matching(self):
        """ Randomly pop a demand from the demand dictionary and return it """
        if not self.demand:
            raise ValueError("No demand available in market ", self.name)
        else:   
            a_demand = self.demand.popitem()[1]
            return a_demand

    def hop_demand_matching(self):
        pass

    def lop_demand_matching(self):
        pass

    def bhop_demand_matching(self):
        pass

    def blop_demand_matching(self):
        pass

    def hop_offer_matching(self):
        pass

    def lop_offer_matching(self):
        pass

    def bhop_offer_matching(self):
        pass

    def blop_offer_matching(self):
        pass


    def market_has_no_offers(self):
        self.demand = {}
        
    def has_offers(self):
        """ A market answers if is has offers (True or False) """
        if not self.offers:
            return False
        else:
            return True

    def has_demand(self):
        """ A market answers if is has demand (True or False) """
        if not self.demand:
            return False
        else:
            return True

    def no_of_offers(self):
        """ A market answers the number of offers it has """
        return self.offers.__len__()
        
    def random_offer_matching(self):
        """ Randomly get an item from self.offers dict without excluding it from dict """
        if not self.offers:
            raise ValueError("No offers available in market ", self.name)
        else:
            offer = random.choice(list(self.offers.values()))
            return offer

    def release_demand(self):
        """Inform the bider that their demand was not satisfied
        """
        for demand in self.demand.values():
            demand.c_owner.release_demand()
            self.demand = {}

    def release_offers(self):
        """Inform the producers/household that their offer was not bought
        """
        self.offers = {}

    def set_partial_offer(self, an_offer):
        partial_offer = type(an_offer)()
        partial_offer = an_offer.copy_attributes(partial_offer)
        return partial_offer
  
   

class CGMarket(Market):
    """Consumers Goods Market

    Args:
        Market (_type_): _description_
    """
    def __init__(self, model, name):
        super().__init__(model, name)
        self.dividends_pool = 0.0

    def new_run(self):
        super().new_run()
        self.dividends_pool = 0.0

    def collect_dividends(self, amount):
        """A firm pays dividends to the market, that distributes them"""
        self.dividends_pool += amount

    def update(self):
        """Matching, then the dividends of the period are distributed
        to the households in proportion to their shares"""
        self.matching()
        self.distribute_dividends()

    def distribute_dividends(self):
        self.dividends = self.dividends_pool
        self.dividends_pool = 0.0
        owners = [agent for agent in self.agents.values()
                  if hasattr(agent, "receive_dividends")]
        total_shares = sum(owner.shares for owner in owners)
        if self.dividends <= 0 or total_shares <= 0:
            return
        for owner in owners:
            owner.receive_dividends(self.dividends * owner.shares / total_shares)


class KGMarket(Market):
    """Capital Goods Market

    The CG firms demand capital goods (real investment, 2.26) and the KG
    firms offer their inventories. The matching is the matching of the
    market (market_type): each contract is paid by the CG firm and becomes a
    new vintage of its capital stock, used from the next period.

    expected_price is the price of capital goods expected by the CG firms:
    the average price of the trades of the period, or (without trades) the
    average price of the offers.
    """

    def __init__(self, model, name):
        super().__init__(model, name)
        self.expected_price = None

    def new_run(self):
        super().new_run()
        self.expected_price = None

    def update(self):
        offers = [offer for offer in self.offers.values() if offer.c_quantity > 0]
        offer_price = (sum(o.c_price * o.c_quantity for o in offers) /
                       sum(o.c_quantity for o in offers)) if offers else None
        self.matching()
        if self.traded_qnt > 0:
            self.expected_price = self.avg_price
        elif offer_price:
            self.expected_price = offer_price
        # without trades the observed price is the expected price
        if self.traded_qnt <= 0 and self.expected_price:
            self.avg_price = self.expected_price


class LaborMarket(Market):
    """Labor Market

    Args:
        Market (_type_): _description_
    """

    def __init__(self, model, name):
        super().__init__(model, name)
        self.allocated = False

    def new_run(self):
        super().new_run()
        self.allocated = False

    def update(self):
        """Matching, then the employment statistics of the period"""
        self.matching()
        workers = [agent for agent in self.agents.values()
                   if hasattr(agent, "labor_contracted")]
        self.employment = sum(w.labor_contracted.c_quantity for w in workers)
        unemployed = sum(1 for w in workers if w.labor_contracted.c_quantity <= 0)
        self.unemployment_rate = unemployed / len(workers) if workers else 0.0
        wages = sum(w.labor_contracted.ammount() for w in workers)
        if self.employment > 0:
            self.avg_wage = wages / self.employment

    def initial_allocation(self):
        """Initial employment (once a run, before the first market).

        The households that start employed (unemployed false in the
        scenario) are allocated at random to the firms until the initial
        labor demand of the firms (Ndc_t) is met. The employed households
        that do not find a firm start unemployed.

        The contracts have the ages of the steady state with nominal growth
        g_ss: a contract lasts until the worker leaves by turnover
        (upsilon), so its age a is geometric, and its wage is the
        reservation wage at the hiring, wd_ht / (1 + g_ss)^(a + 1) (the
        reservation wage of the employed grows with the wages). Without
        growth, the wage is the reservation wage.
        """
        if self.allocated:
            return
        self.allocated = True

        agents = list(self.agents.values())
        for agent in agents:
            if hasattr(agent, "initialize"):
                agent.initialize()

        needs = {firm: firm.Ndc_t for firm in agents
                 if hasattr(firm, "labor_demand") and firm.Ndc_t > 0}
        workers = [worker for worker in agents
                   if hasattr(worker, "labor_contracted") and not worker.unemployed]
        random.shuffle(workers)

        for worker in workers:
            if not needs:
                break
            firm = random.choice(list(needs))
            contract = worker.create_labor(min(worker.labor_capacity, needs[firm]),
                                           worker.wd_ht * contract_age_factor(worker.eq))
            contract.c_owner = firm
            firm.bookkeeper.add_to_workforce({worker.name: contract})
            worker.got_job(self, contract)
            needs[firm] -= contract.c_quantity
            if needs[firm] <= 1e-9:
                del needs[firm]


def contract_age_factor(eq):
    """Wage of a contract relative to the current reservation wage,
    (1 + g_ss)^-(a + 1), with the age a of the contract drawn from the
    geometric distribution of the turnover (P(a) = upsilon (1 - upsilon)^a)"""
    g, upsilon = getattr(eq, "g_ss", 0.0), getattr(eq, "upsilon", 0.0)
    if not g or not upsilon or upsilon >= 1:
        return 1.0
    age = int(math.log(1.0 - random.random()) / math.log(1.0 - upsilon))
    return (1 + g) ** -(age + 1)


class CreditMarket(Market):
    """Credit and deposits market: banks, central bank and government.

    The loans are negotiated directly between firms and banks
    (Bank.request_loan), the deposits move between banks when the
    depositors change their bank (EconomicAgent.select_deposit_bank) and
    the bonds are sold by the government (Government.issue_bonds). The
    market keeps the list of banks and the central bank, makes the initial
    allocation of deposits and bonds, and computes the statistics of the
    period, including the stock-flow consistency gap (sfc_gap), that must
    be zero.
    """

    def __init__(self, model, name):
        super().__init__(model, name)
        self.allocated = False
        self.banks = []
        self.central_bank = None

    def new_run(self):
        super().new_run()
        self.allocated = False
        self.banks = []
        self.central_bank = None

    def initial_allocation(self):
        """Initial balance sheets (once a run, before the first step).

        Each household and firm deposits its cash in a bank chosen at
        random. The banks hold reserves equal to the target liquidity ratio
        (lr_target * deposits) and buy bonds with the rest of their funds
        (deposits + net worth); the central bank holds the bonds that match
        the reserves and the account of the government.
        """
        if self.allocated:
            return
        self.allocated = True

        agents = list(self.agents.values())
        for agent in agents:
            if hasattr(agent, "initialize"):
                agent.initialize()

        self.banks = [agent for agent in agents if hasattr(agent, "request_loan")]
        cbs = [agent for agent in agents if hasattr(agent, "cash_advance")]
        self.central_bank = cbs[0] if cbs else None
        governments = [agent for agent in agents if hasattr(agent, "issue_bonds")]
        if not self.banks:
            return

        for agent in agents:
            if hasattr(agent, "deposit_bank"):
                random.choice(self.banks).add_client(agent)
        for agent in agents:
            self.initial_loans(agent)

        bonds = {}
        reserves = 0.0
        for bank in self.banks:
            deposits = bank.deposits()
            bank_reserves = bank.eq.lr_target * deposits
            bank.B_bt = max(0.0, deposits + bank.NW - bank.L_bt - bank_reserves)
            reserves += bank.reserves(deposits)
            if bank.B_bt > 0:
                bonds[bank] = bank.B_bt
        if governments and self.central_bank is not None:
            government = governments[0]
            # money in transit (dividends not yet distributed) and CB
            # profits not yet transferred, if any agent acted before
            B_CB = (reserves + government.account_balance()
                    + self.money_in_transit() + self.central_bank.profits)
            self.central_bank.B_CB = B_CB
            if B_CB > 0:
                bonds[self.central_bank] = B_CB
            government.set_initial_bonds(bonds)
        self.avg_il = sum(bank.il_bt for bank in self.banks) / len(self.banks)
        self.avg_id = sum(bank.id_bt for bank in self.banks) / len(self.banks)

    def initial_loans(self, firm):
        """Initial loans of a firm (L_ct or L_kt, from scenarios.json), in
        the steady state with nominal growth g_ss: the new loans grow at
        g_ss, so the loan taken k periods ago (k = 1 ... eta - 1) has
        principal P / (1 + g_ss)^k, of which k / eta has been repaid;
        L = P * sum_k (1 + g_ss)^-k (1 - k / eta), where P is the new loan of
        the current period (without growth, L = P (eta - 1) / 2). Each loan
        is given by a bank chosen at random."""
        stock = getattr(firm, "L_ct", None) if hasattr(firm, "inv_ct") else getattr(firm, "L_kt", None)
        if not stock or stock <= 0 or not hasattr(firm, "got_loan"):
            return
        eta = int(self.banks[0].eq.eta)
        growth = 1 + self.banks[0].eq.g_ss
        weights = [growth ** -k * (1 - k / eta) for k in range(1, eta)]
        new_loan = stock / sum(weights)
        for k in range(1, eta):
            bank = random.choice(self.banks)
            principal = new_loan * growth ** -k
            bank.add_initial_loan(firm, principal, principal * (1 - k / eta))

    def update(self):
        """Statistics of the period"""
        if not self.banks:
            return
        n = len(self.banks)
        self.avg_il = sum(bank.il_bt for bank in self.banks) / n
        self.avg_id = sum(bank.id_bt for bank in self.banks) / n
        self.loans = sum(bank.L_bt for bank in self.banks)
        self.deposits = sum(bank.deposits() for bank in self.banks)
        self.reserves = sum(bank.reserves() for bank in self.banks)
        self.bonds_banks = sum(bank.B_bt for bank in self.banks)
        self.net_worth_banks = sum(bank.NW for bank in self.banks)
        cb = self.central_bank
        self.bonds_cb = cb.B_CB if cb is not None else 0.0
        self.cash_advances = sum(cb.cash_advances.values()) if cb is not None else 0.0
        self.sfc_gap = self.stock_flow_gap()

    def money_in_transit(self):
        """Dividends collected by the CG market and not yet distributed"""
        return sum(getattr(space, "dividends_pool", 0.0)
                   for space in self.simulation.spaces.values())

    def stock_flow_gap(self):
        """deposits + NW of banks + government account + CB profits not
        transferred + dividends in transit - loans - bonds (must be 0)"""
        government = next((agent for agent in self.agents.values()
                           if hasattr(agent, "issue_bonds")), None)
        if government is None or self.central_bank is None:
            return 0.0
        return (self.deposits + self.net_worth_banks + government.account_balance()
                + self.central_bank.profits + self.money_in_transit()
                - self.loans - government.total_bonds())

