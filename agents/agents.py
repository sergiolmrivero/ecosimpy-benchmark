import math
import random

from ABMEcoSim import DiscreteEventAgent
from .bookkeeper import Bookkeeper


class EconomicAgent(DiscreteEventAgent):
    """Basic Economic Agent

    This module implements the basic functions of an economic agent
    in the benchmark model. The ``EconomicAgent`` class implements the basic
    actions for the economic agents in the model.

    Example:
            To create an economic agent we must include the agent definition
            in the ``model.json`` file. The definition can be done as follows:

            "agents": [
                    {
                    "agent_type": "EconomicAgent",
                    "agent_prefix": "EA",
                    "agent_spaces": [
                        "Market"
                    ],
                    "no_of_agents": 500
                    }
                ],

    This will create 500 instances of the class EconomicAgent in the model and will
    include the agents in the ``space`` ``Market``.

    Economic agents are subclass of DiscreteEventAgent in the model kernel.


    Todo:
        * implement agent methods

    """

    def __init__(self, simulation, scenario, agent_number, agent_def):
        super().__init__(simulation, scenario, agent_number, agent_def)

        # note: these variables need to go to some
        # bookeeping object (that will deal with them)

        # the initial values come from scenarios.json (agents_init)
        self.bookkeeper = Bookkeeper(self)
        self.has_offer = False
        self.demand_satisfied = False

    def step(self):
        """Implemented by subclass"""

    def set_active_scenario(self, a_scenario):
        """ABMEcoSim calls it at the start of each run (and scenario)"""
        super().set_active_scenario(a_scenario)
        self.new_run()

    def new_run(self):
        """A new run starts: ABMEcoSim resets the scenario variables of the
        agents, not the agent objects, so the internal state is reset here
        (subclasses extend it). The spaces of the agent are reset too.

        The attributes created in the steps of the previous run (w_ht,
        labor_contracted, Se_ct_1, inv_ct_1, ...) are removed: the model
        tests some of them with hasattr/getattr, so a run would depend on
        the runs before it (and differ from the same run executed alone,
        e.g. with ABMEcoSim's parallel_runs). The attributes are those of the
        first new_run (the start of the scenario); the scenario variables
        are created again by ABMEcoSim right after this method."""
        start_attrs = self.__dict__.get("_start_attrs")
        if start_attrs is None:
            self._start_attrs = set(vars(self)) | {"_start_attrs"}
        else:
            for name in [name for name in vars(self) if name not in start_attrs]:
                delattr(self, name)
        self.has_offer = False
        self.demand_satisfied = False
        self.flows = {}
        for space in self.spaces.values():
            if hasattr(space, "new_run"):
                space.new_run()

    def get_contracted_offers(self, contracted_offers):
        """The agent get the contracted_offers"""
        self.contracted_offers = contracted_offers
        self.demand_satisfied = True

    def got_contract(self, market, an_offer, buyer):
        """the agent got a contract for an offer"""
        # TODO: define better - Implemented by subclass
        pass

    def got_partial_contract(self, market, an_offer, buyer):
        """the agent got a contract for an offer"""
        # TODO: define better - Implemented by subclass
        pass
       

    def release_offer(self, a_market, an_offer):
        """Agent releases an offer"""
        # TODO: Implemented by subclass
        pass

    def release_demand(self):
        """Agent releases a demand"""
        # TODO: Implemented by subclass
        self.demand_satisfied = False

    def demand_is_met(self):
        self.demand_satisfied = True

    def demand_not_met(self):
        self.demand_satisfied = False

    def pay_taxes(self):
        """Economic Agent pay taxes"""

    def record_flow(self, name, amount, step):
        """Records a flow (taxes, interest, dole...) in the period (step)
        when it was paid. The agents act in random order, so a flow is
        attributed to its period, not to the time since the last step."""
        flows = self.__dict__.setdefault("flows", {}).setdefault(name, {})
        flows[step] = flows.get(step, 0.0) + amount

    def flow(self, name, step):
        """Total of a flow paid in the period (step); older periods are
        discarded"""
        flows = self.__dict__.setdefault("flows", {}).get(name, {})
        for old in [s for s in flows if s < step]:
            del flows[old]
        return flows.get(step, 0.0)

    #################################
    ### National accounts
    #################################

    def accounts(self):
        """The National_Accounts space (None if the agent is not in it)"""
        return self.spaces.get("National_Accounts")

    def open_period(self):
        """The first agent that acts in a period opens it in the national
        accounts (after the initial allocations of the markets)"""
        accounts = self.accounts()
        if accounts is not None:
            accounts.open_period(self.my_step)

    def account_transfer(self, row, payer, receiver, amount, **accounts_kw):
        """Records a payment in the transaction flow matrix"""
        accounts = self.accounts()
        if accounts is not None:
            accounts.transfer(row, payer, receiver, amount, **accounts_kw)

    def account_internal_flow(self, row, amount):
        """Records a non-monetary flow (inventories, amortization)"""
        accounts = self.accounts()
        if accounts is not None:
            accounts.internal_flow(row, self, amount)

    def account_dividends(self, amount):
        accounts = self.accounts()
        if accounts is not None:
            accounts.dividends(self, amount)

    def credit_market_allocation(self):
        """Initial deposits and bonds (once a run), if there is a credit market"""
        space = self.spaces.get("Credit_Market")
        if space is not None:
            space.initial_allocation()

    def government(self):
        """The government of the simulation (None if there is none)"""
        governments = self.simulation.agents_by_type.get("Government", {})
        return next(iter(governments.values()), None)

    def pay_tax(self, amount):
        """Pays taxes to the government (returns the amount paid)"""
        government = self.government()
        if government is None or amount <= 0:
            return 0.0
        self.bookkeeper.balance_sheet.pay(government, amount)
        government.receive_tax(amount, self.my_step)
        self.account_transfer("taxes", self, government, amount)
        return amount

    def receive_interest(self, amount, step):
        """Interest on deposits paid by the bank of the agent in the period"""
        self.bookkeeper.receive(amount)
        self.record_flow("interest", amount, step)

    def select_deposit_bank(self):
        """Deposit market (nd-07, step 16): the agent compares the interest
        rate on deposits of its bank with the rate of another bank, chosen
        at random, and moves its deposits with probability
        1 - exp(-eps_d * (i_new - i_old) / i_new) when the new rate is higher."""
        bank = getattr(self, "deposit_bank", None)
        space = self.spaces.get("Credit_Market")
        if bank is None or space is None or len(space.banks) < 2:
            return
        other = random.choice(space.banks)
        if other is bank or other.id_bt <= bank.id_bt:
            return
        probability = 1 - math.exp(-bank.eq.eps_d * (other.id_bt - bank.id_bt) / other.id_bt)
        if random.random() < probability:
            bank.remove_client(self)
            other.add_client(self)

    def pay(self, seller, quantity):
        self.bookkeeper.pay(seller, quantity)

    def receive(self, quantity):
        self.bookkeeper.receive(quantity)

    # def got_good(self, a_good):
    #     self.bookkeeper.got_good(a_good)

    def offer_accepted(self, market, buyer):

        self.bookkeeper.offer_accepted(market, buyer)
        self.has_offer = False

    def offer_partially_accepted(self, market,  buyer, an_offer):

        self.bookkeeper.offer_partially_accepted(market, buyer, an_offer)

    def get_accepted_offers(self, accepted_offers):

        self.bookkeeper.get_accepted_offers(accepted_offers)
