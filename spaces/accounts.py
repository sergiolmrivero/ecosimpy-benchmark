# -*- coding: utf-8 -*-
"""National accounts: aggregate balance sheet and transaction flow matrix
(Caiani et al., 2016, Appendix B, Tables 1 and 2).

The agents record in this space every payment between sectors (a ledger of
the transaction flows of the period) and the non-monetary flows of the
firms (change in inventories and capital amortization). The stocks are read
from the agents at the beginning of each period, before any agent acts:
the first agent that acts in period t opens the period (open_period),
which closes period t-1:

    - the balance sheet at the beginning of t is computed;
    - the changes in stocks (deposits, loans, bonds, reserves, advances,
      government account) are the differences between the balance sheets
      at the beginning of t and of t-1;
    - the profits of each sector are the balance of its current account,
      and the retained profits (profits - dividends paid) go to its capital
      account.

The agents act in random order and the spaces are updated in random order,
so the period is closed only when the next one starts. The observer of the
space, in step t, writes the balance sheet at the beginning of period t
(bs__*) and the transaction flows of period t-1 (tfm__*). The variable
names and the structure of the tables are in accounting_scheme.py.
"""

from collections import defaultdict

from ABMEcoSim import Space

from .accounting_scheme import (BS_ROWS, TFM_ROWS, AGENT_SECTOR, CURRENT_ACCOUNT,
                                CAPITAL_ACCOUNT, bs_var, tfm_var)


class NationalAccounts(Space):
    """Aggregate balance sheet and transaction flow matrix"""

    def __init__(self, model, name):
        super().__init__(model, name)
        self.new_run()

    def new_run(self):
        self.period = None
        self.balance_sheet = None
        self.flows = defaultdict(float)
        self.dividends_paid = defaultdict(float)
        self.set_values({}, {})

    def update(self):
        """The values are set when a period opens (open_period)"""

    #################################
    ### Recording the flows
    #################################

    @staticmethod
    def sector(agent):
        return AGENT_SECTOR.get(type(agent).__name__)

    def transfer(self, row, payer, receiver, amount, payer_account="CA",
                 receiver_account="CA"):
        """A payment of amount from payer to receiver (agents), in a row of
        the transaction flow matrix: a use (-) of the payer and a source (+)
        of the receiver"""
        if amount == 0:
            return
        for agent, sign, account in ((payer, -1, payer_account),
                                     (receiver, 1, receiver_account)):
            sector = self.sector(agent)
            if sector is None:
                continue
            columns = CURRENT_ACCOUNT if account == "CA" else CAPITAL_ACCOUNT
            self.flows[(row, columns[sector])] += sign * amount

    def internal_flow(self, row, agent, amount):
        """A non-monetary flow of a firm (change in inventories, capital
        amortization): + amount in its current account, - in its capital
        account"""
        sector = self.sector(agent)
        if sector is None or amount == 0:
            return
        self.flows[(row, CURRENT_ACCOUNT[sector])] += amount
        self.flows[(row, CAPITAL_ACCOUNT[sector])] -= amount

    def dividends(self, payer, amount):
        """Dividends paid by a firm or bank (received by the households in
        the profits row)"""
        sector = self.sector(payer)
        if sector is not None:
            self.dividends_paid[sector] += amount

    #################################
    ### Periods
    #################################

    def open_period(self, step):
        """The first agent that acts in a period opens it (after the
        initial allocations of the markets); the last period is closed"""
        if self.period is not None and step <= self.period:
            return
        balance_sheet = self.compute_balance_sheet()
        tfm = self.close_period(balance_sheet) if self.balance_sheet is not None else {}
        self.balance_sheet = balance_sheet
        self.period = step
        self.flows = defaultdict(float)
        self.dividends_paid = defaultdict(float)
        self.set_values(balance_sheet, tfm)

    def set_values(self, balance_sheet, tfm):
        """Observed variables of the space"""
        for row, _, sectors in BS_ROWS:
            for sector in sectors:
                setattr(self, bs_var(row, sector), balance_sheet.get((row, sector), 0.0))
        for row, _, columns in TFM_ROWS:
            for column in columns:
                setattr(self, tfm_var(row, column), tfm.get((row, column), 0.0))

    def close_period(self, end):
        """Transaction flow matrix of the period that ends: flows of the
        ledger, profits and changes in stocks"""
        start = self.balance_sheet
        tfm = defaultdict(float, self.flows)

        # profits: balance of the current account; retained profits go to
        # the capital account; the households receive the dividends
        for sector in ("cg", "kg", "bk"):
            ca = CURRENT_ACCOUNT[sector]
            profits = sum(value for (row, column), value in self.flows.items()
                          if column == ca and row != "profits")
            tfm[("profits", ca)] = -profits
            tfm[("profits", CAPITAL_ACCOUNT[sector])] = profits - self.dividends_paid[sector]

        def change(row, sector):
            return end.get((row, sector), 0.0) - start.get((row, sector), 0.0)

        # changes in stocks: an increase of an asset is a use (-), of a
        # liability (negative stock) a source (+): - change of the stock
        stocks = {
            "d_deposits": ("deposits", ["hh", "cg", "kg", "bk"]),
            "d_loans": ("loans", ["cg", "kg", "bk"]),
            "d_bonds": ("bonds", ["bk", "gov", "cb"]),
            "d_reserves": ("reserves", ["bk", "cb"]),
            "d_advances": ("advances", ["bk", "cb"]),
            "d_gov_account": ("gov_account", ["gov", "cb"]),
        }
        for tfm_row, (bs_row, sectors) in stocks.items():
            for sector in sectors:
                tfm[(tfm_row, CAPITAL_ACCOUNT[sector])] = -change(bs_row, sector)
        return dict(tfm)

    #################################
    ### Balance sheet
    #################################

    def compute_balance_sheet(self):
        """Aggregate balance sheet: assets (+) and liabilities (-) of each
        sector"""
        bs = defaultdict(float)
        for agent in self.agents.values():
            sector = self.sector(agent)
            if sector in ("hh", "cg", "kg"):
                cash = agent.bookkeeper.balance_sheet.assets["cash"].c_quantity
                bs[("deposits", sector)] += cash
                bs[("deposits", "bk")] -= cash
            if sector in ("cg", "kg"):
                bs[("loans", sector)] -= agent.bookkeeper.outstanding_loans()
            if sector == "cg":
                bs[("cons_goods", "cg")] += agent.inv_ct.c_quantity * agent.uc_ct
                bs[("cap_goods", "cg")] += agent.bookkeeper.capital_book_value(agent.eq.kappa)
            elif sector == "kg":
                bs[("cap_goods", "kg")] += agent.inv_kt.c_quantity * agent.uc_kt
            elif sector == "bk":
                bs[("loans", "bk")] += agent.L_bt
                bs[("bonds", "bk")] += agent.B_bt
                bs[("reserves", "bk")] += agent.reserves()
                bs[("advances", "bk")] -= agent.CA_bt
            elif sector == "gov":
                bs[("bonds", "gov")] -= agent.total_bonds()
                bs[("gov_account", "gov")] += agent.account_balance()
            elif sector == "cb":
                bs[("bonds", "cb")] += agent.B_CB
                bs[("advances", "cb")] += sum(agent.cash_advances.values())
        bs[("reserves", "cb")] = -bs[("reserves", "bk")]
        bs[("gov_account", "cb")] = -bs[("gov_account", "gov")]
        return dict(bs)
