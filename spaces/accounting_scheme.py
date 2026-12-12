# -*- coding: utf-8 -*-
"""Accounting scheme of the aggregate balance sheet and transaction flow
matrix (Caiani et al., 2016, Appendix B, Tables 1 and 2).

This module has no dependencies, so that calibration/calibration.py and
utils/benchmark_utils.py can read it without importing ABMEcoSim.

The observed variables of the National_Accounts space are

    bs__<row>__<sector>      balance sheet at the beginning of the period
    tfm__<row>__<column>     transaction flows of the previous period

Sign conventions (Godley and Lavoie, 2007): in the balance sheet assets are
positive and liabilities negative; in the transaction flow matrix sources of
funds are positive and uses negative. Rows and columns sum to zero.
"""

SECTORS = [
    ("hh", "Households"),
    ("cg", "Cons. firms"),
    ("kg", "Cap. firms"),
    ("bk", "Banks"),
    ("gov", "Govt."),
    ("cb", "Central bank"),
]

# balance sheet rows and the sectors that hold the stock
BS_ROWS = [
    ("deposits", "Deposits", ["hh", "cg", "kg", "bk"]),
    ("loans", "Loans", ["cg", "kg", "bk"]),
    ("cons_goods", "Cons. goods", ["cg"]),
    ("cap_goods", "Cap. goods", ["cg", "kg"]),
    ("bonds", "Bonds", ["bk", "gov", "cb"]),
    ("reserves", "Reserves", ["bk", "cb"]),
    ("advances", "Advances", ["bk", "cb"]),
    ("gov_account", "Gov. account at CB", ["gov", "cb"]),
]

# columns of the transaction flow matrix: current (CA) and capital (KA) accounts
TFM_COLUMNS = [
    ("hh", "Households", ""),
    ("cg_ca", "Cons. firms", "CA"),
    ("cg_ka", "Cons. firms", "KA"),
    ("kg_ca", "Cap. firms", "CA"),
    ("kg_ka", "Cap. firms", "KA"),
    ("bk_ca", "Banks", "CA"),
    ("bk_ka", "Banks", "KA"),
    ("gov", "Govt.", ""),
    ("cb_ca", "Central bank", "CA"),
    ("cb_ka", "Central bank", "KA"),
]

TFM_ROWS = [
    ("consumption", "Consumption", ["hh", "cg_ca"]),
    ("wages", "Wages", ["hh", "cg_ca", "kg_ca", "gov"]),
    ("dole", "Dole", ["hh", "gov"]),
    ("inventories", "CG on inventories", ["cg_ca", "cg_ka", "kg_ca", "kg_ka"]),
    ("investments", "Investments", ["cg_ka", "kg_ca"]),
    ("amortization", "Capital amortization", ["cg_ca", "cg_ka"]),
    ("taxes", "Taxes", ["hh", "cg_ca", "kg_ca", "bk_ca", "gov"]),
    ("dep_interest", "Dep. interest", ["hh", "cg_ca", "kg_ca", "bk_ca"]),
    ("bond_interest", "Bonds interest", ["bk_ca", "gov", "cb_ca"]),
    ("loan_interest", "Loans interest", ["cg_ca", "kg_ca", "bk_ca"]),
    ("adv_interest", "Advances interest", ["bk_ca", "cb_ca"]),
    ("profits", "Profits", ["hh", "cg_ca", "cg_ka", "kg_ca", "kg_ka", "bk_ca", "bk_ka"]),
    ("cb_profits", "CB profits", ["gov", "cb_ca"]),
    ("d_deposits", "Δ Deposits", ["hh", "cg_ka", "kg_ka", "bk_ka"]),
    ("d_advances", "Δ Advances", ["bk_ka", "cb_ka"]),
    ("d_reserves", "Δ Reserves", ["bk_ka", "cb_ka"]),
    ("d_bonds", "Δ Gov. bonds", ["bk_ka", "gov", "cb_ka"]),
    ("d_loans", "Δ Loans", ["cg_ka", "kg_ka", "bk_ka"]),
    ("d_gov_account", "Δ Gov. account at CB", ["gov", "cb_ka"]),
]

# sector of each agent type, and the column of its current account
AGENT_SECTOR = {
    "Household": "hh",
    "CGFirm": "cg",
    "KGFirm": "kg",
    "Bank": "bk",
    "Government": "gov",
    "CentralBank": "cb",
}
CURRENT_ACCOUNT = {"hh": "hh", "cg": "cg_ca", "kg": "kg_ca", "bk": "bk_ca",
                   "gov": "gov", "cb": "cb_ca"}
CAPITAL_ACCOUNT = {"hh": "hh", "cg": "cg_ka", "kg": "kg_ka", "bk": "bk_ka",
                   "gov": "gov", "cb": "cb_ka"}


def bs_var(row, sector):
    return f"bs__{row}__{sector}"


def tfm_var(row, column):
    return f"tfm__{row}__{column}"


def observed_variables():
    """Names of the observed variables of the National_Accounts space"""
    names = [bs_var(row, sector) for row, _, sectors in BS_ROWS for sector in sectors]
    names += [tfm_var(row, column) for row, _, columns in TFM_ROWS for column in columns]
    return names
