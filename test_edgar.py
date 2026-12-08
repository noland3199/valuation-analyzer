"""Offline test of EDGAR XBRL parsing against a mock company-facts payload."""
from edgar_source import EdgarSource
from valuation_analyzer import Config

# Build a mock 'facts' dict shaped exactly like data.sec.gov companyfacts JSON.
def usd_duration(records):  # income/cashflow style
    return {"units": {"USD": records}}
def usd_instant(records):
    return {"units": {"USD": records}}
def shares_instant(records):
    return {"units": {"shares": records}}

facts = {
    "us-gaap": {
        "Revenues": usd_duration([
            {"start":"2022-01-01","end":"2022-12-31","val":700000,"fy":2022,"fp":"FY","form":"10-K"},
            {"start":"2023-01-01","end":"2023-12-31","val":800000,"fy":2023,"fp":"FY","form":"10-K"},
            {"start":"2023-07-01","end":"2023-09-30","val":210000,"fy":2023,"fp":"Q3","form":"10-Q"}, # should be ignored
        ]),
        "GrossProfit": usd_duration([
            {"start":"2022-01-01","end":"2022-12-31","val":410000,"fy":2022,"fp":"FY","form":"10-K"},
            {"start":"2023-01-01","end":"2023-12-31","val":480000,"fy":2023,"fp":"FY","form":"10-K"},
        ]),
        "OperatingIncomeLoss": usd_duration([
            {"start":"2023-01-01","end":"2023-12-31","val":240000,"fy":2023,"fp":"FY","form":"10-K"},
        ]),
        "NetIncomeLoss": usd_duration([
            {"start":"2022-01-01","end":"2022-12-31","val":160000,"fy":2022,"fp":"FY","form":"10-K"},
            {"start":"2023-01-01","end":"2023-12-31","val":186000,"fy":2023,"fp":"FY","form":"10-K"},
        ]),
        "IncomeTaxExpenseBenefit": usd_duration([
            {"start":"2023-01-01","end":"2023-12-31","val":49000,"fy":2023,"fp":"FY","form":"10-K"},
        ]),
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest": usd_duration([
            {"start":"2023-01-01","end":"2023-12-31","val":235000,"fy":2023,"fp":"FY","form":"10-K"},
        ]),
        "InterestExpense": usd_duration([
            {"start":"2023-01-01","end":"2023-12-31","val":5000,"fy":2023,"fp":"FY","form":"10-K"},
        ]),
        "NetCashProvidedByUsedInOperatingActivities": usd_duration([
            {"start":"2021-01-01","end":"2021-12-31","val":190000,"fy":2021,"fp":"FY","form":"10-K"},
            {"start":"2022-01-01","end":"2022-12-31","val":205000,"fy":2022,"fp":"FY","form":"10-K"},
            {"start":"2023-01-01","end":"2023-12-31","val":220000,"fy":2023,"fp":"FY","form":"10-K"},
        ]),
        "PaymentsToAcquirePropertyPlantAndEquipment": usd_duration([
            {"start":"2021-01-01","end":"2021-12-31","val":35000,"fy":2021,"fp":"FY","form":"10-K"},
            {"start":"2022-01-01","end":"2022-12-31","val":38000,"fy":2022,"fp":"FY","form":"10-K"},
            {"start":"2023-01-01","end":"2023-12-31","val":40000,"fy":2023,"fp":"FY","form":"10-K"},
        ]),
        "DepreciationDepletionAndAmortization": usd_duration([
            {"start":"2023-01-01","end":"2023-12-31","val":40000,"fy":2023,"fp":"FY","form":"10-K"},
        ]),
        "Assets": usd_instant([
            {"end":"2022-12-31","val":820000,"fy":2022,"fp":"FY","form":"10-K"},
            {"end":"2023-12-31","val":900000,"fy":2023,"fp":"FY","form":"10-K"},
        ]),
        "AssetsCurrent": usd_instant([
            {"end":"2022-12-31","val":260000,"fy":2022,"fp":"FY","form":"10-K"},
            {"end":"2023-12-31","val":300000,"fy":2023,"fp":"FY","form":"10-K"},
        ]),
        "LiabilitiesCurrent": usd_instant([
            {"end":"2022-12-31","val":130000,"fy":2022,"fp":"FY","form":"10-K"},
            {"end":"2023-12-31","val":120000,"fy":2023,"fp":"FY","form":"10-K"},
        ]),
        "Liabilities": usd_instant([
            {"end":"2023-12-31","val":350000,"fy":2023,"fp":"FY","form":"10-K"},
        ]),
        "LongTermDebtNoncurrent": usd_instant([
            {"end":"2022-12-31","val":95000,"fy":2022,"fp":"FY","form":"10-K"},
            {"end":"2023-12-31","val":80000,"fy":2023,"fp":"FY","form":"10-K"},
        ]),
        "DebtCurrent": usd_instant([
            {"end":"2023-12-31","val":20000,"fy":2023,"fp":"FY","form":"10-K"},
        ]),
        "CashAndCashEquivalentsAtCarryingValue": usd_instant([
            {"end":"2023-12-31","val":150000,"fy":2023,"fp":"FY","form":"10-K"},
        ]),
        "StockholdersEquity": usd_instant([
            {"end":"2023-12-31","val":550000,"fy":2023,"fp":"FY","form":"10-K"},
        ]),
        "RetainedEarningsAccumulatedDeficit": usd_instant([
            {"end":"2023-12-31","val":400000,"fy":2023,"fp":"FY","form":"10-K"},
        ]),
    },
    "dei": {
        "EntityCommonStockSharesOutstanding": shares_instant([
            {"end":"2022-12-31","val":10050,"fy":2022,"fp":"FY","form":"10-K"},
            {"end":"2023-12-31","val":10000,"fy":2023,"fp":"FY","form":"10-K"},
        ]),
    },
}

# Instantiate without triggering network (bypass __init__ user-agent fetch logic
# by calling _build_inputs directly).
src = EdgarSource.__new__(EdgarSource)  # skip __init__/network
src.cfg = Config()
f = src._build_inputs("GOODCO", facts)

print("=== Parsed FinancialInputs from mock EDGAR facts ===")
checks = {
    "revenue": 800000, "revenue_prev": 700000,
    "gross_profit": 480000, "gross_profit_prev": 410000,
    "ebit": 240000, "net_income": 186000, "net_income_prev": 160000,
    "tax_expense": 49000, "pretax_income": 235000, "interest_expense": 5000,
    "operating_cash_flow": 220000, "capex": 40000, "depreciation": 40000,
    "ebitda": 280000,  # 240000 + 40000 synthesized
    "total_assets": 900000, "total_assets_prev": 820000,
    "current_assets": 300000, "current_liabilities": 120000,
    "current_liabilities_prev": 130000,
    "total_liabilities": 350000,
    "long_term_debt": 80000, "long_term_debt_prev": 95000,
    "total_debt": 100000,  # 80000 + 20000 current
    "cash": 150000, "total_equity": 550000, "retained_earnings": 400000,
    "shares_outstanding": 10000, "shares_outstanding_prev": 10050,
}
ok = True
for k, expected in checks.items():
    got = getattr(f, k)
    flag = "OK " if got == expected else "XX "
    if got != expected: ok = False
    print(f"  {flag}{k:28s} got={got}  expected={expected}")

print(f"\n  historical_fcf (oldest..newest): {f.historical_fcf}")
assert f.historical_fcf == [190000-35000, 205000-38000, 220000-40000], "FCF history mismatch"
print("\nALL FIELD CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")

# quarterly record correctly excluded from revenue?
print("Quarterly 10-Q revenue correctly excluded:", f.revenue == 800000)

# SIC sector mapping spot checks
print("\n=== SIC -> sector mapping ===")
for sic, exp in [(7372,"Technology"),(2834,"Health Care"),(6021,"Financials"),
                 (4911,"Utilities"),(1311,"Energy"),(5411,"Consumer")]:
    got = EdgarSource.sic_to_sector(sic)
    print(f"  SIC {sic}: {got}  ({'OK' if got==exp else 'CHECK: expected '+exp})")
