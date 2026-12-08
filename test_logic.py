"""Offline test: build synthetic companies, run metrics + scoring, no network."""
from valuation_analyzer import Config, FinancialInputs, MetricsCalculator, Scorer

cfg = Config()
calc = MetricsCalculator(cfg)

# --- Company A: high-quality compounder (strong margins, high ROIC, cheap-ish) ---
A = FinancialInputs(
    ticker="GOODCO", sector="Technology",
    price=100, market_cap=1_000_000, shares_outstanding=10_000, beta=1.1,
    revenue=800_000, revenue_prev=700_000,
    gross_profit=480_000, gross_profit_prev=410_000,
    ebit=240_000, interest_expense=5_000, pretax_income=235_000,
    tax_expense=49_000, net_income=186_000, net_income_prev=160_000,
    ebitda=280_000,
    total_assets=900_000, total_assets_prev=820_000,
    current_assets=300_000, current_assets_prev=260_000,
    current_liabilities=120_000, current_liabilities_prev=130_000,
    total_liabilities=350_000, total_debt=100_000, long_term_debt=80_000,
    long_term_debt_prev=95_000, cash=150_000, total_equity=550_000,
    retained_earnings=400_000,
    operating_cash_flow=220_000, capex=40_000, depreciation=40_000,
    dividend_per_share=2.0, analyst_growth=0.10,
    historical_fcf=[120_000, 140_000, 160_000, 180_000],
    shares_outstanding_prev=10_050,
)

# --- Company B: cheap but weak (low margins, high leverage, shrinking) ---
B = FinancialInputs(
    ticker="VALUECO", sector="Industrials",
    price=30, market_cap=300_000, shares_outstanding=10_000, beta=1.4,
    revenue=1_200_000, revenue_prev=1_300_000,
    gross_profit=180_000, gross_profit_prev=220_000,
    ebit=60_000, interest_expense=40_000, pretax_income=20_000,
    tax_expense=5_000, net_income=15_000, net_income_prev=45_000,
    ebitda=110_000,
    total_assets=1_100_000, total_assets_prev=1_050_000,
    current_assets=250_000, current_assets_prev=280_000,
    current_liabilities=300_000, current_liabilities_prev=280_000,
    total_liabilities=850_000, total_debt=600_000, long_term_debt=550_000,
    long_term_debt_prev=500_000, cash=30_000, total_equity=250_000,
    retained_earnings=90_000,
    operating_cash_flow=70_000, capex=90_000, depreciation=60_000,
    dividend_per_share=0.5, analyst_growth=0.01,
    historical_fcf=[30_000, 10_000, -5_000, -20_000],
    shares_outstanding_prev=9_500,
)

# --- Company C: expensive high-flyer (great growth, rich multiples) ---
C = FinancialInputs(
    ticker="GROWTHCO", sector="Technology",
    price=250, market_cap=2_500_000, shares_outstanding=10_000, beta=1.6,
    revenue=400_000, revenue_prev=280_000,
    gross_profit=320_000, gross_profit_prev=210_000,
    ebit=80_000, interest_expense=2_000, pretax_income=78_000,
    tax_expense=16_000, net_income=62_000, net_income_prev=35_000,
    ebitda=100_000,
    total_assets=500_000, total_assets_prev=380_000,
    current_assets=200_000, current_assets_prev=150_000,
    current_liabilities=80_000, current_liabilities_prev=70_000,
    total_liabilities=150_000, total_debt=50_000, long_term_debt=40_000,
    long_term_debt_prev=45_000, cash=180_000, total_equity=350_000,
    retained_earnings=120_000,
    operating_cash_flow=90_000, capex=25_000, depreciation=20_000,
    dividend_per_share=0.0, analyst_growth=0.30,
    historical_fcf=[20_000, 35_000, 50_000, 65_000],
    shares_outstanding_prev=9_800,
)

for f in (A, B, C):
    # simulate completeness computation (fetcher normally does this)
    from dataclasses import asdict
    d = asdict(f)
    tracked = [k for k in d if k not in ("ticker","sector","industry",
               "is_financial","historical_fcf","data_completeness")]
    f.data_completeness = sum(1 for k in tracked if d[k] is not None)/len(tracked)

rows = [calc.compute_all(f) for f in (A, B, C)]

print("=== RAW METRICS ===")
for r in rows:
    print(f"\n{r['ticker']}:")
    for k, v in r.items():
        if k in ("ticker","sector","is_financial","price"): continue
        if isinstance(v, float): print(f"  {k:22s} {v:10.4f}")
        elif v is not None:      print(f"  {k:22s} {v}")

print("\n\n=== SCORED & RANKED ===")
scored = Scorer().score_universe(rows)
scored["recommendation"] = scored["composite_adj"].apply(Scorer.label)
show = scored[["rank","recommendation","composite_adj","pillar_value",
               "pillar_quality","pillar_safety","dcf_mos","roic_wacc_spread",
               "piotroski","altman_z"]].round(2)
import pandas as pd
pd.set_option("display.width", 200)
print(show.to_string())
