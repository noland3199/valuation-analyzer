"""Test sector-relative scoring: within-sector ranking + small-group fallback."""
from dataclasses import asdict
from valuation_analyzer import Config, FinancialInputs, MetricsCalculator, Scorer
import pandas as pd

cfg = Config(); calc = MetricsCalculator(cfg)

def mk(ticker, sector, scale, quality):
    """Build a rough company. quality in [0..1] scales margins/ROIC drivers."""
    rev = 1_000_000 * scale
    ni = rev * (0.05 + 0.15 * quality)
    ebit = rev * (0.07 + 0.18 * quality)
    gp = rev * (0.25 + 0.45 * quality)
    equity = rev * 0.6
    return FinancialInputs(
        ticker=ticker, sector=sector,
        price=100, market_cap=rev * (1.5 + 2.0*quality), shares_outstanding=10_000,
        beta=1.0, revenue=rev, revenue_prev=rev*0.93,
        gross_profit=gp, gross_profit_prev=gp*0.9,
        ebit=ebit, interest_expense=rev*0.01, pretax_income=ebit*0.95,
        tax_expense=ebit*0.2, net_income=ni, net_income_prev=ni*0.9,
        ebitda=ebit*1.2,
        total_assets=rev*1.1, total_assets_prev=rev*1.05,
        current_assets=rev*0.3, current_assets_prev=rev*0.28,
        current_liabilities=rev*0.2, current_liabilities_prev=rev*0.21,
        total_liabilities=rev*0.5, total_debt=rev*0.3, long_term_debt=rev*0.25,
        long_term_debt_prev=rev*0.27, cash=rev*0.1, total_equity=equity,
        retained_earnings=rev*0.4,
        operating_cash_flow=ni*1.3, capex=rev*0.05, depreciation=rev*0.04,
        dividend_per_share=1.0*quality, analyst_growth=0.05+0.10*quality,
        historical_fcf=[ni*0.8, ni*0.9, ni, ni*1.1], shares_outstanding_prev=10_050,
    )

universe = [
    # Technology: 4 names, quality varies (best -> worst: TECH_A .. TECH_D)
    mk("TECH_A","Technology",2.0,0.95), mk("TECH_B","Technology",1.5,0.70),
    mk("TECH_C","Technology",1.0,0.45), mk("TECH_D","Technology",0.8,0.20),
    # Utilities: 4 names. Utilities structurally have LOW margins/ROIC vs tech,
    # so compress their quality band into a low range (0.10..0.35).
    mk("UTIL_A","Utilities",1.8,0.35), mk("UTIL_B","Utilities",1.6,0.28),
    mk("UTIL_C","Utilities",1.4,0.20), mk("UTIL_D","Utilities",1.2,0.12),
    # Financials: only 2 names -> below min_sector_size, must fall back to universe
    mk("FIN_A","Financials",2.0,0.60), mk("FIN_B","Financials",1.5,0.40),
]
for f in universe:
    d = asdict(f); tracked=[k for k in d if k not in ("ticker","sector","industry",
        "is_financial","historical_fcf","data_completeness")]
    f.data_completeness = sum(1 for k in tracked if d[k] is not None)/len(tracked)

rows = [calc.compute_all(f) for f in universe]

uni = Scorer().score_universe(rows, sector_relative=False)
sec = Scorer().score_universe(rows, sector_relative=True, min_sector_size=4)

pd.set_option("display.width",200)
def show(df, title):
    print(f"\n=== {title} ===")
    print(df[["sector","sector_rank","rank","composite_adj","pillar_quality"]]
          .round(1).to_string())

show(uni, "UNIVERSE-WIDE scoring")
show(sec, "SECTOR-RELATIVE scoring")

print("\n--- Key observations ---")
# 1. Utilities' quality percentile should RISE under sector-relative scoring,
#    because they're no longer measured against high-margin tech.
util_q_uni = uni.loc[uni.sector=="Utilities","pillar_quality"].mean()
util_q_sec = sec.loc[sec.sector=="Utilities","pillar_quality"].mean()
print(f"Avg Utilities quality pillar: universe={util_q_uni:.1f} -> sector={util_q_sec:.1f}")

# 2. Within-sector ordering should track our quality inputs (A>B>C>D).
tech_order = list(sec.loc[sec.sector=="Technology"].sort_values("sector_rank").index)
print(f"Tech sector_rank order: {tech_order}  (expected TECH_A..TECH_D)")
util_order = list(sec.loc[sec.sector=="Utilities"].sort_values("sector_rank").index)
print(f"Utilities sector_rank order: {util_order}  (expected UTIL_A..UTIL_D)")

# 3. Financials (n=2 < 4) should have fallen back to universe percentiles:
#    verify their per-metric scores are IDENTICAL across both runs.
fin_roic_uni = uni.loc["FIN_A","roic__score"]
fin_roic_sec = sec.loc["FIN_A","roic__score"]
print(f"FIN_A roic score: universe={fin_roic_uni:.1f}, sector-run={fin_roic_sec:.1f} "
      f"-> fallback {'WORKED' if abs(fin_roic_uni-fin_roic_sec)<0.01 else 'FAILED'}")
