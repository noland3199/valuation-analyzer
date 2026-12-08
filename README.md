# Valuation Analyzer

A fundamental stock screener in Python. Give it a list of tickers and it
computes about 15 valuation, quality, and safety metrics for each company,
then ranks them on a 0–100 composite score.

Financials can come from SEC EDGAR filings (the companies' own 10-Ks) or from
yfinance. Scoring can be universe-wide or sector-relative, so a utility is
compared with other utilities rather than with software companies.

> **This is a screening tool, not investment advice.** It narrows a list of
> candidates for further research. Verify anything you would act on against
> the primary filings.

## How it works

The code is split into three layers that don't depend on each other:

1. **Data:** a data source fills in a plain `FinancialInputs` record for each
   company.
2. **Metrics:** `MetricsCalculator` computes every metric from that record.
   It never touches the network, so it can be tested offline on synthetic
   companies.
3. **Scoring:** `Scorer` ranks the whole list together and blends the
   metrics into a composite score.

### Data sources

| Source | Financial statements | Price and market data | Notes |
|---|---|---|---|
| `yfinance` (default) | yfinance | yfinance | Simplest; yfinance data is free but occasionally inconsistent |
| `edgar` | SEC EDGAR | none | Market-based metrics come back empty; sector is taken from the SIC code |
| `hybrid` (recommended) | SEC EDGAR | yfinance | Primary-source financials plus prices |

EDGAR's company-facts API returns the XBRL data filed with each 10-K.
Companies tag the same line item in different ways, so each field tries a
list of alternative US-GAAP tags in priority order. Only full-year 10-K
figures are used. Quarterly and partial-year records are filtered out by
checking that each reporting period spans 330–400 days.

### Metrics

| Pillar (weight) | Metric | What it measures |
|---|---|---|
| **Value** (40%) | DCF margin of safety | Gap between a two-stage discounted-cash-flow estimate and the current price |
| | DDM margin of safety | Same idea using a Gordon growth dividend model |
| | EVA margin | Economic value added (profit above the cost of capital) per dollar of revenue |
| | P/E, P/B, P/S, EV/EBITDA, PEG | Standard price multiples (lower is cheaper) |
| **Quality** (40%) | ROIC | After-tax operating profit per dollar of invested capital |
| | ROIC − WACC spread | Whether returns exceed the cost of capital |
| | Gross and operating margin | Profitability |
| | Owner earnings yield | Buffett-style owner earnings relative to market cap |
| **Safety** (20%) | Piotroski F-Score | Nine-point financial-health checklist |
| | Altman Z-Score | Bankruptcy-risk indicator |

The cost of capital (WACC) uses CAPM for the cost of equity, the company's
actual interest expense for the cost of debt, and market-value weights.

### Scoring

- **Percentile ranks, not absolute thresholds.** A P/E of 25 means little on
  its own, so each relative metric is converted to a 0–100 percentile rank
  against the other companies in the list. Values are clipped at the 2.5th
  and 97.5th percentiles first, so one extreme value doesn't squeeze
  everyone else together.
- **Missing data drops out.** Each pillar averages whatever metrics could be
  computed, and the composite re-weights across the pillars that are
  available.
- **Thin data is penalized.** The composite is multiplied by
  `0.7 + 0.3 × data completeness`, so a company can't rank first on the
  strength of a few fields.
- **Sector-relative mode** ranks each metric within its sector. A sector with
  fewer than four companies falls back to the full list, so a lone company
  isn't ranked only against itself and scored 100.

| Composite | Label |
|---:|---|
| 75+ | Strong candidate |
| 60–74 | Above average |
| 40–59 | Average |
| 25–39 | Below average |
| under 25 | Weak |

## Run it

```bash
pip install -r requirements.txt
python valuation_analyzer.py
```

This screens a sample of 18 large-cap tickers using yfinance with
sector-relative scoring, prints the ranked results grouped by sector, and
writes every metric to `valuation_results.csv`.

To change the source, edit the settings at the top of `main()`:

```python
SOURCE = "hybrid"                          # "yfinance" | "edgar" | "hybrid"
EDGAR_UA = "Your Name you@example.com"     # required for edgar/hybrid
SECTOR_RELATIVE = True
```

The SEC's fair-access policy requires a User-Agent with real contact
information and limits traffic to about 10 requests per second. The EDGAR
client pauses between requests and caches responses in `.edgar_cache/`.

Or use it as a library:

```python
from valuation_analyzer import analyze_universe

results = analyze_universe(
    ["AAPL", "MSFT", "KO", "PEP", "XOM"],
    source="hybrid",
    sector_relative=True,
    edgar_user_agent="Your Name you@example.com",
)
print(results[["sector", "rank", "recommendation", "composite_adj"]])
```

Macro assumptions (risk-free rate, equity risk premium, terminal growth, the
cap on projected growth) live in the `Config` dataclass. **Update the
risk-free rate before each run;** the default is a placeholder.

## Tests

All three run offline:

```bash
python test_edgar.py    # XBRL parsing against a mock EDGAR payload
python test_logic.py    # metrics and ranking on three synthetic companies
python test_sector.py   # sector-relative scoring and the small-sector fallback
```

What they check:

- **EDGAR parsing:** every field comes through correctly from a mock
  company-facts payload, a quarterly 10-Q figure is correctly excluded,
  EBITDA is built from operating income plus depreciation, and total debt
  combines the long-term and current portions.
- **Ranking:** a high-quality synthetic company ranks first ("Strong
  candidate"), ahead of an expensive fast-grower and a cheap but heavily
  indebted company.
- **Sector-relative scoring:** synthetic utilities' average quality score
  rises from about 32 to about 62 when they're ranked against each other
  instead of against tech companies. Order within each sector is preserved,
  and a two-company sector correctly falls back to universe-wide scores.

## Limitations

- **The DCF is deliberately simple.** It projects five years of free cash
  flow at one growth rate (an analyst estimate, otherwise historical FCF
  growth, clamped between −5% and 15%), then adds a terminal value. A real
  valuation needs judgment about margins and reinvestment that this can't
  automate. Treat it as a rough screen.
- **Financial companies break several metrics.** Banks and insurers don't
  fit EV/EBITDA, ROIC, or Altman Z. They're flagged, Altman Z is skipped
  for them, and they're best excluded or analyzed separately.
- **The Piotroski score is a variant.** It tests net income > 0 in place of
  the standard year-over-year improvement in return on assets, so
  profitability is effectively counted twice. When some of the nine checks
  can't be computed, the score is scaled up to the 9-point range.
- **One Altman formula for all non-financial companies.** The original
  manufacturing version is used unless revenue is missing, in which case it
  falls back to the Z'' variant.
- **yfinance growth figures.** The `earningsGrowth` field used for PEG and
  DCF growth may be a trailing year-over-year figure rather than a forward
  estimate. Check what it represents before relying on PEG.
- **Sector mapping from SIC codes is approximate** in EDGAR-only mode.

## Files

| File | Purpose |
|---|---|
| `valuation_analyzer.py` | Config, data model, metrics, scoring, yfinance source, orchestrator |
| `edgar_source.py` | SEC EDGAR data source and XBRL parsing |
| `test_edgar.py`, `test_logic.py`, `test_sector.py` | Offline tests |
| `requirements.txt` | `yfinance`, `pandas`, `numpy` |
