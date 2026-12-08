"""
edgar_source.py
===============
An SEC EDGAR data source for valuation_analyzer.

EDGAR's company-facts API (https://data.sec.gov/api/xbrl/companyfacts/) exposes
the XBRL facts filed in 10-Ks: income statement, balance sheet, and cash flow.
This is PRIMARY-SOURCE data and is far more reliable than scraped aggregators.

What EDGAR does NOT provide: price, market cap, beta, dividend yield, or any
market-derived quantity. Roughly half of the analyzer's metrics need those
(all multiples, DCF, WACC, Altman Z's X4 term). So this module supports an
optional `market_provider` that supplies those fields. Three usage modes:

    EdgarSource(cfg, user_agent)                          # pure EDGAR (market metrics empty)
    EdgarSource(cfg, user_agent, market_provider=YFinanceMarketData(cfg))  # hybrid (recommended)

SEC fair-access rules require a descriptive User-Agent with contact info and
cap traffic at ~10 requests/sec. Pass your own contact string as `user_agent`.

TESTING: The XBRL-parsing logic (the error-prone part) is unit-tested offline
in test_edgar.py against a mock payload shaped like a real company-facts
response.
"""

from __future__ import annotations

import json
import os
import time
import urllib.request
from datetime import date
from dataclasses import asdict
from typing import Optional

from valuation_analyzer import Config, FinancialInputs


# ---------------------------------------------------------------------------
# Concept alias maps. Companies tag the same line item with different US-GAAP
# concepts, so each field lists candidates tried in priority order.
# kind: "duration" (income/cash-flow, needs a ~1yr start->end) or "instant"
# (balance-sheet point-in-time). ns: XBRL namespace.
# ---------------------------------------------------------------------------
DURATION_CONCEPTS = {
    "revenue": ["RevenueFromContractWithCustomerExcludingAssessedTax",
                "Revenues", "SalesRevenueNet",
                "RevenueFromContractWithCustomerIncludingAssessedTax"],
    "gross_profit": ["GrossProfit"],
    "ebit": ["OperatingIncomeLoss"],
    "interest_expense": ["InterestExpense", "InterestExpenseNonoperating",
                         "InterestAndDebtExpense"],
    "pretax_income": [
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments"],
    "tax_expense": ["IncomeTaxExpenseBenefit"],
    "net_income": ["NetIncomeLoss", "ProfitLoss"],
    "operating_cash_flow": [
        "NetCashProvidedByUsedInOperatingActivities",
        "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"],
    "capex": ["PaymentsToAcquirePropertyPlantAndEquipment",
              "PaymentsToAcquireProductiveAssets"],
    "depreciation": ["DepreciationDepletionAndAmortization",
                     "DepreciationAmortizationAndAccretionNet",
                     "DepreciationAndAmortization"],
    "dividends_paid": ["PaymentsOfDividendsCommonStock", "PaymentsOfDividends"],
}

INSTANT_CONCEPTS = {
    "total_assets": ["Assets"],
    "current_assets": ["AssetsCurrent"],
    "current_liabilities": ["LiabilitiesCurrent"],
    "total_liabilities": ["Liabilities"],
    "long_term_debt": ["LongTermDebtNoncurrent", "LongTermDebt"],
    "debt_current": ["LongTermDebtCurrent", "DebtCurrent"],
    "cash": ["CashAndCashEquivalentsAtCarryingValue",
             "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"],
    "total_equity": ["StockholdersEquity",
                     "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
    "retained_earnings": ["RetainedEarningsAccumulatedDeficit"],
}


class EdgarSource:
    TICKER_MAP_URL = "https://www.sec.gov/files/company_tickers.json"
    FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
    SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"

    def __init__(self, cfg: Config, user_agent: str,
                 market_provider=None, cache_dir: str = ".edgar_cache"):
        if not user_agent or "@" not in user_agent:
            raise ValueError(
                "SEC requires a descriptive User-Agent with contact email, e.g. "
                "'Jane Doe jane@example.com'. Pass it as user_agent=."
            )
        self.cfg = cfg
        self.headers = {"User-Agent": user_agent,
                        "Accept-Encoding": "identity",
                        "Host": "data.sec.gov"}
        self.market_provider = market_provider
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        self._ticker_cik: dict[str, int] = {}

    # --- low-level HTTP with rate limiting + disk cache --------------------
    def _get_json(self, url: str, cache_key: Optional[str] = None,
                  host: str = "data.sec.gov") -> Optional[dict]:
        if cache_key:
            path = os.path.join(self.cache_dir, cache_key)
            if os.path.exists(path):
                with open(path) as fh:
                    return json.load(fh)
        headers = dict(self.headers)
        headers["Host"] = host
        req = urllib.request.Request(url, headers=headers)
        for attempt in range(3):
            try:
                time.sleep(0.12)  # stay under SEC's ~10 req/s ceiling
                with urllib.request.urlopen(req, timeout=30) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                if cache_key:
                    with open(os.path.join(self.cache_dir, cache_key), "w") as fh:
                        json.dump(data, fh)
                return data
            except Exception as e:  # noqa
                if attempt == 2:
                    print(f"  ! EDGAR request failed for {url}: {e}")
                    return None
                time.sleep(1.0 * (attempt + 1))
        return None

    def _load_ticker_map(self):
        if self._ticker_cik:
            return
        data = self._get_json(self.TICKER_MAP_URL, cache_key="ticker_map.json",
                              host="www.sec.gov")
        if not data:
            raise RuntimeError("Could not load SEC ticker->CIK map.")
        # payload is {"0": {"cik_str":320193,"ticker":"AAPL",...}, ...}
        self._ticker_cik = {row["ticker"].upper(): int(row["cik_str"])
                            for row in data.values()}

    # --- XBRL extraction (pure; tested offline) ---------------------------
    @staticmethod
    def _annual_series(records: list, duration: bool) -> dict:
        """Return {fiscal_year: value} using only full-year 10-K/FY records."""
        out: dict[int, tuple[str, float]] = {}
        for r in records:
            form = r.get("form", "")
            if not form.startswith("10-K") or r.get("fp") != "FY":
                continue
            if duration:
                start, end = r.get("start"), r.get("end")
                if not (start and end):
                    continue
                span = (date.fromisoformat(end) - date.fromisoformat(start)).days
                if not (330 <= span <= 400):     # exclude quarterly / partial YTD
                    continue
            fy, end, val = r.get("fy"), r.get("end"), r.get("val")
            if fy is None or end is None or val is None:
                continue
            # keep the latest-dated record for each fiscal year
            if fy not in out or end > out[fy][0]:
                out[fy] = (end, float(val))
        return {fy: v for fy, (_, v) in out.items()}

    def _extract(self, facts: dict, aliases: list, duration: bool,
                 unit: str = "USD", ns: str = "us-gaap"):
        """Return (latest_value, prior_year_value) for the first matching tag."""
        node = facts.get(ns, {})
        for tag in aliases:
            if tag not in node:
                continue
            units = node[tag].get("units", {})
            recs = units.get(unit)
            if recs is None and units:            # fall back to whatever unit exists
                recs = next(iter(units.values()))
            if not recs:
                continue
            series = self._annual_series(recs, duration)
            if not series:
                continue
            fys = sorted(series)
            latest = series[fys[-1]]
            prev = series[fys[-2]] if len(fys) >= 2 else None
            return latest, prev
        return None, None

    def _build_inputs(self, ticker: str, facts: dict) -> FinancialInputs:
        f = FinancialInputs(ticker=ticker)

        for attr, aliases in DURATION_CONCEPTS.items():
            latest, prev = self._extract(facts, aliases, duration=True)
            setattr(f, attr, latest)
            if attr in ("revenue", "gross_profit", "net_income"):
                setattr(f, f"{attr}_prev", prev)

        for attr, aliases in INSTANT_CONCEPTS.items():
            latest, prev = self._extract(facts, aliases, duration=False)
            if attr == "debt_current":
                f._debt_current = latest          # temp, folded into total_debt
                f._debt_current_prev = prev
                continue
            setattr(f, attr, latest)
            if attr in ("total_assets", "current_assets", "current_liabilities",
                        "long_term_debt"):
                setattr(f, f"{attr}_prev", prev)

        # capex is stored positive by convention (EDGAR reports it positive already
        # for PaymentsToAcquire..., but guard the sign)
        if f.capex is not None:
            f.capex = abs(f.capex)
        if f.dividends_paid is not None:
            f.dividends_paid = abs(f.dividends_paid)

        # total debt = long-term + current portion (EDGAR has no single tag)
        dc = getattr(f, "_debt_current", None)
        if f.long_term_debt is not None or dc is not None:
            f.total_debt = (f.long_term_debt or 0.0) + (dc or 0.0)

        # EBITDA not a GAAP tag -> synthesize from operating income + D&A
        if f.ebit is not None and f.depreciation is not None:
            f.ebitda = f.ebit + f.depreciation

        # historical FCF for DCF growth (oldest..newest), from OCF and capex series
        ocf_series = self._concept_series(facts, DURATION_CONCEPTS["operating_cash_flow"], True)
        capex_series = self._concept_series(facts, DURATION_CONCEPTS["capex"], True)
        if ocf_series and capex_series:
            fcf = []
            for fy in sorted(set(ocf_series) & set(capex_series)):
                fcf.append(ocf_series[fy] - abs(capex_series[fy]))
            f.historical_fcf = fcf

        # shares outstanding from DEI namespace (instant, unit "shares")
        sh_latest, sh_prev = self._extract(
            facts, ["EntityCommonStockSharesOutstanding"], duration=False,
            unit="shares", ns="dei")
        if sh_latest is None:
            sh_latest, sh_prev = self._extract(
                facts, ["CommonStockSharesOutstanding"], duration=False,
                unit="shares", ns="us-gaap")
        f.shares_outstanding = sh_latest
        f.shares_outstanding_prev = sh_prev

        return f

    def _concept_series(self, facts, aliases, duration, unit="USD", ns="us-gaap"):
        node = facts.get(ns, {})
        for tag in aliases:
            if tag in node:
                units = node[tag].get("units", {})
                recs = units.get(unit) or (next(iter(units.values())) if units else None)
                if recs:
                    s = self._annual_series(recs, duration)
                    if s:
                        return s
        return {}

    # --- sector resolution ------------------------------------------------
    @staticmethod
    def sic_to_sector(sic: Optional[int]) -> str:
        if sic is None:
            return "Unknown"
        s = int(sic)
        if 6000 <= s <= 6199 or 6300 <= s <= 6499:
            return "Financials"
        if 6500 <= s <= 6599 or s == 6798:
            return "Real Estate"
        if 6200 <= s <= 6299 or 6700 <= s <= 6799:
            return "Financials"
        if s in range(3570, 3580) or s in range(3670, 3680) or \
           s in range(7370, 7380) or s in range(3661, 3670):
            return "Technology"
        if 2833 <= s <= 2836 or 8000 <= s <= 8099 or 3840 <= s <= 3851:
            return "Health Care"
        if 1300 <= s <= 1399 or 2900 <= s <= 2999 or s == 1311:
            return "Energy"
        if 4900 <= s <= 4999:
            return "Utilities"
        if 4800 <= s <= 4899 or 2700 <= s <= 2799 or 7800 <= s <= 7899:
            return "Communication Services"
        if 2000 <= s <= 2199 or 5200 <= s <= 5999 or 2080 <= s <= 2090:
            return "Consumer"
        if 1000 <= s <= 1499 or 2600 <= s <= 2699 or 2800 <= s <= 2899 or \
           3300 <= s <= 3399:
            return "Materials"
        if 1500 <= s <= 1799 or 3400 <= s <= 3569 or 3700 <= s <= 3799:
            return "Industrials"
        return "Other"

    # --- public entry point ----------------------------------------------
    def fetch(self, ticker: str) -> Optional[FinancialInputs]:
        self._load_ticker_map()
        cik = self._ticker_cik.get(ticker.upper())
        if cik is None:
            print(f"  ! {ticker}: no CIK found in SEC map")
            return None

        facts_payload = self._get_json(
            self.FACTS_URL.format(cik=cik), cache_key=f"facts_{cik}.json")
        if not facts_payload or "facts" not in facts_payload:
            print(f"  ! {ticker}: no company facts")
            return None

        f = self._build_inputs(ticker, facts_payload["facts"])

        # market data + sector
        if self.market_provider is not None:
            md = self.market_provider.get(ticker) or {}
            f.price = md.get("price")
            f.market_cap = md.get("market_cap")
            f.beta = md.get("beta")
            f.dividend_per_share = md.get("dividend_per_share")
            f.analyst_growth = md.get("analyst_growth")
            f.sector = md.get("sector") or f.sector
            f.industry = md.get("industry") or f.industry
            if md.get("shares_outstanding"):     # prefer market source if present
                f.shares_outstanding = md["shares_outstanding"]
        else:
            # no market data -> derive sector from SIC via submissions endpoint
            sub = self._get_json(self.SUBMISSIONS_URL.format(cik=cik),
                                 cache_key=f"sub_{cik}.json")
            if sub:
                f.sector = self.sic_to_sector(sub.get("sic"))
                f.industry = sub.get("sicDescription", "Unknown")

        f.is_financial = f.sector in {"Financials", "Real Estate"}

        # data completeness
        d = asdict(f)
        tracked = [k for k in d if k not in
                   ("ticker", "sector", "industry", "is_financial",
                    "historical_fcf", "data_completeness")]
        present = sum(1 for k in tracked if d[k] is not None)
        f.data_completeness = present / len(tracked)
        return f
