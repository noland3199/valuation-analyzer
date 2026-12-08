"""
valuation_analyzer.py
=====================
A systematic fundamental-analysis engine that computes intrinsic-value,
relative-value, quality, and safety metrics for a universe of companies and
ranks them by a composite score.

Design philosophy
------------------
1. The DATA layer (DataFetcher) is fully decoupled from the CALCULATION layer
   (MetricsCalculator) and the SCORING layer (Scorer). The calculators operate
   on plain `FinancialInputs` dataclasses, so they can be unit-tested with
   synthetic data and never touch the network.
2. Relative metrics (P/E, EV/EBITDA, P/S, P/B, PEG, ROIC, margins) are scored
   by CROSS-SECTIONAL PERCENTILE RANK within the analyzed universe. An absolute
   multiple is meaningless in isolation; a percentile rank against peers is not.
3. Metrics with natural cutoffs (Altman Z, Piotroski F-Score) are scored on
   absolute thresholds.
4. Missing data degrades gracefully: if a metric can't be computed, its weight
   is redistributed across the metrics that *were* computed, and data
   completeness is reported per company.

IMPORTANT LIMITATIONS  (read README.md before trusting any number)
------------------------------------------------------------------
* The automated DCF is a deliberately simplified 2-stage model. A real DCF
  requires judgment about growth, margins, and reinvestment that cannot be
  fully automated. Treat DCF output as a rough screen, not a valuation.
* Banks, insurers, and other financials break EV/EBITDA, Altman Z, ROIC, and
  more. The script flags them; consider excluding or handling them separately.
* yfinance data is free but inconsistent and occasionally wrong. Cross-check
  anything that drives a real decision against primary filings (SEC EDGAR).
* This is an educational screening tool, NOT investment advice.
"""

from __future__ import annotations

import math
import time
import warnings
from dataclasses import dataclass, field, asdict
from typing import Optional

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# Configuration: macro assumptions used by DCF / WACC / DDM.
# These are the levers you should revisit; defaults are reasonable-ish for a
# US large-cap analysis but you MUST sanity-check them against current markets.
# ---------------------------------------------------------------------------
@dataclass
class Config:
    risk_free_rate: float = 0.043        # ~10Y Treasury yield; UPDATE to current
    equity_risk_premium: float = 0.050   # Damodaran-style implied ERP
    terminal_growth: float = 0.025       # long-run GDP-ish; must be < WACC
    projection_years: int = 5            # explicit forecast horizon
    default_tax_rate: float = 0.21       # US statutory; overridden if derivable
    fcf_growth_cap: float = 0.15         # cap on extrapolated growth (sanity)
    fcf_growth_floor: float = -0.05
    default_beta: float = 1.0            # fallback if beta missing
    request_pause: float = 0.4           # seconds between API calls (politeness)


# ---------------------------------------------------------------------------
# Financial inputs: the normalized bundle every calculator consumes.
# The DataFetcher's only job is to populate this from yfinance. Everything
# downstream is pure functions of these fields, so it's all testable offline.
# All monetary values in the reporting currency, most-recent fiscal year unless
# suffixed _prev (prior year, for year-over-year Piotroski checks).
# ---------------------------------------------------------------------------
@dataclass
class FinancialInputs:
    ticker: str
    sector: str = "Unknown"
    industry: str = "Unknown"
    is_financial: bool = False

    # Market data
    price: Optional[float] = None
    market_cap: Optional[float] = None
    shares_outstanding: Optional[float] = None
    shares_outstanding_prev: Optional[float] = None
    beta: Optional[float] = None

    # Income statement
    revenue: Optional[float] = None
    revenue_prev: Optional[float] = None
    gross_profit: Optional[float] = None
    gross_profit_prev: Optional[float] = None
    ebit: Optional[float] = None
    interest_expense: Optional[float] = None
    pretax_income: Optional[float] = None
    tax_expense: Optional[float] = None
    net_income: Optional[float] = None
    net_income_prev: Optional[float] = None
    ebitda: Optional[float] = None

    # Balance sheet
    total_assets: Optional[float] = None
    total_assets_prev: Optional[float] = None
    current_assets: Optional[float] = None
    current_assets_prev: Optional[float] = None
    current_liabilities: Optional[float] = None
    current_liabilities_prev: Optional[float] = None
    total_liabilities: Optional[float] = None
    total_debt: Optional[float] = None
    long_term_debt: Optional[float] = None
    long_term_debt_prev: Optional[float] = None
    cash: Optional[float] = None
    total_equity: Optional[float] = None
    retained_earnings: Optional[float] = None

    # Cash flow
    operating_cash_flow: Optional[float] = None
    capex: Optional[float] = None                 # stored as a positive number
    depreciation: Optional[float] = None
    dividends_paid: Optional[float] = None

    # Per-share / growth
    dividend_per_share: Optional[float] = None
    historical_fcf: list = field(default_factory=list)  # oldest..newest, for CAGR
    analyst_growth: Optional[float] = None        # forward EPS growth if available

    # Bookkeeping
    data_completeness: float = 0.0                # 0..1, fraction of fields present


# ===========================================================================
#  METRICS CALCULATOR  (pure, offline-testable)
# ===========================================================================
class MetricsCalculator:
    def __init__(self, cfg: Config):
        self.cfg = cfg

    # --- small helpers -----------------------------------------------------
    @staticmethod
    def _safe_div(a, b):
        if a is None or b is None or b == 0:
            return None
        return a / b

    def _effective_tax_rate(self, f: FinancialInputs) -> float:
        if f.tax_expense is not None and f.pretax_income not in (None, 0):
            r = f.tax_expense / f.pretax_income
            if 0 <= r <= 0.6:          # ignore nonsense (refunds, tiny bases)
                return r
        return self.cfg.default_tax_rate

    # --- capital-structure primitives -------------------------------------
    def free_cash_flow(self, f: FinancialInputs) -> Optional[float]:
        if f.operating_cash_flow is None or f.capex is None:
            return None
        return f.operating_cash_flow - f.capex

    def wacc(self, f: FinancialInputs) -> Optional[float]:
        """Weighted average cost of capital via CAPM cost of equity."""
        beta = f.beta if f.beta is not None else self.cfg.default_beta
        cost_equity = self.cfg.risk_free_rate + beta * self.cfg.equity_risk_premium

        e = f.market_cap
        d = f.total_debt or 0.0
        if e is None or (e + d) == 0:
            return None

        # after-tax cost of debt
        if d > 0 and f.interest_expense:
            pretax_kd = abs(f.interest_expense) / d
            pretax_kd = min(pretax_kd, 0.15)      # clamp data glitches
        else:
            pretax_kd = self.cfg.risk_free_rate + 0.01
        kd_after_tax = pretax_kd * (1 - self._effective_tax_rate(f))

        w_e = e / (e + d)
        w_d = d / (e + d)
        w = w_e * cost_equity + w_d * kd_after_tax
        # keep WACC in a sane band so terminal-value math doesn't explode
        return min(max(w, self.cfg.terminal_growth + 0.01, 0.04), 0.20)

    def invested_capital(self, f: FinancialInputs) -> Optional[float]:
        if f.total_debt is not None and f.total_equity is not None:
            ic = f.total_debt + f.total_equity - (f.cash or 0.0)
            return ic if ic > 0 else None
        return None

    def nopat(self, f: FinancialInputs) -> Optional[float]:
        if f.ebit is None:
            return None
        return f.ebit * (1 - self._effective_tax_rate(f))

    # --- 1. INTRINSIC VALUE: simplified 2-stage DCF ------------------------
    def dcf_margin_of_safety(self, f: FinancialInputs) -> Optional[float]:
        """
        Returns (intrinsic_value_per_share - price) / price.
        Positive => model thinks it's undervalued. This is a CRUDE 2-stage FCF
        model; see README caveats.
        """
        fcf0 = self.free_cash_flow(f)
        w = self.wacc(f)
        if fcf0 is None or fcf0 <= 0 or w is None or f.shares_outstanding in (None, 0):
            return None

        # Stage-1 growth: prefer analyst estimate, else historical FCF CAGR, clamped.
        g = f.analyst_growth
        if g is None and len(f.historical_fcf) >= 2 and f.historical_fcf[0] > 0:
            years = len(f.historical_fcf) - 1
            g = (f.historical_fcf[-1] / f.historical_fcf[0]) ** (1 / years) - 1
        if g is None:
            g = self.cfg.terminal_growth
        g = min(max(g, self.cfg.fcf_growth_floor), self.cfg.fcf_growth_cap)

        tg = self.cfg.terminal_growth
        pv = 0.0
        fcf = fcf0
        for t in range(1, self.cfg.projection_years + 1):
            fcf *= (1 + g)
            pv += fcf / ((1 + w) ** t)

        terminal_fcf = fcf * (1 + tg)
        terminal_value = terminal_fcf / (w - tg)
        pv += terminal_value / ((1 + w) ** self.cfg.projection_years)

        # enterprise -> equity value
        equity_value = pv - (f.total_debt or 0.0) + (f.cash or 0.0)
        intrinsic_per_share = equity_value / f.shares_outstanding
        if f.price in (None, 0):
            return None
        return (intrinsic_per_share - f.price) / f.price

    # --- 2. DIVIDEND DISCOUNT (Gordon growth) ------------------------------
    def ddm_margin_of_safety(self, f: FinancialInputs) -> Optional[float]:
        if not f.dividend_per_share or f.dividend_per_share <= 0 or f.price in (None, 0):
            return None
        w = self.wacc(f)
        if w is None:
            return None
        g = min(self.cfg.terminal_growth, w - 0.005)   # must stay below required return
        d1 = f.dividend_per_share * (1 + g)
        fair = d1 / (w - g)
        return (fair - f.price) / f.price

    # --- 3. RESIDUAL INCOME / EVA -----------------------------------------
    def eva(self, f: FinancialInputs) -> Optional[float]:
        nop = self.nopat(f)
        ic = self.invested_capital(f)
        w = self.wacc(f)
        if nop is None or ic is None or w is None:
            return None
        return nop - ic * w      # >0 means value created above cost of capital

    def eva_margin(self, f: FinancialInputs) -> Optional[float]:
        """EVA scaled by revenue, for cross-company comparability."""
        e = self.eva(f)
        return self._safe_div(e, f.revenue)

    # --- 4. RELATIVE MULTIPLES --------------------------------------------
    def pe(self, f):  # noqa
        return self._safe_div(f.market_cap, f.net_income) if (f.net_income or 0) > 0 else None

    def pb(self, f):
        return self._safe_div(f.market_cap, f.total_equity) if (f.total_equity or 0) > 0 else None

    def ps(self, f):
        return self._safe_div(f.market_cap, f.revenue)

    def ev(self, f):
        if f.market_cap is None:
            return None
        return f.market_cap + (f.total_debt or 0.0) - (f.cash or 0.0)

    def ev_ebitda(self, f):
        ev = self.ev(f)
        return self._safe_div(ev, f.ebitda) if (f.ebitda or 0) > 0 else None

    def peg(self, f):
        pe = self.pe(f)
        g = f.analyst_growth
        if pe is None or g is None or g <= 0:
            return None
        return pe / (g * 100)     # g as decimal -> percentage points

    # --- 5. QUALITY: ROIC, margins ----------------------------------------
    def roic(self, f):
        return self._safe_div(self.nopat(f), self.invested_capital(f))

    def roic_wacc_spread(self, f):
        r, w = self.roic(f), self.wacc(f)
        if r is None or w is None:
            return None
        return r - w              # the "is the moat real" number

    def gross_margin(self, f):
        return self._safe_div(f.gross_profit, f.revenue)

    def operating_margin(self, f):
        return self._safe_div(f.ebit, f.revenue)

    # --- 6. OWNER EARNINGS (Buffett) --------------------------------------
    def owner_earnings(self, f):
        """
        Net income + D&A - maintenance capex.
        We approximate maintenance capex as min(capex, depreciation): the idea
        being that spending above depreciation is largely growth capex. This is
        an approximation Buffett himself calls a guess.
        """
        if f.net_income is None or f.depreciation is None or f.capex is None:
            return None
        maint_capex = min(f.capex, f.depreciation)
        return f.net_income + f.depreciation - maint_capex

    def owner_earnings_yield(self, f):
        oe = self.owner_earnings(f)
        return self._safe_div(oe, f.market_cap)

    # --- 7. PIOTROSKI F-SCORE (0..9) --------------------------------------
    def piotroski(self, f: FinancialInputs) -> Optional[int]:
        score, checkable = 0, 0

        def roa(ni, ta):
            return self._safe_div(ni, ta)

        # Profitability
        if f.net_income is not None:
            checkable += 1; score += 1 if f.net_income > 0 else 0
        r_now = roa(f.net_income, f.total_assets)
        if r_now is not None:
            checkable += 1; score += 1 if r_now > 0 else 0
        if f.operating_cash_flow is not None:
            checkable += 1; score += 1 if f.operating_cash_flow > 0 else 0
        if f.operating_cash_flow is not None and f.net_income is not None:
            checkable += 1; score += 1 if f.operating_cash_flow > f.net_income else 0

        # Leverage / liquidity / dilution
        ltd_ratio_now = self._safe_div(f.long_term_debt, f.total_assets)
        ltd_ratio_prev = self._safe_div(f.long_term_debt_prev, f.total_assets_prev)
        if ltd_ratio_now is not None and ltd_ratio_prev is not None:
            checkable += 1; score += 1 if ltd_ratio_now < ltd_ratio_prev else 0
        cr_now = self._safe_div(f.current_assets, f.current_liabilities)
        cr_prev = self._safe_div(f.current_assets_prev, f.current_liabilities_prev)
        if cr_now is not None and cr_prev is not None:
            checkable += 1; score += 1 if cr_now > cr_prev else 0
        if f.shares_outstanding is not None and f.shares_outstanding_prev is not None:
            checkable += 1; score += 1 if f.shares_outstanding <= f.shares_outstanding_prev else 0

        # Operating efficiency
        gm_now = self.gross_margin(f)
        gm_prev = self._safe_div(f.gross_profit_prev, f.revenue_prev)
        if gm_now is not None and gm_prev is not None:
            checkable += 1; score += 1 if gm_now > gm_prev else 0
        at_now = self._safe_div(f.revenue, f.total_assets)
        at_prev = self._safe_div(f.revenue_prev, f.total_assets_prev)
        if at_now is not None and at_prev is not None:
            checkable += 1; score += 1 if at_now > at_prev else 0

        if checkable == 0:
            return None
        # scale to the full 9-point range if some checks were unavailable
        return round(score * 9 / checkable)

    # --- 8. ALTMAN Z-SCORE -------------------------------------------------
    def altman_z(self, f: FinancialInputs) -> Optional[float]:
        """
        Original Z for manufacturers. For non-manufacturers the Z''-score is
        more appropriate; we pick based on the is_financial / sector flag.
        Financials: Altman is not meaningful -> return None.
        """
        if f.is_financial:
            return None
        ta = f.total_assets
        if not ta:
            return None
        wc = None
        if f.current_assets is not None and f.current_liabilities is not None:
            wc = f.current_assets - f.current_liabilities
        x1 = self._safe_div(wc, ta)
        x2 = self._safe_div(f.retained_earnings, ta)
        x3 = self._safe_div(f.ebit, ta)
        x4 = self._safe_div(f.market_cap, f.total_liabilities)
        x5 = self._safe_div(f.revenue, ta)
        if None in (x1, x2, x3, x4):
            return None
        if x5 is None:  # Z''-score variant (no sales/TA term)
            return 6.56 * x1 + 3.26 * x2 + 6.72 * x3 + 1.05 * x4
        return 1.2 * x1 + 1.4 * x2 + 3.3 * x3 + 0.6 * x4 + 1.0 * x5

    # --- master: compute everything into a flat dict -----------------------
    def compute_all(self, f: FinancialInputs) -> dict:
        return {
            "ticker": f.ticker,
            "sector": f.sector,
            "is_financial": f.is_financial,
            "price": f.price,
            "data_completeness": round(f.data_completeness, 2),
            # intrinsic
            "dcf_mos": self.dcf_margin_of_safety(f),
            "ddm_mos": self.ddm_margin_of_safety(f),
            "eva_margin": self.eva_margin(f),
            # relative (lower is cheaper for the first five)
            "pe": self.pe(f),
            "pb": self.pb(f),
            "ps": self.ps(f),
            "ev_ebitda": self.ev_ebitda(f),
            "peg": self.peg(f),
            # quality
            "roic": self.roic(f),
            "roic_wacc_spread": self.roic_wacc_spread(f),
            "gross_margin": self.gross_margin(f),
            "operating_margin": self.operating_margin(f),
            "owner_earnings_yield": self.owner_earnings_yield(f),
            # safety
            "piotroski": self.piotroski(f),
            "altman_z": self.altman_z(f),
        }


# ===========================================================================
#  SCORER  (cross-sectional; turns raw metrics into a 0-100 composite)
# ===========================================================================
class Scorer:
    """
    Scores a whole universe together, because relative metrics only mean
    something in context. Each pillar (value / quality / safety) is scored
    independently then blended with configurable weights.
    """

    # metric -> (pillar, direction) ; direction=+1 higher is better, -1 lower is better
    METRIC_SPEC = {
        "dcf_mos":            ("value",  +1),
        "ddm_mos":            ("value",  +1),
        "eva_margin":         ("value",  +1),
        "pe":                 ("value",  -1),
        "pb":                 ("value",  -1),
        "ps":                 ("value",  -1),
        "ev_ebitda":          ("value",  -1),
        "peg":                ("value",  -1),
        "roic":               ("quality", +1),
        "roic_wacc_spread":   ("quality", +1),
        "gross_margin":       ("quality", +1),
        "operating_margin":   ("quality", +1),
        "owner_earnings_yield": ("quality", +1),
        "piotroski":          ("safety", +1),
        "altman_z":           ("safety", +1),
    }

    PILLAR_WEIGHTS = {"value": 0.40, "quality": 0.40, "safety": 0.20}

    def __init__(self, pillar_weights: dict | None = None):
        if pillar_weights:
            self.PILLAR_WEIGHTS = pillar_weights

    @staticmethod
    def _winsorized_percentile(series: pd.Series, direction: int) -> pd.Series:
        """
        Convert a raw metric column into a 0-100 percentile rank.
        Winsorize at 2.5/97.5 pct first so a single outlier (common in
        yfinance data) doesn't compress everyone else.
        """
        s = series.astype(float).copy()
        if s.notna().sum() < 3:
            return pd.Series(np.nan, index=s.index)
        lo, hi = s.quantile(0.025), s.quantile(0.975)
        s = s.clip(lo, hi)
        pct = s.rank(pct=True) * 100.0
        return pct if direction > 0 else (100.0 - pct)

    def _percentile_within_groups(self, df: pd.DataFrame, metric: str,
                                  direction: int, group_col: str,
                                  min_group: int) -> pd.Series:
        """
        Percentile-rank a metric WITHIN each group (e.g. sector). Groups with
        fewer than `min_group` companies that actually have the metric fall
        back to the universe-wide percentile, so a lone utility isn't scored
        against itself and handed a 100.
        """
        universe = self._winsorized_percentile(df[metric], direction)
        result = pd.Series(np.nan, index=df.index, dtype=float)
        for _, idx in df.groupby(group_col).groups.items():
            sub = df.loc[idx, metric]
            if sub.notna().sum() >= min_group:
                result.loc[idx] = self._winsorized_percentile(sub, direction)
            else:
                result.loc[idx] = universe.loc[idx]
        return result

    def score_universe(self, rows: list[dict], sector_relative: bool = False,
                       min_sector_size: int = 4) -> pd.DataFrame:
        df = pd.DataFrame(rows).set_index("ticker")
        if "sector" not in df.columns:
            df["sector"] = "Unknown"

        # per-metric percentile columns (universe-wide or sector-relative)
        pillar_scores = {p: [] for p in self.PILLAR_WEIGHTS}
        for metric, (pillar, direction) in self.METRIC_SPEC.items():
            if metric not in df.columns:
                continue
            if sector_relative:
                col = self._percentile_within_groups(
                    df, metric, direction, "sector", min_sector_size)
            else:
                col = self._winsorized_percentile(df[metric], direction)
            df[f"{metric}__score"] = col
            pillar_scores[pillar].append(f"{metric}__score")

        # pillar = mean of available metric scores (missing metrics simply drop out)
        for pillar, cols in pillar_scores.items():
            if cols:
                df[f"pillar_{pillar}"] = df[cols].mean(axis=1, skipna=True)
            else:
                df[f"pillar_{pillar}"] = np.nan

        # composite = weighted mean of available pillars, weights renormalized
        def _composite(r):
            num, den = 0.0, 0.0
            for pillar, w in self.PILLAR_WEIGHTS.items():
                v = r.get(f"pillar_{pillar}")
                if v is not None and not (isinstance(v, float) and math.isnan(v)):
                    num += w * v
                    den += w
            return num / den if den else np.nan

        df["composite"] = df.apply(_composite, axis=1)

        # a data-confidence haircut: penalize thin data so we don't rank a
        # company #1 on the strength of three lucky fields
        df["composite_adj"] = df["composite"] * (0.7 + 0.3 * df["data_completeness"])

        df["rank"] = df["composite_adj"].rank(ascending=False, method="min")

        # within-sector rank is meaningful in both modes, but it's the headline
        # number when scoring sector-relative ("best tech name vs other tech")
        df["sector_rank"] = (df.groupby("sector")["composite_adj"]
                             .rank(ascending=False, method="min"))
        df["scoring_mode"] = "sector_relative" if sector_relative else "universe"
        return df.sort_values("composite_adj", ascending=False)

    @staticmethod
    def label(score: float) -> str:
        if score is None or (isinstance(score, float) and math.isnan(score)):
            return "Insufficient data"
        if score >= 75: return "Strong candidate"
        if score >= 60: return "Above average"
        if score >= 40: return "Average"
        if score >= 25: return "Below average"
        return "Weak"


# ===========================================================================
#  MARKET DATA HELPER
#  EDGAR has no prices, so the hybrid EDGAR path uses this to supply the
#  market-derived fields (price, market cap, beta, dividend, sector).
# ===========================================================================
class YFinanceMarketData:
    """Lightweight market-data provider: just the price-derived fields."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        try:
            import yfinance  # noqa
            self.yf = yfinance
        except ImportError as e:
            raise ImportError("yfinance required for market data: pip install yfinance") from e

    def get(self, ticker: str) -> dict:
        try:
            info = self.yf.Ticker(ticker).info or {}
        except Exception as e:  # noqa
            print(f"  ! {ticker}: market data fetch failed ({e})")
            return {}
        return {
            "price": info.get("currentPrice") or info.get("regularMarketPrice"),
            "market_cap": info.get("marketCap"),
            "shares_outstanding": info.get("sharesOutstanding"),
            "beta": info.get("beta"),
            "dividend_per_share": info.get("dividendRate"),
            "analyst_growth": info.get("earningsGrowth"),
            "sector": info.get("sector"),
            "industry": info.get("industry"),
        }


# ===========================================================================
#  YFINANCE DATA SOURCE  (network-touching; needs `pip install yfinance`)
# ===========================================================================
class YFinanceSource:
    """
    Wraps yfinance and normalizes its messy output into FinancialInputs.
    Every extraction is defensive: yfinance changes field names and returns
    partial frames constantly, so we try multiple aliases and never assume.
    """

    FINANCIAL_SECTORS = {"Financial Services", "Financials", "Bank", "Insurance"}

    def __init__(self, cfg: Config):
        self.cfg = cfg
        try:
            import yfinance  # noqa
            self.yf = yfinance
        except ImportError as e:
            raise ImportError(
                "yfinance is required at runtime: pip install yfinance"
            ) from e

    # try a list of candidate row labels against a statement DataFrame
    @staticmethod
    def _row(df: pd.DataFrame, names: list[str], col_index: int = 0) -> Optional[float]:
        if df is None or df.empty:
            return None
        for n in names:
            if n in df.index:
                try:
                    val = df.loc[n].iloc[col_index]
                    if pd.notna(val):
                        return float(val)
                except (IndexError, KeyError):
                    continue
        return None

    def fetch(self, ticker: str) -> Optional[FinancialInputs]:
        try:
            t = self.yf.Ticker(ticker)
            info = t.info or {}
            inc = t.income_stmt
            bs = t.balance_sheet
            cf = t.cashflow
        except Exception as e:  # noqa
            print(f"  ! {ticker}: fetch failed ({e})")
            return None

        f = FinancialInputs(ticker=ticker)
        f.sector = info.get("sector", "Unknown")
        f.industry = info.get("industry", "Unknown")
        f.is_financial = f.sector in self.FINANCIAL_SECTORS

        # --- market ---
        f.price = info.get("currentPrice") or info.get("regularMarketPrice")
        f.market_cap = info.get("marketCap")
        f.shares_outstanding = info.get("sharesOutstanding")
        f.beta = info.get("beta")
        f.analyst_growth = info.get("earningsGrowth")  # decimal, may be None
        f.dividend_per_share = info.get("dividendRate")

        # --- income statement (col 0 = latest, col 1 = prior) ---
        f.revenue = self._row(inc, ["Total Revenue", "TotalRevenue", "Revenue"])
        f.revenue_prev = self._row(inc, ["Total Revenue", "TotalRevenue"], 1)
        f.gross_profit = self._row(inc, ["Gross Profit", "GrossProfit"])
        f.gross_profit_prev = self._row(inc, ["Gross Profit", "GrossProfit"], 1)
        f.ebit = self._row(inc, ["EBIT", "Operating Income", "OperatingIncome"])
        f.ebitda = self._row(inc, ["EBITDA", "Normalized EBITDA"])
        f.interest_expense = self._row(inc, ["Interest Expense", "InterestExpense"])
        f.pretax_income = self._row(inc, ["Pretax Income", "Income Before Tax"])
        f.tax_expense = self._row(inc, ["Tax Provision", "Income Tax Expense"])
        f.net_income = self._row(inc, ["Net Income", "NetIncome",
                                       "Net Income Common Stockholders"])
        f.net_income_prev = self._row(inc, ["Net Income", "NetIncome"], 1)

        # --- balance sheet ---
        f.total_assets = self._row(bs, ["Total Assets", "TotalAssets"])
        f.total_assets_prev = self._row(bs, ["Total Assets", "TotalAssets"], 1)
        f.current_assets = self._row(bs, ["Current Assets", "Total Current Assets"])
        f.current_assets_prev = self._row(bs, ["Current Assets", "Total Current Assets"], 1)
        f.current_liabilities = self._row(bs, ["Current Liabilities",
                                               "Total Current Liabilities"])
        f.current_liabilities_prev = self._row(bs, ["Current Liabilities",
                                                    "Total Current Liabilities"], 1)
        f.total_liabilities = self._row(bs, ["Total Liabilities Net Minority Interest",
                                             "Total Liab", "Total Liabilities"])
        f.total_debt = self._row(bs, ["Total Debt", "TotalDebt"])
        f.long_term_debt = self._row(bs, ["Long Term Debt", "LongTermDebt"])
        f.long_term_debt_prev = self._row(bs, ["Long Term Debt", "LongTermDebt"], 1)
        f.cash = self._row(bs, ["Cash And Cash Equivalents",
                                "Cash Cash Equivalents And Short Term Investments"])
        f.total_equity = self._row(bs, ["Stockholders Equity",
                                        "Total Stockholder Equity",
                                        "Common Stock Equity"])
        f.retained_earnings = self._row(bs, ["Retained Earnings", "RetainedEarnings"])

        # --- cash flow ---
        f.operating_cash_flow = self._row(cf, ["Operating Cash Flow",
                                               "Total Cash From Operating Activities"])
        capex = self._row(cf, ["Capital Expenditure", "CapitalExpenditures"])
        f.capex = abs(capex) if capex is not None else None
        f.depreciation = self._row(cf, ["Depreciation And Amortization",
                                        "Depreciation Amortization Depletion"])
        div = self._row(cf, ["Cash Dividends Paid", "Common Stock Dividend Paid"])
        f.dividends_paid = abs(div) if div is not None else None

        # historical FCF for CAGR (oldest..newest)
        if cf is not None and not cf.empty:
            ocf_series, capex_series = None, None
            for name in ["Operating Cash Flow", "Total Cash From Operating Activities"]:
                if name in cf.index:
                    ocf_series = cf.loc[name]; break
            for name in ["Capital Expenditure", "CapitalExpenditures"]:
                if name in cf.index:
                    capex_series = cf.loc[name]; break
            if ocf_series is not None and capex_series is not None:
                fcf_hist = (ocf_series + capex_series).dropna()  # capex is negative
                f.historical_fcf = list(fcf_hist.values[::-1])   # oldest..newest

        # shares prior year (dilution check) - best-effort
        try:
            sh = t.get_shares_full(start="2019-01-01")
            if sh is not None and len(sh) > 1:
                f.shares_outstanding_prev = float(sh.iloc[0])
        except Exception:  # noqa
            pass

        # data completeness score
        d = asdict(f)
        tracked = [k for k in d if k not in
                   ("ticker", "sector", "industry", "is_financial",
                    "historical_fcf", "data_completeness")]
        present = sum(1 for k in tracked if d[k] is not None)
        f.data_completeness = present / len(tracked)
        return f


# backward-compatible alias (the class was renamed from DataFetcher)
DataFetcher = YFinanceSource


# ===========================================================================
#  ORCHESTRATOR
# ===========================================================================
def build_source(source: str, cfg: Config, edgar_user_agent: str | None = None):
    """
    Factory for a data source.
      "yfinance" -> YFinanceSource (fundamentals + market data from yfinance)
      "edgar"    -> EdgarSource, fundamentals only (market metrics come back empty)
      "hybrid"   -> EdgarSource fundamentals + yfinance market data  [recommended]
    """
    source = source.lower()
    if source == "yfinance":
        return YFinanceSource(cfg)
    if source in ("edgar", "hybrid"):
        from edgar_source import EdgarSource
        if not edgar_user_agent:
            raise ValueError(
                "EDGAR requires edgar_user_agent='Your Name you@example.com' "
                "(SEC fair-access policy).")
        market = YFinanceMarketData(cfg) if source == "hybrid" else None
        return EdgarSource(cfg, user_agent=edgar_user_agent, market_provider=market)
    raise ValueError(f"Unknown source '{source}'. Use yfinance | edgar | hybrid.")


def analyze_universe(tickers: list[str], cfg: Config | None = None,
                     pillar_weights: dict | None = None,
                     source: str = "yfinance",
                     sector_relative: bool = False,
                     min_sector_size: int = 4,
                     edgar_user_agent: str | None = None) -> pd.DataFrame:
    cfg = cfg or Config()
    data_source = build_source(source, cfg, edgar_user_agent)
    calc = MetricsCalculator(cfg)

    rows = []
    print(f"Analyzing {len(tickers)} companies via '{source}' "
          f"({'sector-relative' if sector_relative else 'universe-wide'} scoring)...")
    for i, tk in enumerate(tickers, 1):
        print(f"[{i}/{len(tickers)}] {tk}")
        f = data_source.fetch(tk)
        if f is None:
            continue
        rows.append(calc.compute_all(f))
        time.sleep(cfg.request_pause)

    if not rows:
        raise RuntimeError("No data fetched for any ticker.")

    scored = Scorer(pillar_weights).score_universe(
        rows, sector_relative=sector_relative, min_sector_size=min_sector_size)
    scored["recommendation"] = scored["composite_adj"].apply(Scorer.label)
    return scored


def main():
    # S&P 100 tickers (edit freely). Kept short here; full list in README.
    sp100_sample = [
        "AAPL", "MSFT", "AMZN", "GOOGL", "META", "NVDA", "JPM", "JNJ",
        "V", "PG", "HD", "MA", "XOM", "KO", "PEP", "COST", "WMT", "DIS",
    ]
    cfg = Config()

    # ---- choose your configuration --------------------------------------
    # source:  "yfinance" | "edgar" | "hybrid"
    # hybrid = SEC-EDGAR fundamentals + yfinance market data (most reliable).
    # For EDGAR/hybrid, set a real contact string per SEC policy:
    SOURCE = "yfinance"
    EDGAR_UA = "Your Name your.email@example.com"
    SECTOR_RELATIVE = True   # rank tech-vs-tech instead of tech-vs-utilities
    # ---------------------------------------------------------------------

    result = analyze_universe(
        sp100_sample, cfg,
        source=SOURCE,
        sector_relative=SECTOR_RELATIVE,
        edgar_user_agent=EDGAR_UA,
    )

    cols = ["sector", "sector_rank", "rank", "recommendation", "composite_adj",
            "pillar_value", "pillar_quality", "pillar_safety",
            "roic_wacc_spread", "piotroski", "data_completeness"]
    display = result[cols].round(2)
    pd.set_option("display.max_rows", None, "display.width", 220)
    print("\n" + "=" * 100)
    mode = "SECTOR-RELATIVE" if SECTOR_RELATIVE else "UNIVERSE-WIDE"
    print(f"RANKED RESULTS ({mode})  composite_adj 0-100, higher = more attractive")
    print("=" * 100)
    # print grouped by sector for readability when sector-relative
    if SECTOR_RELATIVE:
        for sector, grp in display.sort_values(["sector", "sector_rank"]).groupby("sector"):
            print(f"\n--- {sector} ---")
            print(grp.drop(columns=["sector"]).to_string())
    else:
        print(display.to_string())

    result.to_csv("valuation_results.csv")
    print("\nFull metric detail written to valuation_results.csv")
    print("\nReminder: this is a systematic screen, not investment advice. "
          "Verify anything actionable against primary filings.")


if __name__ == "__main__":
    main()
