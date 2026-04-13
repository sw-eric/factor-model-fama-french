"""
portfolio_analyzer.py
=====================
High-level analysis functions that tie together data loading, factor modelling,
and performance metrics for individual tickers and multi-portfolio comparisons.

This module is the main user-facing interface: pass in tickers, get back
factor attribution tables and FamaFrenchModel objects ready for charting.

HOW FACTOR ATTRIBUTION WORKS IN PRACTICE
-----------------------------------------
A quant risk team at a hedge fund runs this exact analysis every month for
every portfolio manager in the fund:

  1. Get the PM's monthly P&L (our `excess_returns`)
  2. Run the factor regression
  3. Report: "Your 8% return this year consisted of:
     - 5.2% from market beta (the market was up, and you held it)
     - 1.1% from value factor (you own cheap stocks)
     - 0.3% from small-cap factor
     - 1.4% genuine alpha (statistically significant at 95%)"
  4. The PM only gets credit (and a bonus) for the alpha portion.
     The beta portion could have been replicated with cheap ETFs.

This is exactly why the Fama-French framework matters to hedge fund careers.
"""

import warnings

import numpy  as np
import pandas as pd

from .data_loader  import FactorDataLoader
from .factor_model import FamaFrenchModel


class PortfolioAnalyzer:
    """
    Analyzes a portfolio or weighted combination of ETFs using factor models.

    Parameters
    ----------
    tickers_and_weights : dict
        Map of ticker → portfolio weight (weights should sum to 1).
        Examples:
          {'SPY': 1.0}               → Single ETF analysis
          {'SPY': 0.6, 'QQQ': 0.4}  → Blended portfolio
    start_date, end_date : str  ('YYYY-MM-DD')
    """

    def __init__(
        self,
        tickers_and_weights: dict,
        start_date:          str,
        end_date:            str,
    ):
        self.tickers_and_weights = tickers_and_weights
        self.start_date          = start_date
        self.end_date            = end_date
        self.loader              = FactorDataLoader()

        # Cache factor data to avoid re-downloading for each ticker
        self._factors_cache      = {}

    def _get_factors(self, model: str = "5factor_plus_momentum") -> pd.DataFrame:
        if model not in self._factors_cache:
            self._factors_cache[model] = self.loader.get_combined_factors(
                self.start_date, self.end_date, model=model
            )
        return self._factors_cache[model]

    # ------------------------------------------------------------------
    # Portfolio return computation
    # ------------------------------------------------------------------

    def compute_portfolio_returns(self) -> pd.Series:
        """
        Download individual ticker returns and compute the weighted portfolio return.

        Weighted portfolio return:
            R_portfolio = sum_i (w_i * R_i)

        where w_i is the weight and R_i is the monthly return of ticker i.

        For a single-ticker analysis (weight = 1.0), this is just that ticker's
        monthly return.

        Returns
        -------
        pd.Series
            Monthly portfolio returns.
        """
        factors   = self._get_factors()
        rf_series = factors["RF"]

        all_returns = []
        for ticker, weight in self.tickers_and_weights.items():
            ret, _ = self.loader.download_portfolio_returns(
                ticker, rf_series, self.start_date, self.end_date
            )
            if ret is not None:
                all_returns.append(ret * weight)

        if not all_returns:
            raise ValueError("No valid return data found for any ticker.")

        portfolio_ret = pd.concat(all_returns, axis=1).sum(axis=1)
        portfolio_ret.name = "Portfolio"
        return portfolio_ret

    # ------------------------------------------------------------------
    # Analyze a single ticker
    # ------------------------------------------------------------------

    def analyze_single_ticker(
        self,
        ticker: str,
        model:  str = "5factor_plus_momentum",
    ) -> FamaFrenchModel:
        """
        Run the full factor model analysis for a single ticker.

        Downloads data, aligns it with factor data, runs the OLS regression,
        and returns a FamaFrenchModel object ready for reporting and charting.

        Parameters
        ----------
        ticker : str
            Yahoo Finance ticker symbol.
        model : str
            Factor model to use ('3factor', '5factor', '5factor_plus_momentum').

        Returns
        -------
        FamaFrenchModel
            Fitted model with all computed attributes.
        """
        print(f"\nAnalyzing {ticker} using {model} model ...")
        factors   = self._get_factors(model)
        rf_series = factors["RF"]

        factor_cols = [c for c in factors.columns if c != "RF"]

        ret, exc_ret = self.loader.download_portfolio_returns(
            ticker, rf_series, self.start_date, self.end_date
        )

        if exc_ret is None or len(exc_ret) < 24:
            print(f"  WARNING: Insufficient data for {ticker}. Skipping.")
            return None

        model_label = {
            "3factor":             "3-Factor",
            "5factor":             "5-Factor",
            "5factor_plus_momentum": "5-Factor + Momentum",
        }.get(model, model)

        ff_model = FamaFrenchModel(
            excess_returns = exc_ret,
            factor_df      = factors[factor_cols],
            model_name     = model_label,
            ticker         = ticker,
        )
        ff_model.run_regression()
        return ff_model

    # ------------------------------------------------------------------
    # Compare multiple portfolios
    # ------------------------------------------------------------------

    def compare_portfolios(
        self,
        ticker_list: list,
        model:       str = "5factor_plus_momentum",
    ) -> pd.DataFrame:
        """
        Run factor analysis on each ticker and return a side-by-side comparison.

        This produces the standard "factor attribution table" used by risk
        teams to compare portfolio managers: who is generating genuine alpha
        vs. who is just buying market risk?

        Returns
        -------
        pd.DataFrame
            One row per ticker. Columns:
            Ticker, Alpha (ann.%), Alpha T-stat, Mkt Beta, SMB Beta, HML Beta,
            RMW Beta, CMA Beta, Mom Beta, R², Info Ratio, Sharpe, N months
        """
        factors   = self._get_factors(model)
        rf_series = factors["RF"]
        rows      = []

        for ticker in ticker_list:
            print(f"  Analyzing {ticker} ...", end=" ", flush=True)
            ret, exc_ret = self.loader.download_portfolio_returns(
                ticker, rf_series, self.start_date, self.end_date
            )

            if exc_ret is None or len(exc_ret) < 24:
                print("SKIPPED (insufficient data)")
                continue

            factor_cols = [c for c in factors.columns if c != "RF"]
            ff = FamaFrenchModel(
                excess_returns = exc_ret,
                factor_df      = factors[factor_cols],
                model_name     = model,
                ticker         = ticker,
            )
            ff.run_regression()

            alpha    = ff.get_alpha()
            loadings = ff.get_factor_loadings()
            r2_info  = ff.get_r_squared()
            ir       = ff.information_ratio()

            # Annualized Sharpe of excess returns
            ann_sharpe = (
                exc_ret.mean() * 12 / (exc_ret.std() * np.sqrt(12))
                if exc_ret.std() > 0 else 0.0
            )

            row = {
                "Ticker":          ticker,
                "Alpha (ann.%)":   round(alpha["annualized_alpha"] * 100, 3),
                "Alpha T-stat":    alpha["t_stat"],
                "Alpha Sig.":      "*" if alpha["is_significant"] else "",
                "Mkt Beta":        loadings.get("Mkt-RF", {}).get("loading", np.nan),
                "SMB Beta":        loadings.get("SMB",    {}).get("loading", np.nan),
                "HML Beta":        loadings.get("HML",    {}).get("loading", np.nan),
                "RMW Beta":        loadings.get("RMW",    {}).get("loading", np.nan),
                "CMA Beta":        loadings.get("CMA",    {}).get("loading", np.nan),
                "Mom Beta":        loadings.get("Mom",    {}).get("loading", np.nan),
                "R²":              r2_info["r_squared"],
                "Info Ratio":      ir,
                "Sharpe":          round(ann_sharpe, 3),
                "N months":        r2_info["n_observations"],
            }
            rows.append(row)
            print("done")

        return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Pre-configured standalone analysis functions
# ---------------------------------------------------------------------------

def _default_analyzer(tickers, start="2010-01-01", end="2023-12-31"):
    """Create a PortfolioAnalyzer for a single or multiple tickers."""
    weights = {t: 1.0 / len(tickers) for t in tickers}
    return PortfolioAnalyzer(weights, start_date=start, end_date=end)


def analyze_spy(start: str = "2010-01-01", end: str = "2023-12-31") -> FamaFrenchModel:
    """
    Run factor analysis on SPY (S&P 500 ETF).

    Expected results:
      - Market beta ≈ 1.0    (it IS the market)
      - SMB beta    ≈ 0      (market-cap weighted → large-cap dominated)
      - HML beta    ≈ 0      (blend of value and growth)
      - Alpha       ≈ 0      (passive ETF, no active management)
      - R²          ≈ 0.99   (almost perfectly explained by market factor alone)

    SPY is the benchmark. Any fund that can't beat SPY's factor-adjusted return
    is destroying value after fees.
    """
    analyzer = _default_analyzer(["SPY"], start, end)
    return analyzer.analyze_single_ticker("SPY")


def analyze_qqq(start: str = "2010-01-01", end: str = "2023-12-31") -> FamaFrenchModel:
    """
    Run factor analysis on QQQ (Nasdaq-100 ETF).

    Expected results:
      - Market beta ≈ 1.1–1.2   (more volatile than S&P 500)
      - HML beta    < 0          (strong growth tilt — Nasdaq is anti-value)
      - RMW beta    > 0          (large Nasdaq stocks tend to be very profitable)
      - Alpha       ≈ 0          (passive — but historically outperformed on factor adj.)
      - R²          ≈ 0.90–0.95

    QQQ vs SPY is a classic example of factor tilts: QQQ earns higher returns
    not from skill but from its systematic growth and high-beta tilts.
    """
    analyzer = _default_analyzer(["QQQ"], start, end)
    return analyzer.analyze_single_ticker("QQQ")


def analyze_value_vs_growth(
    start: str = "2010-01-01",
    end:   str = "2023-12-31",
) -> pd.DataFrame:
    """
    Compare VTV (Vanguard Value ETF) vs VUG (Vanguard Growth ETF) factor exposures.

    This is the archetypal factor contrast:
      - VTV should have positive HML (value tilt)
      - VUG should have negative HML (growth tilt)
      - Both should have similar market betas (same asset class)

    The comparison shows that the difference in returns between value and growth
    is almost entirely explained by the HML factor — no alpha required.
    """
    analyzer = PortfolioAnalyzer(
        {"VTV": 0.5, "VUG": 0.5}, start_date=start, end_date=end
    )
    return analyzer.compare_portfolios(["VTV", "VUG"])
