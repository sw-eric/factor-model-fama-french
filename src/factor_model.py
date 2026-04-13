"""
factor_model.py
===============
Implements the Fama-French factor regression and computes all derived metrics
including alpha, factor loadings, rolling regressions, and information ratio.

WHAT IS A FACTOR REGRESSION?
------------------------------
A factor regression answers: "How much of this portfolio's return can be
explained by exposure to known systematic risk factors?"

The model:
    R_port - RF = alpha + beta_mkt*(Mkt-RF) + beta_smb*SMB + beta_hml*HML
                  + beta_rmw*RMW + beta_cma*CMA + beta_mom*Mom + epsilon

Where:
    alpha       = intercept = return NOT explained by factors (the "edge")
    beta_X      = sensitivity (loading) to factor X
    epsilon     = idiosyncratic noise (unexplained by the model)

If we can explain most of the portfolio's returns with known factors (high R²),
then the portfolio manager is mostly just harvesting risk premia that any
investor could access cheaply via factor ETFs. A statistically significant
alpha means the manager is adding genuine value beyond these exposures.

THE CLOSET INDEXER PROBLEM
---------------------------
One of the most important applications of this analysis is identifying
"closet indexers" — active fund managers who charge high fees but simply
replicate index exposure. They advertise active management but their R² against
the market factor is 0.97+, meaning 97% of their returns come from just
owning the market. You could replicate them with a cheap index fund.

ALPHA vs BETA
--------------
  Alpha: Skill-based return. Independent of which way the market moves.
         A manager generating alpha earns positive returns even in flat markets.
  Beta:  Risk-based return. Compensation for bearing systematic risk.
         Anyone can get beta exposure — just buy SPY.

The question every allocator asks: "Am I paying active fees for passive beta?"
"""

import warnings

import numpy  as np
import pandas as pd
import statsmodels.api as sm


# Factor descriptions for display and reporting
FACTOR_DESCRIPTIONS = {
    "Mkt-RF": "Market risk premium (systematic market exposure)",
    "SMB":    "Size premium (small-cap tilt)",
    "HML":    "Value premium (value vs. growth tilt)",
    "RMW":    "Profitability premium (quality tilt)",
    "CMA":    "Investment premium (conservative vs. aggressive growth)",
    "Mom":    "Momentum premium (past winners vs. losers)",
}


class FamaFrenchModel:
    """
    Fits an OLS factor regression and computes all derived statistics.

    Parameters
    ----------
    excess_returns : pd.Series
        Monthly excess returns of the portfolio (return minus risk-free rate).
        These are the dependent variable (left-hand side) in the regression.
    factor_df : pd.DataFrame
        Monthly factor returns. Columns should be a subset of:
        ['Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA', 'Mom']
        The RF column (if present) is excluded from factors.
    model_name : str
        Human-readable model label for reports and charts.
    ticker : str
        Name of the portfolio or ETF being analyzed.
    """

    # The RF column is the risk-free rate, not a factor to regress on
    _NON_FACTOR_COLS = {"RF"}

    def __init__(
        self,
        excess_returns: pd.Series,
        factor_df:      pd.DataFrame,
        model_name:     str = "5-Factor + Momentum",
        ticker:         str = "Portfolio",
    ):
        self.ticker      = ticker
        self.model_name  = model_name

        # Identify factor columns (exclude RF)
        self.factor_cols = [
            c for c in factor_df.columns if c not in self._NON_FACTOR_COLS
        ]
        factors = factor_df[self.factor_cols]

        # Align: keep only dates present in BOTH series
        combined        = pd.concat([excess_returns, factors], axis=1).dropna()
        self.y          = combined.iloc[:, 0]                     # excess returns
        self.X          = sm.add_constant(combined.iloc[:, 1:])   # factors + intercept
        self.factor_df  = combined.iloc[:, 1:]                    # factors only (no const)

        # Regression results (populated by run_regression)
        self.results     = None
        self._rolling_df = None   # cached rolling regression output

    # ------------------------------------------------------------------
    # Core regression
    # ------------------------------------------------------------------

    def run_regression(self):
        """
        Fit the OLS factor regression.

        OLS (Ordinary Least Squares) finds the coefficients that minimize
        the sum of squared residuals — the best linear fit through the data.

        The regression equation is:
            excess_return_t = alpha
                              + beta_1 * factor_1_t
                              + beta_2 * factor_2_t
                              + ...
                              + epsilon_t

        statsmodels.OLS gives us coefficient estimates, standard errors,
        t-statistics, p-values, R², and more — everything we need.

        Returns
        -------
        statsmodels.regression.linear_model.RegressionResultsWrapper
            The full OLS results object. Store it as self.results.
        """
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model        = sm.OLS(self.y, self.X)
            self.results = model.fit()

        return self.results

    def _ensure_fit(self):
        """Run regression if not already done."""
        if self.results is None:
            self.run_regression()

    # ------------------------------------------------------------------
    # Alpha
    # ------------------------------------------------------------------

    def get_alpha(self) -> dict:
        """
        Return the regression alpha (intercept) and its statistical significance.

        Alpha is the excess return not explained by factor exposure.
        A statistically significant positive alpha (t-stat > 2, p < 0.05)
        suggests the portfolio is generating genuine skill-based returns
        beyond what you'd get from passive factor ETFs.

        IMPORTANT: Monthly alpha must be annualized for intuitive interpretation.
        Annualized alpha ≈ monthly_alpha * 12
        (This is an approximation; compounding gives a slightly different result.)

        Returns
        -------
        dict with keys:
            monthly_alpha, annualized_alpha, t_stat, p_value, is_significant
        """
        self._ensure_fit()

        monthly_alpha = float(self.results.params["const"])
        t_stat        = float(self.results.tvalues["const"])
        p_value       = float(self.results.pvalues["const"])

        return {
            "monthly_alpha":     round(monthly_alpha,      6),
            "annualized_alpha":  round(monthly_alpha * 12, 4),
            "t_stat":            round(t_stat,              3),
            "p_value":           round(p_value,             4),
            "is_significant":    bool(p_value < 0.05),
        }

    # ------------------------------------------------------------------
    # Factor loadings
    # ------------------------------------------------------------------

    def get_factor_loadings(self) -> dict:
        """
        Return all factor loadings (betas) with their statistical tests.

        A factor loading (beta) measures the portfolio's sensitivity to that
        factor. Interpretation guide:

          Mkt-RF loading (market beta):
            > 1.0 → more volatile than the market (aggressive)
            ≈ 1.0 → moves with the market (index-like)
            < 1.0 → less volatile than market (defensive)
            < 0.0 → market-hedged (rare for long-only funds)

          SMB loading (size beta):
            > 0 → small-cap tilt (higher exposure to smaller companies)
            < 0 → large-cap tilt (mega-cap heavy)

          HML loading (value beta):
            > 0 → value tilt (cheap stocks by book-to-market)
            < 0 → growth tilt (high P/E, high P/B tech-type stocks)

          RMW loading (profitability beta):
            > 0 → quality/profitability tilt
            < 0 → exposure to unprofitable/speculative companies

          CMA loading (investment beta):
            > 0 → conservative investment tilt
            < 0 → aggressive growth/investment tilt

          Mom loading (momentum beta):
            > 0 → momentum tilt (owns recent winners)
            < 0 → contrarian (owns recent losers)

        Returns
        -------
        dict of {factor: {'loading', 't_stat', 'p_value', 'std_err', 'is_significant'}}
        """
        self._ensure_fit()

        loadings = {}
        for factor in self.factor_cols:
            if factor in self.results.params.index:
                loadings[factor] = {
                    "loading":        round(float(self.results.params[factor]),  4),
                    "t_stat":         round(float(self.results.tvalues[factor]), 3),
                    "p_value":        round(float(self.results.pvalues[factor]), 4),
                    "std_err":        round(float(self.results.bse[factor]),     4),
                    "is_significant": bool(self.results.pvalues[factor] < 0.05),
                }
        return loadings

    # ------------------------------------------------------------------
    # R-squared
    # ------------------------------------------------------------------

    def get_r_squared(self) -> dict:
        """
        Return R² (coefficient of determination) of the regression.

        R² tells us what fraction of portfolio return variance is explained
        by the factors. Interpretation:

          R² = 0.95 → 95% of the portfolio's moves are explained by factors.
                       The portfolio is essentially a factor-tilted index fund.
          R² = 0.50 → Half the portfolio's variance is unexplained by factors.
                       There is significant idiosyncratic exposure (which could
                       be alpha, or just undiversified stock-specific risk).
          R² = 0.98 → Typical for a diversified large-cap US equity fund.
                       A mutual fund with R²=0.98 is essentially a closet index
                       fund — charging active fees for passive exposure.

        We also return adjusted R², which penalizes for adding more factors
        (important when comparing the 3-factor vs 5-factor vs 6-factor models).

        Returns
        -------
        dict with keys: r_squared, adj_r_squared, n_observations, n_factors
        """
        self._ensure_fit()
        return {
            "r_squared":      round(float(self.results.rsquared),     4),
            "adj_r_squared":  round(float(self.results.rsquared_adj), 4),
            "n_observations": int(self.results.nobs),
            "n_factors":      len(self.factor_cols),
        }

    # ------------------------------------------------------------------
    # Rolling regression
    # ------------------------------------------------------------------

    def run_rolling_regression(self, window: int = 36) -> pd.DataFrame:
        """
        Run OLS regression on rolling windows to detect time-varying exposures.

        Instead of one regression on the full sample (which gives a single
        average loading), we fit a new regression every month using only the
        prior `window` months of data. This produces a time series of alpha
        and factor loadings.

        Rolling regression shows whether factor exposures are stable over time
        or shift. Unstable factor loadings may indicate:
          - Style drift: a "value" fund gradually becoming a growth fund
          - Regime changes: a fund's strategy performing differently in
            different market environments
          - Manager changes: strategy changed after a personnel change

        For a passive ETF like SPY, loadings should be very stable over time
        (it always just owns the market). For an active fund like ARKK, we
        might see loadings shift dramatically, especially during 2020-2022.

        Parameters
        ----------
        window : int, default 36
            Number of months per rolling window. 36 months (3 years) is the
            academic standard — enough data for stable estimates, short enough
            to detect style drift.

        Returns
        -------
        pd.DataFrame
            Rolling alpha and factor loadings, indexed by month-end date.
            Each row uses data from (date - window) to date.
        """
        if self._rolling_df is not None:
            return self._rolling_df

        n       = len(self.y)
        records = []

        for end in range(window, n + 1):
            y_w = self.y.iloc[end - window : end]
            X_w = self.X.iloc[end - window : end]
            date = self.y.index[end - 1]

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    res = sm.OLS(y_w, X_w).fit()
                    row = {"date": date}
                    row["alpha"]       = float(res.params.get("const", np.nan))
                    row["alpha_tstat"] = float(res.tvalues.get("const", np.nan))
                    for f in self.factor_cols:
                        if f in res.params.index:
                            row[f]           = float(res.params[f])
                            row[f"t_{f}"]    = float(res.tvalues[f])
                    records.append(row)
                except Exception:
                    pass

        self._rolling_df = pd.DataFrame(records).set_index("date")
        return self._rolling_df

    # ------------------------------------------------------------------
    # Summary table
    # ------------------------------------------------------------------

    def get_summary_table(self) -> pd.DataFrame:
        """
        Return a formatted DataFrame summarizing alpha and all factor loadings.

        Format:
            Factor | Loading | T-Stat | P-Value | 95% CI | Significant?
            alpha  | ...     | ...    | ...     | ...    | Yes/No
            Mkt-RF | ...     | ...    | ...     | ...    | Yes/No
            ...

        The 95% confidence interval is computed as:
            [loading - 1.96 * std_err, loading + 1.96 * std_err]

        A factor loading is statistically significant if p < 0.05,
        meaning we can reject the hypothesis that it equals zero at
        the 95% confidence level. Marked with an asterisk (*).

        Returns
        -------
        pd.DataFrame
        """
        self._ensure_fit()

        rows = []

        # Alpha row (annualized for interpretability)
        alpha_info = self.get_alpha()
        ann_alpha  = alpha_info["annualized_alpha"]
        se_alpha   = float(self.results.bse["const"]) * 12
        ci_lo      = round(ann_alpha - 1.96 * se_alpha, 4)
        ci_hi      = round(ann_alpha + 1.96 * se_alpha, 4)
        rows.append({
            "Factor":       "Alpha (ann.)",
            "Loading":      round(ann_alpha, 4),
            "T-Stat":       alpha_info["t_stat"],
            "P-Value":      alpha_info["p_value"],
            "95% CI":       f"[{ci_lo}, {ci_hi}]",
            "Significant?": "Yes *" if alpha_info["is_significant"] else "No",
        })

        # Factor loading rows
        loadings = self.get_factor_loadings()
        for factor, info in loadings.items():
            ci_lo = round(info["loading"] - 1.96 * info["std_err"], 4)
            ci_hi = round(info["loading"] + 1.96 * info["std_err"], 4)
            rows.append({
                "Factor":       factor,
                "Loading":      info["loading"],
                "T-Stat":       info["t_stat"],
                "P-Value":      info["p_value"],
                "95% CI":       f"[{ci_lo}, {ci_hi}]",
                "Significant?": "Yes *" if info["is_significant"] else "No",
            })

        # Footer info
        r2 = self.get_r_squared()
        rows.append({
            "Factor":       f"R² = {r2['r_squared']:.4f} | Adj-R² = {r2['adj_r_squared']:.4f}",
            "Loading":      "",
            "T-Stat":       "",
            "P-Value":      "",
            "95% CI":       "",
            "Significant?": f"N = {r2['n_observations']}",
        })

        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Information Ratio
    # ------------------------------------------------------------------

    def information_ratio(self) -> float:
        """
        Compute the annualized Information Ratio (IR).

        IR = Annualized Alpha / Annualized Tracking Error

        where Tracking Error = std dev of the residuals (unexplained returns).

        The Information Ratio measures risk-adjusted alpha. An IR > 0.5 is
        considered good in practice; IR > 1.0 is exceptional and very rare
        for fund managers over long periods.

        Intuition: A fund with alpha = 2% and tracking error = 10% has
        IR = 0.20 — generating 0.20 units of alpha per unit of active risk.
        A fund with alpha = 2% and tracking error = 2% has IR = 1.0 —
        very precise and consistent alpha generation.

        Returns
        -------
        float
            Annualized information ratio. Positive = alpha-generating.
        """
        self._ensure_fit()

        # Monthly alpha and residual std
        monthly_alpha    = float(self.results.params["const"])
        monthly_te       = float(self.results.resid.std())

        if monthly_te == 0:
            return 0.0

        # Annualize: multiply alpha by 12, multiply std by sqrt(12)
        ann_alpha        = monthly_alpha * 12
        ann_te           = monthly_te * np.sqrt(12)

        return round(ann_alpha / ann_te, 3)

    # ------------------------------------------------------------------
    # Fitted values
    # ------------------------------------------------------------------

    def get_predicted_returns(self) -> pd.Series:
        """Return factor-model predicted excess returns (fitted values)."""
        self._ensure_fit()
        return self.results.fittedvalues

    def get_residuals(self) -> pd.Series:
        """Return residuals (actual - predicted), i.e., idiosyncratic returns."""
        self._ensure_fit()
        return self.results.resid
