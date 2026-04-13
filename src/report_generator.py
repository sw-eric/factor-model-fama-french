"""
report_generator.py
===================
Generates plain-text research memos from FamaFrenchModel results.

WHY A TEXT REPORT?
------------------
Research teams at asset managers produce regular factor attribution memos
for portfolio review meetings. This module generates a report in that style:
clear, quantitative, and opinionated — not just a data dump.

The text report follows the structure of a real investment research memo:
  1. Header: portfolio, period, model used
  2. Executive Summary: 2-3 sentences of plain-English insight
  3. Factor Exposure Table: the numbers
  4. Alpha Analysis: is the alpha significant? What does it mean?
  5. R² Discussion: how much is factor-explained vs. idiosyncratic?
  6. Rolling Analysis: are the exposures stable or drifting?
  7. Conclusion: actionable take
"""

import os
import datetime
import numpy as np
import pandas as pd

from .factor_model import FamaFrenchModel, FACTOR_DESCRIPTIONS


class ReportGenerator:
    """
    Generates a text-based factor attribution research report.

    Parameters
    ----------
    model : FamaFrenchModel
        A fitted FamaFrenchModel object (run_regression() must have been called).
    ticker : str
        Ticker or portfolio name.
    period : str
        Human-readable date range, e.g. "2010-01-01 to 2023-12-31".
    """

    def __init__(self, model: FamaFrenchModel, ticker: str, period: str):
        self.model    = model
        self.ticker   = ticker
        self.period   = period

        # Ensure regression has been run
        if model.results is None:
            model.run_regression()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_executive_summary(self) -> str:
        """
        Write 2-3 sentence plain-English summary of the key findings.
        """
        alpha    = self.model.get_alpha()
        r2_info  = self.model.get_r_squared()
        loadings = self.model.get_factor_loadings()
        ir       = self.model.information_ratio()

        ann_alpha_pct = alpha["annualized_alpha"] * 100
        r2            = r2_info["r_squared"]
        mkt_beta      = loadings.get("Mkt-RF", {}).get("loading", None)
        hml_loading   = loadings.get("HML", {}).get("loading", None)

        # R² interpretation
        if r2 >= 0.95:
            r2_sentence = (
                f"Factor exposure explains {r2*100:.1f}% of return variance — "
                f"the portfolio is largely a factor-tilted index."
            )
        elif r2 >= 0.80:
            r2_sentence = (
                f"Factor exposure explains {r2*100:.1f}% of return variance — "
                f"meaningful idiosyncratic risk remains."
            )
        else:
            r2_sentence = (
                f"Factor exposure explains only {r2*100:.1f}% of return variance — "
                f"substantial idiosyncratic risk or alternative strategy exposure."
            )

        # Alpha interpretation
        if alpha["is_significant"] and ann_alpha_pct > 0:
            alpha_sentence = (
                f"The portfolio generates a statistically significant annualized alpha "
                f"of {ann_alpha_pct:+.2f}% (t-stat {alpha['t_stat']:.2f}), suggesting "
                f"genuine excess return beyond factor compensation."
            )
        elif alpha["is_significant"] and ann_alpha_pct < 0:
            alpha_sentence = (
                f"The portfolio generates a statistically significant NEGATIVE annualized "
                f"alpha of {ann_alpha_pct:+.2f}% (t-stat {alpha['t_stat']:.2f}), "
                f"implying persistent underperformance relative to factor benchmarks."
            )
        else:
            alpha_sentence = (
                f"Alpha of {ann_alpha_pct:+.2f}% per year is NOT statistically significant "
                f"(t-stat {alpha['t_stat']:.2f}, p={alpha['p_value']:.3f}) — returns are "
                f"fully consistent with passive factor exposure."
            )

        # Tilt sentence
        tilt_parts = []
        if mkt_beta is not None:
            if mkt_beta > 1.1:
                tilt_parts.append(f"high market beta ({mkt_beta:.2f})")
            elif mkt_beta < 0.8:
                tilt_parts.append(f"defensive market beta ({mkt_beta:.2f})")
        if hml_loading is not None and abs(hml_loading) > 0.1:
            tilt = "value" if hml_loading > 0 else "growth"
            tilt_parts.append(f"{tilt} tilt (HML={hml_loading:+.2f})")
        tilt_sentence = (
            f"Dominant style characteristics: {', '.join(tilt_parts)}."
            if tilt_parts else ""
        )

        lines = [alpha_sentence, r2_sentence]
        if tilt_sentence:
            lines.append(tilt_sentence)

        return "\n".join(lines)

    def _build_alpha_section(self) -> str:
        """Detailed alpha analysis paragraph."""
        alpha = self.model.get_alpha()
        ir    = self.model.information_ratio()

        ann_pct = alpha["annualized_alpha"] * 100
        mon_bps = alpha["monthly_alpha"] * 10000

        lines = [
            f"  Monthly alpha   : {mon_bps:+.2f} bps/month ({ann_pct:+.3f}% annualized)",
            f"  T-statistic     : {alpha['t_stat']:.3f}",
            f"  P-value         : {alpha['p_value']:.4f}",
            f"  Significant?    : {'YES (p < 0.05)' if alpha['is_significant'] else 'NO (p >= 0.05)'}",
            f"  Information Ratio: {ir:.3f}",
            "",
        ]

        if alpha["is_significant"] and ann_pct > 0:
            interp = (
                "INTERPRETATION: Statistically significant positive alpha. The portfolio "
                "is generating returns that cannot be explained by passive factor exposure. "
                "This is evidence of genuine investment skill or structural edge."
            )
        elif alpha["is_significant"] and ann_pct < 0:
            interp = (
                "INTERPRETATION: Statistically significant NEGATIVE alpha. Even after "
                "accounting for its factor exposures (market, size, value, etc.), the "
                "portfolio persistently underperforms. This is a strong warning sign — "
                "the portfolio is destroying value even relative to cheap passive alternatives."
            )
        else:
            interp = (
                "INTERPRETATION: Alpha is not statistically distinguishable from zero. "
                "The portfolio's returns are fully explained by its factor loadings. "
                "An investor could replicate the strategy at lower cost using factor ETFs."
            )

        lines.append(interp)

        if ir != 0:
            if abs(ir) > 1.0:
                ir_interp = f"\n  Information Ratio of {ir:.2f} is exceptional (> 1.0 threshold)."
            elif abs(ir) > 0.5:
                ir_interp = f"\n  Information Ratio of {ir:.2f} is solid (> 0.5 threshold)."
            else:
                ir_interp = f"\n  Information Ratio of {ir:.2f} is below the 0.5 threshold for practical significance."
            lines.append(ir_interp)

        return "\n".join(lines)

    def _build_r2_section(self) -> str:
        """R² discussion paragraph."""
        r2_info = self.model.get_r_squared()
        r2      = r2_info["r_squared"]
        adj_r2  = r2_info["adj_r_squared"]
        n       = r2_info["n_observations"]
        nf      = r2_info["n_factors"]

        lines = [
            f"  R²              : {r2:.4f} ({r2*100:.2f}% of variance explained)",
            f"  Adjusted R²     : {adj_r2:.4f}",
            f"  Observations    : {n} monthly returns",
            f"  Factors used    : {nf}",
            "",
        ]

        if r2 >= 0.97:
            interp = (
                "INTERPRETATION: R² > 0.97 indicates the portfolio is essentially a "
                "factor-mimicking strategy. Over 97% of its return variation is mechanically "
                "driven by known, tradeable risk premia. This is consistent with a passive "
                "or near-passive index fund. If active fees are being charged, they are "
                "very likely not justified."
            )
        elif r2 >= 0.85:
            interp = (
                f"INTERPRETATION: R² of {r2:.2f} indicates strong but not complete "
                "factor explanation. The portfolio has identifiable style tilts but "
                "retains meaningful idiosyncratic exposure. Could be a factor-tilted "
                "active strategy or a concentrated portfolio."
            )
        else:
            interp = (
                f"INTERPRETATION: R² of {r2:.2f} indicates substantial unexplained "
                "return variance. This portfolio has significant idiosyncratic exposure "
                "beyond standard equity factors — possibly alternative strategies, "
                "concentrated bets, or exposure to unlisted factors."
            )

        lines.append(interp)
        return "\n".join(lines)

    def _build_rolling_section(self) -> str:
        """Summary of rolling regression stability."""
        try:
            roll = self.model.run_rolling_regression(window=36)
            if roll.empty:
                return "  Rolling analysis requires at least 36 months of data."

            alpha_mean = roll["alpha"].mean() * 12 * 100
            alpha_std  = roll["alpha"].std()  * 12 * 100
            alpha_min  = roll["alpha"].min()  * 12 * 100
            alpha_max  = roll["alpha"].max()  * 12 * 100

            lines = [
                f"  Rolling 36-month alpha range: {alpha_min:+.2f}% to {alpha_max:+.2f}% per year",
                f"  Mean rolling alpha           : {alpha_mean:+.2f}% per year",
                f"  Std dev of rolling alpha     : {alpha_std:.2f}% per year",
                "",
            ]

            # Check for significant drift in market beta
            if "Mkt-RF" in roll.columns:
                mkt_roll  = roll["Mkt-RF"]
                mkt_range = mkt_roll.max() - mkt_roll.min()
                if mkt_range > 0.3:
                    lines.append(
                        f"  NOTE: Market beta ranged from {mkt_roll.min():.2f} to "
                        f"{mkt_roll.max():.2f} — significant time variation detected."
                    )

            alpha_range_pct = abs(alpha_max - alpha_min)
            if alpha_range_pct > 5:
                lines.append(
                    "  WARNING: Rolling alpha varies substantially over time. "
                    "The portfolio's alpha generation is not consistent — "
                    "performance may be driven by specific periods rather than persistent skill."
                )
            else:
                lines.append(
                    "  Rolling alpha is relatively stable, consistent with "
                    "a persistent (if modest) factor exposure profile."
                )

            return "\n".join(lines)

        except Exception as e:
            return f"  Rolling analysis could not be completed: {e}"

    def _build_conclusion(self) -> str:
        """2-3 sentence actionable conclusion."""
        alpha   = self.model.get_alpha()
        r2_info = self.model.get_r_squared()
        ir      = self.model.information_ratio()

        r2         = r2_info["r_squared"]
        ann_alpha  = alpha["annualized_alpha"] * 100
        is_sig     = alpha["is_significant"]

        if is_sig and ann_alpha > 0 and ir > 0.5:
            return (
                f"{self.ticker} demonstrates genuine positive alpha of {ann_alpha:+.2f}% per year "
                f"(IR = {ir:.2f}) with high statistical confidence. Factor exposure accounts for "
                f"{r2*100:.1f}% of return variance. This portfolio warrants closer examination "
                f"as a potential source of true alpha in a diversified multi-strategy allocation."
            )
        elif is_sig and ann_alpha < 0:
            return (
                f"{self.ticker} generates statistically significant negative alpha of "
                f"{ann_alpha:+.2f}% per year after controlling for factor exposures. "
                f"Factor exposure explains {r2*100:.1f}% of return variance. An investor "
                f"holding this portfolio would have been better served by a combination of "
                f"passive factor ETFs at a fraction of the cost."
            )
        else:
            return (
                f"{self.ticker} does not generate statistically significant alpha "
                f"(t-stat = {alpha['t_stat']:.2f}). Factor exposure explains {r2*100:.1f}% "
                f"of return variance. The portfolio's returns are consistent with passive "
                f"exposure to standard risk premia, which can be replicated cheaply with "
                f"factor ETFs."
            )

    # ------------------------------------------------------------------
    # Public: generate text report
    # ------------------------------------------------------------------

    def generate_text_report(self, save_path: str = None) -> str:
        """
        Generate a complete plain-text factor attribution research memo.

        The report is printed to the terminal AND saved to disk.

        Parameters
        ----------
        save_path : str, optional
            File path for saving. If None, auto-generates as
            outputs/reports/{ticker}_factor_report.txt

        Returns
        -------
        str
            The full report text.
        """
        # Run any pending analyses
        summary_df = self.model.get_summary_table()
        generated  = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")

        # ---- Assemble report ----
        divider  = "=" * 72
        thin_div = "-" * 72

        report = f"""
{divider}
FACTOR ATTRIBUTION REPORT
{thin_div}
Portfolio    : {self.ticker}
Period       : {self.period}
Model        : {self.model.model_name}
Generated    : {generated}
{divider}

EXECUTIVE SUMMARY
{thin_div}
{self._build_executive_summary()}

FACTOR EXPOSURE TABLE
{thin_div}
{summary_df.to_string(index=False)}

ALPHA ANALYSIS
{thin_div}
{self._build_alpha_section()}

R² AND FACTOR EXPLANATION QUALITY
{thin_div}
{self._build_r2_section()}

ROLLING FACTOR ANALYSIS (36-month windows)
{thin_div}
{self._build_rolling_section()}

CONCLUSION
{thin_div}
{self._build_conclusion()}

{divider}
DISCLAIMER: This report is for educational purposes only and does not constitute
investment advice. Past factor exposures may not persist in the future.
References: Fama & French (1993, 2015), Carhart (1997).
{divider}
"""

        # Print to terminal
        print(report)

        # Save to file
        if save_path is None:
            os.makedirs("outputs/reports", exist_ok=True)
            save_path = os.path.join("outputs", "reports", f"{self.ticker}_factor_report.txt")

        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        with open(save_path, "w") as f:
            f.write(report)

        print(f"  Report saved to: {save_path}")
        return report
