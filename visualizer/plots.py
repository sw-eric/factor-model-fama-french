"""
plots.py
========
Research-quality visualizations for factor model analysis.

Each chart type is designed to answer a specific question:
  - plot_factor_returns: "What did each risk premium earn historically?"
  - plot_regression_results: "What are this portfolio's factor tilts?"
  - plot_rolling_alpha: "Is alpha persistent or episodic?"
  - plot_rolling_factor_loadings: "Are factor exposures stable over time?"
  - plot_actual_vs_predicted: "How well does the model fit?"
  - plot_portfolio_comparison: "Which portfolio has the best alpha?"

Design principles:
  - Blue bars / lines = positive (good for long investors)
  - Red bars / lines = negative
  - Dashed lines = thresholds / references
  - Error bars on factor loadings show statistical uncertainty
"""

import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot   as plt
import matplotlib.dates    as mdates
import matplotlib.patches  as mpatches
import numpy  as np
import pandas as pd
import seaborn as sns

sns.set_style("whitegrid")
plt.rcParams.update({
    "font.family":    "DejaVu Sans",
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
})

# Avoid importing FamaFrenchModel at module level to prevent circular deps
# We type-hint with strings instead.


def _save(fig, save_path):
    """Save figure and close."""
    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Chart saved: {save_path}")
    plt.close(fig)


class FactorVisualizer:
    """
    Collection of visualization methods for Fama-French factor analysis.
    All methods are static — pass in data, get a chart.
    """

    # ------------------------------------------------------------------
    # 1. Cumulative factor returns
    # ------------------------------------------------------------------

    @staticmethod
    def plot_factor_returns(
        factor_df: pd.DataFrame,
        save_path: str = None,
    ) -> None:
        """
        Plot cumulative returns of each factor over time.

        This chart answers: "If you had bet on each risk premium since the
        start of the sample, how much would you have earned?"

        A factor with a consistently rising cumulative return line is a
        robust premium. Flat or declining periods show when the premium
        was "in drawdown" and losing money.

        Parameters
        ----------
        factor_df : pd.DataFrame
            Factor returns (decimal), indexed by date.
            Typically the output of FactorDataLoader.get_combined_factors().
        save_path : str, optional
        """
        # Exclude RF from plotting (it's an input, not a traded factor)
        factor_cols = [c for c in factor_df.columns if c != "RF"]
        colors      = plt.cm.tab10(np.linspace(0, 1, len(factor_cols)))

        fig, axes = plt.subplots(
            len(factor_cols), 1,
            figsize=(13, 2.8 * len(factor_cols)),
            sharex=True,
        )
        if len(factor_cols) == 1:
            axes = [axes]

        factor_labels = {
            "Mkt-RF": "Market Premium (Mkt-RF)",
            "SMB":    "Size Premium (Small Minus Big)",
            "HML":    "Value Premium (High Minus Low)",
            "RMW":    "Profitability Premium (Robust Minus Weak)",
            "CMA":    "Investment Premium (Conservative Minus Aggressive)",
            "Mom":    "Momentum Premium (Up Minus Down)",
        }

        for ax, (factor, color) in zip(axes, zip(factor_cols, colors)):
            cum_ret = (1 + factor_df[factor].fillna(0)).cumprod()
            ax.plot(
                factor_df.index, cum_ret,
                color=color, linewidth=1.4, label=factor,
            )
            # Shade below 1.0 (drawdown from start)
            ax.fill_between(
                factor_df.index, cum_ret, 1.0,
                where=cum_ret < 1.0,
                color="red", alpha=0.15, label="_nolegend_",
            )
            ax.axhline(1.0, color="black", linewidth=0.8, linestyle="--", alpha=0.4)
            ax.set_ylabel("Cum. Return ($1)")
            ax.set_title(factor_labels.get(factor, factor))

        axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        plt.setp(axes[-1].get_xticklabels(), rotation=30, ha="right")
        fig.suptitle(
            "Fama-French Factor Cumulative Returns\n"
            "(starting value = $1; red shading = below starting value)",
            y=1.01, fontsize=13,
        )
        fig.tight_layout()
        _save(fig, save_path)

    # ------------------------------------------------------------------
    # 2. Factor loadings bar chart with error bars
    # ------------------------------------------------------------------

    @staticmethod
    def plot_regression_results(
        model,
        save_path: str = None,
    ) -> None:
        """
        Bar chart of factor loadings with 95% confidence interval error bars.

        How to read:
          - Blue bar = positive loading (portfolio benefits from that factor being positive)
          - Red bar  = negative loading (portfolio benefits from that factor going down)
          - Error bars = ±1.96 * std_error (95% confidence interval)
          - Stars (*) on bars = statistically significant at 5% level
          - The alpha bar is shown separately (annualized)

        Parameters
        ----------
        model : FamaFrenchModel
            A fitted model object.
        save_path : str, optional
        """
        if model.results is None:
            model.run_regression()

        alpha    = model.get_alpha()
        loadings = model.get_factor_loadings()

        factors   = ["Alpha (ann.)"] + list(loadings.keys())
        values    = [alpha["annualized_alpha"]] + [l["loading"] for l in loadings.values()]
        t_stats   = [alpha["t_stat"]]            + [l["t_stat"] for l in loadings.values()]
        sig_flags = [alpha["is_significant"]]    + [l["is_significant"] for l in loadings.values()]
        std_errs  = [model.results.bse["const"] * 12]  # annualized SE for alpha
        for f in loadings:
            std_errs.append(loadings[f]["std_err"])

        ci_95 = [1.96 * se for se in std_errs]

        fig, ax = plt.subplots(figsize=(max(8, len(factors) * 1.3), 6))

        bar_colors = ["#1565C0" if v >= 0 else "#C62828" for v in values]
        bars = ax.bar(factors, values, color=bar_colors, alpha=0.78,
                      width=0.55, edgecolor="white", linewidth=0.8)
        ax.errorbar(
            factors, values,
            yerr=ci_95,
            fmt="none",
            color="black", capsize=5, linewidth=1.2,
        )

        # Add star for significant factors
        for i, (bar, sig, v) in enumerate(zip(bars, sig_flags, values)):
            if sig:
                offset = 0.02 + ci_95[i] if v >= 0 else -(0.02 + ci_95[i])
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    v + offset,
                    "★", ha="center", va="bottom" if v >= 0 else "top",
                    fontsize=11, color="black",
                )

        ax.axhline(0, color="black", linewidth=1.0, linestyle="--", alpha=0.5)
        ax.set_title(
            f"{model.ticker} — Factor Loadings ({model.model_name})\n"
            f"★ = significant at 5% | Error bars = 95% CI | "
            f"R² = {model.get_r_squared()['r_squared']:.3f}",
        )
        ax.set_ylabel("Loading / Beta  (Alpha is annualized %)")
        plt.xticks(rotation=20, ha="right")
        fig.tight_layout()
        _save(fig, save_path)

    # ------------------------------------------------------------------
    # 3. Rolling alpha
    # ------------------------------------------------------------------

    @staticmethod
    def plot_rolling_alpha(
        model,
        save_path: str = None,
        window:    int = 36,
    ) -> None:
        """
        Line chart of rolling 36-month alpha over time.

        Interpretation:
          - Periods above zero: the portfolio was generating positive alpha
            over the prior 3 years.
          - Periods below zero: underperforming factor benchmarks.
          - Green shaded region: statistically significant positive alpha
            (rolling t-stat > 2).
          - The overall alpha from the full-sample regression is a single
            average; rolling alpha shows whether it was consistent.

        Parameters
        ----------
        model : FamaFrenchModel
        save_path : str, optional
        window : int
            Rolling window size in months.
        """
        roll = model.run_rolling_regression(window=window)
        if roll.empty or "alpha" not in roll.columns:
            print(f"  Not enough data for rolling regression (need > {window} months).")
            return

        ann_alpha  = roll["alpha"] * 12 * 100       # annualized %
        t_alpha    = roll.get("alpha_tstat", None)

        fig, ax = plt.subplots(figsize=(13, 5))

        ax.plot(ann_alpha.index, ann_alpha, color="#1565C0", linewidth=1.4,
                label=f"Rolling {window}m Alpha (annualized %)")
        ax.axhline(0, color="black", linewidth=1.0, linestyle="--", alpha=0.5,
                   label="Zero alpha")

        # Shade green where alpha is positive AND t-stat > 2
        if t_alpha is not None:
            sig_positive = (ann_alpha > 0) & (t_alpha.abs() > 2)
            sig_negative = (ann_alpha < 0) & (t_alpha.abs() > 2)
            ax.fill_between(
                ann_alpha.index, ann_alpha, 0,
                where=sig_positive,
                color="green", alpha=0.25,
                label="Significant positive alpha (|t|>2)",
            )
            ax.fill_between(
                ann_alpha.index, ann_alpha, 0,
                where=sig_negative,
                color="red", alpha=0.25,
                label="Significant negative alpha (|t|>2)",
            )

        full_ann_alpha = model.get_alpha()["annualized_alpha"] * 100
        ax.axhline(
            full_ann_alpha,
            color="orange", linewidth=1.2, linestyle=":",
            label=f"Full-sample alpha: {full_ann_alpha:+.2f}%",
        )

        ax.set_title(
            f"{model.ticker} — Rolling {window}-Month Alpha\n"
            "Green/red shading = statistically significant regions"
        )
        ax.set_ylabel("Annualized Alpha (%)")
        ax.set_xlabel("Date")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
        ax.legend(loc="upper left", framealpha=0.9)
        fig.tight_layout()
        _save(fig, save_path)

    # ------------------------------------------------------------------
    # 4. Rolling factor loadings
    # ------------------------------------------------------------------

    @staticmethod
    def plot_rolling_factor_loadings(
        model,
        save_path: str = None,
        window:    int = 36,
    ) -> None:
        """
        Multi-line chart of rolling factor loadings over time.

        A passive ETF like SPY should show near-constant loadings.
        An active fund might show loadings drifting — indicating style drift.
        This chart lets you visually inspect that stability.

        Parameters
        ----------
        model : FamaFrenchModel
        save_path : str, optional
        window : int
        """
        roll = model.run_rolling_regression(window=window)
        if roll.empty:
            return

        # Only plot factor columns (not alpha or t-stats)
        plot_cols = [c for c in model.factor_cols if c in roll.columns]
        if not plot_cols:
            return

        colors    = plt.cm.tab10(np.linspace(0, 1, len(plot_cols)))

        fig, ax = plt.subplots(figsize=(13, 5))

        for col, color in zip(plot_cols, colors):
            ax.plot(roll.index, roll[col], linewidth=1.2, color=color, label=col)

        ax.axhline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.5)
        ax.set_title(
            f"{model.ticker} — Rolling {window}-Month Factor Loadings\n"
            "Stable lines = consistent style | Drifting lines = style change"
        )
        ax.set_ylabel("Factor Loading (Beta)")
        ax.set_xlabel("Date")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
        ax.legend(loc="upper left", framealpha=0.9, ncol=2)
        fig.tight_layout()
        _save(fig, save_path)

    # ------------------------------------------------------------------
    # 5. Actual vs. predicted scatter
    # ------------------------------------------------------------------

    @staticmethod
    def plot_actual_vs_predicted(
        model,
        save_path: str = None,
    ) -> None:
        """
        Scatter plot: actual monthly excess returns vs. factor-model predictions.

        The diagonal 45-degree line is perfect fit. Points above the line
        are months where the portfolio did better than the factor model
        predicted (positive alpha months). Points below did worse.

        A tight cluster around the diagonal = high R² = strong factor explanation.
        A wide scatter = low R² = lots of idiosyncratic exposure.

        Parameters
        ----------
        model : FamaFrenchModel
        save_path : str, optional
        """
        if model.results is None:
            model.run_regression()

        actual    = model.y * 100
        predicted = model.get_predicted_returns() * 100
        r2        = model.get_r_squared()["r_squared"]

        fig, ax = plt.subplots(figsize=(7, 7))

        ax.scatter(actual, predicted, alpha=0.45, s=20, color="#5E35B1",
                   edgecolors="white", linewidth=0.3)

        # 45-degree perfect-fit line
        lo = min(actual.min(), predicted.min()) * 1.05
        hi = max(actual.max(), predicted.max()) * 1.05
        ax.plot([lo, hi], [lo, hi], "k--", linewidth=1.2,
                alpha=0.7, label="Perfect fit (45°)")

        ax.set_title(
            f"{model.ticker} — Actual vs. Factor-Predicted Monthly Returns\n"
            f"R² = {r2:.4f} | Model: {model.model_name}"
        )
        ax.set_xlabel("Actual Excess Return (%)")
        ax.set_ylabel("Factor-Predicted Return (%)")
        ax.legend()
        ax.set_aspect("equal")
        fig.tight_layout()
        _save(fig, save_path)

    # ------------------------------------------------------------------
    # 6. Portfolio alpha comparison
    # ------------------------------------------------------------------

    @staticmethod
    def plot_portfolio_comparison(
        comparison_df: pd.DataFrame,
        save_path:     str = None,
    ) -> None:
        """
        Horizontal bar chart comparing annualized alpha across multiple portfolios.

        This is the "scorecard" chart — which portfolio has the best
        factor-adjusted returns? Significant alphas are starred.

        Parameters
        ----------
        comparison_df : pd.DataFrame
            Output of PortfolioAnalyzer.compare_portfolios().
            Must have columns: Ticker, Alpha (ann.%), Alpha T-stat, Alpha Sig., R²
        save_path : str, optional
        """
        if comparison_df.empty:
            print("  No data to plot.")
            return

        df     = comparison_df.sort_values("Alpha (ann.%)", ascending=True).copy()
        alphas = df["Alpha (ann.%)"].values
        ticks  = df["Ticker"].values
        sigs   = df["Alpha Sig."].values
        r2s    = df["R²"].values

        colors = ["#1565C0" if a >= 0 else "#C62828" for a in alphas]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, max(5, len(df) * 0.75)))

        # Left: alpha comparison
        bars = ax1.barh(ticks, alphas, color=colors, alpha=0.78,
                        height=0.55, edgecolor="white")
        ax1.axvline(0, color="black", linewidth=1.2, linestyle="--", alpha=0.6)

        for bar, sig, a in zip(bars, sigs, alphas):
            if sig == "*":
                offset = 0.05 if a >= 0 else -0.05
                ax1.text(
                    a + offset,
                    bar.get_y() + bar.get_height() / 2,
                    "★", va="center", ha="left" if a >= 0 else "right",
                    fontsize=12,
                )

        ax1.set_title("Annualized Alpha (%)\n★ = statistically significant")
        ax1.set_xlabel("Annualized Alpha (%)")

        # Right: R² comparison
        r2_colors = ["#2E7D32" if r >= 0.95 else "#F57F17" for r in r2s]
        ax2.barh(ticks, r2s, color=r2_colors, alpha=0.78,
                 height=0.55, edgecolor="white")
        ax2.axvline(0.95, color="red", linewidth=1.2, linestyle="--",
                    alpha=0.5, label="R²=0.95 threshold")
        ax2.set_title("R² (Factor Explanation Quality)\nGreen ≥ 0.95 | Orange < 0.95")
        ax2.set_xlabel("R²")
        ax2.set_xlim(0, 1.05)
        ax2.legend(fontsize=8)

        fig.suptitle(
            "Factor Attribution Comparison: Alpha & R²\n"
            f"Model: {comparison_df.shape[0]} portfolios",
            fontsize=13,
        )
        fig.tight_layout()
        _save(fig, save_path)
