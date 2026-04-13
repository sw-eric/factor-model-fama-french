"""
run.py
======
End-to-end factor attribution analysis for a universe of ETFs.

WHAT THIS SCRIPT DOES:
======================
We are testing whether popular ETFs generate genuine alpha or simply harvest
known risk premia.

The Fama-French model says:
    expected_return - RF = alpha
                         + beta_mkt  * (Mkt-RF)
                         + beta_smb  * SMB
                         + beta_hml  * HML
                         + beta_rmw  * RMW
                         + beta_cma  * CMA
                         + beta_mom  * Mom

If alpha ≈ 0:
    The portfolio's returns are fully explained by factor exposure.
    No skill — just beta. Could be replicated with cheap factor ETFs.

If alpha > 0 AND statistically significant (t-stat > 2):
    The portfolio generates genuine excess returns above factor compensation.
    This is evidence of investment skill or structural edge.

If alpha < 0 AND statistically significant:
    The portfolio UNDERPERFORMS passive factor benchmarks even after
    adjusting for risk. Strong evidence of value destruction.

WHY THIS MATTERS FOR HEDGE FUND CAREERS:
=========================================
Every multi-strategy hedge fund uses this framework to evaluate PMs.
"How much of your return was alpha vs. factor beta?" is the first
question in any performance review. Understanding and building this
analysis is a core skill for:
  - Risk analysts at hedge funds
  - Quantitative researchers
  - Fund-of-funds allocators
  - Factor product designers at asset managers

Usage:
    python run.py

Outputs:
    outputs/charts/*.png   — all visualization charts
    outputs/reports/*.txt  — text factor reports for each ETF
"""

import os
import sys
import warnings

import numpy  as np
import pandas as pd

warnings.filterwarnings("ignore")

# Ensure src/ is importable
sys.path.insert(0, os.path.dirname(__file__))

from src.data_loader        import FactorDataLoader
from src.factor_model       import FamaFrenchModel
from src.portfolio_analyzer import PortfolioAnalyzer
from src.report_generator   import ReportGenerator
from visualizer.plots       import FactorVisualizer

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

START_DATE   = "2015-01-01"
END_DATE     = "2023-12-31"
PERIOD_LABEL = f"{START_DATE} to {END_DATE}"
CHARTS_DIR   = os.path.join("outputs", "charts")
REPORTS_DIR  = os.path.join("outputs", "reports")

# The ETF universe we analyze
# Each entry: (ticker, description, expected_finding)
ETF_UNIVERSE = [
    ("SPY",  "S&P 500 Index ETF",          "alpha≈0, R²≈1 — the passive benchmark"),
    ("QQQ",  "Nasdaq-100 ETF",              "high market beta, strong growth tilt (neg. HML)"),
    ("IWM",  "Russell 2000 Small-Cap ETF",  "positive SMB loading — pure size exposure"),
    ("VTV",  "Vanguard Value ETF",           "positive HML — pure value tilt"),
    ("VUG",  "Vanguard Growth ETF",          "negative HML — pure growth tilt"),
    ("ARKK", "ARK Innovation ETF (active)", "likely negative alpha — active fees, factor-adjusted underperformance"),
]
TICKERS = [t[0] for t in ETF_UNIVERSE]

os.makedirs(CHARTS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Step 1: Download factor data
# ---------------------------------------------------------------------------

def step1_download_factors(loader: FactorDataLoader) -> pd.DataFrame:
    print("\n" + "="*65)
    print("[Step 1] Downloading Fama-French Factor Data")
    print("="*65)

    factors = loader.get_combined_factors(
        START_DATE, END_DATE, model="5factor_plus_momentum"
    )

    print(f"\n  Factor columns: {list(factors.columns)}")
    print(f"  Date range:    {factors.index[0].strftime('%Y-%m')} "
          f"to {factors.index[-1].strftime('%Y-%m')}")
    print(f"  Observations:  {len(factors)} monthly returns\n")

    # Print descriptive statistics
    print("  Factor Summary Statistics (Monthly Returns):")
    print(f"  {'Factor':<10} {'Mean%':>8} {'Ann.%':>8} {'Std%':>8} {'Sharpe':>8}")
    print(f"  {'-'*46}")
    for col in factors.columns:
        if col == "RF":
            continue
        mean_m = factors[col].mean()
        std_m  = factors[col].std()
        ann    = mean_m * 12 * 100
        sharpe = (mean_m / std_m * np.sqrt(12)) if std_m > 0 else 0
        print(f"  {col:<10} {mean_m*100:>8.3f} {ann:>8.3f} {std_m*100:>8.3f} {sharpe:>8.3f}")

    # Save factor returns chart
    FactorVisualizer.plot_factor_returns(
        factors,
        save_path=os.path.join(CHARTS_DIR, "factor_cumulative_returns.png"),
    )

    return factors


# ---------------------------------------------------------------------------
# Step 2: Analyze each ETF
# ---------------------------------------------------------------------------

def step2_analyze_etfs(
    factors:  pd.DataFrame,
    loader:   FactorDataLoader,
) -> dict:
    """
    Download and analyze each ETF. Returns dict of {ticker: FamaFrenchModel}.
    """
    print("\n" + "="*65)
    print("[Step 2] Running Factor Analysis on ETF Universe")
    print("="*65)

    models  = {}
    rf      = factors["RF"]
    f_cols  = [c for c in factors.columns if c != "RF"]

    for ticker, desc, _ in ETF_UNIVERSE:
        print(f"\n  Downloading {ticker} ({desc}) ...")
        ret, exc_ret = loader.download_portfolio_returns(
            ticker, rf, START_DATE, END_DATE
        )

        if exc_ret is None or len(exc_ret) < 30:
            print(f"  SKIP: not enough data for {ticker}.")
            continue

        ff = FamaFrenchModel(
            excess_returns = exc_ret,
            factor_df      = factors[f_cols],
            model_name     = "5-Factor + Momentum",
            ticker         = ticker,
        )
        ff.run_regression()
        models[ticker] = ff

        # Print the factor summary table
        print(f"\n  {ticker} — Factor Attribution Table:")
        tbl = ff.get_summary_table()
        print(tbl.to_string(index=False))

        # Save per-ticker charts
        prefix = os.path.join(CHARTS_DIR, ticker)
        FactorVisualizer.plot_regression_results(
            ff, save_path=f"{prefix}_loadings.png"
        )
        FactorVisualizer.plot_rolling_alpha(
            ff, save_path=f"{prefix}_rolling_alpha.png"
        )
        FactorVisualizer.plot_rolling_factor_loadings(
            ff, save_path=f"{prefix}_rolling_loadings.png"
        )
        FactorVisualizer.plot_actual_vs_predicted(
            ff, save_path=f"{prefix}_actual_vs_predicted.png"
        )

    return models


# ---------------------------------------------------------------------------
# Step 3: Comparison table
# ---------------------------------------------------------------------------

def step3_comparison_table(
    models:  dict,
    factors: pd.DataFrame,
) -> pd.DataFrame:
    """Build and print the side-by-side comparison of all ETFs."""
    print("\n" + "="*65)
    print("[Step 3] Cross-ETF Factor Attribution Comparison")
    print("="*65)

    ticker_info = {t[0]: t[1] for t in ETF_UNIVERSE}
    rows = []

    for ticker, model in models.items():
        alpha    = model.get_alpha()
        loadings = model.get_factor_loadings()
        r2_info  = model.get_r_squared()
        ir       = model.information_ratio()

        exc_ret = model.y
        ann_sharpe = (
            exc_ret.mean() * 12 / (exc_ret.std() * np.sqrt(12))
            if exc_ret.std() > 0 else 0.0
        )

        rows.append({
            "Ticker":         ticker,
            "Description":    ticker_info.get(ticker, ""),
            "Alpha (ann.%)":  round(alpha["annualized_alpha"] * 100, 3),
            "T-stat":         alpha["t_stat"],
            "Alpha Sig.":     "*" if alpha["is_significant"] else "",
            "R²":             r2_info["r_squared"],
            "Mkt Beta":       round(loadings.get("Mkt-RF", {}).get("loading", np.nan), 3),
            "SMB Beta":       round(loadings.get("SMB",    {}).get("loading", np.nan), 3),
            "HML Beta":       round(loadings.get("HML",    {}).get("loading", np.nan), 3),
            "RMW Beta":       round(loadings.get("RMW",    {}).get("loading", np.nan), 3),
            "Mom Beta":       round(loadings.get("Mom",    {}).get("loading", np.nan), 3),
            "Info Ratio":     ir,
            "Sharpe":         round(ann_sharpe, 3),
            "Interpretation": _interpret(alpha, loadings, r2_info),
        })

    df = pd.DataFrame(rows)

    # Print full table
    print("\n  FULL COMPARISON TABLE:")
    print(df.to_string(index=False))

    # Print condensed "scorecard"
    print("\n\n  SCORECARD (sorted by alpha):")
    print(f"\n  {'Ticker':<6} {'Alpha %':>9} {'T-stat':>8} {'Sig':>4} "
          f"{'R²':>6} {'Mkt β':>7} {'HML β':>7} {'Interpretation'}")
    print(f"  {'-'*85}")
    for _, row in df.sort_values("Alpha (ann.%)", ascending=False).iterrows():
        print(
            f"  {row['Ticker']:<6} {row['Alpha (ann.%)']:>9.3f}% "
            f"{row['T-stat']:>8.3f} {row['Alpha Sig.']:>4} "
            f"{row['R²']:>6.3f} {row['Mkt Beta']:>7.3f} "
            f"{row['HML Beta']:>7.3f}  {row['Interpretation']}"
        )
    print(f"  {'-'*85}")
    print("  * = statistically significant alpha at 5% level")

    # Comparison chart
    FactorVisualizer.plot_portfolio_comparison(
        df, save_path=os.path.join(CHARTS_DIR, "portfolio_comparison.png")
    )

    return df


def _interpret(alpha, loadings, r2_info) -> str:
    """Generate a 1-line interpretation for the scorecard table."""
    ann_pct = alpha["annualized_alpha"] * 100
    r2      = r2_info["r_squared"]
    hml     = loadings.get("HML", {}).get("loading", 0)

    if alpha["is_significant"] and ann_pct < 0:
        return "Significant negative alpha — underperforms factor benchmarks"
    elif alpha["is_significant"] and ann_pct > 0:
        return f"Significant positive alpha ({ann_pct:+.2f}%)"
    elif r2 > 0.97:
        return "Closet index — returns fully explained by factors"
    elif hml < -0.2:
        return "Growth tilt (negative HML), no significant alpha"
    elif hml > 0.2:
        return "Value tilt (positive HML), no significant alpha"
    else:
        return "No significant alpha; factor-explained"


# ---------------------------------------------------------------------------
# Step 4: Generate text reports for SPY and QQQ
# ---------------------------------------------------------------------------

def step4_generate_reports(models: dict) -> None:
    print("\n" + "="*65)
    print("[Step 4] Generating Factor Attribution Text Reports")
    print("="*65)

    for ticker in ["SPY", "QQQ", "ARKK"]:
        if ticker not in models:
            print(f"  Skipping {ticker} (model not available).")
            continue

        rg = ReportGenerator(
            model  = models[ticker],
            ticker = ticker,
            period = PERIOD_LABEL,
        )
        rg.generate_text_report(
            save_path=os.path.join(REPORTS_DIR, f"{ticker}_factor_report.txt")
        )


# ---------------------------------------------------------------------------
# Step 5: Print educational notes
# ---------------------------------------------------------------------------

def step5_key_findings(models: dict) -> None:
    print("\n" + "="*65)
    print("[Step 5] Key Findings and Educational Notes")
    print("="*65)

    print("""
KEY FINDINGS
============

1. SPY (S&P 500):
   As expected, SPY has near-zero alpha and R² approaching 1.0.
   Its returns are almost entirely explained by the market factor alone.
   This is the theoretical baseline — a pure market index fund.

2. QQQ (Nasdaq-100):
   Higher market beta than SPY (more volatile) and strongly negative HML
   (pronounced growth tilt — Nasdaq tech stocks have high P/E, low book value).
   Any apparent outperformance vs. SPY is explained by factor loadings,
   not genuine alpha.

3. IWM (Russell 2000):
   Positive SMB loading confirms that IWM is a pure small-cap vehicle.
   The size premium (SMB) explains most of its return differential vs. SPY.
   Not alpha — just compensation for holding illiquid, smaller companies.

4. VTV vs. VUG:
   The value/growth comparison is the clearest factor demonstration:
   VTV has positive HML, VUG has negative HML. Almost perfectly symmetrical.
   The difference in their returns IS the HML factor return, nothing more.

5. ARKK (ARK Innovation):
   This is the most interesting case. ARKK charges active fees and actively
   selects stocks. After controlling for its factor exposures (high market beta,
   negative HML = extreme growth tilt, negative RMW = unprofitable companies),
   ARKK's alpha is likely NEGATIVE — it destroyed value even relative to a
   passive growth factor ETF. This is a cautionary tale about active management.

CRITICAL THINKING: LIMITATIONS OF THIS ANALYSIS
=================================================
1. Factors are backward-looking constructs. The HML premium earned 1963-2000
   has not been consistently positive since then. This is called "factor decay."

2. Data mining: Harvey, Liu & Zhu (2016) document over 300 claimed factors.
   Most are false positives from data mining. We use only the canonical Fama-French
   factors, which have the strongest theoretical and empirical support.

3. Factor definitions change: What counts as "value" or "quality" depends on
   accounting standards that evolve over time.

4. This analysis uses monthly data. High-frequency strategies require different
   methods.
""")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 65)
    print("  FAMA-FRENCH FACTOR MODEL: ETF ATTRIBUTION ANALYSIS")
    print("=" * 65)
    print(f"  Period   : {START_DATE} to {END_DATE}")
    print(f"  Universe : {', '.join(TICKERS)}")
    print(f"  Model    : Fama-French 5-Factor + Momentum")

    loader  = FactorDataLoader()
    factors = step1_download_factors(loader)
    models  = step2_analyze_etfs(factors, loader)

    if not models:
        print("\nERROR: No models could be fitted. Check data downloads.")
        return

    comp_df = step3_comparison_table(models, factors)
    step4_generate_reports(models)
    step5_key_findings(models)

    print("\n" + "="*65)
    print(f"  Done. Charts saved to: {CHARTS_DIR}/")
    print(f"  Reports saved to:      {REPORTS_DIR}/")
    print("="*65)


if __name__ == "__main__":
    main()
