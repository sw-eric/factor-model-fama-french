# Fama-French Factor Model: Portfolio Attribution Analysis

A complete Python implementation of the Fama-French 3-factor, 5-factor, and
Carhart 4-factor (momentum) asset pricing models. This project decomposes the
returns of ETFs and portfolios into systematic factor exposure vs. genuine alpha —
the core question asked of every portfolio manager at a quantitative investment firm.

---

## What This Project Does

When you observe that a fund returned 15% last year, the relevant question is
**not** "was that good?" The relevant question is: **"How much of that return
was compensation for taking known, tradeable risks — and how much was genuine skill?"**

This project answers that question by decomposing any portfolio's returns into:

1. **Factor exposure (beta)**: Return earned by passively holding systematic risk premia
   — the market, the size premium, the value premium, profitability, investment, momentum.
2. **Genuine alpha**: The residual return that factors cannot explain.

If a fund's alpha is near zero, its returns could be replicated at a fraction of the
cost using factor ETFs. If alpha is statistically positive, the fund is generating
genuine value. If alpha is statistically negative — even after accounting for risk —
the fund is destroying wealth.

---

## The Factors — An Intuitive Guide

### 1. Mkt-RF — The Market Premium

The oldest and most powerful factor. The market portfolio earns a premium over
the risk-free rate because investors demand compensation for bearing market risk
(your portfolio could halve during a recession). This premium averages roughly
5–7% per year historically.

Every diversified stock portfolio has a market beta close to 1.0. A beta of 1.2
means 20% more volatile than the market — you earn more in bull markets and lose
more in bear markets.

### 2. SMB — The Size Premium (Small Minus Big)

Small-cap stocks have historically outperformed large-cap stocks by about 2–3%
per year. Why?
- **Illiquidity risk**: Smaller stocks are harder to trade without moving the price
- **Less analyst coverage**: Less-followed stocks may be mispriced more often
- **Higher distress risk**: Small companies fail more often than mega-caps

A fund with positive SMB loading tilts toward smaller companies. IWM (Russell 2000)
is a pure-play on this factor.

### 3. HML — The Value Premium (High Minus Low)

Value stocks (high book-to-market ratio — "cheap" by accounting measures) have
historically outperformed growth stocks (low book-to-market — "expensive"). Why?
- **Distress risk**: Value companies are often struggling firms — you earn a premium
  for holding that risk
- **Behavioral mispricing**: Investors systematically overpay for exciting growth
  companies and underpay for boring, unloved value companies

Positive HML loading = value fund (VTV). Negative HML = growth fund (QQQ, VUG, ARKK).

### 4. RMW — The Profitability Premium (Robust Minus Weak)

Added in Fama-French (2015). Highly profitable companies outperform unprofitable ones.
Why? Profitable companies generate cash that can be reinvested efficiently or returned
to shareholders. Profitability is more persistent than growth expectations.

ARKK, which specializes in companies that aren't yet profitable, has a strongly
negative RMW loading — systematically betting against this factor.

### 5. CMA — The Investment Premium (Conservative Minus Aggressive)

Firms that invest conservatively (returning cash through dividends and buybacks)
tend to outperform firms that aggressively expand assets. Overinvestment destroys
value — the "empire building" problem. Conservative capital allocation is rewarded.

### 6. Mom (UMD) — The Momentum Premium

Past 12-month winners continue to outperform past losers for roughly 3–12 months.
Momentum is one of the most robust anomalies across asset classes globally.

Notably, Fama & French **excluded momentum from their 5-factor model**. They argue
it is a behavioral anomaly (investors underreact to news) rather than compensation
for systematic risk. Carhart (1997) added it, creating the "4-factor model." We
include all six factors for completeness.

---

## How to Interpret Results

### R² — Factor Explanation Quality

| R² Value | Interpretation |
|---|---|
| 0.99+ | Near-perfect factor explanation. Essentially a passive index fund. |
| 0.95–0.99 | Very high. "Closet indexer" territory if active fees are charged. |
| 0.85–0.95 | High but with meaningful idiosyncratic exposure. |
| 0.70–0.85 | Moderate. Significant alpha or non-factor risk sources. |
| < 0.70 | Low factor explanation. Alternative strategies or concentrated bets. |

### Alpha — Genuine Excess Return

- **Alpha ≈ 0, t-stat < 2**: Returns fully explained by factor exposure. No edge.
- **Alpha > 0, t-stat > 2**: Statistically significant positive alpha. Genuine skill.
- **Alpha < 0, t-stat > 2**: Statistically significant negative alpha. Value destruction.

**Why t-stat matters**: With only 50–100 monthly observations, a point estimate of
alpha = 2% per year has enormous uncertainty. A t-stat < 2 means the observed alpha
is consistent with random chance (could be zero). A t-stat > 2 means we're 95%
confident the alpha is genuinely non-zero.

### Factor Loadings — Style Tilts

| Loading | Implication |
|---|---|
| HML > 0.3 | Strong value tilt |
| HML < -0.3 | Strong growth tilt |
| SMB > 0.3 | Small-cap tilt |
| Mkt > 1.2 | Aggressive / high-beta portfolio |
| Mkt < 0.8 | Defensive / low-beta portfolio |
| Mom > 0 | Momentum strategy (own recent winners) |

---

## Academic Foundation

### Fama & French (1993)
> Fama, E.F. & French, K.R. (1993). "Common Risk Factors in the Returns on Stocks
> and Bonds." *Journal of Financial Economics*, 33(1), 3–56.

Introduced the 3-factor model (Market + Size + Value) as an extension of CAPM.
Showed that a large portion of cross-sectional return variation, previously attributed
to alpha, was actually compensation for systematic factor exposure. Arguably the most
cited paper in empirical finance.

### Fama & French (2015)
> Fama, E.F. & French, K.R. (2015). "A Five-Factor Asset Pricing Model."
> *Journal of Financial Economics*, 116(1), 1–22.

Extended the 3-factor model with profitability (RMW) and investment (CMA) factors.
Motivated by dividend discount theory: if investors set prices rationally, profitability
and investment decisions should predict future returns. Notably excludes momentum.

### Carhart (1997)
> Carhart, M.M. (1997). "On Persistence in Mutual Fund Performance."
> *Journal of Finance*, 52(1), 57–82.

Added a momentum factor to the Fama-French model, creating the "Carhart 4-factor model."
Used this to show that most mutual fund persistence (winning funds staying winners)
was explained by momentum exposure, not manager skill.

---

## Key Finding: The ARKK Case Study

ARKK (ARK Innovation ETF) is one of the most famous active equity funds of the
2010s–2020s. It charges active fees for picking "disruptive technology" companies.

After factor adjustment, ARKK's story becomes sobering:
- **High market beta** (more volatile than market)
- **Strongly negative HML** (pure growth tilt — holds expensive, unprofitable companies)
- **Negative RMW** (companies with no current profitability)
- **Alpha is negative** after accounting for these exposures

Translation: an investor could have gotten a similar (or better) risk-adjusted return
by combining a growth ETF with a leverage strategy — at 1/10th the fee. ARKK was not
generating alpha; it was systematically harvesting well-known risk premia badly.

---

## Project Structure

```
factor-model-fama-french/
├── README.md                      ← You are here
├── requirements.txt               ← Dependencies
├── run.py                         ← Main analysis script
│
├── src/
│   ├── data_loader.py             ← Downloads factor & ETF data
│   ├── factor_model.py            ← OLS regression, alpha, rolling analysis
│   ├── portfolio_analyzer.py      ← High-level ETF and portfolio analysis
│   └── report_generator.py        ← Text research report generation
│
├── visualizer/
│   └── plots.py                   ← All charts
│
├── notebooks/
│   └── factor_deep_dive.ipynb     ← Interactive deep-dive walkthrough
│
└── outputs/
    ├── charts/                    ← Generated charts
    └── reports/                   ← Generated text reports
```

## How to Install and Run

**1. Install dependencies:**
```bash
pip install -r requirements.txt
```

**2. Run the full analysis:**
```bash
python run.py
```

This will:
- Download Fama-French factor data from Ken French's Data Library (~2s)
- Download monthly ETF price data from Yahoo Finance (~10s)
- Run factor regressions for 6 ETFs
- Print factor attribution tables and comparison scorecard
- Generate text reports for SPY, QQQ, and ARKK
- Save ~25 charts to `outputs/charts/`

**3. Explore interactively:**
```bash
jupyter notebook notebooks/factor_deep_dive.ipynb
```

## Skills Demonstrated

- **Time-series econometrics**: OLS regression, rolling windows, t-statistics
- **Asset pricing theory**: Factor models, alpha/beta decomposition
- **Data engineering**: Aligning multiple data sources (Ken French library + Yahoo Finance)
- **Research communication**: Automated text report generation
- **Critical thinking**: Identifying closet indexers, style drift, negative alpha

## Honest Limitations

1. **Factor decay**: Factors documented in academic papers often earn lower premia
   after publication as investors arbitrage them away. Harvey, Liu & Zhu (2016) in
   "...and the Cross-Section of Expected Returns" argue most published factors are
   false positives from data mining.

2. **Backward-looking**: Factor loadings estimated on historical data may not predict
   future exposures, especially for actively managed funds that can shift style.

3. **Factor definitions evolve**: Accounting changes mean that "book value" today
   is not comparable to "book value" in 1970. Factor constructions need updating.

4. **Omitted factors**: Only 6 factors are modeled. Other documented premia
   (quality, low volatility, ESG, liquidity) may be relevant for specific funds.

5. **Monthly frequency**: Some strategies (high-frequency, options) cannot be
   evaluated with monthly data.

---

## References

- Fama, E.F. & French, K.R. (1993). *Journal of Financial Economics*, 33(1), 3–56.
- Fama, E.F. & French, K.R. (2015). *Journal of Financial Economics*, 116(1), 1–22.
- Carhart, M.M. (1997). *Journal of Finance*, 52(1), 57–82.
- Harvey, C.R., Liu, Y. & Zhu, H. (2016). "...and the Cross-Section of Expected Returns." *Review of Financial Studies*, 29(1), 5–68.
