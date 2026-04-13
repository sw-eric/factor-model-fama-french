"""
factor-model-fama-french
========================
Replicates the Fama-French 3-factor, 5-factor, and Carhart 4-factor models
and uses them to decompose portfolio returns into:
  - Systematic factor exposure (market, size, value, profitability, investment, momentum)
  - Idiosyncratic alpha (genuine skill-based return beyond factor exposure)

This is the core toolkit used by quantitative risk teams and multi-strategy
hedge funds to evaluate portfolio managers: does this fund earn its fees through
genuine skill (alpha), or does it simply harvest known, tradeable risk premia?

Academic references
-------------------
- Fama, E.F. & French, K.R. (1993). "Common Risk Factors in the Returns on
  Stocks and Bonds." Journal of Financial Economics, 33(1), 3–56.
- Fama, E.F. & French, K.R. (2015). "A Five-Factor Asset Pricing Model."
  Journal of Financial Economics, 116(1), 1–22.
- Carhart, M.M. (1997). "On Persistence in Mutual Fund Performance."
  Journal of Finance, 52(1), 57–82.
"""
