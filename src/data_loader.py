"""
data_loader.py
==============
Downloads Fama-French factor data from Kenneth French's Data Library and
portfolio/ETF return data from Yahoo Finance.

WHERE DOES THE FACTOR DATA COME FROM?
--------------------------------------
Kenneth French (Dartmouth) maintains a publicly available data library at
https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html

This library is the canonical source for academic factor research. Every
Fama-French paper uses this data, and it is updated monthly. The data goes
back to 1926 for US equity factors.

`pandas_datareader` has a built-in connector to this library, making it
trivial to download in Python. The data arrives as *percentages*, so a
value of 0.65 means a 0.65% return for that month. We divide by 100 to
convert to decimal form (0.0065) to keep it consistent with yfinance returns.

WHY MONTHLY DATA?
-----------------
Fama-French regressions are conventionally run on monthly returns, not daily.
Reasons:
  1. Factor data is available monthly (daily factors exist but are noisier)
  2. Monthly reduces microstructure noise (bid-ask bounce, short-term reversals)
  3. Academic literature uses monthly for comparability
  4. 36-month rolling windows give reasonable estimates without too many observations

THE SIX FACTORS
---------------
1. Mkt-RF (Market Risk Premium)
   Return of the stock market minus the risk-free rate.
   This is the CAPM beta factor — the most powerful single factor.
   A portfolio with market beta = 1.2 moves 1.2% for every 1% market move.
   Source: Value-weighted return of all NYSE/AMEX/NASDAQ stocks minus T-bill rate.

2. SMB (Small Minus Big) — Size Factor
   Return of small-cap stocks minus large-cap stocks.
   Historically, smaller companies earn higher returns (the "size premium").
   Why? Illiquidity risk, lower analyst coverage, higher distress risk.
   A positive SMB loading means the portfolio tilts toward smaller companies.
   Source: Fama & French construct 6 size/value portfolios and take differences.

3. HML (High Minus Low) — Value Factor
   Return of value stocks (high book-to-market ratio) minus growth stocks.
   The "value premium": cheap stocks (by book value) historically outperform.
   Why? Distress risk (value stocks are often struggling companies),
   behavioral mispricing, or both.
   A positive HML loading = value tilt; negative HML = growth tilt.

4. RMW (Robust Minus Weak) — Profitability Factor
   Return of highly profitable firms minus unprofitable firms.
   More profitable companies tend to outperform.
   Why? Profitability is persistent and predicts future dividends.
   Added in Fama-French (2015) 5-factor model.

5. CMA (Conservative Minus Aggressive) — Investment Factor
   Return of firms that invest conservatively vs. aggressively.
   Firms that invest less (pay dividends, buy back shares) tend to outperform.
   Why? Overinvestment destroys value; conservative firms return capital.
   Added in Fama-French (2015) 5-factor model.

6. UMD / Mom (Up Minus Down) — Momentum Factor
   Return of past 12-month winners minus past 12-month losers.
   Momentum is one of the most robust anomalies in finance.
   Notably ABSENT from the Fama-French 5-factor model — Fama & French
   controversially argue momentum is a behavioral anomaly, not a risk factor.
   We include it via Carhart (1997) as a robustness check.
"""

import warnings

import numpy  as np
import pandas as pd
import yfinance as yf
import pandas_datareader.data as pdr


class FactorDataLoader:
    """
    Downloads and aligns Fama-French factor data and portfolio return data.

    Parameters
    ----------
    None — all download parameters are passed to individual methods so this
    class can be used flexibly for different date ranges and models.
    """

    # ------------------------------------------------------------------
    # Fama-French 3-Factor
    # ------------------------------------------------------------------

    def download_fama_french_3_factor(
        self, start_date: str, end_date: str
    ) -> pd.DataFrame:
        """
        Download the Fama-French 3-factor data from Ken French's Data Library.

        The 3 factors are:
          - Mkt-RF : Market excess return (market return minus risk-free rate)
          - SMB    : Small minus big (size premium)
          - HML    : High minus low (value premium)

        Plus RF (risk-free rate), needed to convert raw returns to excess returns.

        The data comes in percentage form (e.g., 0.65 = 0.65%), so we divide
        by 100 to get decimal returns for use in OLS regressions.

        Parameters
        ----------
        start_date, end_date : str  ('YYYY-MM-DD')

        Returns
        -------
        pd.DataFrame
            Monthly factor returns in decimal form, indexed by month-end dates.
            Columns: Mkt-RF, SMB, HML, RF
        """
        print("  Downloading Fama-French 3-Factor data from Ken French's library ...")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            raw = pdr.DataReader(
                "F-F_Research_Data_Factors",
                "famafrench",
                start=start_date,
                end=end_date,
            )

        # pdr returns a dict; key 0 is the monthly data
        df = raw[0].copy()

        # Convert from percentage to decimal
        df = df / 100.0
        df.index = pd.to_datetime(df.index.to_timestamp("M"))
        df = df.loc[start_date:end_date]

        print(f"  3-Factor data: {len(df)} monthly observations "
              f"({df.index[0].strftime('%Y-%m')} to {df.index[-1].strftime('%Y-%m')})")
        return df

    # ------------------------------------------------------------------
    # Fama-French 5-Factor
    # ------------------------------------------------------------------

    def download_fama_french_5_factor(
        self, start_date: str, end_date: str
    ) -> pd.DataFrame:
        """
        Download the Fama-French 5-factor data.

        Extends the 3-factor model with:
          - RMW : Robust minus weak (profitability premium)
          - CMA : Conservative minus aggressive (investment premium)

        The 5-factor model was introduced in Fama & French (2015) to address
        anomalies the 3-factor model couldn't explain: highly profitable firms
        and low-investment firms earned higher returns than the 3-factor model
        predicted.

        Returns
        -------
        pd.DataFrame
            Columns: Mkt-RF, SMB, HML, RMW, CMA, RF
        """
        print("  Downloading Fama-French 5-Factor data ...")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            raw = pdr.DataReader(
                "F-F_Research_Data_5_Factors_2x3",
                "famafrench",
                start=start_date,
                end=end_date,
            )

        df = raw[0].copy()
        df = df / 100.0
        df.index = pd.to_datetime(df.index.to_timestamp("M"))
        df = df.loc[start_date:end_date]

        print(f"  5-Factor data: {len(df)} monthly observations")
        return df

    # ------------------------------------------------------------------
    # Momentum factor
    # ------------------------------------------------------------------

    def download_momentum_factor(
        self, start_date: str, end_date: str
    ) -> pd.Series:
        """
        Download the momentum factor (UMD = Up Minus Down).

        Carhart (1997) added momentum to the Fama-French 3-factor model,
        creating the Carhart 4-factor model. Momentum is constructed as:
            UMD = return of past 12-month winners minus past 12-month losers
            (skipping the most recent month to avoid short-term reversal)

        Fama & French deliberately excluded momentum from their 5-factor model.
        They argue it is a behavioral anomaly (investor underreaction to news)
        rather than compensation for systematic risk. This is one of the most
        debated questions in asset pricing.

        UMD (Up Minus Down): Past winners minus past losers. Momentum premium.
        Notably absent from Fama-French 5-factor model — Fama & French argue
        it's not a risk factor but an anomaly. We include it separately for
        robustness.

        Returns
        -------
        pd.Series
            Monthly momentum factor returns, column name 'Mom'.
        """
        print("  Downloading Momentum factor data ...")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            raw = pdr.DataReader(
                "F-F_Momentum_Factor",
                "famafrench",
                start=start_date,
                end=end_date,
            )

        df = raw[0].copy()
        df = df / 100.0
        df.index = pd.to_datetime(df.index.to_timestamp("M"))
        df = df.loc[start_date:end_date]

        # Rename column to 'Mom' for clarity
        df.columns = ["Mom"]

        print(f"  Momentum data: {len(df)} monthly observations")
        return df

    # ------------------------------------------------------------------
    # Portfolio / ETF returns from Yahoo Finance
    # ------------------------------------------------------------------

    def download_portfolio_returns(
        self,
        ticker:       str,
        rf_series:    pd.Series,
        start_date:   str,
        end_date:     str,
    ) -> tuple:
        """
        Download monthly returns for a ticker from Yahoo Finance.

        We use adjusted closing prices (accounting for dividends and splits),
        resample to month-end, and compute simple percentage returns.

        Excess returns = monthly return - monthly risk-free rate

        The risk-free rate is essential because factor regressions use
        excess returns (not raw returns) as the dependent variable. The
        regression is then:
            R_portfolio - RF = alpha + beta_mkt*(Mkt-RF) + beta_smb*SMB + ...

        If we used raw returns instead of excess returns, the intercept would
        capture the risk-free rate instead of alpha, which would be misleading.

        Parameters
        ----------
        ticker : str
            Yahoo Finance ticker (e.g., 'SPY', 'QQQ').
        rf_series : pd.Series
            Monthly risk-free rate from Fama-French data (RF column).
        start_date, end_date : str

        Returns
        -------
        (returns, excess_returns) : tuple of pd.Series
            Both indexed by month-end dates.
        """
        try:
            raw = yf.download(
                ticker,
                start=start_date,
                end=end_date,
                auto_adjust=True,
                progress=False,
            )
            if raw.empty:
                raise ValueError(f"No data returned for {ticker}")

            # yfinance may return a DataFrame even for a single ticker;
            # squeeze to a Series so arithmetic with RF (also a Series) works.
            close = raw["Close"]
            if isinstance(close, pd.DataFrame):
                close = close.iloc[:, 0]   # take the first (only) column

            # Resample to month-end prices, then compute returns
            monthly_px  = close.resample("M").last()
            returns     = monthly_px.pct_change().dropna()
            returns     = returns.squeeze()   # ensure Series, not single-col DataFrame
            returns.name = ticker
            returns.index = pd.to_datetime(returns.index)

            # Align to RF index and compute excess returns
            rf_aligned   = rf_series.reindex(returns.index).ffill().fillna(0)
            excess_ret   = returns - rf_aligned
            excess_ret.name = f"{ticker}_excess"

            return returns, excess_ret

        except Exception as e:
            print(f"  WARNING: Could not download {ticker}: {e}")
            return None, None

    # ------------------------------------------------------------------
    # Convenience: assemble all factors into one DataFrame
    # ------------------------------------------------------------------

    def get_combined_factors(
        self,
        start_date: str,
        end_date:   str,
        model:      str = "5factor_plus_momentum",
    ) -> pd.DataFrame:
        """
        Download and combine all factor data into a single aligned DataFrame.

        Parameters
        ----------
        start_date, end_date : str
        model : str
            One of:
              '3factor'              → Mkt-RF, SMB, HML
              '5factor'              → Mkt-RF, SMB, HML, RMW, CMA
              '5factor_plus_momentum'→ Mkt-RF, SMB, HML, RMW, CMA, Mom

        Returns
        -------
        pd.DataFrame
            Factor columns + RF column, monthly, decimal returns.
        """
        if model == "3factor":
            ff = self.download_fama_french_3_factor(start_date, end_date)
            return ff

        elif model == "5factor":
            ff = self.download_fama_french_5_factor(start_date, end_date)
            return ff

        elif model == "5factor_plus_momentum":
            ff5  = self.download_fama_french_5_factor(start_date, end_date)
            mom  = self.download_momentum_factor(start_date, end_date)
            combined = ff5.join(mom, how="inner")
            return combined

        else:
            raise ValueError(
                f"Unknown model '{model}'. "
                "Choose '3factor', '5factor', or '5factor_plus_momentum'."
            )
