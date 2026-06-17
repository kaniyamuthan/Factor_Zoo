"""
factors/implementations.py — Concrete Factor Implementations

Implements all nine academic equity factors:

    1. Market Factor (MKT)       — Sharpe/Lintner CAPM excess return
    2. Size (SMB)                — Fama & French (1993)
    3. Value (HML)               — Fama & French (1993)
    4. Momentum (MOM)            — Jegadeesh & Titman (1993)
    5. Short-Term Reversal (STR) — Jegadeesh (1990), Lehmann (1990)
    6. Low Volatility (LVOL)     — Baker, Bradley & Wurgler (2011)
    7. Quality (QMJ)             — Asness, Frazzini & Pedersen (2019)
    8. Profitability (RMW)       — Novy-Marx (2013), Fama & French (2015)
    9. Investment (CMA)          — Fama & French (2015)

Each factor follows the Template Method pattern from FactorBase:
    _compute_signal() → FactorBase.compute() handles the rest.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from ..utils import TRADING_DAYS_PER_MONTH, TRADING_DAYS_PER_YEAR, setup_logger
from .base import FactorBase

logger = setup_logger(__name__)


# ── 1. Market Factor ──────────────────────────────────────────────────────────

class MarketFactor(FactorBase):
    """
    Market Factor (MKT-RF): Excess return of the value-weighted market portfolio.

    Construction:
        MKT = r_vw_market - r_f

    where r_vw_market is the value-weighted return of all stocks in the
    universe and r_f is the risk-free rate.

    Reference:
        Sharpe (1964), Lintner (1965), Black (1972)
    """

    def __init__(self, risk_free_rate: float = 0.02 / 252) -> None:
        """
        Parameters
        ----------
        risk_free_rate : float
            Daily risk-free rate (default: 2% annual / 252).
        """
        # Market factor is not long-short; we override this
        super().__init__(
            name="MKT",
            n_quantiles=1,
            long_quantile=1,
            short_quantile=1,
            rebalance_freq="daily",
        )
        self.risk_free_rate = risk_free_rate

    def _compute_signal(self, data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """Signal is trivially 1 for all stocks (market portfolio)."""
        returns = data["returns"]
        # Return a constant signal (all stocks equally eligible)
        return pd.DataFrame(1.0, index=returns.index, columns=returns.columns)

    def compute(self, data: Dict[str, pd.DataFrame]) -> "MarketFactor":
        """
        Override compute to build value-weighted market return directly.

        Parameters
        ----------
        data : Dict[str, pd.DataFrame]
            Data dictionary with "returns" and optionally "market_caps".

        Returns
        -------
        MarketFactor
            Self for method chaining.
        """
        returns = data["returns"]
        market_caps = data.get("market_caps")

        if market_caps is not None:
            # Value-weighted market return
            common = returns.columns.intersection(market_caps.columns)
            ret = returns[common]
            caps = market_caps[common].reindex(ret.index).ffill()

            # Normalize weights each day
            weights = caps.div(caps.sum(axis=1), axis=0)
            vw_return = (ret * weights).sum(axis=1)
        else:
            # Equal-weighted fallback
            vw_return = returns.mean(axis=1)

        # Excess return over risk-free
        self.long_short_returns = vw_return - self.risk_free_rate
        self.long_short_returns.name = self.name

        # Dummy signal and quantile returns for compatibility
        self.signal = pd.DataFrame(1.0, index=returns.index, columns=returns.columns)
        self.quantile_returns = pd.DataFrame({"Q1": self.long_short_returns})
        self.turnover = pd.Series(0.0, index=returns.index, name="turnover")

        logger.info(f"Market factor computed: {len(self.long_short_returns)} days")
        return self


# ── 2. Size Factor (SMB) ──────────────────────────────────────────────────────

class SizeFactor(FactorBase):
    """
    Size Factor (SMB — Small Minus Big).

    Signal: Market capitalization (negative, so small = high rank).
    Long small-cap stocks, short large-cap stocks.

    Construction:
        SMB = (Q1 portfolio return) - (Q5 portfolio return)

    where Q1 contains the smallest stocks by market cap.

    Reference:
        Fama & French (1993), "Common risk factors in the returns
        on stocks and bonds", Journal of Financial Economics.
    """

    def __init__(self) -> None:
        super().__init__(
            name="SMB",
            n_quantiles=5,
            long_quantile=1,   # Long small (low market cap → quantile 1)
            short_quantile=5,  # Short large (high market cap → quantile 5)
            rebalance_freq="monthly",
            dollar_neutral=True,
        )

    def _compute_signal(self, data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """
        Compute size signal: negative log market cap.

        We negate so that small stocks have a HIGH signal value
        (consistent with the convention that high signal → long).

        Parameters
        ----------
        data : Dict[str, pd.DataFrame]
            Must contain "market_caps".

        Returns
        -------
        pd.DataFrame
            Negative log market cap signal.
        """
        market_caps = data.get("market_caps")
        if market_caps is None:
            # Fallback: use price as a proxy for size (imperfect)
            logger.warning("No market caps available; using price as size proxy.")
            return -np.log(data["prices"].clip(lower=0.01))

        # Negative log market cap: smaller cap → higher signal → long
        signal = -np.log(market_caps.clip(lower=1.0))

        # Monthly resampling: use end-of-month market cap
        signal = signal.resample("BME").last().reindex(
            data["returns"].index, method="ffill"
        )
        return signal


# ── 3. Value Factor (HML) ─────────────────────────────────────────────────────

class ValueFactor(FactorBase):
    """
    Value Factor (HML — High Minus Low Book-to-Market).

    Signal: Book-to-market ratio (B/M).
    Long high B/M stocks (value), short low B/M stocks (growth).

    Construction uses a 6-month accounting data lag to ensure
    point-in-time validity (avoid look-ahead bias).

    Reference:
        Fama & French (1993), "Common risk factors in the returns
        on stocks and bonds", Journal of Financial Economics.
    """

    def __init__(self, lag_months: int = 6) -> None:
        """
        Parameters
        ----------
        lag_months : int
            Accounting data reporting lag (default: 6 months).
        """
        super().__init__(
            name="HML",
            n_quantiles=5,
            long_quantile=5,   # High B/M = value (long)
            short_quantile=1,  # Low B/M = growth (short)
            rebalance_freq="annual",
            dollar_neutral=True,
        )
        self.lag_months = lag_months

    def _compute_signal(self, data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """
        Compute book-to-market ratio with 6-month reporting lag.

        B/M = Book Value of Equity / Market Capitalization

        Parameters
        ----------
        data : Dict[str, pd.DataFrame]
            Must contain "book_value" and "market_caps".

        Returns
        -------
        pd.DataFrame
            B/M signal (lagged to ensure point-in-time validity).
        """
        book_value = data.get("book_value")
        market_caps = data.get("market_caps")
        returns = data["returns"]

        if book_value is None or market_caps is None:
            logger.warning("Missing book_value or market_caps; using synthetic proxy.")
            # Synthetic: random B/M to demonstrate pipeline
            np.random.seed(123)
            signal = pd.DataFrame(
                np.random.lognormal(0, 0.5, (len(returns), len(returns.columns))),
                index=returns.index,
                columns=returns.columns,
            )
            return signal

        # Compute B/M at annual frequency
        common_tickers = book_value.columns.intersection(market_caps.columns)
        bv = book_value[common_tickers]
        mc = market_caps[common_tickers].resample("YE").last()

        # Point-in-time: lag book value by 6 months
        bv_lagged = bv.shift(1)  # shift by 1 year (annual data)
        bm_ratio = bv_lagged.div(mc.clip(lower=1e6))

        # Replace negative B/M (negative book equity) with NaN
        bm_ratio = bm_ratio.where(bm_ratio > 0, other=np.nan)
        bm_ratio = np.log(bm_ratio.clip(lower=0.001))  # log B/M

        # Forward-fill to daily frequency
        signal = bm_ratio.reindex(returns.index, method="ffill")
        return signal.reindex(columns=returns.columns)


# ── 4. Momentum Factor ────────────────────────────────────────────────────────

class MomentumFactor(FactorBase):
    """
    Momentum Factor (MOM — 12-1 Month Momentum).

    Signal: Cumulative return over months [-12, -2] (skip most recent month
    to avoid short-term reversal contamination).

    Long past winners, short past losers.

    Reference:
        Jegadeesh & Titman (1993), "Returns to Buying Winners and
        Selling Losers", Journal of Finance.
        Carhart (1997), "On Persistence in Mutual Fund Performance".
    """

    def __init__(
        self,
        formation_period: int = 252,
        skip_period: int = 21,
    ) -> None:
        """
        Parameters
        ----------
        formation_period : int
            Lookback window in trading days (default: 252 = 12 months).
        skip_period : int
            Recent days to skip (default: 21 = 1 month).
        """
        super().__init__(
            name="MOM",
            n_quantiles=5,
            long_quantile=5,   # Past winners
            short_quantile=1,  # Past losers
            rebalance_freq="monthly",
            dollar_neutral=True,
        )
        self.formation_period = formation_period
        self.skip_period = skip_period

    def _compute_signal(self, data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """
        Compute 12-1 month cumulative return.

        Momentum signal = prod(1 + r_t) for t in [-252, -22] - 1

        Parameters
        ----------
        data : Dict[str, pd.DataFrame]
            Must contain "returns".

        Returns
        -------
        pd.DataFrame
            Momentum signal (cumulative return over formation period).
        """
        returns = data["returns"]

        # Cumulative return from -formation_period to -skip_period
        # Using log returns for numerical stability
        log_ret = np.log1p(returns.fillna(0))

        # Rolling sum of log returns over formation window
        long_window = log_ret.rolling(self.formation_period, min_periods=126).sum()

        # Subtract the most recent skip_period (avoid reversal overlap)
        short_window = log_ret.rolling(self.skip_period, min_periods=5).sum()

        # 12-1 momentum: long window minus skip period
        signal = (long_window - short_window).shift(self.skip_period)

        # Replace infinities and NaN
        signal = signal.replace([np.inf, -np.inf], np.nan)
        return signal


# ── 5. Short-Term Reversal ────────────────────────────────────────────────────

class ReversalFactor(FactorBase):
    """
    Short-Term Reversal Factor (STR).

    Signal: Prior 1-month return (inverted — buy prior losers).

    Stocks that declined in the prior month tend to outperform
    in the next month due to microstructure liquidity effects.

    Reference:
        Jegadeesh (1990), "Evidence of Predictable Behavior of Security Returns"
        Lehmann (1990), "Fads, Martingales, and Market Efficiency"
    """

    def __init__(self, formation_period: int = 21) -> None:
        """
        Parameters
        ----------
        formation_period : int
            Lookback window in trading days (default: 21 = 1 month).
        """
        super().__init__(
            name="STR",
            n_quantiles=5,
            long_quantile=1,   # Prior losers (contrarian: buy low)
            short_quantile=5,  # Prior winners (contrarian: sell high)
            rebalance_freq="monthly",
            dollar_neutral=True,
        )
        self.formation_period = formation_period

    def _compute_signal(self, data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """
        Compute 1-month cumulative return (inverted).

        STR signal = -1 × prior_month_return

        (Negative so that prior losers have HIGH signal → long.)

        Parameters
        ----------
        data : Dict[str, pd.DataFrame]
            Must contain "returns".

        Returns
        -------
        pd.DataFrame
            Short-term reversal signal.
        """
        returns = data["returns"]
        log_ret = np.log1p(returns.fillna(0))

        # Prior 1-month cumulative log return
        one_month_ret = log_ret.rolling(self.formation_period, min_periods=10).sum()

        # Negate: prior losers get HIGH signal value (we go long them)
        signal = -one_month_ret.shift(1)  # Lag 1 day to avoid look-ahead
        return signal.replace([np.inf, -np.inf], np.nan)


# ── 6. Low Volatility Factor ──────────────────────────────────────────────────

class LowVolatilityFactor(FactorBase):
    """
    Low Volatility Factor (LVOL — Low Minus High Volatility).

    Signal: Realized daily return volatility (inverted — buy low vol stocks).

    Low volatility stocks persistently outperform high volatility stocks
    on a risk-adjusted basis — the "volatility anomaly."

    Reference:
        Baker, Bradley & Wurgler (2011), "Benchmarks as Limits to Arbitrage"
        Ang, Hodrick, Xing & Zhang (2006), "The Cross-Section of Volatility and
            Expected Returns"
        Frazzini & Pedersen (2014), "Betting Against Beta"
    """

    def __init__(self, estimation_window: int = 252, min_obs: int = 126) -> None:
        """
        Parameters
        ----------
        estimation_window : int
            Rolling window for realized volatility (default: 252 = 1 year).
        min_obs : int
            Minimum observations required for volatility estimate.
        """
        super().__init__(
            name="LVOL",
            n_quantiles=5,
            long_quantile=1,   # Low volatility (long)
            short_quantile=5,  # High volatility (short)
            rebalance_freq="monthly",
            dollar_neutral=True,
        )
        self.estimation_window = estimation_window
        self.min_obs = min_obs

    def _compute_signal(self, data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """
        Compute realized daily return volatility (inverted).

        LVOL signal = -1 × std(daily_returns, window=252)

        (Negative so that low-vol stocks have HIGH signal → long.)

        Parameters
        ----------
        data : Dict[str, pd.DataFrame]
            Must contain "returns".

        Returns
        -------
        pd.DataFrame
            Low-volatility signal.
        """
        returns = data["returns"]

        # Realized volatility: rolling standard deviation
        vol = returns.rolling(
            self.estimation_window,
            min_periods=self.min_obs,
        ).std()

        # Annualize
        vol = vol * np.sqrt(TRADING_DAYS_PER_YEAR)

        # Invert: low vol → high signal (long)
        signal = -vol.shift(1)  # Lag 1 day
        return signal.replace([np.inf, -np.inf], np.nan)


# ── 7. Quality Factor (QMJ) ───────────────────────────────────────────────────

class QualityFactor(FactorBase):
    """
    Quality Factor (QMJ — Quality Minus Junk).

    Composite quality score combining:
        - Profitability (ROE, ROA, gross margin)
        - Growth (5-year earnings growth)
        - Safety (low leverage, low volatility of earnings)
        - Payout (dividend yield, net buybacks)

    Long high-quality stocks, short junk (low-quality) stocks.

    Reference:
        Asness, Frazzini & Pedersen (2019), "Quality Minus Junk",
        Review of Accounting Studies.
    """

    def __init__(self) -> None:
        super().__init__(
            name="QMJ",
            n_quantiles=5,
            long_quantile=5,   # High quality
            short_quantile=1,  # Low quality (junk)
            rebalance_freq="quarterly",
            dollar_neutral=True,
        )

    def _compute_signal(self, data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """
        Compute composite quality score.

        Quality = 0.25 × z(ROE) + 0.25 × z(ROA) +
                  0.25 × z(GrossMargin) + 0.25 × z(-Accruals)

        where z() is cross-sectional z-score standardization.

        Parameters
        ----------
        data : Dict[str, pd.DataFrame]
            Must contain "earnings", "book_value", "total_assets",
            "revenue", "cogs".

        Returns
        -------
        pd.DataFrame
            Composite quality signal.
        """
        returns = data["returns"]
        earnings = data.get("earnings")
        book_value = data.get("book_value")
        total_assets = data.get("total_assets")
        revenue = data.get("revenue")
        cogs = data.get("cogs")

        if any(v is None for v in [earnings, book_value, total_assets, revenue, cogs]):
            logger.warning("Missing fundamentals for QMJ; using synthetic proxy.")
            np.random.seed(456)
            signal = pd.DataFrame(
                np.random.normal(0, 1, (len(returns), len(returns.columns))),
                index=returns.index,
                columns=returns.columns,
            )
            return signal

        common = (
            earnings.columns
            .intersection(book_value.columns)
            .intersection(total_assets.columns)
            .intersection(revenue.columns)
            .intersection(cogs.columns)
        )

        # Compute quality sub-components (annual)
        roe = earnings[common].div(book_value[common].clip(lower=1e6))
        roa = earnings[common].div(total_assets[common].clip(lower=1e6))
        gross_margin = (revenue[common] - cogs[common]).div(
            revenue[common].clip(lower=1e6)
        )
        # Accruals proxy: (net income - operating cash flow) / assets
        # Simplified here as earnings/assets - roa rank
        accruals = -roe  # Negative correlation with quality (higher accruals = lower quality)

        # Cross-sectional z-score each component
        def z_score_cs(df: pd.DataFrame) -> pd.DataFrame:
            return df.apply(
                lambda row: (row - row.mean()) / (row.std() + 1e-8), axis=1
            )

        quality = (
            0.25 * z_score_cs(roe)
            + 0.25 * z_score_cs(roa)
            + 0.25 * z_score_cs(gross_margin)
            + 0.25 * z_score_cs(-accruals)
        )

        # Forward-fill annual data to daily
        signal = quality.reindex(returns.index, method="ffill")
        return signal.reindex(columns=returns.columns)


# ── 8. Profitability Factor (RMW) ─────────────────────────────────────────────

class ProfitabilityFactor(FactorBase):
    """
    Profitability Factor (RMW — Robust Minus Weak).

    Signal: Gross profitability = (Revenue - COGS) / Total Assets.

    Novy-Marx (2013) shows that gross profitability has roughly the same
    predictive power for expected returns as book-to-market ratio.
    Adopted into the Fama-French 5-factor model.

    Reference:
        Novy-Marx (2013), "The Other Side of Value: The Gross Profitability
            Premium", Journal of Financial Economics.
        Fama & French (2015), "A Five-Factor Asset Pricing Model".
    """

    def __init__(self) -> None:
        super().__init__(
            name="RMW",
            n_quantiles=5,
            long_quantile=5,   # Robust profitability (long)
            short_quantile=1,  # Weak profitability (short)
            rebalance_freq="annual",
            dollar_neutral=True,
        )

    def _compute_signal(self, data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """
        Compute gross profitability: (Revenue - COGS) / Total Assets.

        Parameters
        ----------
        data : Dict[str, pd.DataFrame]
            Must contain "revenue", "cogs", "total_assets".

        Returns
        -------
        pd.DataFrame
            Gross profitability signal.
        """
        returns = data["returns"]
        revenue = data.get("revenue")
        cogs = data.get("cogs")
        total_assets = data.get("total_assets")

        if any(v is None for v in [revenue, cogs, total_assets]):
            logger.warning("Missing fundamentals for RMW; using synthetic proxy.")
            np.random.seed(789)
            signal = pd.DataFrame(
                np.random.normal(0, 1, (len(returns), len(returns.columns))),
                index=returns.index,
                columns=returns.columns,
            )
            return signal

        common = (
            revenue.columns
            .intersection(cogs.columns)
            .intersection(total_assets.columns)
        )

        gross_profit = (revenue[common] - cogs[common]).clip(lower=0)
        gross_profitability = gross_profit.div(total_assets[common].clip(lower=1e6))

        # Log-transform to normalize skewed distribution
        signal_annual = np.log1p(gross_profitability.clip(lower=0))

        # Forward-fill to daily
        signal = signal_annual.reindex(returns.index, method="ffill")
        return signal.reindex(columns=returns.columns)


# ── 9. Investment Factor (CMA) ────────────────────────────────────────────────

class InvestmentFactor(FactorBase):
    """
    Investment Factor (CMA — Conservative Minus Aggressive).

    Signal: Year-over-year asset growth rate (inverted).
    Long conservative investors (low asset growth), short aggressive.

    Firms with high asset growth subsequently underperform — consistent
    with share issuance, overinvestment, and mispricing theories.

    Reference:
        Fama & French (2015), "A Five-Factor Asset Pricing Model".
        Titman, Wei & Xie (2004), "Capital Investments and Stock Returns".
        Cooper, Gulen & Schill (2008), "Asset Growth and the Cross-Section
            of Stock Returns".
    """

    def __init__(self) -> None:
        super().__init__(
            name="CMA",
            n_quantiles=5,
            long_quantile=1,   # Low asset growth = conservative (long)
            short_quantile=5,  # High asset growth = aggressive (short)
            rebalance_freq="annual",
            dollar_neutral=True,
        )

    def _compute_signal(self, data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """
        Compute year-over-year asset growth (inverted).

        CMA signal = -1 × (Assets_t - Assets_{t-1}) / Assets_{t-1}

        (Negative so that low-growth firms have HIGH signal → long.)

        Parameters
        ----------
        data : Dict[str, pd.DataFrame]
            Must contain "total_assets".

        Returns
        -------
        pd.DataFrame
            Investment signal (inverted asset growth).
        """
        returns = data["returns"]
        total_assets = data.get("total_assets")

        if total_assets is None:
            logger.warning("Missing total_assets for CMA; using synthetic proxy.")
            np.random.seed(101)
            signal = pd.DataFrame(
                np.random.normal(0, 0.3, (len(returns), len(returns.columns))),
                index=returns.index,
                columns=returns.columns,
            )
            return signal

        # YoY asset growth rate
        asset_growth = total_assets.pct_change(periods=1)  # 1-year lag (annual data)

        # Clip extreme growth (mergers/acquisitions)
        asset_growth = asset_growth.clip(lower=-0.5, upper=5.0)

        # Invert: low growth → high signal (long)
        signal_annual = -asset_growth

        # Forward-fill to daily
        signal = signal_annual.reindex(returns.index, method="ffill")
        return signal.reindex(columns=returns.columns)


# ── Factor Registry ───────────────────────────────────────────────────────────

FACTOR_REGISTRY: Dict[str, type] = {
    # Long names (original)
    "market":         MarketFactor,
    "size":           SizeFactor,
    "value":          ValueFactor,
    "momentum":       MomentumFactor,
    "reversal":       ReversalFactor,
    "low_volatility": LowVolatilityFactor,
    "quality":        QualityFactor,
    "profitability":  ProfitabilityFactor,
    "investment":     InvestmentFactor,
    # Standard 2-3 letter codes (used throughout tests, notebooks, and papers)
    "MKT":  MarketFactor,
    "SMB":  SizeFactor,
    "HML":  ValueFactor,
    "MOM":  MomentumFactor,
    "STR":  ReversalFactor,
    "LVOL": LowVolatilityFactor,
    "QMJ":  QualityFactor,
    "RMW":  ProfitabilityFactor,
    "CMA":  InvestmentFactor,
}


def build_factor(factor_name: str, **kwargs) -> FactorBase:
    """
    Factory function to instantiate a factor by name.

    Parameters
    ----------
    factor_name : str
        Factor identifier from FACTOR_REGISTRY.
    **kwargs
        Additional keyword arguments passed to the factor constructor.

    Returns
    -------
    FactorBase
        Instantiated factor object.

    Raises
    ------
    ValueError
        If factor_name is not found in the registry.
    """
    if factor_name not in FACTOR_REGISTRY:
        raise ValueError(
            f"Unknown factor: '{factor_name}'. "
            f"Available: {list(FACTOR_REGISTRY.keys())}"
        )
    return FACTOR_REGISTRY[factor_name](**kwargs)


def build_all_factors() -> Dict[str, FactorBase]:
    """
    Instantiate all factors in the registry with default parameters.

    Returns
    -------
    Dict[str, FactorBase]
        Dictionary mapping factor name → factor instance.
    """
    return {name: cls() for name, cls in FACTOR_REGISTRY.items()}


# ---------------------------------------------------------------------------
# Convenience API — wraps the data-dict-based API for tests and notebooks
# ---------------------------------------------------------------------------

class _FactorHandle:
    """
    Thin handle returned by build_factor() that exposes the simplified
    test-suite API (compute_ls_returns, compute_signal, etc.) by
    wrapping a pre-computed FactorBase instance.
    """

    def __init__(self, factor: "FactorBase", data: dict) -> None:
        self._factor = factor
        self._data = data
        # Run the full computation pipeline once
        self._factor.compute(data)

    def compute_signal(self) -> pd.DataFrame:
        return self._factor.signal if self._factor.signal is not None else pd.DataFrame()

    def compute_ls_returns(self) -> pd.Series:
        ls = self._factor.long_short_returns
        return ls if ls is not None else pd.Series(dtype=float)

    def compute_quantile_returns(self, n_quantiles: int = 5) -> pd.DataFrame:
        qr = self._factor.quantile_returns
        return qr if qr is not None else pd.DataFrame()

    def compute_turnover(self) -> pd.Series:
        to = self._factor.turnover
        return to if to is not None else pd.Series(dtype=float)

    def compute_ic(self, forward_period: int = 1) -> pd.Series:
        """Rank correlation between signal and next-period returns."""
        signal = self._factor.signal
        returns = self._data.get("returns")
        if signal is None or returns is None:
            return pd.Series(dtype=float)
        from scipy.stats import spearmanr
        dates = signal.index.intersection(returns.index[:-forward_period])
        ic_values = []
        for date in dates:
            try:
                s = signal.loc[date].dropna()
                fwd_ret = returns.loc[
                    returns.index[returns.index.get_loc(date) + forward_period]
                ]
                common = s.index.intersection(fwd_ret.dropna().index)
                if len(common) < 10:
                    ic_values.append(float("nan"))
                    continue
                rho, _ = spearmanr(s[common], fwd_ret[common])
                ic_values.append(rho)
            except Exception:
                ic_values.append(float("nan"))
        return pd.Series(ic_values, index=dates, name="IC")

    def compute_stats(self) -> dict:
        ls = self.compute_ls_returns().dropna()
        if len(ls) == 0:
            return {
                "mean_return": float("nan"),
                "annualized_return": float("nan"),
                "annualized_vol": float("nan"),
                "sharpe_ratio": float("nan"),
                "sortino_ratio": float("nan"),
                "max_drawdown": float("nan"),
                "avg_turnover": float("nan"),
            }
        ann = 252
        mean_r = ls.mean()
        ann_r = mean_r * ann
        ann_v = ls.std() * (ann ** 0.5)
        sharpe = ann_r / ann_v if ann_v > 0 else float("nan")
        # Sortino
        downside = ls[ls < 0].std() * (ann ** 0.5)
        sortino = ann_r / downside if downside > 0 else float("nan")
        # Max drawdown
        cum = (1 + ls).cumprod()
        roll_max = cum.expanding().max()
        mdd = ((cum - roll_max) / roll_max).min()
        # Avg turnover
        to = self.compute_turnover().dropna()
        avg_to = to.mean() if len(to) > 0 else float("nan")
        return {
            "mean_return": mean_r,
            "annualized_return": ann_r,
            "annualized_vol": ann_v,
            "sharpe_ratio": sharpe,
            "sortino_ratio": sortino,
            "max_drawdown": mdd,
            "avg_turnover": avg_to,
        }


def build_factor(
    factor_name: str,
    returns: "pd.DataFrame | None" = None,
    market_caps: "pd.DataFrame | None" = None,
    fundamentals=None,
    **kwargs,
) -> "_FactorHandle":
    """
    Factory that builds and computes a factor, returning a handle with the
    simplified test-suite API.

    Parameters
    ----------
    factor_name : str
        Short code (e.g. 'MOM') or long name (e.g. 'momentum').
    returns : pd.DataFrame
        Daily stock returns (rows=dates, cols=tickers).
    market_caps : pd.DataFrame
        Market capitalizations (same shape as returns).
    fundamentals : dict or pd.DataFrame, optional
        Fundamental data. Dict keys: 'book_value', 'earnings', 'assets',
        'revenue', 'cogs'.
    **kwargs
        Extra arguments forwarded to the factor constructor.

    Returns
    -------
    _FactorHandle
        Object with compute_signal(), compute_ls_returns(), compute_stats(), etc.
    """
    # Resolve short-code duplicates — use de-duplicated registry
    _canonical = {
        "MKT": "market", "SMB": "size", "HML": "value", "MOM": "momentum",
        "STR": "reversal", "LVOL": "low_volatility", "QMJ": "quality",
        "RMW": "profitability", "CMA": "investment",
    }
    key = _canonical.get(factor_name, factor_name)

    _base_registry = {
        "market": MarketFactor,
        "size": SizeFactor,
        "value": ValueFactor,
        "momentum": MomentumFactor,
        "reversal": ReversalFactor,
        "low_volatility": LowVolatilityFactor,
        "quality": QualityFactor,
        "profitability": ProfitabilityFactor,
        "investment": InvestmentFactor,
    }

    if key not in _base_registry:
        raise ValueError(
            f"Unknown factor: '{factor_name}'. "
            f"Available codes: {list(_canonical.keys())} or {list(_base_registry.keys())}"
        )

    factor_cls = _base_registry[key]
    try:
        factor_instance = factor_cls(**kwargs)
    except TypeError:
        factor_instance = factor_cls()

    # Build the data dict
    data: dict = {}
    if returns is not None:
        data["returns"] = returns
        # Derive simple prices from cumulative returns if not provided
        data["prices"] = (1 + returns).cumprod() * 100.0
    if market_caps is not None:
        data["market_caps"] = market_caps
    if fundamentals is not None:
        if isinstance(fundamentals, dict):
            data.update(fundamentals)
        else:
            # Assume DataFrame with columns as metric names
            for col in fundamentals.columns:
                data[col] = fundamentals[col]

    return _FactorHandle(factor_instance, data)
