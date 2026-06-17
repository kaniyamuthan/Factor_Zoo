"""
factors/base.py — Abstract Base Factor Class

Defines the FactorBase interface that all factor implementations inherit.
Ensures consistent API: compute_signal() → build_portfolios() → get_returns().

Design pattern: Template Method — subclasses implement _compute_signal(),
the base class handles quantile assignment, portfolio construction,
and long-short return calculation.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..utils import (
    TRADING_DAYS_PER_MONTH,
    TRADING_DAYS_PER_YEAR,
    assign_quantiles,
    cross_sectional_rank,
    setup_logger,
    standardize,
    winsorize,
)

logger = setup_logger(__name__)


class FactorBase(ABC):
    """
    Abstract base class for all equity factors.

    Subclasses must implement:
        _compute_signal() → pd.DataFrame

    The base class provides:
        - Cross-sectional ranking and standardization
        - Quantile portfolio assignment
        - Long-short return computation
        - Turnover calculation
        - IC computation
        - Rolling IC analysis

    Parameters
    ----------
    name : str
        Factor name.
    n_quantiles : int
        Number of quantile portfolios (5 = quintiles).
    long_quantile : int
        Quantile to go long (typically 5 = top).
    short_quantile : int
        Quantile to go short (typically 1 = bottom).
    rebalance_freq : str
        Rebalance frequency: "daily", "weekly", "monthly".
    winsorize_signal : bool
        Whether to winsorize the factor signal before ranking.
    dollar_neutral : bool
        Enforce dollar neutrality in long-short portfolio.
    """

    def __init__(
        self,
        name: str,
        n_quantiles: int = 5,
        long_quantile: int = 5,
        short_quantile: int = 1,
        rebalance_freq: str = "monthly",
        winsorize_signal: bool = True,
        dollar_neutral: bool = True,
    ) -> None:
        self.name = name
        self.n_quantiles = n_quantiles
        self.long_quantile = long_quantile
        self.short_quantile = short_quantile
        self.rebalance_freq = rebalance_freq
        self.winsorize_signal = winsorize_signal
        self.dollar_neutral = dollar_neutral

        # Populated after compute()
        self.signal: Optional[pd.DataFrame] = None
        self.quantile_assignments: Optional[pd.DataFrame] = None
        self.quantile_returns: Optional[pd.DataFrame] = None
        self.long_short_returns: Optional[pd.Series] = None
        self.turnover: Optional[pd.Series] = None

        logger.info(f"Factor initialized: {name}")

    @abstractmethod
    def _compute_signal(self, data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """
        Compute the raw factor signal.

        Parameters
        ----------
        data : Dict[str, pd.DataFrame]
            Data dictionary with keys: "prices", "returns", "market_caps", etc.

        Returns
        -------
        pd.DataFrame
            Signal DataFrame (rows=dates, cols=tickers).
            Higher values should correspond to the long side.
        """
        ...

    def compute(self, data: Dict[str, pd.DataFrame]) -> "FactorBase":
        """
        Full factor computation pipeline.

        Steps:
            1. Compute raw signal
            2. Winsorize and standardize
            3. Assign quantile portfolios
            4. Compute quantile and long-short returns
            5. Compute turnover

        Parameters
        ----------
        data : Dict[str, pd.DataFrame]
            Data dictionary.

        Returns
        -------
        FactorBase
            Self (for method chaining).
        """
        logger.info(f"Computing factor: {self.name}")

        # Step 1: Compute raw signal
        raw_signal = self._compute_signal(data)

        # Step 2: Clean signal
        self.signal = self._clean_signal(raw_signal)

        # Step 3: Get rebalance dates
        rebalance_dates = self._get_rebalance_dates(self.signal.index)

        # Step 4: Assign quantiles
        self.quantile_assignments = self._assign_quantile_portfolios(
            self.signal, rebalance_dates
        )

        # Step 5: Compute returns
        returns = data.get("returns")
        if returns is not None:
            self.quantile_returns = self._compute_quantile_returns(
                returns, self.quantile_assignments, rebalance_dates
            )
            self.long_short_returns = self._compute_long_short_returns(
                self.quantile_returns
            )
            self.turnover = self._compute_turnover(self.quantile_assignments)

        logger.info(f"Factor {self.name} computed successfully.")
        return self

    def _clean_signal(self, signal: pd.DataFrame) -> pd.DataFrame:
        """
        Winsorize and standardize the signal cross-sectionally.

        Parameters
        ----------
        signal : pd.DataFrame
            Raw factor signal.

        Returns
        -------
        pd.DataFrame
            Cleaned signal.
        """
        if self.winsorize_signal:
            # Apply winsorization cross-sectionally (each row)
            signal = signal.apply(
                lambda row: winsorize(row.dropna(), lower=0.01, upper=0.99)
                if row.notna().sum() > 10 else row,
                axis=1,
            )
        return signal

    def _get_rebalance_dates(self, dates: pd.DatetimeIndex) -> pd.DatetimeIndex:
        """
        Extract rebalance dates based on rebalance frequency.

        Parameters
        ----------
        dates : pd.DatetimeIndex
            Full date range.

        Returns
        -------
        pd.DatetimeIndex
            Subset of dates corresponding to rebalance events.
        """
        if self.rebalance_freq == "daily":
            return dates
        elif self.rebalance_freq == "weekly":
            return dates[dates.weekday == 4]  # Fridays
        elif self.rebalance_freq == "monthly":
            # Last business day of each month
            return dates[dates.is_month_end | (dates.to_period("M") !=
                         dates.shift(-1, freq="B").to_period("M"))]
        elif self.rebalance_freq == "quarterly":
            return dates[dates.month.isin([3, 6, 9, 12]) & dates.is_month_end]
        elif self.rebalance_freq == "annual":
            return dates[dates.month == 6]  # June rebalance (FF convention)
        else:
            raise ValueError(f"Unknown rebalance frequency: {self.rebalance_freq}")

    def _assign_quantile_portfolios(
        self,
        signal: pd.DataFrame,
        rebalance_dates: pd.DatetimeIndex,
    ) -> pd.DataFrame:
        """
        Assign stocks to quantile portfolios at each rebalance date.

        Holdings are held constant between rebalance dates
        (buy-and-hold within each period).

        Parameters
        ----------
        signal : pd.DataFrame
            Factor signal (rows=dates, cols=tickers).
        rebalance_dates : pd.DatetimeIndex
            Dates to rebalance portfolios.

        Returns
        -------
        pd.DataFrame
            Quantile assignment (rows=dates, cols=tickers).
            Values are in {1, 2, ..., n_quantiles} or NaN.
        """
        quantiles = pd.DataFrame(index=signal.index, columns=signal.columns, dtype=float)

        for i, reb_date in enumerate(rebalance_dates):
            if reb_date not in signal.index:
                continue

            # Signal slice at rebalance date
            signal_slice = signal.loc[reb_date].dropna()

            if len(signal_slice) < self.n_quantiles * 2:
                continue  # Need sufficient stocks

            # Assign quantiles
            q_assign = assign_quantiles(signal_slice, n_quantiles=self.n_quantiles)

            # Find next rebalance date
            if i + 1 < len(rebalance_dates):
                next_reb = rebalance_dates[i + 1]
            else:
                next_reb = signal.index[-1]

            # Fill forward between rebalance dates
            mask = (signal.index >= reb_date) & (signal.index < next_reb)
            quantiles.loc[mask, q_assign.index] = q_assign.values

        return quantiles.astype(float)

    def _compute_quantile_returns(
        self,
        returns: pd.DataFrame,
        quantile_assignments: pd.DataFrame,
        rebalance_dates: pd.DatetimeIndex,
    ) -> pd.DataFrame:
        """
        Compute equal-weighted returns for each quantile portfolio.

        Parameters
        ----------
        returns : pd.DataFrame
            Daily returns (rows=dates, cols=tickers).
        quantile_assignments : pd.DataFrame
            Quantile assignments (same shape as returns).
        rebalance_dates : pd.DatetimeIndex
            Rebalance dates.

        Returns
        -------
        pd.DataFrame
            Quantile portfolio returns (rows=dates, cols=quantile_1..n).
        """
        common_dates = returns.index.intersection(quantile_assignments.index)
        common_cols = returns.columns.intersection(quantile_assignments.columns)

        ret = returns.loc[common_dates, common_cols]
        q_assign = quantile_assignments.loc[common_dates, common_cols]

        quantile_rets = {}
        for q in range(1, self.n_quantiles + 1):
            # Equal-weight portfolio within each quantile
            mask = q_assign == q
            # Daily portfolio return: mean of constituent returns
            q_ret = ret.where(mask).mean(axis=1)
            quantile_rets[f"Q{q}"] = q_ret

        return pd.DataFrame(quantile_rets, index=common_dates)

    def _compute_long_short_returns(
        self, quantile_returns: pd.DataFrame
    ) -> pd.Series:
        """
        Compute long-short factor return (top quantile minus bottom quantile).

        Parameters
        ----------
        quantile_returns : pd.DataFrame
            Per-quantile portfolio returns.

        Returns
        -------
        pd.Series
            Long-short daily factor returns.
        """
        long_col = f"Q{self.long_quantile}"
        short_col = f"Q{self.short_quantile}"

        if long_col not in quantile_returns.columns:
            raise ValueError(f"Long quantile {long_col} not found.")
        if short_col not in quantile_returns.columns:
            raise ValueError(f"Short quantile {short_col} not found.")

        ls_returns = quantile_returns[long_col] - quantile_returns[short_col]
        ls_returns.name = self.name

        if self.dollar_neutral:
            # Scale to 1x leverage (long 1, short 1 → divide by 2)
            ls_returns = ls_returns / 2.0

        return ls_returns

    def _compute_turnover(
        self, quantile_assignments: pd.DataFrame
    ) -> pd.Series:
        """
        Compute portfolio turnover as fraction of portfolio that changes.

        Turnover = |weight_t - weight_{t-1}| / 2 (one-way).

        Parameters
        ----------
        quantile_assignments : pd.DataFrame
            Quantile portfolio assignments.

        Returns
        -------
        pd.Series
            Daily turnover estimates.
        """
        # Focus on long and short books
        long_mask = quantile_assignments == self.long_quantile
        short_mask = quantile_assignments == self.short_quantile

        # Number of stocks in each book
        n_long = long_mask.sum(axis=1).replace(0, np.nan)
        n_short = short_mask.sum(axis=1).replace(0, np.nan)

        # Equal weights
        long_weights = long_mask.div(n_long, axis=0).fillna(0)
        short_weights = short_mask.div(n_short, axis=0).fillna(0)

        # Turnover: weight changes (one-way)
        long_turnover = long_weights.diff().abs().sum(axis=1) / 2
        short_turnover = short_weights.diff().abs().sum(axis=1) / 2
        total_turnover = (long_turnover + short_turnover) / 2

        return total_turnover

    def compute_ic(
        self,
        data: Dict[str, pd.DataFrame],
        forward_period: int = TRADING_DAYS_PER_MONTH,
    ) -> pd.Series:
        """
        Compute Information Coefficient (rank IC) vs forward returns.

        IC = Spearman correlation between factor signal and
        subsequent forward returns.

        Parameters
        ----------
        data : Dict[str, pd.DataFrame]
            Data dictionary with "returns".
        forward_period : int
            Number of days for forward return calculation.

        Returns
        -------
        pd.Series
            Monthly IC series.
        """
        if self.signal is None:
            raise ValueError("Signal not computed. Run compute() first.")

        returns = data["returns"]
        forward_ret = returns.rolling(forward_period).sum().shift(-forward_period)

        ic_series = {}
        rebalance_dates = self._get_rebalance_dates(self.signal.index)

        for date in rebalance_dates:
            if date not in self.signal.index or date not in forward_ret.index:
                continue

            sig = self.signal.loc[date].dropna()
            fwd = forward_ret.loc[date].reindex(sig.index).dropna()

            common = sig.index.intersection(fwd.index)
            if len(common) < 20:
                continue

            # Rank IC (Spearman)
            sig_rank = sig[common].rank()
            fwd_rank = fwd[common].rank()
            ic = sig_rank.corr(fwd_rank)
            ic_series[date] = ic

        return pd.Series(ic_series, name=f"{self.name}_IC")

    def compute_ic_decay(
        self,
        data: Dict[str, pd.DataFrame],
        max_periods: int = 12,
    ) -> pd.Series:
        """
        Compute IC decay across multiple forward horizons.

        Shows how quickly the predictive power of the signal decays.

        Parameters
        ----------
        data : Dict[str, pd.DataFrame]
            Data dictionary.
        max_periods : int
            Maximum number of months to compute IC for.

        Returns
        -------
        pd.Series
            Mean IC at each forward horizon (months 1-12).
        """
        decay = {}
        for horizon in range(1, max_periods + 1):
            ic = self.compute_ic(data, forward_period=horizon * TRADING_DAYS_PER_MONTH)
            decay[horizon] = ic.mean()

        return pd.Series(decay, name=f"{self.name}_IC_decay")

    def get_summary(self) -> Dict[str, Any]:
        """
        Return a summary of factor metadata.

        Returns
        -------
        Dict[str, Any]
            Factor metadata dictionary.
        """
        return {
            "name": self.name,
            "n_quantiles": self.n_quantiles,
            "long_quantile": self.long_quantile,
            "short_quantile": self.short_quantile,
            "rebalance_freq": self.rebalance_freq,
            "dollar_neutral": self.dollar_neutral,
        }
