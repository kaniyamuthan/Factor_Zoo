"""
utils.py — Core utility functions for Factor Zoo framework.

Provides configuration management, logging setup, date utilities,
and shared helper functions used across all modules.
"""

from __future__ import annotations

import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import yaml

# ── Constants ────────────────────────────────────────────────────────────────
TRADING_DAYS_PER_YEAR: int = 252
TRADING_DAYS_PER_MONTH: int = 21
TRADING_DAYS_PER_WEEK: int = 5
BPS: float = 1e-4                  # 1 basis point

ROOT_DIR: Path = Path(__file__).parent
CONFIG_DIR: Path = ROOT_DIR / "config"
DATA_DIR: Path = ROOT_DIR / "data"
REPORTS_DIR: Path = ROOT_DIR / "reports"
LOGS_DIR: Path = ROOT_DIR / "logs"


# ── Configuration ─────────────────────────────────────────────────────────────

def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Load YAML configuration file.

    Parameters
    ----------
    config_path : str, optional
        Path to config YAML file. Defaults to config/config.yaml.

    Returns
    -------
    Dict[str, Any]
        Parsed configuration dictionary.
    """
    if config_path is None:
        config_path = ROOT_DIR / "config" / "config.yaml"
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


def load_factor_definitions(factors_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Load factor definition registry from YAML.

    Parameters
    ----------
    factors_path : str, optional
        Path to factors YAML file. Defaults to config/factors.yaml.

    Returns
    -------
    Dict[str, Any]
        Factor definition dictionary.
    """
    if factors_path is None:
        factors_path = ROOT_DIR / "config" / "factors.yaml"
    with open(factors_path, "r") as f:
        return yaml.safe_load(f)


# ── Logging ───────────────────────────────────────────────────────────────────

def setup_logger(
    name: str,
    level: str = "INFO",
    log_file: Optional[str] = None,
    console: bool = True,
) -> logging.Logger:
    """
    Configure and return a logger instance.

    Parameters
    ----------
    name : str
        Logger name (typically __name__).
    level : str
        Logging level (DEBUG, INFO, WARNING, ERROR).
    log_file : str, optional
        Path to log file. If None, file logging is disabled.
    console : bool
        Whether to also log to console.

    Returns
    -------
    logging.Logger
        Configured logger instance.
    """
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    if console and not logger.handlers:
        ch = logging.StreamHandler(sys.stdout)
        ch.setFormatter(fmt)
        logger.addHandler(ch)

    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        fh = logging.FileHandler(log_file)
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    return logger


# ── Date utilities ────────────────────────────────────────────────────────────

def to_monthly_dates(dates: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """
    Convert a DatetimeIndex to month-end dates.

    Parameters
    ----------
    dates : pd.DatetimeIndex
        Input dates.

    Returns
    -------
    pd.DatetimeIndex
        Month-end dates.
    """
    return dates.to_period("M").to_timestamp("M")


def get_month_end_dates(
    start: str, end: str, freq: str = "BME"
) -> pd.DatetimeIndex:
    """
    Generate business month-end dates between start and end.

    Parameters
    ----------
    start : str
        Start date string (YYYY-MM-DD).
    end : str
        End date string (YYYY-MM-DD).
    freq : str
        Frequency string. BME = Business Month End.

    Returns
    -------
    pd.DatetimeIndex
        Series of month-end dates.
    """
    return pd.date_range(start=start, end=end, freq=freq)


def lag_date(date: pd.Timestamp, months: int = 6) -> pd.Timestamp:
    """
    Lag a date by a given number of months (for accounting data delay).

    Parameters
    ----------
    date : pd.Timestamp
        Reference date.
    months : int
        Number of months to lag.

    Returns
    -------
    pd.Timestamp
        Lagged date.
    """
    return date - pd.DateOffset(months=months)


# ── Return calculations ───────────────────────────────────────────────────────

def compute_returns(
    prices: pd.DataFrame,
    method: str = "simple",
    fill_method: Optional[str] = "ffill",
) -> pd.DataFrame:
    """
    Compute returns from price series.

    Parameters
    ----------
    prices : pd.DataFrame
        Price DataFrame (rows=dates, columns=tickers).
    method : str
        "simple" or "log".
    fill_method : str, optional
        Forward-fill method for missing prices.

    Returns
    -------
    pd.DataFrame
        Returns DataFrame.
    """
    if fill_method:
        prices = prices.ffill()

    if method == "simple":
        returns = prices.pct_change()
    elif method == "log":
        returns = np.log(prices / prices.shift(1))
    else:
        raise ValueError(f"Unknown return method: {method}")

    return returns


def annualize_return(
    returns: Union[pd.Series, np.ndarray],
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> float:
    """
    Annualize a return series using geometric compounding.

    Parameters
    ----------
    returns : pd.Series or np.ndarray
        Period returns.
    periods_per_year : int
        Number of periods per year (252 for daily, 12 for monthly).

    Returns
    -------
    float
        Annualized return.
    """
    returns = np.asarray(returns)
    n = len(returns)
    if n == 0:
        return np.nan
    compound = np.prod(1 + returns)
    return compound ** (periods_per_year / n) - 1


def annualize_volatility(
    returns: Union[pd.Series, np.ndarray],
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> float:
    """
    Annualize volatility (standard deviation of returns).

    Parameters
    ----------
    returns : pd.Series or np.ndarray
        Period returns.
    periods_per_year : int
        Number of periods per year.

    Returns
    -------
    float
        Annualized volatility.
    """
    returns = np.asarray(returns)
    return np.nanstd(returns, ddof=1) * np.sqrt(periods_per_year)


def compute_sharpe(
    returns: Union[pd.Series, np.ndarray],
    risk_free: float = 0.0,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> float:
    """
    Compute annualized Sharpe ratio.

    Parameters
    ----------
    returns : pd.Series or np.ndarray
        Period excess returns (or raw returns with risk_free specified).
    risk_free : float
        Risk-free rate per period.
    periods_per_year : int
        Trading periods per year.

    Returns
    -------
    float
        Annualized Sharpe ratio.
    """
    returns = np.asarray(returns)
    excess = returns - risk_free
    if np.nanstd(excess, ddof=1) == 0:
        return np.nan
    mean_excess = np.nanmean(excess)
    vol = np.nanstd(excess, ddof=1)
    return (mean_excess / vol) * np.sqrt(periods_per_year)


def compute_sortino(
    returns: Union[pd.Series, np.ndarray],
    target: float = 0.0,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> float:
    """
    Compute annualized Sortino ratio.

    Parameters
    ----------
    returns : pd.Series or np.ndarray
        Period returns.
    target : float
        Minimum acceptable return per period.
    periods_per_year : int
        Trading periods per year.

    Returns
    -------
    float
        Annualized Sortino ratio.
    """
    returns = np.asarray(returns)
    excess = returns - target
    downside = excess[excess < 0]
    if len(downside) == 0 or np.nanstd(downside, ddof=1) == 0:
        return np.nan
    downside_vol = np.sqrt(np.nanmean(downside**2)) * np.sqrt(periods_per_year)
    ann_return = annualize_return(returns, periods_per_year)
    return (ann_return - target * periods_per_year) / downside_vol


def compute_max_drawdown(
    returns: Union[pd.Series, np.ndarray]
) -> Tuple[float, int, int]:
    """
    Compute maximum drawdown and the drawdown period.

    Parameters
    ----------
    returns : pd.Series or np.ndarray
        Period returns.

    Returns
    -------
    Tuple[float, int, int]
        (max_drawdown, peak_index, trough_index)
    """
    returns = np.asarray(returns)
    cumulative = np.cumprod(1 + returns)
    rolling_max = np.maximum.accumulate(cumulative)
    drawdowns = (cumulative - rolling_max) / rolling_max
    max_dd = np.nanmin(drawdowns)
    trough_idx = int(np.nanargmin(drawdowns))
    peak_idx = int(np.nanargmax(cumulative[:trough_idx + 1]))
    return float(max_dd), peak_idx, trough_idx


def compute_information_ratio(
    returns: Union[pd.Series, np.ndarray],
    benchmark: Union[pd.Series, np.ndarray],
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> float:
    """
    Compute the Information Ratio vs a benchmark.

    Parameters
    ----------
    returns : array-like
        Strategy returns.
    benchmark : array-like
        Benchmark returns.
    periods_per_year : int
        Trading periods per year.

    Returns
    -------
    float
        Information ratio.
    """
    active = np.asarray(returns) - np.asarray(benchmark)
    if np.nanstd(active, ddof=1) == 0:
        return np.nan
    return np.nanmean(active) / np.nanstd(active, ddof=1) * np.sqrt(periods_per_year)


# ── Cross-sectional utilities ─────────────────────────────────────────────────

def cross_sectional_rank(
    signal: pd.Series,
    ascending: bool = True,
    pct: bool = True,
) -> pd.Series:
    """
    Compute cross-sectional percentile ranks of a signal.

    Parameters
    ----------
    signal : pd.Series
        Factor signal values across stocks at a point in time.
    ascending : bool
        If True, higher signal → higher rank.
    pct : bool
        If True, return percentage ranks in [0, 1].

    Returns
    -------
    pd.Series
        Ranked signal (same index as input).
    """
    return signal.rank(ascending=ascending, pct=pct, na_option="keep")


def winsorize(
    series: pd.Series,
    lower: float = 0.01,
    upper: float = 0.99,
) -> pd.Series:
    """
    Winsorize a series at specified percentile bounds.

    Parameters
    ----------
    series : pd.Series
        Input data series.
    lower : float
        Lower percentile bound (e.g., 0.01 for 1st percentile).
    upper : float
        Upper percentile bound (e.g., 0.99 for 99th percentile).

    Returns
    -------
    pd.Series
        Winsorized series.
    """
    lb = series.quantile(lower)
    ub = series.quantile(upper)
    return series.clip(lower=lb, upper=ub)


def standardize(series: pd.Series) -> pd.Series:
    """
    Z-score standardize a cross-sectional signal.

    Parameters
    ----------
    series : pd.Series
        Input signal.

    Returns
    -------
    pd.Series
        Z-scored series with mean 0 and std 1.
    """
    mu = series.mean()
    sigma = series.std()
    if sigma == 0:
        return series * 0
    return (series - mu) / sigma


def assign_quantiles(
    signal: pd.Series,
    n_quantiles: int = 5,
    labels: Optional[List] = None,
) -> pd.Series:
    """
    Assign stocks to quantile bins based on a signal.

    Parameters
    ----------
    signal : pd.Series
        Factor signal values.
    n_quantiles : int
        Number of quantile groups (5 = quintiles, 10 = deciles).
    labels : list, optional
        Custom labels for quantile groups.

    Returns
    -------
    pd.Series
        Quantile assignment (1 = lowest, n_quantiles = highest).
    """
    if labels is None:
        labels = list(range(1, n_quantiles + 1))
    return pd.qcut(
        signal,
        q=n_quantiles,
        labels=labels,
        duplicates="drop",
    )


# ── File I/O ──────────────────────────────────────────────────────────────────

def ensure_dir(path: Union[str, Path]) -> Path:
    """
    Create directory if it does not exist.

    Parameters
    ----------
    path : str or Path
        Directory path.

    Returns
    -------
    Path
        Created (or existing) directory path.
    """
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_dataframe(
    df: pd.DataFrame,
    path: Union[str, Path],
    format: str = "parquet",
) -> None:
    """
    Save a DataFrame to disk in a specified format.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to save.
    path : str or Path
        Output file path (without extension if format is specified).
    format : str
        Storage format: "parquet", "csv", or "pickle".
    """
    path = Path(path)
    ensure_dir(path.parent)
    if format == "parquet":
        df.to_parquet(path.with_suffix(".parquet"))
    elif format == "csv":
        df.to_csv(path.with_suffix(".csv"))
    elif format == "pickle":
        df.to_pickle(path.with_suffix(".pkl"))
    else:
        raise ValueError(f"Unsupported format: {format}")


def load_dataframe(
    path: Union[str, Path],
    format: str = "parquet",
) -> pd.DataFrame:
    """
    Load a DataFrame from disk.

    Parameters
    ----------
    path : str or Path
        File path.
    format : str
        Storage format: "parquet", "csv", or "pickle".

    Returns
    -------
    pd.DataFrame
        Loaded DataFrame.
    """
    path = Path(path)
    if format == "parquet":
        return pd.read_parquet(path)
    elif format == "csv":
        return pd.read_csv(path, index_col=0, parse_dates=True)
    elif format == "pickle":
        return pd.read_pickle(path)
    else:
        raise ValueError(f"Unsupported format: {format}")
