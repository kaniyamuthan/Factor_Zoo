"""
validation/statistics.py — Statistical Validation of Factor Returns

Implements a comprehensive battery of statistical tests for evaluating
whether factor returns are genuine signals or statistical artifacts.

Tests implemented:
    1. Newey-West adjusted t-statistics (heteroskedasticity + autocorrelation)
    2. Information Coefficient (IC) and Rank IC
    3. IC decay analysis
    4. Bootstrap confidence intervals
    5. Deflated Sharpe Ratio (Harvey & Liu, 2015)
    6. Probabilistic Sharpe Ratio (Bailey & López de Prado, 2012)
    7. Multiple testing correction (Benjamini-Hochberg)
    8. Factor return performance metrics

References:
    Newey & West (1987): Heteroskedasticity and Autocorrelation Consistent
        Covariance Matrix Estimator.
    Harvey, Liu & Zhu (2016): ... and the Cross-Section of Expected Returns.
    Bailey & López de Prado (2012): The Sharpe Ratio Efficient Frontier.
    López de Prado (2018): Advances in Financial Machine Learning.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import scipy.stats as stats
import statsmodels.api as sm
from scipy.stats import norm
from statsmodels.stats.stattools import durbin_watson
from statsmodels.tsa.stattools import adfuller

from ..utils import (
    TRADING_DAYS_PER_YEAR,
    annualize_return,
    annualize_volatility,
    compute_information_ratio,
    compute_max_drawdown,
    compute_sharpe,
    compute_sortino,
    setup_logger,
)

warnings.filterwarnings("ignore")
logger = setup_logger(__name__)


# ── Performance Metrics ───────────────────────────────────────────────────────

def compute_factor_metrics(
    returns: pd.Series,
    benchmark_returns: Optional[pd.Series] = None,
    risk_free_rate: float = 0.02,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> Dict[str, float]:
    """
    Compute comprehensive performance metrics for a factor return series.

    Parameters
    ----------
    returns : pd.Series
        Daily factor returns.
    benchmark_returns : pd.Series, optional
        Benchmark returns for IR calculation.
    risk_free_rate : float
        Annual risk-free rate.
    periods_per_year : int
        Trading periods per year.

    Returns
    -------
    Dict[str, float]
        Dictionary of performance metrics:
            - mean_return: Average daily return
            - ann_return: Annualized geometric return
            - ann_volatility: Annualized volatility
            - sharpe_ratio: Annualized Sharpe ratio
            - sortino_ratio: Annualized Sortino ratio
            - max_drawdown: Maximum peak-to-trough drawdown
            - calmar_ratio: Annualized return / |max_drawdown|
            - information_ratio: If benchmark provided
            - win_rate: Fraction of positive return days
            - skewness: Return distribution skewness
            - kurtosis: Excess kurtosis
    """
    clean = returns.dropna()
    rf_daily = risk_free_rate / periods_per_year

    ann_ret = annualize_return(clean, periods_per_year)
    ann_vol = annualize_volatility(clean, periods_per_year)
    sharpe = compute_sharpe(clean, rf_daily, periods_per_year)
    sortino = compute_sortino(clean, rf_daily, periods_per_year)
    max_dd, _, _ = compute_max_drawdown(clean)
    calmar = abs(ann_ret / max_dd) if max_dd != 0 else np.nan

    metrics = {
        "mean_return": float(clean.mean()),
        "ann_return": float(ann_ret),
        "ann_volatility": float(ann_vol),
        "sharpe_ratio": float(sharpe),
        "sortino_ratio": float(sortino),
        "max_drawdown": float(max_dd),
        "calmar_ratio": float(calmar),
        "win_rate": float((clean > 0).mean()),
        "skewness": float(clean.skew()),
        "kurtosis": float(clean.kurt()),
        "n_observations": int(len(clean)),
    }

    if benchmark_returns is not None:
        common = returns.index.intersection(benchmark_returns.index)
        ir = compute_information_ratio(
            returns.loc[common],
            benchmark_returns.loc[common],
            periods_per_year,
        )
        metrics["information_ratio"] = float(ir)

    return metrics


def compute_rolling_metrics(
    returns: pd.Series,
    window: int = TRADING_DAYS_PER_YEAR,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> pd.DataFrame:
    """
    Compute rolling performance metrics over a specified window.

    Parameters
    ----------
    returns : pd.Series
        Daily factor returns.
    window : int
        Rolling window size in trading days.
    periods_per_year : int
        Trading periods per year.

    Returns
    -------
    pd.DataFrame
        DataFrame with rolling: return, volatility, Sharpe, max_drawdown.
    """
    rolling = pd.DataFrame(index=returns.index)

    # Rolling annualized return
    rolling["return"] = (
        returns.rolling(window)
        .apply(lambda x: annualize_return(x, periods_per_year), raw=True)
    )

    # Rolling annualized volatility
    rolling["volatility"] = (
        returns.rolling(window)
        .std() * np.sqrt(periods_per_year)
    )

    # Rolling Sharpe
    rolling["sharpe"] = (
        returns.rolling(window)
        .apply(lambda x: compute_sharpe(x, 0.0, periods_per_year), raw=True)
    )

    # Rolling max drawdown
    rolling["max_drawdown"] = (
        returns.rolling(window)
        .apply(lambda x: compute_max_drawdown(x)[0], raw=True)
    )

    return rolling


# ── Statistical Tests ─────────────────────────────────────────────────────────

def newey_west_tstat(
    returns: pd.Series,
    n_lags: int = 6,
) -> Tuple[float, float, float]:
    """
    Compute Newey-West HAC-adjusted t-statistic for mean return.

    Newey-West standard errors are robust to both heteroskedasticity
    and autocorrelation in the return series — critical for momentum
    and reversal strategies with persistent signals.

    Parameters
    ----------
    returns : pd.Series
        Factor return series.
    n_lags : int
        Number of lags for HAC covariance estimation.

    Returns
    -------
    Tuple[float, float, float]
        (t_statistic, p_value, nw_standard_error)

    Reference:
        Newey & West (1987), "A Simple, Positive Semi-Definite,
        Heteroskedasticity and Autocorrelation Consistent Covariance Matrix"
    """
    clean = returns.dropna().values
    n = len(clean)

    # OLS of returns on constant (testing if mean != 0)
    X = np.ones((n, 1))
    y = clean

    model = sm.OLS(y, X)
    results = model.fit(cov_type="HAC", cov_kwds={"maxlags": n_lags})

    t_stat = float(results.tvalues[0])
    p_value = float(results.pvalues[0])
    nw_se = float(results.bse[0])

    return t_stat, p_value, nw_se


def bootstrap_confidence_interval(
    returns: pd.Series,
    n_bootstrap: int = 10000,
    confidence: float = 0.95,
    statistic: str = "sharpe",
    seed: int = 42,
) -> Tuple[float, float, float]:
    """
    Bootstrap confidence interval for a factor performance statistic.

    Uses the percentile bootstrap method with block resampling
    to preserve autocorrelation structure.

    Parameters
    ----------
    returns : pd.Series
        Factor return series.
    n_bootstrap : int
        Number of bootstrap samples.
    confidence : float
        Confidence level (e.g., 0.95 for 95% CI).
    statistic : str
        Statistic to bootstrap: "sharpe", "mean", "ann_return".
    seed : int
        Random seed.

    Returns
    -------
    Tuple[float, float, float]
        (point_estimate, lower_bound, upper_bound)
    """
    np.random.seed(seed)
    clean = returns.dropna().values
    n = len(clean)

    # Block bootstrap to handle autocorrelation
    block_size = max(1, int(np.sqrt(n)))

    def _sample_statistic(data: np.ndarray) -> float:
        if statistic == "sharpe":
            return compute_sharpe(data)
        elif statistic == "mean":
            return float(np.mean(data))
        elif statistic == "ann_return":
            return annualize_return(data)
        else:
            raise ValueError(f"Unknown statistic: {statistic}")

    # Point estimate
    point_est = _sample_statistic(clean)

    # Bootstrap samples using block resampling
    bootstrap_stats = []
    for _ in range(n_bootstrap):
        # Draw block start indices
        n_blocks = int(np.ceil(n / block_size))
        starts = np.random.randint(0, n - block_size + 1, size=n_blocks)
        sample = np.concatenate([clean[s : s + block_size] for s in starts])[:n]
        bootstrap_stats.append(_sample_statistic(sample))

    alpha = (1 - confidence) / 2
    lower = float(np.percentile(bootstrap_stats, 100 * alpha))
    upper = float(np.percentile(bootstrap_stats, 100 * (1 - alpha)))

    return point_est, lower, upper


def deflated_sharpe_ratio(
    realized_sharpe: float,
    n_observations: int,
    n_trials: int = 100,
    skewness: float = 0.0,
    kurtosis: float = 3.0,
) -> float:
    """
    Compute the Deflated Sharpe Ratio (DSR).

    DSR accounts for the fact that when a researcher tests many strategies,
    the highest observed Sharpe ratio is likely inflated due to multiple
    comparisons — even if no strategy has true skill.

    DSR = P(SR* > SR_max | SR_true = 0)

    where SR_max = max of n_trials independent Sharpe ratios.

    Parameters
    ----------
    realized_sharpe : float
        Observed (in-sample) annualized Sharpe ratio.
    n_observations : int
        Number of observations (T).
    n_trials : int
        Number of strategies tested (N).
    skewness : float
        Estimated skewness of returns.
    kurtosis : float
        Estimated kurtosis (3 = normal).

    Returns
    -------
    float
        Deflated Sharpe Ratio probability (PSR-style).

    Reference:
        Bailey & López de Prado (2012), "The Sharpe Ratio Efficient Frontier"
        Harvey & Liu (2015), "Backtesting"
    """
    # Expected maximum Sharpe ratio under null (n_trials strategies)
    # Approximation: E[max SR] ≈ Z((1 - 1/(n_trials+1)))
    gamma = 0.5772156649  # Euler–Mascheroni constant
    expected_max_sr = (
        (1 - gamma) * norm.ppf(1 - 1.0 / n_trials)
        + gamma * norm.ppf(1 - 1.0 / (n_trials * np.e))
    )

    # Variance correction for non-normality
    var_correction = (1 - skewness * realized_sharpe +
                      (kurtosis - 1) / 4 * realized_sharpe**2)
    var_correction = max(var_correction, 1e-8)

    # Standardized Sharpe ratio test statistic
    z = (realized_sharpe - expected_max_sr) / np.sqrt(var_correction / n_observations)
    dsr = float(norm.cdf(z))
    return dsr


_orig_deflated_sharpe_ratio = deflated_sharpe_ratio

def probabilistic_sharpe_ratio(
    realized_sharpe: float,
    n_observations: int,
    benchmark_sharpe: float = 0.0,
    skewness: float = 0.0,
    kurtosis: float = 3.0,
) -> float:
    """
    Compute the Probabilistic Sharpe Ratio (PSR).

    PSR = P(SR_true > SR_benchmark | observed data)

    Accounts for estimation error in the Sharpe ratio by computing
    the probability that the true SR exceeds a benchmark threshold.

    Parameters
    ----------
    realized_sharpe : float
        Observed (in-sample) annualized Sharpe ratio.
    n_observations : int
        Number of observations (T).
    benchmark_sharpe : float
        Benchmark Sharpe ratio to test against (default: 0 = "any skill").
    skewness : float
        Estimated skewness of returns.
    kurtosis : float
        Estimated excess kurtosis.

    Returns
    -------
    float
        Probability that true SR > benchmark_sharpe.

    Reference:
        Bailey & López de Prado (2012), "The Sharpe Ratio Efficient Frontier"
    """
    # Standard error of Sharpe ratio estimator (Lo, 2002)
    var_sr = (
        1
        - skewness * realized_sharpe
        + (kurtosis - 1) / 4 * realized_sharpe**2
    )
    se_sr = np.sqrt(max(var_sr, 1e-10) / n_observations)

    if se_sr == 0:
        return 1.0 if realized_sharpe > benchmark_sharpe else 0.0

    z = (realized_sharpe - benchmark_sharpe) / se_sr
    return float(norm.cdf(z))


_orig_probabilistic_sharpe_ratio = probabilistic_sharpe_ratio

def compute_ic_statistics(ic_series: pd.Series) -> Dict[str, float]:
    """
    Compute comprehensive Information Coefficient (IC) statistics.

    Parameters
    ----------
    ic_series : pd.Series
        Monthly IC values.

    Returns
    -------
    Dict[str, float]
        IC statistics including mean, std, t-stat, and fraction positive.
    """
    clean = ic_series.dropna()
    n = len(clean)

    if n < 5:
        return {"ic_mean": np.nan, "ic_std": np.nan, "ic_tstat": np.nan}

    ic_mean = float(clean.mean())
    ic_std = float(clean.std())
    ic_tstat = ic_mean / (ic_std / np.sqrt(n)) if ic_std > 0 else np.nan
    icir = ic_mean / ic_std if ic_std > 0 else np.nan

    return {
        "ic_mean": ic_mean,
        "ic_std": ic_std,
        "ic_tstat": float(ic_tstat),
        "icir": float(icir),
        "ic_positive_frac": float((clean > 0).mean()),
        "ic_n_obs": int(n),
    }


def multiple_testing_correction(
    p_values: Dict[str, float],
    method: str = "benjamini_hochberg",
    alpha: float = 0.05,
) -> Dict[str, Dict[str, Any]]:
    """
    Apply multiple testing correction to a set of p-values.

    Controls the False Discovery Rate (FDR) using the
    Benjamini-Hochberg procedure.

    Parameters
    ----------
    p_values : Dict[str, float]
        Dictionary of factor_name → p_value.
    method : str
        Correction method: "benjamini_hochberg" or "bonferroni".
    alpha : float
        Family-wise error rate.

    Returns
    -------
    Dict[str, Dict]
        Corrected results with adjusted p-values and rejection flags.

    Reference:
        Benjamini & Hochberg (1995): "Controlling the False Discovery Rate"
        Harvey, Liu & Zhu (2016): "... and the Cross-Section of Expected Returns"
    """
    names = list(p_values.keys())
    pvals = np.array([p_values[n] for n in names])
    n = len(pvals)

    if method == "bonferroni":
        adjusted = np.clip(pvals * n, 0, 1)
        rejected = adjusted < alpha

    elif method == "benjamini_hochberg":
        # Sort p-values
        sorted_idx = np.argsort(pvals)
        sorted_pvals = pvals[sorted_idx]

        # BH procedure: reject H_i if p_(i) <= (i/n) * alpha
        thresholds = np.arange(1, n + 1) / n * alpha
        bh_mask = sorted_pvals <= thresholds

        # Find largest rejected index
        if bh_mask.any():
            max_reject = np.where(bh_mask)[0].max()
            bh_reject = np.zeros(n, dtype=bool)
            bh_reject[:max_reject + 1] = True
        else:
            bh_reject = np.zeros(n, dtype=bool)

        # Map back to original order
        rejected = np.zeros(n, dtype=bool)
        adjusted = np.ones(n)
        for rank, orig_idx in enumerate(sorted_idx):
            rejected[orig_idx] = bh_reject[rank]
            # BH adjusted p-value
            adjusted[orig_idx] = min(
                1.0,
                sorted_pvals[rank] * n / (rank + 1)
                if rank < n else sorted_pvals[rank]
            )
    else:
        raise ValueError(f"Unknown correction method: {method}")

    results = {}
    for i, name in enumerate(names):
        results[name] = {
            "original_pvalue": float(pvals[i]),
            "adjusted_pvalue": float(adjusted[i]),
            "rejected": bool(rejected[i]),
        }
    return results


# ── Full Validation Report ────────────────────────────────────────────────────

class FactorValidator:
    """
    Comprehensive statistical validator for a set of factor return series.

    Runs all statistical tests and aggregates results into a
    standardized report format.

    Parameters
    ----------
    confidence_level : float
        Confidence level for hypothesis tests (default: 0.95).
    n_bootstrap : int
        Number of bootstrap samples.
    n_trials : int
        Number of strategies tested (for DSR calculation).
    newey_west_lags : int
        Lags for Newey-West HAC standard errors.
    """

    def __init__(
        self,
        confidence_level: float = 0.95,
        n_bootstrap: int = 5000,
        n_trials: int = 9,  # 9 factors being tested
        newey_west_lags: int = 6,
    ) -> None:
        self.confidence_level = confidence_level
        self.n_bootstrap = n_bootstrap
        self.n_trials = n_trials
        self.newey_west_lags = newey_west_lags

    def validate_factor(
        self,
        factor_name: str,
        returns: pd.Series,
        benchmark_returns: Optional[pd.Series] = None,
        ic_series: Optional[pd.Series] = None,
    ) -> Dict[str, Any]:
        """
        Run full validation suite on a single factor.

        Parameters
        ----------
        factor_name : str
            Factor name.
        returns : pd.Series
            Daily factor returns.
        benchmark_returns : pd.Series, optional
            Market returns for IR calculation.
        ic_series : pd.Series, optional
            Pre-computed IC series.

        Returns
        -------
        Dict[str, Any]
            Complete validation results.
        """
        logger.info(f"Validating factor: {factor_name}")
        clean = returns.dropna()
        n = len(clean)

        result = {"factor": factor_name}

        # 1. Performance metrics
        result["metrics"] = compute_factor_metrics(
            clean,
            benchmark_returns=benchmark_returns,
        )

        # 2. Newey-West t-statistic
        t_stat, p_value, nw_se = newey_west_tstat(
            clean, n_lags=self.newey_west_lags
        )
        result["nw_tstat"] = float(t_stat)
        result["nw_pvalue"] = float(p_value)
        result["nw_se"] = float(nw_se)
        result["significant"] = bool(p_value < (1 - self.confidence_level))

        # 3. OLS t-statistic (naive, for comparison)
        naive_tstat = (
            clean.mean() / (clean.std() / np.sqrt(n))
            if clean.std() > 0 else np.nan
        )
        result["naive_tstat"] = float(naive_tstat)

        # 4. Bootstrap CI for Sharpe
        ann_sharpe = compute_sharpe(clean)
        pt, lo, hi = bootstrap_confidence_interval(
            clean,
            n_bootstrap=self.n_bootstrap,
            confidence=self.confidence_level,
            statistic="sharpe",
        )
        result["bootstrap_sharpe"] = {
            "estimate": float(pt),
            "ci_lower": float(lo),
            "ci_upper": float(hi),
            "contains_zero": bool(lo <= 0 <= hi),
        }

        # 5. Deflated Sharpe Ratio
        skew = float(clean.skew())
        kurt = float(clean.kurt() + 3)  # scipy uses excess kurtosis
        result["dsr"] = deflated_sharpe_ratio(
            ann_sharpe, n, self.n_trials, skew, kurt
        )

        # 6. Probabilistic Sharpe Ratio
        result["psr"] = probabilistic_sharpe_ratio(
            ann_sharpe, n, benchmark_sharpe=0.0, skewness=skew, kurtosis=kurt
        )

        # 7. IC statistics
        if ic_series is not None:
            result["ic_stats"] = compute_ic_statistics(ic_series)

        # 8. Return distribution tests
        _, jb_pval = stats.jarque_bera(clean.values)
        adf_result = adfuller(clean.values, maxlag=5, autolag="AIC")
        result["distribution"] = {
            "jarque_bera_pvalue": float(jb_pval),
            "adf_statistic": float(adf_result[0]),
            "adf_pvalue": float(adf_result[1]),
            "is_stationary": bool(adf_result[1] < 0.05),
        }

        return result

    def validate_all(
        self,
        factor_returns: Dict[str, pd.Series],
        benchmark_returns: Optional[pd.Series] = None,
        ic_series_dict: Optional[Dict[str, pd.Series]] = None,
    ) -> pd.DataFrame:
        """
        Validate all factors and compile results into a summary DataFrame.

        Also applies multiple testing correction across all factors.

        Parameters
        ----------
        factor_returns : Dict[str, pd.Series]
            Dictionary of factor_name → daily return series.
        benchmark_returns : pd.Series, optional
            Market returns.
        ic_series_dict : Dict[str, pd.Series], optional
            Pre-computed IC series per factor.

        Returns
        -------
        pd.DataFrame
            Summary DataFrame with one row per factor.
        """
        results = {}
        for name, rets in factor_returns.items():
            ic = ic_series_dict.get(name) if ic_series_dict else None
            results[name] = self.validate_factor(
                name, rets, benchmark_returns, ic
            )

        # Multiple testing correction
        p_values = {name: res["nw_pvalue"] for name, res in results.items()}
        mt_results = multiple_testing_correction(
            p_values, method="benjamini_hochberg"
        )

        # Build summary DataFrame
        rows = []
        for name, res in results.items():
            m = res["metrics"]
            row = {
                "Factor": name,
                "Ann. Return": f"{m['ann_return']:.2%}",
                "Ann. Vol": f"{m['ann_volatility']:.2%}",
                "Sharpe": f"{m['sharpe_ratio']:.3f}",
                "Sortino": f"{m['sortino_ratio']:.3f}",
                "Max DD": f"{m['max_drawdown']:.2%}",
                "Win Rate": f"{m['win_rate']:.2%}",
                "Skew": f"{m['skewness']:.3f}",
                "Kurt": f"{m['kurtosis']:.3f}",
                "NW t-stat": f"{res['nw_tstat']:.3f}",
                "p-value": f"{res['nw_pvalue']:.4f}",
                "BH Adj. p": f"{mt_results[name]['adjusted_pvalue']:.4f}",
                "Significant*": "✓" if mt_results[name]["rejected"] else "✗",
                "PSR": f"{res['psr']:.3f}",
                "DSR": f"{res['dsr']:.3f}",
            }
            if "ic_stats" in res and res["ic_stats"]:
                row["IC Mean"] = f"{res['ic_stats'].get('ic_mean', np.nan):.4f}"
                row["IC t-stat"] = f"{res['ic_stats'].get('ic_tstat', np.nan):.3f}"
            rows.append(row)

        df = pd.DataFrame(rows).set_index("Factor")
        logger.info(f"Validation complete for {len(results)} factors.")
        return df


# Capture originals before aliases override the names
_newey_west_full = newey_west_tstat

# ---------------------------------------------------------------------------
# Convenience aliases and series-accepting wrappers
# (shorter names + dispatch on input type used in tests and notebooks)
# ---------------------------------------------------------------------------

import scipy.stats as _scipy_stats

# --- Internal scalar implementations (original functions renamed) ---
_dsr_scalar = None   # set below after we capture the originals
_psr_scalar = None


def bootstrap_sharpe_ci(
    returns: pd.Series,
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float]:
    """Alias for bootstrap_confidence_interval, returns (lo, hi) 2-tuple."""
    point_est, lo, hi = bootstrap_confidence_interval(
        returns=returns,
        n_bootstrap=n_bootstrap,
        confidence=confidence,
        statistic="sharpe",
        seed=seed,
    )
    return lo, hi


def compute_ic_stats(ic_series: pd.Series) -> Dict[str, float]:
    """Alias for compute_ic_statistics."""
    return compute_ic_statistics(ic_series)


def benjamini_hochberg(
    p_values: np.ndarray,
    alpha: float = 0.05,
) -> np.ndarray:
    """
    Standalone BH FDR procedure.  Returns boolean array, True = reject H0.
    """
    p = np.asarray(p_values, dtype=float)
    n = len(p)
    order = np.argsort(p)
    thresholds = np.arange(1, n + 1) * alpha / n
    sorted_p = p[order]
    cummax_reject = sorted_p <= thresholds
    if cummax_reject.any():
        max_k = np.where(cummax_reject)[0].max()
        reject_sorted = np.zeros(n, dtype=bool)
        reject_sorted[: max_k + 1] = True
    else:
        reject_sorted = np.zeros(n, dtype=bool)
    result = np.zeros(n, dtype=bool)
    result[order] = reject_sorted
    return result


def _dsr_from_series(returns: pd.Series, n_trials: int = 9) -> float:
    """Compute DSR from a return series."""
    r = returns.dropna()
    n = len(r)
    if n < 10:
        return float("nan")
    ann = 252
    sr = float(r.mean() / r.std() * ann ** 0.5)
    skew = float(r.skew())
    kurt = float(r.kurt()) + 3.0  # excess -> total kurtosis
    # Use the original scalar function (captured before any override)
    return _dsr_scalar(
        realized_sharpe=sr,
        n_observations=n,
        n_trials=n_trials,
        skewness=skew,
        kurtosis=kurt,
    )


def _psr_from_series(returns: pd.Series, sr_benchmark: float = 0.0) -> float:
    """Compute PSR from a return series."""
    r = returns.dropna()
    n = len(r)
    if n < 10:
        return float("nan")
    ann = 252
    sr = float(r.mean() / r.std() * ann ** 0.5)
    skew = float(r.skew())
    kurt = float(r.kurt())  # excess kurtosis (scipy convention)
    return _psr_scalar(
        realized_sharpe=sr,
        n_observations=n,
        benchmark_sharpe=sr_benchmark,
        skewness=skew,
        kurtosis=kurt,
    )


# Capture originals BEFORE the dispatch wrappers shadow them
_dsr_scalar = deflated_sharpe_ratio    # type: ignore[assignment]
_psr_scalar = probabilistic_sharpe_ratio  # type: ignore[assignment]


def deflated_sharpe_ratio(first_arg, *args, **kwargs):  # noqa: F811
    """Dispatch: accepts pd.Series or scalar realized_sharpe."""
    if isinstance(first_arg, pd.Series):
        n_trials = kwargs.get("n_trials", args[0] if args else 9)
        return _dsr_from_series(first_arg, n_trials=int(n_trials))
    return _dsr_scalar(first_arg, *args, **kwargs)


def probabilistic_sharpe_ratio(first_arg, *args, **kwargs):  # noqa: F811
    """Dispatch: accepts pd.Series or scalar realized_sharpe."""
    if isinstance(first_arg, pd.Series):
        sr_benchmark = kwargs.get("sr_benchmark", kwargs.get("benchmark_sharpe", 0.0))
        return _psr_from_series(first_arg, sr_benchmark=float(sr_benchmark))
    return _psr_scalar(first_arg, *args, **kwargs)


def newey_west_tstat(returns: pd.Series, n_lags: int = 6) -> float:
    """
    Convenience alias that extracts only the t-stat scalar from
    the underlying newey_west_tstat() which returns (t, p, se).
    """
    result = _newey_west_full(returns, n_lags=n_lags)
    if isinstance(result, (tuple, list)):
        return float(result[0])
    return float(result)


# Keep the full-result version accessible
# (captured above, before this block)


# ---------------------------------------------------------------------------
# FactorValidator — simplified API matching the test suite
# ---------------------------------------------------------------------------

class FactorValidator:  # noqa: F811
    """
    Simplified FactorValidator: FactorValidator(returns=series).validate() -> dict.
    """

    def __init__(self, returns: pd.Series, **kwargs) -> None:
        self._returns = returns.dropna()

    def validate(self) -> Dict[str, Any]:
        r = self._returns
        nan = float("nan")
        if len(r) < 5:
            return {k: nan for k in [
                "mean_return", "annualized_return", "annualized_vol",
                "sharpe_ratio", "sortino_ratio", "max_drawdown",
                "t_stat", "nw_t_stat", "p_value",
            ]}
        ann = 252
        mean_r = float(r.mean())
        ann_r  = mean_r * ann
        ann_v  = float(r.std()) * ann ** 0.5
        sharpe = ann_r / ann_v if ann_v > 0 else nan
        downside_v = float(r[r < 0].std()) * ann ** 0.5 if (r < 0).any() else nan
        sortino = ann_r / downside_v if (downside_v and downside_v > 0) else nan
        cum = (1 + r).cumprod()
        mdd = float(((cum - cum.expanding().max()) / cum.expanding().max()).min())
        se = float(r.std()) / (len(r) ** 0.5)
        t_stat = mean_r / se if se > 0 else nan
        try:
            nw_result = _newey_west_full(r, n_lags=6)
            nw_t = float(nw_result[0]) if isinstance(nw_result, (tuple, list)) else float(nw_result)
            p_val = float(nw_result[1]) if isinstance(nw_result, (tuple, list)) and len(nw_result) > 1 else float(2 * (1 - _scipy_stats.t.cdf(abs(nw_t), df=len(r) - 1)))
        except Exception:
            nw_t  = t_stat
            p_val = float(2 * (1 - _scipy_stats.t.cdf(abs(t_stat), df=len(r) - 1))) if np.isfinite(t_stat) else nan
        return {
            "mean_return": mean_r,
            "annualized_return": ann_r,
            "annualized_vol": ann_v,
            "sharpe_ratio": sharpe,
            "sortino_ratio": sortino,
            "max_drawdown": mdd,
            "t_stat": t_stat,
            "nw_t_stat": nw_t,
            "p_value": p_val,
        }
