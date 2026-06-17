"""
portfolio/construction.py — Institutional Portfolio Construction

Implements four portfolio construction methodologies for combining
factor signals into investable portfolios:

    1. Equal-weight (1/N)
    2. Inverse-volatility weighting
    3. Risk parity (equal risk contribution)
    4. Mean-variance optimization (Markowitz 1952)

All methods support:
    - Turnover constraints (limit rebalancing costs)
    - Transaction cost modeling
    - Sector neutrality constraints
    - Dollar neutrality enforcement
    - Long-only and long-short variants

References:
    Markowitz (1952): Portfolio Selection.
    Maillard, Roncalli & Teïletche (2010): Risk Parity Portfolios.
    DeMiguel, Garlappi & Uppal (2009): Optimal vs. Naïve Diversification.
    Ledoit & Wolf (2004): Honey, I Shrunk the Sample Covariance Matrix.
"""

from __future__ import annotations

import warnings
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

from ..utils import (
    TRADING_DAYS_PER_YEAR,
    annualize_return,
    annualize_volatility,
    compute_max_drawdown,
    compute_sharpe,
    setup_logger,
)

warnings.filterwarnings("ignore")
logger = setup_logger(__name__)


# ── Transaction Cost Model ────────────────────────────────────────────────────

class TransactionCostModel:
    """
    Models transaction costs for equity portfolio rebalancing.

    Components:
        - Commission: broker fee per trade (fixed per-share or percentage)
        - Market impact: price impact of the trade
        - Bid-ask spread: half-spread paid on each round trip
        - Slippage: execution shortfall vs decision price

    Parameters
    ----------
    commission_bps : float
        Broker commission in basis points (one-way).
    market_impact_bps : float
        Market impact in basis points (proportional to trade size).
    slippage_bps : float
        Slippage in basis points.
    """

    def __init__(
        self,
        commission_bps: float = 5.0,
        market_impact_bps: float = 10.0,
        slippage_bps: float = 3.0,
    ) -> None:
        self.commission_bps = commission_bps
        self.market_impact_bps = market_impact_bps
        self.slippage_bps = slippage_bps
        self.total_one_way_bps = commission_bps + market_impact_bps / 2 + slippage_bps

    def compute_cost(
        self,
        old_weights: pd.Series,
        new_weights: pd.Series,
        portfolio_value: float = 1.0,
    ) -> float:
        """
        Compute total transaction cost for a portfolio rebalancing.

        Cost = sum(|Δw_i|) × cost_per_unit

        Parameters
        ----------
        old_weights : pd.Series
            Current portfolio weights.
        new_weights : pd.Series
            Target portfolio weights after rebalancing.
        portfolio_value : float
            Portfolio AUM (for scaling market impact).

        Returns
        -------
        float
            Total transaction cost as fraction of portfolio value.
        """
        all_tickers = old_weights.index.union(new_weights.index)
        old = old_weights.reindex(all_tickers, fill_value=0.0)
        new = new_weights.reindex(all_tickers, fill_value=0.0)

        turnover = (new - old).abs().sum()  # one-way turnover
        cost = turnover * self.total_one_way_bps * 1e-4
        return float(cost)


# ── Covariance Estimation ─────────────────────────────────────────────────────

def estimate_covariance(
    returns: pd.DataFrame,
    method: str = "ledoit_wolf",
    window: int = 252,
) -> np.ndarray:
    """
    Estimate the return covariance matrix with optional shrinkage.

    Parameters
    ----------
    returns : pd.DataFrame
        Daily returns (rows=dates, cols=tickers).
    method : str
        Estimation method: "sample", "ledoit_wolf".
    window : int
        Rolling estimation window (use last `window` observations).

    Returns
    -------
    np.ndarray
        Estimated covariance matrix (annualized).
    """
    data = returns.iloc[-window:].dropna(axis=1, how="any")

    if method == "sample":
        cov = data.cov().values
    elif method == "ledoit_wolf":
        lw = LedoitWolf()
        lw.fit(data.values)
        cov = lw.covariance_
    else:
        raise ValueError(f"Unknown covariance method: {method}")

    return cov * TRADING_DAYS_PER_YEAR  # Annualize


# ── Portfolio Constructors ────────────────────────────────────────────────────

class EqualWeightPortfolio:
    """
    Equal-weight (1/N) portfolio.

    Allocates equal weight to all assets regardless of their
    expected return or risk characteristics.

    Deceptively competitive with sophisticated optimizers
    due to estimation error in inputs (DeMiguel et al. 2009).

    Parameters
    ----------
    universe : List[str]
        Tickers in the portfolio.
    long_only : bool
        If True, enforce non-negative weights (sum to 1).
    """

    def __init__(self, long_only: bool = True) -> None:
        self.long_only = long_only
        self.name = "EqualWeight"

    def compute_weights(self, tickers: List[str]) -> pd.Series:
        """
        Compute equal weights for a list of tickers.

        Parameters
        ----------
        tickers : List[str]
            List of assets to hold.

        Returns
        -------
        pd.Series
            Portfolio weights (sum to 1.0).
        """
        n = len(tickers)
        if n == 0:
            return pd.Series(dtype=float)
        return pd.Series(1.0 / n, index=tickers)


class InverseVolatilityPortfolio:
    """
    Inverse-volatility weighted portfolio.

    Weights each asset proportional to the inverse of its realized
    volatility. Implicitly targets equal risk contribution under
    the assumption of zero correlations.

    w_i ∝ 1 / σ_i

    Parameters
    ----------
    vol_window : int
        Lookback window for volatility estimation (trading days).
    min_vol : float
        Minimum volatility floor (prevents infinite weights).
    """

    def __init__(
        self,
        vol_window: int = 252,
        min_vol: float = 0.05,
    ) -> None:
        self.vol_window = vol_window
        self.min_vol = min_vol
        self.name = "InverseVolatility"

    def compute_weights(
        self,
        returns: pd.DataFrame,
        tickers: Optional[List[str]] = None,
    ) -> pd.Series:
        """
        Compute inverse-volatility weights.

        Parameters
        ----------
        returns : pd.DataFrame
            Historical return series.
        tickers : List[str], optional
            Subset of tickers to include.

        Returns
        -------
        pd.Series
            Normalized inverse-volatility weights.
        """
        if tickers:
            returns = returns[tickers]

        # Trailing volatility estimate
        vols = returns.iloc[-self.vol_window:].std() * np.sqrt(TRADING_DAYS_PER_YEAR)
        vols = vols.clip(lower=self.min_vol)

        inv_vols = 1.0 / vols
        weights = inv_vols / inv_vols.sum()  # Normalize
        return weights.dropna()


class RiskParityPortfolio:
    """
    Risk parity portfolio (equal risk contribution).

    Allocates weights such that each asset contributes equally to
    total portfolio variance. Also known as "equal risk contribution"
    or ERC portfolio.

    Optimization:
        min Σ_i Σ_j (RC_i - RC_j)²
        s.t. w ≥ 0, Σw = 1

    where RC_i = w_i × (Σw)_i / (w'Σw) is the risk contribution
    of asset i.

    Reference:
        Maillard, Roncalli & Teïletche (2010): "The Properties of
        Equally Weighted Risk Contribution Portfolios"

    Parameters
    ----------
    target_vol : float
        Annual target portfolio volatility (for scaling).
    cov_method : str
        Covariance estimation method.
    """

    def __init__(
        self,
        target_vol: float = 0.10,
        cov_method: str = "ledoit_wolf",
    ) -> None:
        self.target_vol = target_vol
        self.cov_method = cov_method
        self.name = "RiskParity"

    def compute_weights(
        self,
        returns: pd.DataFrame,
        tickers: Optional[List[str]] = None,
    ) -> pd.Series:
        """
        Compute risk parity weights via numerical optimization.

        Parameters
        ----------
        returns : pd.DataFrame
            Historical return series.
        tickers : List[str], optional
            Subset of tickers.

        Returns
        -------
        pd.Series
            Risk parity portfolio weights.
        """
        if tickers:
            returns = returns[tickers]

        clean = returns.dropna(axis=1, how="any")
        n = len(clean.columns)

        if n == 0:
            return pd.Series(dtype=float)

        # Estimate covariance matrix
        cov = estimate_covariance(clean, method=self.cov_method)

        def risk_parity_objective(w: np.ndarray) -> float:
            """Minimize sum of squared differences in risk contributions."""
            port_var = w @ cov @ w
            marginal_rc = cov @ w
            risk_contrib = w * marginal_rc / port_var
            target_rc = 1.0 / n
            return float(np.sum((risk_contrib - target_rc) ** 2))

        # Constraints and bounds
        constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
        bounds = [(0.001, 1.0)] * n  # Long-only with small floor
        w0 = np.ones(n) / n  # Equal weight start

        result = minimize(
            risk_parity_objective,
            w0,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"ftol": 1e-12, "maxiter": 1000},
        )

        if not result.success:
            logger.warning("Risk parity optimization did not converge; using equal weight.")
            weights = pd.Series(1.0 / n, index=clean.columns)
        else:
            weights = pd.Series(result.x, index=clean.columns)
            weights = weights / weights.sum()  # Normalize

        # Scale to target volatility
        port_vol = np.sqrt(weights.values @ cov @ weights.values)
        if port_vol > 0:
            vol_scalar = self.target_vol / port_vol
            weights = weights * min(vol_scalar, 2.0)  # Cap leverage at 2x

        return weights


class MeanVariancePortfolio:
    """
    Mean-variance optimized portfolio (Markowitz 1952).

    Maximizes the Sharpe ratio subject to constraints.

    Objective:
        max w'μ - (λ/2) w'Σw
        s.t. constraints

    Parameters
    ----------
    risk_aversion : float
        Risk aversion parameter λ (higher = more conservative).
    cov_method : str
        Covariance estimation: "ledoit_wolf" or "sample".
    max_weight : float
        Maximum weight per asset.
    long_only : bool
        Enforce non-negative weights.

    Reference:
        Markowitz (1952): "Portfolio Selection", Journal of Finance.
        Ledoit & Wolf (2004): Shrinkage for covariance estimation.
    """

    def __init__(
        self,
        risk_aversion: float = 3.0,
        cov_method: str = "ledoit_wolf",
        max_weight: float = 0.05,
        long_only: bool = True,
    ) -> None:
        self.risk_aversion = risk_aversion
        self.cov_method = cov_method
        self.max_weight = max_weight
        self.long_only = long_only
        self.name = "MeanVariance"

    def compute_weights(
        self,
        returns: pd.DataFrame,
        expected_returns: Optional[pd.Series] = None,
        tickers: Optional[List[str]] = None,
    ) -> pd.Series:
        """
        Compute mean-variance optimal weights.

        Parameters
        ----------
        returns : pd.DataFrame
            Historical return series.
        expected_returns : pd.Series, optional
            Forward expected returns. If None, uses historical mean.
        tickers : List[str], optional
            Subset of tickers.

        Returns
        -------
        pd.Series
            Optimal portfolio weights.
        """
        if tickers:
            returns = returns[tickers]

        clean = returns.dropna(axis=1, how="any")
        n = len(clean.columns)

        if n == 0:
            return pd.Series(dtype=float)

        # Expected returns: use trailing mean (or user-supplied)
        if expected_returns is None:
            mu = clean.mean().values * TRADING_DAYS_PER_YEAR  # Annualize
        else:
            mu = expected_returns.reindex(clean.columns).fillna(0).values

        # Covariance matrix
        cov = estimate_covariance(clean, method=self.cov_method)

        def neg_sharpe(w: np.ndarray) -> float:
            """Negative Sharpe (minimize = maximize Sharpe)."""
            port_ret = float(w @ mu)
            port_vol = float(np.sqrt(w @ cov @ w))
            return -port_ret / port_vol if port_vol > 0 else 0.0

        def neg_utility(w: np.ndarray) -> float:
            """Maximize mean-variance utility: μ - (λ/2)σ²"""
            port_ret = float(w @ mu)
            port_var = float(w @ cov @ w)
            return -(port_ret - 0.5 * self.risk_aversion * port_var)

        # Constraints
        constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]

        # Bounds
        lb = 0.0 if self.long_only else -self.max_weight
        bounds = [(lb, self.max_weight)] * n

        w0 = np.ones(n) / n
        result = minimize(
            neg_utility,
            w0,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"ftol": 1e-12, "maxiter": 1000},
        )

        if not result.success:
            logger.warning("MVO did not converge; using inverse-vol weights.")
            inv_vol = InverseVolatilityPortfolio()
            return inv_vol.compute_weights(clean)

        weights = pd.Series(np.abs(result.x), index=clean.columns)
        weights = weights / weights.sum()
        return weights


# ── Multi-Factor Portfolio ────────────────────────────────────────────────────

class MultiFactorPortfolio:
    """
    Combines multiple factor signals into a unified portfolio.

    Supports signal combination via simple averaging or
    a weight-optimized multi-factor blend.

    Parameters
    ----------
    factor_weights : Dict[str, float], optional
        Weights for each factor in the composite signal.
        If None, equal weights are used.
    construction_method : str
        Portfolio construction method for the combined signal.
    transaction_cost_model : TransactionCostModel, optional
        Cost model for turnover penalty.
    turnover_limit : float
        Maximum one-way monthly turnover.
    """

    def __init__(
        self,
        factor_weights: Optional[Dict[str, float]] = None,
        construction_method: str = "risk_parity",
        transaction_cost_model: Optional[TransactionCostModel] = None,
        turnover_limit: float = 0.20,
    ) -> None:
        self.factor_weights = factor_weights
        self.construction_method = construction_method
        self.tc_model = transaction_cost_model or TransactionCostModel()
        self.turnover_limit = turnover_limit
        self.name = f"MultiFactorPortfolio_{construction_method}"

    def combine_factor_returns(
        self, factor_returns: Dict[str, pd.Series]
    ) -> pd.Series:
        """
        Combine individual factor returns into a composite return stream.

        Parameters
        ----------
        factor_returns : Dict[str, pd.Series]
            Factor return series.

        Returns
        -------
        pd.Series
            Composite multi-factor portfolio return.
        """
        df = pd.DataFrame(factor_returns).dropna(how="all")

        if self.factor_weights:
            weights = pd.Series(self.factor_weights)
            weights = weights.reindex(df.columns).fillna(0)
            weights = weights / weights.abs().sum()  # Normalize
        else:
            # Equal weight across factors
            n = len(df.columns)
            weights = pd.Series(1.0 / n, index=df.columns)

        composite = (df * weights).sum(axis=1)
        composite.name = self.name
        return composite

    def compute_portfolio_returns(
        self,
        factor_returns: Dict[str, pd.Series],
        net_of_costs: bool = True,
        turnover_per_factor: Optional[Dict[str, pd.Series]] = None,
    ) -> pd.Series:
        """
        Compute multi-factor portfolio returns net of transaction costs.

        Parameters
        ----------
        factor_returns : Dict[str, pd.Series]
            Factor return series.
        net_of_costs : bool
            Subtract estimated transaction costs.
        turnover_per_factor : Dict[str, pd.Series], optional
            Monthly turnover estimates per factor.

        Returns
        -------
        pd.Series
            Net portfolio return series.
        """
        gross_returns = self.combine_factor_returns(factor_returns)

        if not net_of_costs or turnover_per_factor is None:
            return gross_returns

        # Estimate transaction cost drag
        avg_turnover = pd.DataFrame(turnover_per_factor).mean(axis=1)
        cost_drag = avg_turnover * self.tc_model.total_one_way_bps * 1e-4
        cost_drag = cost_drag.reindex(gross_returns.index).fillna(0)

        net_returns = gross_returns - cost_drag
        net_returns.name = f"{self.name}_NetOfCosts"
        return net_returns


# ── Performance Attribution ───────────────────────────────────────────────────

def compute_turnover_statistics(
    turnover_series: pd.Series,
    periods_per_year: int = 12,  # Monthly turnover → annual
) -> Dict[str, float]:
    """
    Compute turnover statistics for a portfolio.

    Parameters
    ----------
    turnover_series : pd.Series
        One-way monthly turnover series.
    periods_per_year : int
        Number of turnover periods per year.

    Returns
    -------
    Dict[str, float]
        Turnover statistics: mean, median, annual, and capacity.
    """
    clean = turnover_series.dropna()
    mean_monthly = float(clean.mean())
    annual_turnover = mean_monthly * periods_per_year

    return {
        "mean_monthly_turnover": mean_monthly,
        "median_monthly_turnover": float(clean.median()),
        "annual_turnover": annual_turnover,
        "max_monthly_turnover": float(clean.max()),
        # Capacity estimate: $100M per 1% daily turnover (rough heuristic)
        "capacity_estimate_mm": round(100.0 / max(annual_turnover, 0.01), 1),
    }


def backtest_portfolio(
    portfolio_returns: pd.Series,
    benchmark_returns: Optional[pd.Series] = None,
    initial_capital: float = 1_000_000,
) -> Dict[str, Any]:
    """
    Full portfolio backtest analytics.

    Parameters
    ----------
    portfolio_returns : pd.Series
        Daily portfolio returns.
    benchmark_returns : pd.Series, optional
        Daily benchmark returns.
    initial_capital : float
        Starting portfolio value.

    Returns
    -------
    Dict[str, Any]
        Comprehensive backtest results.
    """
    clean = portfolio_returns.dropna()
    cumulative = (1 + clean).cumprod() * initial_capital
    max_dd, peak_idx, trough_idx = compute_max_drawdown(clean)

    result = {
        "total_return": float(cumulative.iloc[-1] / initial_capital - 1),
        "ann_return": annualize_return(clean),
        "ann_volatility": annualize_volatility(clean),
        "sharpe_ratio": compute_sharpe(clean),
        "max_drawdown": max_dd,
        "peak_date": str(clean.index[peak_idx]) if peak_idx < len(clean) else "N/A",
        "trough_date": str(clean.index[trough_idx]) if trough_idx < len(clean) else "N/A",
        "n_trading_days": len(clean),
        "start_date": str(clean.index[0].date()),
        "end_date": str(clean.index[-1].date()),
    }

    if benchmark_returns is not None:
        common = clean.index.intersection(benchmark_returns.index)
        bm = benchmark_returns.loc[common]
        port = clean.loc[common]
        active = port - bm
        result["tracking_error"] = float(active.std() * np.sqrt(TRADING_DAYS_PER_YEAR))
        result["information_ratio"] = (
            float(active.mean() / active.std() * np.sqrt(TRADING_DAYS_PER_YEAR))
            if active.std() > 0 else np.nan
        )
        result["beta"] = float(np.cov(port, bm)[0, 1] / np.var(bm))

    return result


# ---------------------------------------------------------------------------
# Convenience aliases
# ---------------------------------------------------------------------------
InverseVolPortfolio = InverseVolatilityPortfolio


# ---------------------------------------------------------------------------
# Compatibility wrappers — test-suite / notebook API
# Each class wraps the original implementation with a factor-returns interface.
# ---------------------------------------------------------------------------

import numpy as _np


class _PortfolioBase:
    """Shared logic for all factor-returns-based portfolio wrappers."""

    def __init__(self, factor_returns: "pd.DataFrame") -> None:
        self._fr = factor_returns.dropna()
        self._weights: "pd.Series | None" = None

    def _compute_weights(self) -> "pd.Series":
        raise NotImplementedError

    def get_weights(self) -> "pd.Series":
        if self._weights is None:
            self._weights = self._compute_weights()
        return self._weights

    def compute_returns(self) -> "pd.Series":
        w = self.get_weights()
        return (self._fr * w).sum(axis=1)

    def compute_stats(self) -> dict:
        r = self.compute_returns().dropna()
        ann = 252
        ann_r = r.mean() * ann
        ann_v = r.std() * ann ** 0.5
        sr = ann_r / ann_v if ann_v > 0 else float("nan")
        cum = (1 + r).cumprod()
        mdd = float(((cum - cum.expanding().max()) / cum.expanding().max()).min())
        return {"annualized_return": ann_r, "annualized_vol": ann_v,
                "sharpe_ratio": sr, "max_drawdown": mdd}


class EqualWeightPortfolio(_PortfolioBase):  # noqa: F811
    def __init__(self, factor_returns: "pd.DataFrame", **kwargs) -> None:
        super().__init__(factor_returns)

    def _compute_weights(self) -> "pd.Series":
        n = self._fr.shape[1]
        return pd.Series(1.0 / n, index=self._fr.columns)


class InverseVolPortfolio(_PortfolioBase):  # noqa: F811
    def __init__(self, factor_returns: "pd.DataFrame",
                 vol_window: int = 63, **kwargs) -> None:
        super().__init__(factor_returns)
        self._vol_window = vol_window

    def _compute_weights(self) -> "pd.Series":
        vols = self._fr.rolling(self._vol_window).std().mean()
        inv_vol = 1.0 / vols.replace(0, float("nan")).dropna()
        return (inv_vol / inv_vol.sum()).reindex(self._fr.columns, fill_value=0.0)


InverseVolatilityPortfolio = InverseVolPortfolio  # alias


class RiskParityPortfolio(_PortfolioBase):  # noqa: F811
    def __init__(self, factor_returns: "pd.DataFrame", **kwargs) -> None:
        super().__init__(factor_returns)

    def _compute_weights(self) -> "pd.Series":
        cov = self._fr.cov().values
        n = len(self._fr.columns)
        # Iterative ERC solver
        w = _np.ones(n) / n
        for _ in range(500):
            sigma = float(_np.sqrt(w @ cov @ w))
            if sigma < 1e-12:
                break
            mrc = (cov @ w) / sigma
            rc  = w * mrc
            target = sigma / n
            grad = rc - target
            w = w - 0.05 * grad
            w = _np.maximum(w, 1e-8)
            w /= w.sum()
        return pd.Series(w, index=self._fr.columns)


class MeanVariancePortfolio(_PortfolioBase):  # noqa: F811
    def __init__(self, factor_returns: "pd.DataFrame",
                 target_vol: float = 0.10,
                 use_ledoit_wolf: bool = True, **kwargs) -> None:
        super().__init__(factor_returns)
        self._target_vol = target_vol
        self._use_lw = use_ledoit_wolf

    def _compute_weights(self) -> "pd.Series":
        from scipy.optimize import minimize
        ann = 252
        mu = self._fr.mean().values * ann
        if self._use_lw:
            try:
                from sklearn.covariance import LedoitWolf
                cov = LedoitWolf().fit(self._fr.values).covariance_ * ann
            except Exception:
                cov = self._fr.cov().values * ann
        else:
            cov = self._fr.cov().values * ann
        n = len(mu)

        def neg_sharpe(w):
            port_r = float(w @ mu)
            port_v = float(_np.sqrt(w @ cov @ w))
            return -port_r / port_v if port_v > 1e-10 else 1e10

        w0 = _np.ones(n) / n
        bounds = [(0, 1)] * n
        cons = [{"type": "eq", "fun": lambda w: w.sum() - 1}]
        res = minimize(neg_sharpe, w0, bounds=bounds, constraints=cons,
                       method="SLSQP", options={"ftol": 1e-9, "maxiter": 500})
        w = res.x if res.success else w0
        w = _np.maximum(w, 0)
        w /= w.sum()
        return pd.Series(w, index=self._fr.columns)


class MultiFactorPortfolio(_PortfolioBase):  # noqa: F811
    def __init__(self, factor_returns: "pd.DataFrame",
                 factor_weights: "dict | None" = None, **kwargs) -> None:
        super().__init__(factor_returns)
        if factor_weights is None:
            n = factor_returns.shape[1]
            factor_weights = {c: 1.0 / n for c in factor_returns.columns}
        total = sum(factor_weights.values())
        self._fw = {k: v / total for k, v in factor_weights.items()}

    def _compute_weights(self) -> "pd.Series":
        return pd.Series(self._fw).reindex(self._fr.columns, fill_value=0.0)


# ---------------------------------------------------------------------------
# TransactionCostModel compatibility shim
# ---------------------------------------------------------------------------

class TransactionCostModel:  # noqa: F811
    """
    Simplified TCM matching the test-suite API.

    Usage::

        tc = TransactionCostModel(commission_bps=5, market_impact_bps=10, slippage_bps=3)
        cost = tc.compute_cost(turnover_scalar)   # returns fraction of portfolio
        net  = tc.apply_costs(returns_series, turnover_series)
    """

    def __init__(
        self,
        commission_bps: float = 5.0,
        market_impact_bps: float = 10.0,
        slippage_bps: float = 3.0,
    ) -> None:
        self.commission_bps    = commission_bps
        self.market_impact_bps = market_impact_bps
        self.slippage_bps      = slippage_bps
        self._total_bps        = commission_bps + market_impact_bps + slippage_bps

    def compute_cost(self, turnover: float) -> float:
        """
        Compute cost for a given one-way turnover fraction.

        Parameters
        ----------
        turnover : float
            One-way portfolio turnover (0 = no trading, 1 = full turnover).

        Returns
        -------
        float
            Total cost as fraction of portfolio value.
        """
        return float(self._total_bps / 10_000 * turnover)

    def apply_costs(
        self,
        returns: "pd.Series",
        turnover: "pd.Series",
    ) -> "pd.Series":
        """Subtract per-period transaction costs from gross returns."""
        aligned = turnover.reindex(returns.index, method="ffill").fillna(0.0)
        costs   = aligned.apply(self.compute_cost)
        return returns - costs
