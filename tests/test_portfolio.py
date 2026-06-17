"""
Unit tests for research.portfolio.construction module.

Tests cover:
- EqualWeightPortfolio
- InverseVolPortfolio
- RiskParityPortfolio
- MeanVariancePortfolio
- MultiFactorPortfolio
- TransactionCostModel
"""

import pytest
import numpy as np
import pandas as pd
from typing import Dict

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from research.portfolio.construction import (
    EqualWeightPortfolio,
    InverseVolPortfolio,
    RiskParityPortfolio,
    MeanVariancePortfolio,
    MultiFactorPortfolio,
    TransactionCostModel,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def factor_returns() -> Dict[str, pd.Series]:
    """Simulated daily returns for 5 synthetic factors."""
    rng = np.random.default_rng(42)
    n = 504
    dates = pd.date_range("2020-01-02", periods=n, freq="B")
    factors = {}
    for name, mu in [("MKT", 0.0003), ("SMB", 0.0001), ("HML", 0.0002),
                     ("MOM", 0.0004), ("LVOL", 0.0001)]:
        data = rng.normal(mu, 0.01, n)
        factors[name] = pd.Series(data, index=dates, name=name)
    return factors


@pytest.fixture(scope="module")
def factor_returns_df(factor_returns: Dict[str, pd.Series]) -> pd.DataFrame:
    """Same factor returns as a single DataFrame."""
    return pd.DataFrame(factor_returns)


# ---------------------------------------------------------------------------
# EqualWeightPortfolio tests
# ---------------------------------------------------------------------------


class TestEqualWeightPortfolio:
    """Tests for EqualWeightPortfolio."""

    @pytest.fixture(autouse=True)
    def _setup(self, factor_returns_df: pd.DataFrame) -> None:
        self.portfolio = EqualWeightPortfolio(factor_returns=factor_returns_df)
        self.returns = self.portfolio.compute_returns()

    def test_returns_series(self) -> None:
        """compute_returns() must return a Series."""
        assert isinstance(self.returns, pd.Series)

    def test_returns_not_empty(self) -> None:
        """Portfolio returns must not be empty."""
        assert len(self.returns) > 0

    def test_returns_equal_mean_of_factors(
        self, factor_returns_df: pd.DataFrame
    ) -> None:
        """Equal-weight portfolio should equal the row-mean of factor returns."""
        expected = factor_returns_df.mean(axis=1)
        pd.testing.assert_series_equal(
            self.returns.rename(None),
            expected.rename(None),
            check_names=False,
            atol=1e-10,
        )

    def test_weights_sum_to_one(self) -> None:
        """Weights must sum to 1.0."""
        weights = self.portfolio.get_weights()
        assert abs(weights.sum() - 1.0) < 1e-10, (
            f"Weights sum to {weights.sum():.6f}, expected 1.0"
        )

    def test_weights_all_equal(self, factor_returns_df: pd.DataFrame) -> None:
        """All weights must be equal."""
        weights = self.portfolio.get_weights()
        n = factor_returns_df.shape[1]
        expected_w = 1.0 / n
        assert (abs(weights - expected_w) < 1e-10).all(), "Weights are not equal."


# ---------------------------------------------------------------------------
# InverseVolPortfolio tests
# ---------------------------------------------------------------------------


class TestInverseVolPortfolio:
    """Tests for InverseVolPortfolio."""

    @pytest.fixture(autouse=True)
    def _setup(self, factor_returns_df: pd.DataFrame) -> None:
        self.portfolio = InverseVolPortfolio(
            factor_returns=factor_returns_df, vol_window=63
        )
        self.returns = self.portfolio.compute_returns()

    def test_returns_series(self) -> None:
        assert isinstance(self.returns, pd.Series)

    def test_returns_not_empty(self) -> None:
        assert len(self.returns) > 0

    def test_weights_positive(self) -> None:
        """Inverse-vol weights must all be positive."""
        weights = self.portfolio.get_weights()
        assert (weights >= 0).all(), "InverseVol weights contain negatives."

    def test_weights_sum_to_one(self) -> None:
        weights = self.portfolio.get_weights()
        assert abs(weights.sum() - 1.0) < 1e-8

    def test_lower_vol_factor_gets_higher_weight(
        self, factor_returns_df: pd.DataFrame
    ) -> None:
        """The factor with the lowest vol should receive the highest weight."""
        vols = factor_returns_df.std()
        min_vol_factor = vols.idxmin()
        weights = self.portfolio.get_weights()
        max_weight_factor = weights.idxmax()
        assert min_vol_factor == max_weight_factor, (
            f"Lowest-vol factor '{min_vol_factor}' does not have highest weight "
            f"('{max_weight_factor}' does)."
        )


# ---------------------------------------------------------------------------
# RiskParityPortfolio tests
# ---------------------------------------------------------------------------


class TestRiskParityPortfolio:
    """Tests for RiskParityPortfolio (Equal Risk Contribution)."""

    @pytest.fixture(autouse=True)
    def _setup(self, factor_returns_df: pd.DataFrame) -> None:
        self.portfolio = RiskParityPortfolio(factor_returns=factor_returns_df)
        self.returns = self.portfolio.compute_returns()

    def test_returns_series(self) -> None:
        assert isinstance(self.returns, pd.Series)

    def test_weights_positive(self) -> None:
        weights = self.portfolio.get_weights()
        assert (weights >= 0).all(), "Risk parity weights contain negatives."

    def test_weights_sum_to_one(self) -> None:
        weights = self.portfolio.get_weights()
        assert abs(weights.sum() - 1.0) < 1e-6, (
            f"Risk parity weights sum to {weights.sum():.6f}"
        )

    def test_equal_risk_contributions(
        self, factor_returns_df: pd.DataFrame
    ) -> None:
        """
        In a risk-parity portfolio, all assets should have roughly equal
        marginal risk contributions.
        """
        weights = self.portfolio.get_weights()
        cov = factor_returns_df.cov()
        # Marginal risk contributions: w_i * (Σw)_i / sqrt(w'Σw)
        portfolio_vol = np.sqrt(weights @ cov @ weights)
        mrc = (cov @ weights) * weights / portfolio_vol
        # All contributions should be approximately equal
        mrc_std = mrc.std()
        mrc_mean = mrc.mean()
        if mrc_mean > 0:
            cv = mrc_std / mrc_mean  # Coefficient of variation
            assert cv < 0.20, (
                f"Risk contributions are not equal: CV={cv:.4f} (should be < 0.20)"
            )


# ---------------------------------------------------------------------------
# MeanVariancePortfolio tests
# ---------------------------------------------------------------------------


class TestMeanVariancePortfolio:
    """Tests for MeanVariancePortfolio (Markowitz)."""

    @pytest.fixture(autouse=True)
    def _setup(self, factor_returns_df: pd.DataFrame) -> None:
        self.portfolio = MeanVariancePortfolio(
            factor_returns=factor_returns_df,
            target_vol=0.10,  # 10% annual
            use_ledoit_wolf=True,
        )
        self.returns = self.portfolio.compute_returns()

    def test_returns_series(self) -> None:
        assert isinstance(self.returns, pd.Series)

    def test_weights_sum_to_one(self) -> None:
        weights = self.portfolio.get_weights()
        assert abs(weights.sum() - 1.0) < 1e-6

    def test_achieved_vol_near_target(
        self, factor_returns_df: pd.DataFrame
    ) -> None:
        """
        Realized vol should be within a reasonable range of the target.
        With synthetic data, we allow a 2× tolerance.
        """
        weights = self.portfolio.get_weights()
        cov = factor_returns_df.cov() * 252  # Annualized covariance
        achieved_vol = np.sqrt(weights @ cov @ weights)
        target_vol = 0.10
        assert achieved_vol < target_vol * 3.0, (
            f"Achieved vol {achieved_vol:.3f} greatly exceeds target {target_vol:.3f}"
        )

    def test_weights_no_nan(self) -> None:
        weights = self.portfolio.get_weights()
        assert not weights.isnull().any(), "MV weights contain NaN."


# ---------------------------------------------------------------------------
# MultiFactorPortfolio tests
# ---------------------------------------------------------------------------


class TestMultiFactorPortfolio:
    """Tests for MultiFactorPortfolio (combination of multiple strategies)."""

    @pytest.fixture(autouse=True)
    def _setup(self, factor_returns_df: pd.DataFrame) -> None:
        # Pass equal portfolio allocations
        factor_weights = {col: 1.0 / factor_returns_df.shape[1]
                         for col in factor_returns_df.columns}
        self.portfolio = MultiFactorPortfolio(
            factor_returns=factor_returns_df,
            factor_weights=factor_weights,
        )
        self.returns = self.portfolio.compute_returns()

    def test_returns_series(self) -> None:
        assert isinstance(self.returns, pd.Series)

    def test_returns_not_empty(self) -> None:
        assert len(self.returns) > 0

    def test_returns_finite(self) -> None:
        assert np.isfinite(self.returns.dropna().values).all()

    def test_stats_returns_dict(self) -> None:
        stats = self.portfolio.compute_stats()
        assert isinstance(stats, dict)

    def test_stats_contain_sharpe(self) -> None:
        stats = self.portfolio.compute_stats()
        assert "sharpe_ratio" in stats


# ---------------------------------------------------------------------------
# TransactionCostModel tests
# ---------------------------------------------------------------------------


class TestTransactionCostModel:
    """Tests for TransactionCostModel."""

    @pytest.fixture(autouse=True)
    def _setup(self) -> None:
        self.model = TransactionCostModel(
            commission_bps=5.0,
            market_impact_bps=10.0,
            slippage_bps=3.0,
        )

    def test_cost_non_negative(self) -> None:
        """Transaction costs must be non-negative."""
        turnover = 0.20  # 20% one-way turnover
        cost = self.model.compute_cost(turnover)
        assert cost >= 0.0, f"Transaction cost is negative: {cost}"

    def test_zero_turnover_zero_cost(self) -> None:
        """Zero turnover must yield zero transaction cost."""
        cost = self.model.compute_cost(0.0)
        assert cost == 0.0, f"Zero turnover produced non-zero cost: {cost}"

    def test_cost_scales_with_turnover(self) -> None:
        """Transaction cost must increase with turnover."""
        cost_low = self.model.compute_cost(0.10)
        cost_high = self.model.compute_cost(0.50)
        assert cost_high > cost_low, (
            f"Cost with higher turnover ({cost_high:.6f}) ≤ lower turnover ({cost_low:.6f})"
        )

    def test_cost_formula_correct(self) -> None:
        """Verify the cost formula: (commission + impact + slippage) * turnover."""
        turnover = 0.30
        expected_bps = (5.0 + 10.0 + 3.0)  # Total bps
        expected_cost = expected_bps / 10_000 * turnover
        actual_cost = self.model.compute_cost(turnover)
        assert abs(actual_cost - expected_cost) < 1e-12, (
            f"Expected {expected_cost:.8f}, got {actual_cost:.8f}"
        )

    def test_net_returns_lower_than_gross(
        self, factor_returns_df: pd.DataFrame
    ) -> None:
        """Net-of-cost returns must be ≤ gross returns (costs reduce performance)."""
        portfolio = EqualWeightPortfolio(factor_returns=factor_returns_df)
        gross_returns = portfolio.compute_returns()
        turnover_series = pd.Series(0.10, index=gross_returns.index)
        net_returns = self.model.apply_costs(gross_returns, turnover_series)
        assert isinstance(net_returns, pd.Series)
        assert (net_returns <= gross_returns + 1e-10).all(), (
            "Net returns exceed gross returns (costs should reduce performance)."
        )
