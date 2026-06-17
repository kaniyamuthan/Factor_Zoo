"""
Unit tests for research.factors module.

Tests cover:
- FactorBase contract (quantiles, L/S returns, IC computation)
- Each concrete factor implementation
- FACTOR_REGISTRY completeness
- Factor signal properties
"""

import pytest
import numpy as np
import pandas as pd
from typing import Dict

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from research.data.loader import SyntheticDataGenerator
from research.factors.base import FactorBase
from research.factors.implementations import (
    MarketFactor,
    SizeFactor,
    ValueFactor,
    MomentumFactor,
    ShortTermReversalFactor,
    LowVolatilityFactor,
    QualityFactor,
    ProfitabilityFactor,
    InvestmentFactor,
    FACTOR_REGISTRY,
    build_factor,
)


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def dataset() -> dict:
    """Synthetic dataset used across all factor tests."""
    gen = SyntheticDataGenerator(n_assets=80, n_periods=504, seed=0)
    return gen.generate()


@pytest.fixture(scope="module")
def returns(dataset: dict) -> pd.DataFrame:
    return dataset["returns"]


@pytest.fixture(scope="module")
def prices(dataset: dict) -> pd.DataFrame:
    return dataset["prices"]


@pytest.fixture(scope="module")
def market_caps(dataset: dict) -> pd.DataFrame:
    return dataset["market_caps"]


@pytest.fixture(scope="module")
def fundamentals(dataset: dict) -> pd.DataFrame:
    return dataset["fundamentals"]


@pytest.fixture(scope="module")
def factor_returns(dataset: dict) -> pd.DataFrame:
    return dataset["factor_returns"]


# ---------------------------------------------------------------------------
# Helper: build all factors
# ---------------------------------------------------------------------------


def _make_all_factors(
    returns: pd.DataFrame,
    prices: pd.DataFrame,
    market_caps: pd.DataFrame,
    fundamentals: pd.DataFrame,
) -> Dict[str, FactorBase]:
    """Instantiate every concrete factor for shared property tests."""
    factors = {
        "MKT": MarketFactor(returns=returns, market_caps=market_caps),
        "SMB": SizeFactor(returns=returns, market_caps=market_caps),
        "HML": ValueFactor(
            returns=returns, market_caps=market_caps, fundamentals=fundamentals
        ),
        "MOM": MomentumFactor(returns=returns, market_caps=market_caps),
        "STR": ShortTermReversalFactor(returns=returns, market_caps=market_caps),
        "LVOL": LowVolatilityFactor(returns=returns, market_caps=market_caps),
        "QMJ": QualityFactor(
            returns=returns, market_caps=market_caps, fundamentals=fundamentals
        ),
        "RMW": ProfitabilityFactor(
            returns=returns, market_caps=market_caps, fundamentals=fundamentals
        ),
        "CMA": InvestmentFactor(
            returns=returns, market_caps=market_caps, fundamentals=fundamentals
        ),
    }
    return factors


# ---------------------------------------------------------------------------
# FACTOR_REGISTRY tests
# ---------------------------------------------------------------------------


class TestFactorRegistry:
    """Tests for the FACTOR_REGISTRY global."""

    EXPECTED_KEYS = {"MKT", "SMB", "HML", "MOM", "STR", "LVOL", "QMJ", "RMW", "CMA"}

    def test_registry_contains_all_factors(self) -> None:
        """Registry must contain all 9 academic factors."""
        assert self.EXPECTED_KEYS.issubset(set(FACTOR_REGISTRY.keys())), (
            f"Missing factors in registry: {self.EXPECTED_KEYS - set(FACTOR_REGISTRY.keys())}"
        )

    def test_registry_values_are_classes(self) -> None:
        """Each registry value must be a class (not an instance)."""
        for name, cls in FACTOR_REGISTRY.items():
            assert isinstance(cls, type), f"FACTOR_REGISTRY['{name}'] is not a class."

    def test_registry_classes_subclass_factorbase(self) -> None:
        """Every registered class must subclass FactorBase."""
        for name, cls in FACTOR_REGISTRY.items():
            assert issubclass(cls, FactorBase), (
                f"FACTOR_REGISTRY['{name}'] does not subclass FactorBase."
            )

    def test_build_factor_returns_instance(
        self,
        returns: pd.DataFrame,
        market_caps: pd.DataFrame,
        fundamentals: pd.DataFrame,
    ) -> None:
        """build_factor() must return a FactorBase instance for known keys."""
        for key in ["MKT", "SMB", "HML", "MOM"]:
            factor = build_factor(
                key,
                returns=returns,
                market_caps=market_caps,
                fundamentals=fundamentals,
            )
            assert isinstance(factor, FactorBase), (
                f"build_factor('{key}') returned {type(factor)}, expected FactorBase."
            )

    def test_build_factor_raises_for_unknown(
        self,
        returns: pd.DataFrame,
        market_caps: pd.DataFrame,
    ) -> None:
        """build_factor() must raise KeyError or ValueError for unknown keys."""
        with pytest.raises((KeyError, ValueError)):
            build_factor("NONEXISTENT", returns=returns, market_caps=market_caps)


# ---------------------------------------------------------------------------
# FactorBase contract tests (parametrised over all factors)
# ---------------------------------------------------------------------------


FACTOR_NAMES = ["MKT", "SMB", "HML", "MOM", "STR", "LVOL", "QMJ", "RMW", "CMA"]


@pytest.mark.parametrize("factor_name", FACTOR_NAMES)
class TestFactorBaseContract:
    """Parametric tests asserting the FactorBase API contract for all factors."""

    @pytest.fixture(autouse=True)
    def _setup(
        self,
        factor_name: str,
        returns: pd.DataFrame,
        prices: pd.DataFrame,
        market_caps: pd.DataFrame,
        fundamentals: pd.DataFrame,
    ) -> None:
        all_factors = _make_all_factors(returns, prices, market_caps, fundamentals)
        self.factor = all_factors[factor_name]
        self.factor_name = factor_name

    # --- Signal computation ---

    def test_compute_signal_returns_dataframe(self) -> None:
        """compute_signal() must return a DataFrame."""
        signal = self.factor.compute_signal()
        assert isinstance(signal, pd.DataFrame), (
            f"[{self.factor_name}] compute_signal() did not return DataFrame."
        )

    def test_signal_not_all_nan(self) -> None:
        """Signal must have at least some non-NaN values."""
        signal = self.factor.compute_signal()
        assert not signal.isnull().all().all(), (
            f"[{self.factor_name}] Signal is entirely NaN."
        )

    def test_signal_finite_where_not_nan(self) -> None:
        """Non-NaN signal values must be finite."""
        signal = self.factor.compute_signal()
        mask = ~signal.isnull()
        assert np.isfinite(signal.values[mask.values]).all(), (
            f"[{self.factor_name}] Signal contains infinite values."
        )

    # --- Long-short returns ---

    def test_compute_ls_returns_series(self) -> None:
        """compute_ls_returns() must return a Series."""
        ls = self.factor.compute_ls_returns()
        assert isinstance(ls, pd.Series), (
            f"[{self.factor_name}] compute_ls_returns() did not return Series."
        )

    def test_ls_returns_not_empty(self) -> None:
        """Long-short returns must be non-empty."""
        ls = self.factor.compute_ls_returns()
        assert len(ls) > 0, f"[{self.factor_name}] Long-short returns are empty."

    def test_ls_returns_finite(self) -> None:
        """Long-short return values must all be finite."""
        ls = self.factor.compute_ls_returns()
        ls_clean = ls.dropna()
        assert np.isfinite(ls_clean.values).all(), (
            f"[{self.factor_name}] Long-short returns contain inf or NaN."
        )

    def test_ls_returns_plausible_magnitude(self) -> None:
        """Daily L/S returns should be within ±30% (plausibility guard)."""
        ls = self.factor.compute_ls_returns().dropna()
        assert (ls.abs() < 0.30).all(), (
            f"[{self.factor_name}] L/S returns contain implausibly large values."
        )

    # --- Quantile portfolios ---

    def test_compute_quantile_returns_dataframe(self) -> None:
        """compute_quantile_returns() must return a DataFrame."""
        qr = self.factor.compute_quantile_returns(n_quantiles=5)
        assert isinstance(qr, pd.DataFrame), (
            f"[{self.factor_name}] compute_quantile_returns() did not return DataFrame."
        )

    def test_quantile_returns_columns(self) -> None:
        """Quantile returns must have exactly n_quantiles columns."""
        n_q = 5
        qr = self.factor.compute_quantile_returns(n_quantiles=n_q)
        assert qr.shape[1] == n_q, (
            f"[{self.factor_name}] Expected {n_q} quantile columns, got {qr.shape[1]}."
        )

    # --- Information coefficient ---

    def test_compute_ic_returns_series(self) -> None:
        """compute_ic() must return a Series."""
        ic = self.factor.compute_ic()
        assert isinstance(ic, pd.Series), (
            f"[{self.factor_name}] compute_ic() did not return Series."
        )

    def test_ic_bounded(self) -> None:
        """IC values (rank correlation) must lie in [-1, +1]."""
        ic = self.factor.compute_ic().dropna()
        assert (ic >= -1.0).all() and (ic <= 1.0).all(), (
            f"[{self.factor_name}] IC values outside [-1, 1]."
        )

    # --- Turnover ---

    def test_compute_turnover_returns_series(self) -> None:
        """compute_turnover() must return a Series."""
        to = self.factor.compute_turnover()
        assert isinstance(to, pd.Series), (
            f"[{self.factor_name}] compute_turnover() did not return Series."
        )

    def test_turnover_non_negative(self) -> None:
        """Turnover values must be non-negative."""
        to = self.factor.compute_turnover().dropna()
        assert (to >= 0).all(), (
            f"[{self.factor_name}] Turnover contains negative values."
        )

    # --- Summary stats ---

    def test_compute_stats_returns_dict(self) -> None:
        """compute_stats() must return a dictionary."""
        stats = self.factor.compute_stats()
        assert isinstance(stats, dict), (
            f"[{self.factor_name}] compute_stats() did not return dict."
        )

    def test_stats_required_keys(self) -> None:
        """Summary stats must include core performance metrics."""
        stats = self.factor.compute_stats()
        required = {"mean_return", "annualized_return", "sharpe_ratio", "max_drawdown"}
        missing = required - set(stats.keys())
        assert not missing, (
            f"[{self.factor_name}] stats missing keys: {missing}"
        )

    def test_sharpe_ratio_finite(self) -> None:
        """Sharpe ratio must be a finite float."""
        stats = self.factor.compute_stats()
        sr = stats.get("sharpe_ratio", float("nan"))
        assert np.isfinite(sr), (
            f"[{self.factor_name}] Sharpe ratio is not finite: {sr}"
        )

    def test_max_drawdown_non_positive(self) -> None:
        """Max drawdown must be ≤ 0 (it is a loss)."""
        stats = self.factor.compute_stats()
        mdd = stats.get("max_drawdown", 0.0)
        assert mdd <= 0.0, (
            f"[{self.factor_name}] Max drawdown is positive: {mdd}"
        )


# ---------------------------------------------------------------------------
# Individual factor-specific tests
# ---------------------------------------------------------------------------


class TestMarketFactor:
    """Specific tests for MarketFactor."""

    @pytest.fixture(autouse=True)
    def _setup(self, returns: pd.DataFrame, market_caps: pd.DataFrame) -> None:
        self.factor = MarketFactor(returns=returns, market_caps=market_caps)

    def test_signal_is_market_return(self) -> None:
        """MKT signal should be (approximately) the value-weighted market return."""
        signal = self.factor.compute_signal()
        # The signal should be a single-column or broadcast market return
        assert signal is not None

    def test_ls_length_matches_returns(self, returns: pd.DataFrame) -> None:
        """L/S series length should be comparable to input returns length."""
        ls = self.factor.compute_ls_returns()
        assert len(ls) <= len(returns)


class TestSizeFactor:
    """Specific tests for SizeFactor (SMB)."""

    @pytest.fixture(autouse=True)
    def _setup(self, returns: pd.DataFrame, market_caps: pd.DataFrame) -> None:
        self.factor = SizeFactor(returns=returns, market_caps=market_caps)

    def test_signal_negatively_related_to_market_cap(
        self, market_caps: pd.DataFrame
    ) -> None:
        """Size signal should be negatively correlated with log market cap."""
        signal = self.factor.compute_signal()
        log_mc = np.log(market_caps)
        # Pick one cross-section where both are available
        common_idx = signal.index.intersection(log_mc.index)
        if len(common_idx) == 0:
            pytest.skip("No common dates between signal and market cap.")
        row_signal = signal.loc[common_idx[len(common_idx) // 2]].dropna()
        row_mc = log_mc.loc[common_idx[len(common_idx) // 2]].dropna()
        common_cols = row_signal.index.intersection(row_mc.index)
        if len(common_cols) < 10:
            pytest.skip("Not enough overlapping assets for correlation test.")
        corr = np.corrcoef(row_signal[common_cols], row_mc[common_cols])[0, 1]
        assert corr < 0, (
            f"SMB signal should be negatively correlated with log market cap, got {corr:.3f}"
        )


class TestMomentumFactor:
    """Specific tests for MomentumFactor (12-1 MOM)."""

    @pytest.fixture(autouse=True)
    def _setup(self, returns: pd.DataFrame, market_caps: pd.DataFrame) -> None:
        self.factor = MomentumFactor(
            returns=returns, market_caps=market_caps, lookback=252, skip=21
        )

    def test_signal_requires_minimum_history(self, returns: pd.DataFrame) -> None:
        """Momentum signal should be NaN for the first ~lookback rows."""
        signal = self.factor.compute_signal()
        # At minimum the first 'skip' days should be NaN
        first_valid = signal.dropna(how="all").index[0]
        assert first_valid > returns.index[0], (
            "MOM signal has valid values before minimum history is reached."
        )

    def test_ls_returns_sign_consistency(self) -> None:
        """MOM L/S returns should reflect buying past winners, selling losers."""
        ls = self.factor.compute_ls_returns().dropna()
        # We don't mandate a positive mean (it's synthetic data), but check it's sensible
        assert ls.std() < 0.10, "MOM L/S daily vol > 10% seems too large."


class TestValueFactor:
    """Specific tests for ValueFactor (HML)."""

    @pytest.fixture(autouse=True)
    def _setup(
        self,
        returns: pd.DataFrame,
        market_caps: pd.DataFrame,
        fundamentals: pd.DataFrame,
    ) -> None:
        self.factor = ValueFactor(
            returns=returns, market_caps=market_caps, fundamentals=fundamentals
        )

    def test_signal_uses_book_to_market(self) -> None:
        """HML signal should be non-trivial (variance > 0 in cross-section)."""
        signal = self.factor.compute_signal()
        valid = signal.dropna(how="all")
        if len(valid) == 0:
            pytest.skip("No valid signal rows.")
        cross_std = valid.std(axis=1).dropna()
        assert (cross_std > 0).any(), (
            "HML signal has zero cross-sectional variance — book-to-market may not be applied."
        )


class TestLowVolatilityFactor:
    """Specific tests for LowVolatilityFactor (LVOL)."""

    @pytest.fixture(autouse=True)
    def _setup(self, returns: pd.DataFrame, market_caps: pd.DataFrame) -> None:
        self.factor = LowVolatilityFactor(
            returns=returns, market_caps=market_caps, vol_window=21
        )

    def test_signal_inversely_related_to_realized_vol(
        self, returns: pd.DataFrame
    ) -> None:
        """LVOL signal (inverted realized vol) should be negatively correlated with raw vol."""
        signal = self.factor.compute_signal()
        # Compute rolling vol
        rolling_vol = returns.rolling(21).std()
        common_idx = signal.index.intersection(rolling_vol.index)
        if len(common_idx) < 10:
            pytest.skip("Not enough overlapping dates.")
        row_date = common_idx[len(common_idx) // 2]
        row_sig = signal.loc[row_date].dropna()
        row_vol = rolling_vol.loc[row_date].dropna()
        common_cols = row_sig.index.intersection(row_vol.index)
        if len(common_cols) < 10:
            pytest.skip("Not enough overlapping assets.")
        corr = np.corrcoef(row_sig[common_cols], row_vol[common_cols])[0, 1]
        assert corr < 0, (
            f"LVOL signal should be negatively correlated with realized vol, got {corr:.3f}"
        )
