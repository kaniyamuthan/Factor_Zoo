"""
Unit tests for research.data.loader module.

Tests cover:
- SyntheticDataGenerator correctness
- DataCleaner transforms
- DataPipeline end-to-end
"""

import pytest
import numpy as np
import pandas as pd
from unittest.mock import patch, MagicMock

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from research.data.loader import (
    SyntheticDataGenerator,
    DataCleaner,
    DataPipeline,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def synthetic_gen() -> SyntheticDataGenerator:
    """Return a reproducible synthetic data generator."""
    return SyntheticDataGenerator(n_assets=50, n_periods=252, seed=42)


@pytest.fixture(scope="module")
def synthetic_data(synthetic_gen: SyntheticDataGenerator) -> dict:
    """Generate a full synthetic dataset once for the module."""
    return synthetic_gen.generate()


@pytest.fixture(scope="module")
def cleaner() -> DataCleaner:
    """Return a DataCleaner with default settings."""
    return DataCleaner(
        min_price=1.0,
        min_market_cap=1e8,
        min_history_days=60,
        winsorize_pct=0.01,
    )


# ---------------------------------------------------------------------------
# SyntheticDataGenerator tests
# ---------------------------------------------------------------------------


class TestSyntheticDataGenerator:
    """Tests for SyntheticDataGenerator."""

    def test_output_keys(self, synthetic_data: dict) -> None:
        """Generated dict must contain all expected keys."""
        required = {"prices", "returns", "market_caps", "fundamentals", "factor_returns"}
        assert required.issubset(set(synthetic_data.keys())), (
            f"Missing keys: {required - set(synthetic_data.keys())}"
        )

    def test_prices_shape(
        self, synthetic_gen: SyntheticDataGenerator, synthetic_data: dict
    ) -> None:
        """Prices DataFrame must have the expected dimensions."""
        prices = synthetic_data["prices"]
        assert isinstance(prices, pd.DataFrame)
        assert prices.shape[0] == synthetic_gen.n_periods
        assert prices.shape[1] == synthetic_gen.n_assets

    def test_prices_positive(self, synthetic_data: dict) -> None:
        """All simulated prices must be strictly positive."""
        prices = synthetic_data["prices"]
        assert (prices > 0).all().all(), "Prices contain non-positive values."

    def test_returns_aligned_with_prices(self, synthetic_data: dict) -> None:
        """Returns index must align with prices (one fewer row for the first diff)."""
        prices = synthetic_data["prices"]
        returns = synthetic_data["returns"]
        # Returns have one fewer row than prices when computed from log-diff
        assert len(returns) <= len(prices), "Returns longer than prices."

    def test_market_caps_positive(self, synthetic_data: dict) -> None:
        """Market caps must be strictly positive."""
        mc = synthetic_data["market_caps"]
        assert isinstance(mc, pd.DataFrame)
        assert (mc > 0).all().all(), "Market caps contain non-positive values."

    def test_fundamentals_columns(self, synthetic_data: dict) -> None:
        """Fundamentals must include at minimum book_value and earnings."""
        fundamentals = synthetic_data["fundamentals"]
        assert isinstance(fundamentals, pd.DataFrame)
        required_cols = {"book_value", "earnings", "assets", "revenue", "cogs"}
        assert required_cols.issubset(set(fundamentals.columns)), (
            f"Missing fundamental columns: {required_cols - set(fundamentals.columns)}"
        )

    def test_reproducibility(self) -> None:
        """Two generators with the same seed must produce identical prices."""
        gen1 = SyntheticDataGenerator(n_assets=20, n_periods=100, seed=123)
        gen2 = SyntheticDataGenerator(n_assets=20, n_periods=100, seed=123)
        data1 = gen1.generate()
        data2 = gen2.generate()
        pd.testing.assert_frame_equal(data1["prices"], data2["prices"])

    def test_different_seeds_differ(self) -> None:
        """Two generators with different seeds must produce different prices."""
        gen1 = SyntheticDataGenerator(n_assets=20, n_periods=100, seed=1)
        gen2 = SyntheticDataGenerator(n_assets=20, n_periods=100, seed=2)
        data1 = gen1.generate()
        data2 = gen2.generate()
        assert not data1["prices"].equals(data2["prices"]), (
            "Different seeds produced identical prices."
        )

    def test_factor_returns_structure(self, synthetic_data: dict) -> None:
        """Factor returns must be a DataFrame with known factor columns."""
        factor_rets = synthetic_data["factor_returns"]
        assert isinstance(factor_rets, pd.DataFrame)
        expected_factors = {"MKT", "SMB", "HML", "MOM"}
        assert expected_factors.issubset(set(factor_rets.columns)), (
            f"Missing factor columns: {expected_factors - set(factor_rets.columns)}"
        )

    def test_no_null_prices(self, synthetic_data: dict) -> None:
        """Prices should not contain NaN in the synthetic generator output."""
        prices = synthetic_data["prices"]
        assert not prices.isnull().any().any(), "Prices contain NaN values."

    def test_returns_magnitude(self, synthetic_data: dict) -> None:
        """Daily returns should be within a plausible range (-50%, +50%)."""
        returns = synthetic_data["returns"]
        assert (returns.abs() < 0.50).all().all(), (
            "Some daily returns exceed ±50%, which seems implausible."
        )


# ---------------------------------------------------------------------------
# DataCleaner tests
# ---------------------------------------------------------------------------


class TestDataCleaner:
    """Tests for DataCleaner transformations."""

    def _make_returns(self, n_assets: int = 30, n_periods: int = 126) -> pd.DataFrame:
        """Helper: random returns DataFrame."""
        rng = np.random.default_rng(42)
        dates = pd.date_range("2020-01-02", periods=n_periods, freq="B")
        tickers = [f"TICK{i:03d}" for i in range(n_assets)]
        data = rng.normal(0.0005, 0.02, (n_periods, n_assets))
        return pd.DataFrame(data, index=dates, columns=tickers)

    def _make_prices(self, n_assets: int = 30, n_periods: int = 126) -> pd.DataFrame:
        """Helper: price DataFrame derived from returns."""
        rets = self._make_returns(n_assets, n_periods)
        prices = (1 + rets).cumprod() * 100
        return prices

    def _make_market_caps(
        self, prices: pd.DataFrame
    ) -> pd.DataFrame:
        """Helper: market cap DataFrame aligned with prices."""
        rng = np.random.default_rng(7)
        shares = rng.uniform(1e6, 1e8, prices.shape[1])
        return prices * shares

    def test_winsorize_clips_extremes(self, cleaner: DataCleaner) -> None:
        """Winsorization must clip values at the specified percentile."""
        rng = np.random.default_rng(99)
        dates = pd.date_range("2020-01-02", periods=252, freq="B")
        tickers = [f"T{i}" for i in range(20)]
        data = rng.normal(0, 0.02, (252, 20))
        # Inject outliers
        data[0, 0] = 10.0   # extreme positive
        data[1, 1] = -10.0  # extreme negative
        returns = pd.DataFrame(data, index=dates, columns=tickers)

        winsorized = cleaner.winsorize_returns(returns)
        assert winsorized.max().max() < 5.0, "Winsorization did not clip positive outlier."
        assert winsorized.min().min() > -5.0, "Winsorization did not clip negative outlier."

    def test_winsorize_preserves_shape(self, cleaner: DataCleaner) -> None:
        """Winsorization must preserve the shape of the input."""
        rets = self._make_returns()
        result = cleaner.winsorize_returns(rets)
        assert result.shape == rets.shape

    def test_filter_min_price(self, cleaner: DataCleaner) -> None:
        """Assets with price below min_price should be excluded."""
        prices = self._make_prices()
        # Force first column to a tiny price
        prices.iloc[:, 0] = 0.10
        mc = self._make_market_caps(prices)
        filtered_prices, filtered_mc = cleaner.filter_universe(prices, mc)
        assert prices.columns[0] not in filtered_prices.columns, (
            "Asset with sub-minimum price was not filtered out."
        )

    def test_filter_min_market_cap(self, cleaner: DataCleaner) -> None:
        """Assets with market cap below threshold should be filtered."""
        prices = self._make_prices()
        mc = self._make_market_caps(prices)
        # Force second column to tiny market cap
        mc.iloc[:, 1] = 1.0
        filtered_prices, filtered_mc = cleaner.filter_universe(prices, mc)
        assert prices.columns[1] not in filtered_prices.columns, (
            "Micro-cap asset was not filtered out."
        )

    def test_filter_preserves_compliant_assets(self, cleaner: DataCleaner) -> None:
        """Assets meeting all criteria must remain in the filtered universe."""
        prices = self._make_prices()
        mc = self._make_market_caps(prices)
        filtered_prices, _ = cleaner.filter_universe(prices, mc)
        # Most assets should survive a lenient filter
        assert filtered_prices.shape[1] > 0, "No assets survived filtering."

    def test_fill_missing_returns(self, cleaner: DataCleaner) -> None:
        """Missing returns should be filled (0 or forward-fill) without NaNs."""
        rets = self._make_returns()
        # Inject NaNs
        rets.iloc[5:10, 3] = np.nan
        filled = cleaner.handle_missing_returns(rets)
        assert not filled.isnull().any().any(), "Missing returns were not filled."

    def test_fill_missing_preserves_shape(self, cleaner: DataCleaner) -> None:
        """Missing-value handling must preserve shape."""
        rets = self._make_returns()
        rets.iloc[5, 0] = np.nan
        filled = cleaner.handle_missing_returns(rets)
        assert filled.shape == rets.shape


# ---------------------------------------------------------------------------
# DataPipeline tests
# ---------------------------------------------------------------------------


class TestDataPipeline:
    """Integration tests for DataPipeline."""

    @pytest.fixture
    def pipeline(self) -> DataPipeline:
        """Pipeline wired to synthetic data generator."""
        return DataPipeline(use_synthetic=True, synthetic_config={"n_assets": 40, "n_periods": 126, "seed": 77})

    def test_pipeline_returns_dict(self, pipeline: DataPipeline) -> None:
        """Pipeline.run() must return a dictionary."""
        result = pipeline.run()
        assert isinstance(result, dict)

    def test_pipeline_contains_returns(self, pipeline: DataPipeline) -> None:
        """Pipeline output must include processed returns."""
        result = pipeline.run()
        assert "returns" in result, "Pipeline output missing 'returns' key."

    def test_pipeline_returns_dataframe(self, pipeline: DataPipeline) -> None:
        """Pipeline returns value must be a DataFrame."""
        result = pipeline.run()
        assert isinstance(result["returns"], pd.DataFrame)

    def test_pipeline_no_nulls_in_returns(self, pipeline: DataPipeline) -> None:
        """Processed returns should have no NaNs (after cleaning)."""
        result = pipeline.run()
        returns = result["returns"]
        null_count = returns.isnull().sum().sum()
        assert null_count == 0, f"Pipeline returns contain {null_count} NaN values."

    def test_pipeline_positive_market_caps(self, pipeline: DataPipeline) -> None:
        """Market caps in pipeline output must be positive."""
        result = pipeline.run()
        if "market_caps" in result:
            mc = result["market_caps"]
            assert (mc > 0).all().all(), "Market caps contain non-positive values after pipeline."
