"""
conftest.py — Shared pytest fixtures and configuration for the Factor Zoo test suite.

All module-level fixtures that span multiple test files live here.
File-level fixtures should live in the individual test_*.py files.
"""

import pytest
import numpy as np
import pandas as pd
import sys
import os

# Ensure the project root is on the Python path regardless of where pytest is run from
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from research.data.loader import SyntheticDataGenerator


# ---------------------------------------------------------------------------
# Session-scoped shared dataset
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def session_dataset() -> dict:
    """
    Session-scoped synthetic dataset shared across all test modules.

    Generates a larger dataset (100 assets × 756 periods = ~3 years)
    that is rich enough for meaningful statistical tests.

    Using scope="session" means this is generated once and reused,
    keeping the test suite fast.
    """
    gen = SyntheticDataGenerator(n_assets=100, n_periods=756, seed=2024)
    return gen.generate()


@pytest.fixture(scope="session")
def session_returns(session_dataset: dict) -> pd.DataFrame:
    """Session-scoped daily returns DataFrame."""
    return session_dataset["returns"]


@pytest.fixture(scope="session")
def session_prices(session_dataset: dict) -> pd.DataFrame:
    """Session-scoped prices DataFrame."""
    return session_dataset["prices"]


@pytest.fixture(scope="session")
def session_market_caps(session_dataset: dict) -> pd.DataFrame:
    """Session-scoped market caps DataFrame."""
    return session_dataset["market_caps"]


@pytest.fixture(scope="session")
def session_fundamentals(session_dataset: dict) -> pd.DataFrame:
    """Session-scoped fundamentals DataFrame."""
    return session_dataset["fundamentals"]


@pytest.fixture(scope="session")
def session_factor_returns(session_dataset: dict) -> pd.DataFrame:
    """Session-scoped Fama-French factor returns DataFrame."""
    return session_dataset["factor_returns"]


# ---------------------------------------------------------------------------
# Reproducible random number generators
# ---------------------------------------------------------------------------


@pytest.fixture
def rng() -> np.random.Generator:
    """Fresh reproducible NumPy RNG for each test function."""
    return np.random.default_rng(42)


@pytest.fixture
def business_dates_1y() -> pd.DatetimeIndex:
    """252 business days starting 2022-01-03."""
    return pd.date_range("2022-01-03", periods=252, freq="B")


@pytest.fixture
def business_dates_3y() -> pd.DatetimeIndex:
    """756 business days starting 2020-01-02."""
    return pd.date_range("2020-01-02", periods=756, freq="B")


# ---------------------------------------------------------------------------
# Pytest configuration hooks
# ---------------------------------------------------------------------------


def pytest_configure(config):
    """Register custom markers to avoid PytestUnknownMarkWarning."""
    config.addinivalue_line(
        "markers", "slow: marks tests as slow (deselect with '-m \"not slow\"')"
    )
    config.addinivalue_line(
        "markers", "integration: marks tests as integration tests"
    )
    config.addinivalue_line(
        "markers", "parametric: marks tests as parametrised"
    )


def pytest_collection_modifyitems(config, items):
    """
    Automatically mark tests that include 'integration' or 'pipeline' in their
    node ID so they can be excluded from fast unit-test runs.
    """
    for item in items:
        if "pipeline" in item.nodeid.lower() or "integration" in item.nodeid.lower():
            item.add_marker(pytest.mark.integration)
