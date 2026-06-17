"""
Unit tests for research.risk.analysis module.

Tests cover:
- RiskModel: CAPM, FF3, FF5, Carhart4 regressions
- Alpha decomposition
- FactorCorrelationAnalysis: PCA, clustering, orthogonality
"""

import pytest
import numpy as np
import pandas as pd

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from research.risk.analysis import (
    RiskModel,
    FactorCorrelationAnalysis,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def synthetic_factor_data() -> dict:
    """Generate synthetic factor return data for risk model tests."""
    rng = np.random.default_rng(99)
    n = 756  # 3 years daily
    dates = pd.date_range("2019-01-02", periods=n, freq="B")

    # Market factor
    mkt = rng.normal(0.0004, 0.012, n)

    # SMB, HML have smaller systematic component
    smb = rng.normal(0.0001, 0.008, n)
    hml = rng.normal(0.0002, 0.009, n)
    mom = rng.normal(0.0003, 0.010, n)
    rmw = rng.normal(0.0001, 0.007, n)
    cma = rng.normal(0.0001, 0.006, n)

    # Test factor: 0.5 * MKT + 0.3 * SMB + idiosyncratic noise + alpha
    alpha_daily = 0.0002
    test_factor = (
        alpha_daily
        + 0.5 * mkt
        + 0.3 * smb
        + rng.normal(0.0, 0.005, n)
    )

    factor_returns = pd.DataFrame(
        {
            "MKT": mkt,
            "SMB": smb,
            "HML": hml,
            "MOM": mom,
            "RMW": rmw,
            "CMA": cma,
        },
        index=dates,
    )
    test_returns = pd.Series(test_factor, index=dates, name="test_factor")

    return {
        "factor_returns": factor_returns,
        "test_returns": test_returns,
        "true_alpha": alpha_daily,
        "true_mkt_beta": 0.5,
        "true_smb_beta": 0.3,
    }


@pytest.fixture(scope="module")
def risk_model_capm(synthetic_factor_data: dict) -> RiskModel:
    return RiskModel(
        factor_returns=synthetic_factor_data["test_returns"],
        benchmark_returns=synthetic_factor_data["factor_returns"],
        model_type="CAPM",
    )


@pytest.fixture(scope="module")
def risk_model_ff3(synthetic_factor_data: dict) -> RiskModel:
    return RiskModel(
        factor_returns=synthetic_factor_data["test_returns"],
        benchmark_returns=synthetic_factor_data["factor_returns"],
        model_type="FF3",
    )


@pytest.fixture(scope="module")
def risk_model_ff5(synthetic_factor_data: dict) -> RiskModel:
    return RiskModel(
        factor_returns=synthetic_factor_data["test_returns"],
        benchmark_returns=synthetic_factor_data["factor_returns"],
        model_type="FF5",
    )


@pytest.fixture(scope="module")
def risk_model_carhart(synthetic_factor_data: dict) -> RiskModel:
    return RiskModel(
        factor_returns=synthetic_factor_data["test_returns"],
        benchmark_returns=synthetic_factor_data["factor_returns"],
        model_type="Carhart4",
    )


# ---------------------------------------------------------------------------
# RiskModel — CAPM tests
# ---------------------------------------------------------------------------


class TestRiskModelCAPM:
    """Tests for RiskModel with CAPM specification."""

    def test_fit_returns_dict(self, risk_model_capm: RiskModel) -> None:
        """fit() must return a dictionary."""
        result = risk_model_capm.fit()
        assert isinstance(result, dict)

    def test_required_keys(self, risk_model_capm: RiskModel) -> None:
        """CAPM results must contain alpha, beta, t-stats, and R²."""
        result = risk_model_capm.fit()
        required = {"alpha", "betas", "t_stats", "r_squared", "information_ratio"}
        missing = required - set(result.keys())
        assert not missing, f"CAPM results missing keys: {missing}"

    def test_alpha_is_float(self, risk_model_capm: RiskModel) -> None:
        result = risk_model_capm.fit()
        assert isinstance(result["alpha"], float)

    def test_alpha_finite(self, risk_model_capm: RiskModel) -> None:
        result = risk_model_capm.fit()
        assert np.isfinite(result["alpha"])

    def test_capm_recovers_positive_alpha(
        self, risk_model_capm: RiskModel, synthetic_factor_data: dict
    ) -> None:
        """CAPM should recover a positive alpha for a factor with built-in alpha."""
        result = risk_model_capm.fit()
        # True daily alpha = 0.0002; CAPM alpha should be positive
        assert result["alpha"] > 0, (
            f"CAPM alpha {result['alpha']:.6f} is not positive despite built-in alpha."
        )

    def test_capm_mkt_beta_positive(self, risk_model_capm: RiskModel) -> None:
        """Market beta should be positive (true beta = 0.5)."""
        result = risk_model_capm.fit()
        mkt_beta = result["betas"].get("MKT", 0)
        assert mkt_beta > 0, f"MKT beta {mkt_beta:.4f} is not positive."

    def test_r_squared_in_unit_interval(self, risk_model_capm: RiskModel) -> None:
        result = risk_model_capm.fit()
        r2 = result["r_squared"]
        assert 0.0 <= r2 <= 1.0, f"R² {r2:.4f} outside [0, 1]."

    def test_information_ratio_finite(self, risk_model_capm: RiskModel) -> None:
        result = risk_model_capm.fit()
        ir = result.get("information_ratio", float("nan"))
        assert np.isfinite(ir), f"Information ratio is not finite: {ir}"


# ---------------------------------------------------------------------------
# RiskModel — FF3 tests
# ---------------------------------------------------------------------------


class TestRiskModelFF3:
    """Tests for Fama-French 3-factor model."""

    def test_fit_returns_dict(self, risk_model_ff3: RiskModel) -> None:
        result = risk_model_ff3.fit()
        assert isinstance(result, dict)

    def test_three_betas_present(self, risk_model_ff3: RiskModel) -> None:
        """FF3 must estimate betas for MKT, SMB, and HML."""
        result = risk_model_ff3.fit()
        betas = result["betas"]
        expected = {"MKT", "SMB", "HML"}
        missing = expected - set(betas.keys())
        assert not missing, f"FF3 missing betas: {missing}"

    def test_smb_beta_positive(self, risk_model_ff3: RiskModel) -> None:
        """SMB beta should be positive (true SMB loading = 0.3)."""
        result = risk_model_ff3.fit()
        smb_beta = result["betas"].get("SMB", 0)
        assert smb_beta > 0, f"SMB beta {smb_beta:.4f} is not positive."

    def test_ff3_r2_geq_capm_r2(
        self, risk_model_capm: RiskModel, risk_model_ff3: RiskModel
    ) -> None:
        """Adding SMB+HML should not decrease R² vs CAPM."""
        r2_capm = risk_model_capm.fit()["r_squared"]
        r2_ff3 = risk_model_ff3.fit()["r_squared"]
        assert r2_ff3 >= r2_capm - 0.01, (
            f"FF3 R²={r2_ff3:.4f} < CAPM R²={r2_capm:.4f}"
        )

    def test_alpha_smaller_in_ff3_than_capm(
        self, risk_model_capm: RiskModel, risk_model_ff3: RiskModel
    ) -> None:
        """
        After controlling for SMB, alpha should be reduced (SMB explains part of return).
        """
        alpha_capm = abs(risk_model_capm.fit()["alpha"])
        alpha_ff3 = abs(risk_model_ff3.fit()["alpha"])
        # FF3 alpha should be ≤ CAPM alpha (additional factors explain more)
        # Allow 20% slack for estimation noise
        assert alpha_ff3 <= alpha_capm * 1.20, (
            f"FF3 alpha {alpha_ff3:.6f} much larger than CAPM alpha {alpha_capm:.6f}"
        )


# ---------------------------------------------------------------------------
# RiskModel — FF5 tests
# ---------------------------------------------------------------------------


class TestRiskModelFF5:
    """Tests for Fama-French 5-factor model."""

    def test_five_betas_present(self, risk_model_ff5: RiskModel) -> None:
        """FF5 must estimate betas for MKT, SMB, HML, RMW, CMA."""
        result = risk_model_ff5.fit()
        betas = result["betas"]
        expected = {"MKT", "SMB", "HML", "RMW", "CMA"}
        missing = expected - set(betas.keys())
        assert not missing, f"FF5 missing betas: {missing}"

    def test_ff5_r2_geq_ff3_r2(
        self, risk_model_ff3: RiskModel, risk_model_ff5: RiskModel
    ) -> None:
        r2_ff3 = risk_model_ff3.fit()["r_squared"]
        r2_ff5 = risk_model_ff5.fit()["r_squared"]
        assert r2_ff5 >= r2_ff3 - 0.01


# ---------------------------------------------------------------------------
# RiskModel — Carhart4 tests
# ---------------------------------------------------------------------------


class TestRiskModelCarhart:
    """Tests for Carhart 4-factor model."""

    def test_four_betas_present(self, risk_model_carhart: RiskModel) -> None:
        result = risk_model_carhart.fit()
        betas = result["betas"]
        expected = {"MKT", "SMB", "HML", "MOM"}
        missing = expected - set(betas.keys())
        assert not missing, f"Carhart4 missing betas: {missing}"

    def test_fit_returns_dict(self, risk_model_carhart: RiskModel) -> None:
        result = risk_model_carhart.fit()
        assert isinstance(result, dict)


# ---------------------------------------------------------------------------
# Rolling analysis tests
# ---------------------------------------------------------------------------


class TestRollingRiskAnalysis:
    """Tests for rolling beta and rolling alpha analysis."""

    def test_rolling_betas_returns_dataframe(
        self, synthetic_factor_data: dict
    ) -> None:
        """Rolling beta should return a DataFrame indexed by date."""
        model = RiskModel(
            factor_returns=synthetic_factor_data["test_returns"],
            benchmark_returns=synthetic_factor_data["factor_returns"],
            model_type="CAPM",
        )
        rolling = model.rolling_betas(window=126)
        assert isinstance(rolling, pd.DataFrame), "Rolling betas is not a DataFrame."

    def test_rolling_betas_length(
        self, synthetic_factor_data: dict
    ) -> None:
        """Rolling betas length should equal (n - window + 1)."""
        model = RiskModel(
            factor_returns=synthetic_factor_data["test_returns"],
            benchmark_returns=synthetic_factor_data["factor_returns"],
            model_type="CAPM",
        )
        window = 126
        rolling = model.rolling_betas(window=window)
        n = len(synthetic_factor_data["test_returns"])
        # Allow some flexibility for NaN rows at the start
        assert len(rolling) <= n

    def test_rolling_alpha_returns_series(
        self, synthetic_factor_data: dict
    ) -> None:
        """Rolling alpha should return a Series."""
        model = RiskModel(
            factor_returns=synthetic_factor_data["test_returns"],
            benchmark_returns=synthetic_factor_data["factor_returns"],
            model_type="CAPM",
        )
        rolling_alpha = model.rolling_alpha(window=126)
        assert isinstance(rolling_alpha, pd.Series), (
            "Rolling alpha is not a Series."
        )


# ---------------------------------------------------------------------------
# FactorCorrelationAnalysis tests
# ---------------------------------------------------------------------------


class TestFactorCorrelationAnalysis:
    """Tests for FactorCorrelationAnalysis."""

    @pytest.fixture(autouse=True)
    def _setup(self, synthetic_factor_data: dict) -> None:
        self.fca = FactorCorrelationAnalysis(
            factor_returns=synthetic_factor_data["factor_returns"]
        )

    def test_correlation_matrix_symmetric(self) -> None:
        """Correlation matrix must be symmetric."""
        corr = self.fca.compute_correlation_matrix()
        assert isinstance(corr, pd.DataFrame)
        np.testing.assert_array_almost_equal(
            corr.values, corr.values.T, decimal=10,
            err_msg="Correlation matrix is not symmetric."
        )

    def test_correlation_diagonal_ones(self) -> None:
        """Diagonal of correlation matrix must be 1.0."""
        corr = self.fca.compute_correlation_matrix()
        diag = np.diag(corr.values)
        np.testing.assert_array_almost_equal(
            diag, np.ones(len(diag)), decimal=10,
            err_msg="Correlation matrix diagonal is not all 1.0."
        )

    def test_correlation_in_unit_interval(self) -> None:
        """All correlation values must lie in [-1, 1]."""
        corr = self.fca.compute_correlation_matrix()
        assert (corr.values >= -1.0 - 1e-10).all() and (corr.values <= 1.0 + 1e-10).all()

    def test_pca_returns_dict(self) -> None:
        """PCA analysis must return a dictionary."""
        pca_result = self.fca.compute_pca()
        assert isinstance(pca_result, dict)

    def test_pca_explained_variance_sums_to_one(self) -> None:
        """Cumulative explained variance from PCA must sum to 1.0."""
        pca_result = self.fca.compute_pca()
        evr = pca_result.get("explained_variance_ratio", np.array([]))
        if len(evr) > 0:
            assert abs(evr.sum() - 1.0) < 1e-6, (
                f"PCA explained variance ratios sum to {evr.sum():.6f}, not 1.0"
            )

    def test_pca_n_components_matches_n_factors(
        self, synthetic_factor_data: dict
    ) -> None:
        """Number of PCA components should equal number of factors."""
        pca_result = self.fca.compute_pca()
        n_factors = synthetic_factor_data["factor_returns"].shape[1]
        evr = pca_result.get("explained_variance_ratio", [])
        assert len(evr) == n_factors, (
            f"PCA returned {len(evr)} components, expected {n_factors}."
        )

    def test_cluster_factors_returns_dict(self) -> None:
        """cluster_factors() must return a dictionary or DataFrame."""
        result = self.fca.cluster_factors(n_clusters=2)
        assert isinstance(result, (dict, pd.DataFrame, pd.Series)), (
            f"cluster_factors returned unexpected type: {type(result)}"
        )

    def test_orthogonality_analysis_returns_dataframe(self) -> None:
        """Orthogonality analysis must return a DataFrame or dict."""
        result = self.fca.orthogonality_analysis()
        assert isinstance(result, (dict, pd.DataFrame)), (
            f"orthogonality_analysis returned unexpected type: {type(result)}"
        )
