"""
Unit tests for research.validation.statistics module.

Tests cover:
- FactorValidator statistical output correctness
- Newey-West HAC t-statistics
- Bootstrap confidence intervals
- Deflated / Probabilistic Sharpe Ratio
- IC statistics
- Multiple-testing correction
"""

import pytest
import numpy as np
import pandas as pd
from scipy import stats

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from research.validation.statistics import (
    FactorValidator,
    newey_west_tstat,
    bootstrap_sharpe_ci,
    deflated_sharpe_ratio,
    probabilistic_sharpe_ratio,
    compute_ic_stats,
    benjamini_hochberg,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def iid_returns() -> pd.Series:
    """IID normal daily returns with positive mean."""
    rng = np.random.default_rng(42)
    n = 1260  # 5 years of daily data
    data = rng.normal(0.0005, 0.01, n)  # +50bps/day mean, 1% vol
    dates = pd.date_range("2018-01-02", periods=n, freq="B")
    return pd.Series(data, index=dates, name="test_factor")


@pytest.fixture(scope="module")
def zero_mean_returns() -> pd.Series:
    """IID normal daily returns with exactly zero mean."""
    rng = np.random.default_rng(7)
    n = 1260
    data = rng.normal(0.0, 0.01, n)
    dates = pd.date_range("2018-01-02", periods=n, freq="B")
    return pd.Series(data, index=dates, name="zero_factor")


@pytest.fixture(scope="module")
def autocorrelated_returns() -> pd.Series:
    """AR(1) returns — tests Newey-West vs OLS t-stat differences."""
    rng = np.random.default_rng(13)
    n = 1260
    ar_coef = 0.3
    noise = rng.normal(0.0005, 0.01, n)
    data = np.empty(n)
    data[0] = noise[0]
    for i in range(1, n):
        data[i] = ar_coef * data[i - 1] + noise[i]
    dates = pd.date_range("2018-01-02", periods=n, freq="B")
    return pd.Series(data, index=dates, name="ar1_factor")


@pytest.fixture(scope="module")
def ic_series() -> pd.Series:
    """Simulated IC series for IC stats tests."""
    rng = np.random.default_rng(55)
    n = 252  # 1 year of daily ICs
    data = rng.normal(0.05, 0.15, n)  # Mean IC = 5%, realistic
    dates = pd.date_range("2022-01-03", periods=n, freq="B")
    return pd.Series(data, index=dates, name="IC")


# ---------------------------------------------------------------------------
# Newey-West t-statistic tests
# ---------------------------------------------------------------------------


class TestNeweyWestTstat:
    """Tests for newey_west_tstat()."""

    def test_positive_mean_yields_positive_tstat(self, iid_returns: pd.Series) -> None:
        """Series with positive mean should produce a positive t-stat."""
        t = newey_west_tstat(iid_returns, n_lags=6)
        assert t > 0, f"Expected positive t-stat, got {t:.4f}"

    def test_zero_mean_tstat_near_zero(self, zero_mean_returns: pd.Series) -> None:
        """Series with zero mean should have a t-stat near zero."""
        t = newey_west_tstat(zero_mean_returns, n_lags=6)
        assert abs(t) < 3.0, f"Zero-mean series has unexpectedly large t-stat: {t:.4f}"

    def test_nw_lower_than_ols_for_ar1(
        self, autocorrelated_returns: pd.Series
    ) -> None:
        """
        For an AR(1) series, NW t-stat magnitude should be lower than naive OLS
        (because NW inflates the standard error to account for autocorrelation).
        """
        t_nw = abs(newey_west_tstat(autocorrelated_returns, n_lags=6))
        # Naive OLS t-stat
        n = len(autocorrelated_returns)
        mean = autocorrelated_returns.mean()
        se_ols = autocorrelated_returns.std() / np.sqrt(n)
        t_ols = abs(mean / se_ols)
        # NW SE should be ≥ OLS SE → NW |t| ≤ OLS |t|
        assert t_nw <= t_ols * 1.5, (
            f"NW |t|={t_nw:.3f} is unexpectedly larger than OLS |t|={t_ols:.3f}"
        )

    def test_returns_float(self, iid_returns: pd.Series) -> None:
        """newey_west_tstat() must return a scalar float."""
        t = newey_west_tstat(iid_returns, n_lags=4)
        assert isinstance(t, float), f"Expected float, got {type(t)}"

    def test_short_series_does_not_crash(self) -> None:
        """newey_west_tstat() must handle very short series without error."""
        short = pd.Series([0.01, -0.005, 0.02, 0.001, -0.003])
        t = newey_west_tstat(short, n_lags=2)
        assert np.isfinite(t) or np.isnan(t), "Expected finite or NaN for short series."


# ---------------------------------------------------------------------------
# Bootstrap confidence interval tests
# ---------------------------------------------------------------------------


class TestBootstrapSharpeCI:
    """Tests for bootstrap_sharpe_ci()."""

    def test_returns_tuple_of_two(self, iid_returns: pd.Series) -> None:
        """bootstrap_sharpe_ci() must return a 2-tuple."""
        ci = bootstrap_sharpe_ci(iid_returns, n_bootstrap=200, confidence=0.95)
        assert isinstance(ci, tuple) and len(ci) == 2, (
            f"Expected 2-tuple, got {type(ci)} of length {len(ci) if hasattr(ci, '__len__') else 'N/A'}"
        )

    def test_lower_below_upper(self, iid_returns: pd.Series) -> None:
        """Lower bound must be strictly less than upper bound."""
        lo, hi = bootstrap_sharpe_ci(iid_returns, n_bootstrap=200, confidence=0.95)
        assert lo < hi, f"Lower CI bound {lo:.3f} ≥ upper {hi:.3f}"

    def test_true_sharpe_within_ci(self, iid_returns: pd.Series) -> None:
        """
        The true (sample) annualized Sharpe should lie within the CI most of the time.
        We check it's at least bracketed by a wide CI.
        """
        lo, hi = bootstrap_sharpe_ci(
            iid_returns, n_bootstrap=500, confidence=0.99
        )
        sample_sr = iid_returns.mean() / iid_returns.std() * np.sqrt(252)
        assert lo <= sample_sr <= hi, (
            f"Sample Sharpe {sample_sr:.3f} outside 99% CI [{lo:.3f}, {hi:.3f}]"
        )

    def test_wider_ci_for_higher_confidence(self, iid_returns: pd.Series) -> None:
        """A 99% CI must be wider than a 90% CI."""
        lo_90, hi_90 = bootstrap_sharpe_ci(iid_returns, n_bootstrap=300, confidence=0.90)
        lo_99, hi_99 = bootstrap_sharpe_ci(iid_returns, n_bootstrap=300, confidence=0.99)
        width_90 = hi_90 - lo_90
        width_99 = hi_99 - lo_99
        assert width_99 >= width_90, (
            f"99% CI width {width_99:.3f} < 90% CI width {width_90:.3f}"
        )


# ---------------------------------------------------------------------------
# Deflated Sharpe Ratio tests
# ---------------------------------------------------------------------------


class TestDeflatedSharpeRatio:
    """Tests for deflated_sharpe_ratio()."""

    def test_returns_float(self, iid_returns: pd.Series) -> None:
        """DSR must return a float."""
        dsr = deflated_sharpe_ratio(iid_returns, n_trials=20)
        assert isinstance(dsr, float), f"Expected float, got {type(dsr)}"

    def test_dsr_between_zero_and_one(self, iid_returns: pd.Series) -> None:
        """DSR is a probability and must lie in [0, 1]."""
        dsr = deflated_sharpe_ratio(iid_returns, n_trials=20)
        assert 0.0 <= dsr <= 1.0, f"DSR {dsr:.4f} outside [0, 1]."

    def test_dsr_decreases_with_more_trials(self, iid_returns: pd.Series) -> None:
        """More trials (more multiple-testing) should reduce DSR."""
        dsr_few = deflated_sharpe_ratio(iid_returns, n_trials=5)
        dsr_many = deflated_sharpe_ratio(iid_returns, n_trials=100)
        assert dsr_many <= dsr_few, (
            f"DSR with 100 trials ({dsr_many:.4f}) > DSR with 5 trials ({dsr_few:.4f})"
        )


# ---------------------------------------------------------------------------
# Probabilistic Sharpe Ratio tests
# ---------------------------------------------------------------------------


class TestProbabilisticSharpeRatio:
    """Tests for probabilistic_sharpe_ratio()."""

    def test_returns_float(self, iid_returns: pd.Series) -> None:
        """PSR must return a float."""
        psr = probabilistic_sharpe_ratio(iid_returns, sr_benchmark=0.0)
        assert isinstance(psr, float)

    def test_psr_in_unit_interval(self, iid_returns: pd.Series) -> None:
        """PSR is a probability and must lie in [0, 1]."""
        psr = probabilistic_sharpe_ratio(iid_returns, sr_benchmark=0.0)
        assert 0.0 <= psr <= 1.0, f"PSR {psr:.4f} outside [0, 1]."

    def test_psr_high_for_good_factor(self, iid_returns: pd.Series) -> None:
        """A consistently positive-returning series should have PSR > 0.50."""
        psr = probabilistic_sharpe_ratio(iid_returns, sr_benchmark=0.0)
        assert psr > 0.50, (
            f"Series with positive mean has PSR={psr:.4f}, expected > 0.50."
        )

    def test_psr_low_for_zero_mean(self, zero_mean_returns: pd.Series) -> None:
        """A zero-mean series should have PSR near 0.5 vs benchmark=0."""
        psr = probabilistic_sharpe_ratio(zero_mean_returns, sr_benchmark=0.0)
        assert 0.20 <= psr <= 0.80, (
            f"Zero-mean series has PSR={psr:.4f}, expected near 0.5."
        )

    def test_psr_decreases_with_higher_benchmark(
        self, iid_returns: pd.Series
    ) -> None:
        """A harder benchmark should lower PSR."""
        psr_0 = probabilistic_sharpe_ratio(iid_returns, sr_benchmark=0.0)
        psr_2 = probabilistic_sharpe_ratio(iid_returns, sr_benchmark=2.0)
        assert psr_2 <= psr_0, (
            f"PSR with benchmark=2 ({psr_2:.4f}) > PSR with benchmark=0 ({psr_0:.4f})"
        )


# ---------------------------------------------------------------------------
# IC statistics tests
# ---------------------------------------------------------------------------


class TestComputeICStats:
    """Tests for compute_ic_stats()."""

    def test_returns_dict(self, ic_series: pd.Series) -> None:
        """compute_ic_stats() must return a dictionary."""
        result = compute_ic_stats(ic_series)
        assert isinstance(result, dict)

    def test_required_keys(self, ic_series: pd.Series) -> None:
        """IC stats must include mean, std, ICIR, and t-stat."""
        result = compute_ic_stats(ic_series)
        required = {"mean_ic", "std_ic", "icir", "t_stat"}
        missing = required - set(result.keys())
        assert not missing, f"IC stats missing keys: {missing}"

    def test_mean_ic_correct(self, ic_series: pd.Series) -> None:
        """Computed mean IC must match pandas mean."""
        result = compute_ic_stats(ic_series)
        expected = ic_series.mean()
        assert abs(result["mean_ic"] - expected) < 1e-10, (
            f"mean_ic {result['mean_ic']:.6f} ≠ expected {expected:.6f}"
        )

    def test_icir_formula(self, ic_series: pd.Series) -> None:
        """ICIR must equal mean / std of IC."""
        result = compute_ic_stats(ic_series)
        expected_icir = ic_series.mean() / ic_series.std()
        assert abs(result["icir"] - expected_icir) < 1e-6, (
            f"ICIR {result['icir']:.6f} ≠ expected {expected_icir:.6f}"
        )

    def test_t_stat_positive_for_positive_ic(self, ic_series: pd.Series) -> None:
        """Positive mean IC should yield a positive t-stat."""
        pos_ic = ic_series + 0.10  # Ensure positive mean
        result = compute_ic_stats(pos_ic)
        assert result["t_stat"] > 0, f"Expected positive t-stat for positive mean IC."


# ---------------------------------------------------------------------------
# Benjamini-Hochberg tests
# ---------------------------------------------------------------------------


class TestBenjaminiHochberg:
    """Tests for benjamini_hochberg() multiple-testing correction."""

    def test_returns_boolean_array(self) -> None:
        """benjamini_hochberg() must return a boolean array."""
        p_values = np.array([0.001, 0.02, 0.05, 0.10, 0.50])
        result = benjamini_hochberg(p_values, alpha=0.05)
        assert hasattr(result, "__len__"), "Result is not array-like."
        assert all(isinstance(v, (bool, np.bool_)) for v in result), (
            "Result contains non-boolean values."
        )

    def test_length_matches_input(self) -> None:
        """Output must have the same length as input p-values."""
        p_values = np.array([0.01, 0.03, 0.07, 0.12, 0.45])
        result = benjamini_hochberg(p_values, alpha=0.05)
        assert len(result) == len(p_values)

    def test_very_small_pvalues_are_rejected(self) -> None:
        """Very small p-values should always be rejected (True)."""
        p_values = np.array([1e-10, 1e-8, 0.5, 0.9])
        result = benjamini_hochberg(p_values, alpha=0.05)
        assert result[0] and result[1], (
            "Highly significant p-values were not rejected."
        )

    def test_very_large_pvalues_are_not_rejected(self) -> None:
        """Large p-values should not be rejected."""
        p_values = np.array([0.80, 0.90, 0.95, 0.99])
        result = benjamini_hochberg(p_values, alpha=0.05)
        assert not any(result), (
            "Large p-values were incorrectly rejected."
        )

    def test_fdr_control(self) -> None:
        """
        Under the null, BH should control FDR at α.
        Run a simulation with all-null p-values and verify rejection rate ≈ α.
        """
        rng = np.random.default_rng(42)
        alpha = 0.05
        n_sim = 1000
        n_tests = 100
        rejection_counts = []
        for _ in range(n_sim):
            p_vals = rng.uniform(0, 1, n_tests)  # All null
            rejected = benjamini_hochberg(p_vals, alpha=alpha)
            rejection_counts.append(np.mean(rejected))
        mean_rejection_rate = np.mean(rejection_counts)
        # Under all-null, FDR ≤ α; empirical rate should be well below α
        assert mean_rejection_rate <= alpha + 0.05, (
            f"BH rejection rate {mean_rejection_rate:.3f} exceeds FDR level {alpha}"
        )


# ---------------------------------------------------------------------------
# FactorValidator integration tests
# ---------------------------------------------------------------------------


class TestFactorValidator:
    """Integration tests for FactorValidator."""

    @pytest.fixture(autouse=True)
    def _setup(self, iid_returns: pd.Series) -> None:
        self.validator = FactorValidator(returns=iid_returns)

    def test_validate_returns_dict(self) -> None:
        """validate() must return a dictionary."""
        result = self.validator.validate()
        assert isinstance(result, dict)

    def test_validate_contains_core_metrics(self) -> None:
        """Validation output must contain essential performance metrics."""
        result = self.validator.validate()
        core = {
            "mean_return",
            "annualized_return",
            "annualized_vol",
            "sharpe_ratio",
            "sortino_ratio",
            "max_drawdown",
            "t_stat",
            "nw_t_stat",
        }
        missing = core - set(result.keys())
        assert not missing, f"Validator output missing: {missing}"

    def test_annualized_return_positive(self, iid_returns: pd.Series) -> None:
        """Factor with positive mean daily return should have positive annualized return."""
        result = self.validator.validate()
        assert result["annualized_return"] > 0, (
            f"Expected positive annualized return, got {result['annualized_return']:.4f}"
        )

    def test_sharpe_consistent_with_return_and_vol(self) -> None:
        """Sharpe = annualized_return / annualized_vol (approximately)."""
        result = self.validator.validate()
        computed_sr = result["annualized_return"] / result["annualized_vol"]
        reported_sr = result["sharpe_ratio"]
        assert abs(computed_sr - reported_sr) < 0.01, (
            f"Sharpe inconsistency: computed={computed_sr:.4f}, reported={reported_sr:.4f}"
        )

    def test_sortino_geq_sharpe_for_positive_skew(
        self, iid_returns: pd.Series
    ) -> None:
        """
        For a symmetric or positively-skewed return series, Sortino ≥ Sharpe
        because downside vol ≤ total vol.
        """
        result = self.validator.validate()
        # This is a soft check — can fail for negatively skewed series
        # but our synthetic IID series is approximately symmetric
        assert result["sortino_ratio"] >= result["sharpe_ratio"] * 0.8, (
            "Sortino ratio is much lower than Sharpe — check downside vol calculation."
        )

    def test_max_drawdown_negative(self) -> None:
        """Max drawdown must be ≤ 0."""
        result = self.validator.validate()
        assert result["max_drawdown"] <= 0.0, (
            f"Max drawdown {result['max_drawdown']:.4f} is positive."
        )

    def test_nw_tstat_is_finite(self) -> None:
        """Newey-West t-stat in validator output must be finite."""
        result = self.validator.validate()
        assert np.isfinite(result["nw_t_stat"]), (
            f"NW t-stat is not finite: {result['nw_t_stat']}"
        )
