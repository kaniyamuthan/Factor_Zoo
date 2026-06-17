"""Statistical validation and hypothesis testing modules."""
from .statistics import (
    FactorValidator,
    compute_factor_metrics,
    compute_rolling_metrics,
    newey_west_tstat,
    bootstrap_confidence_interval,
    deflated_sharpe_ratio,
    probabilistic_sharpe_ratio,
    compute_ic_statistics,
    multiple_testing_correction,
)

__all__ = [
    "FactorValidator",
    "compute_factor_metrics",
    "compute_rolling_metrics",
    "newey_west_tstat",
    "bootstrap_confidence_interval",
    "deflated_sharpe_ratio",
    "probabilistic_sharpe_ratio",
    "compute_ic_statistics",
    "multiple_testing_correction",
]
