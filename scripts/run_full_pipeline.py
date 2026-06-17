"""
scripts/run_full_pipeline.py — Full Research Pipeline Orchestrator

Runs the complete Factor Zoo analysis end-to-end:

    Stage 1: Data acquisition and cleaning
    Stage 2: Factor signal computation
    Stage 3: Portfolio construction
    Stage 4: Statistical validation
    Stage 5: Risk analysis and alpha decomposition
    Stage 6: Visualization and report generation

Usage:
    python scripts/run_full_pipeline.py --config config/config.yaml
    python scripts/run_full_pipeline.py --synthetic --output reports/
    python scripts/run_full_pipeline.py --factors MKT SMB HML MOM --synthetic
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from research.data import DataPipeline
from research.factors import build_all_factors, FACTOR_REGISTRY
from research.portfolio import (
    MultiFactorPortfolio,
    TransactionCostModel,
    backtest_portfolio,
)
from research.risk import RiskModel, FactorCorrelationAnalysis
from research.utils import (
    ensure_dir,
    load_config,
    setup_logger,
    save_dataframe,
)
from research.validation import FactorValidator, compute_factor_metrics
from research.visualization import (
    plot_cumulative_returns,
    plot_drawdowns,
    plot_rolling_sharpe,
    plot_correlation_heatmap,
    plot_pca_analysis,
    plot_factor_tearsheet,
    plot_factor_comparison,
)

logger = setup_logger(__name__, level="INFO")


# ── Pipeline Class ────────────────────────────────────────────────────────────

class FactorZooPipeline:
    """
    End-to-end factor research pipeline.

    Orchestrates data acquisition, factor computation, validation,
    risk analysis, and report generation.

    Parameters
    ----------
    config_path : str
        Path to configuration YAML file.
    output_dir : str
        Directory for all outputs (figures, reports, data).
    use_synthetic : bool
        Use synthetic data (no data provider required).
    factors_to_run : List[str], optional
        Subset of factors to compute. None = all.
    """

    def __init__(
        self,
        config_path: str = "config/config.yaml",
        output_dir: str = "reports",
        use_synthetic: bool = True,
        factors_to_run: Optional[List[str]] = None,
    ) -> None:
        self.config = load_config(config_path)
        self.output_dir = Path(output_dir)
        self.use_synthetic = use_synthetic
        self.factors_to_run = factors_to_run or list(FACTOR_REGISTRY.keys())

        # Create output subdirectories
        self.figures_dir = ensure_dir(self.output_dir / "figures")
        self.data_dir = ensure_dir(self.output_dir / "data")
        self.tearsheets_dir = ensure_dir(self.output_dir / "tearsheets")

        # Results containers
        self.data: Optional[Dict] = None
        self.factors = {}
        self.factor_returns: Dict[str, pd.Series] = {}
        self.factor_quantile_returns: Dict[str, pd.DataFrame] = {}
        self.factor_ic: Dict[str, pd.Series] = {}
        self.validation_results: Optional[pd.DataFrame] = None
        self.risk_results: Optional[pd.DataFrame] = None
        self.metrics_df: Optional[pd.DataFrame] = None

        logger.info(f"FactorZooPipeline initialized")
        logger.info(f"Output directory: {self.output_dir}")
        logger.info(f"Factors: {self.factors_to_run}")

    def run(self) -> "FactorZooPipeline":
        """
        Execute the complete research pipeline.

        Returns
        -------
        FactorZooPipeline
            Self (for method chaining).
        """
        start_time = time.time()
        logger.info("=" * 70)
        logger.info("  FACTOR ZOO REPLICATION AND ALPHA VALIDATION FRAMEWORK")
        logger.info("=" * 70)

        self._stage1_data()
        self._stage2_factors()
        self._stage3_portfolio()
        self._stage4_validation()
        self._stage5_risk()
        self._stage6_visualization()
        self._generate_summary_report()

        elapsed = time.time() - start_time
        logger.info(f"Pipeline complete in {elapsed:.1f}s")
        return self

    def _stage1_data(self) -> None:
        """Stage 1: Data Acquisition and Processing."""
        logger.info("")
        logger.info("STAGE 1: Data Acquisition")
        logger.info("-" * 40)

        pipeline = DataPipeline(
            config=self.config,
            use_synthetic=self.use_synthetic,
        )
        pipeline.run()

        self.data = pipeline.get_factor_data()
        returns = self.data["returns"]

        logger.info(f"  Universe: {len(returns.columns)} stocks")
        logger.info(f"  Date range: {returns.index[0].date()} → {returns.index[-1].date()}")
        logger.info(f"  Trading days: {len(returns)}")

        # Cache processed data
        save_dataframe(returns, self.data_dir / "returns", format="parquet")
        if self.data.get("prices") is not None:
            save_dataframe(self.data["prices"], self.data_dir / "prices", format="parquet")

    def _stage2_factors(self) -> None:
        """Stage 2: Factor Signal Computation."""
        logger.info("")
        logger.info("STAGE 2: Factor Construction")
        logger.info("-" * 40)

        all_factors = build_all_factors()

        for name in self.factors_to_run:
            if name not in all_factors:
                logger.warning(f"  Factor '{name}' not found. Skipping.")
                continue

            factor = all_factors[name]
            try:
                logger.info(f"  Computing: {factor.name}...")
                factor.compute(self.data)

                if factor.long_short_returns is not None:
                    self.factor_returns[factor.name] = factor.long_short_returns
                    logger.info(
                        f"    {factor.name}: {len(factor.long_short_returns)} days, "
                        f"mean={factor.long_short_returns.mean()*252:.2%} ann."
                    )

                if factor.quantile_returns is not None:
                    self.factor_quantile_returns[factor.name] = factor.quantile_returns

                # Compute IC
                try:
                    ic = factor.compute_ic(self.data)
                    self.factor_ic[factor.name] = ic
                    logger.info(f"    IC mean={ic.mean():.4f}, IC t-stat={ic.mean()/(ic.std()/len(ic)**0.5):.2f}")
                except Exception as e:
                    logger.debug(f"    IC computation skipped: {e}")

                self.factors[factor.name] = factor

            except Exception as e:
                logger.error(f"  Failed to compute {name}: {e}")
                import traceback
                logger.debug(traceback.format_exc())

        logger.info(f"  Factors computed: {list(self.factor_returns.keys())}")

        # Save factor returns
        if self.factor_returns:
            fr_df = pd.DataFrame(self.factor_returns)
            save_dataframe(fr_df, self.data_dir / "factor_returns", format="parquet")

    def _stage3_portfolio(self) -> None:
        """Stage 3: Multi-Factor Portfolio Construction."""
        logger.info("")
        logger.info("STAGE 3: Portfolio Construction")
        logger.info("-" * 40)

        if not self.factor_returns:
            logger.warning("No factor returns available for portfolio construction.")
            return

        tc_model = TransactionCostModel(
            commission_bps=self.config["portfolio"]["transaction_costs"]["commission_bps"],
            market_impact_bps=self.config["portfolio"]["transaction_costs"]["market_impact_bps"],
            slippage_bps=self.config["portfolio"]["transaction_costs"]["slippage_bps"],
        )

        # Equal-weight multi-factor combination
        mf_portfolio = MultiFactorPortfolio(
            construction_method="equal",
            transaction_cost_model=tc_model,
        )

        self.composite_returns = mf_portfolio.combine_factor_returns(self.factor_returns)

        # Net-of-cost returns
        turnovers = {
            name: fac.turnover
            for name, fac in self.factors.items()
            if hasattr(fac, "turnover") and fac.turnover is not None
        }
        self.composite_net = mf_portfolio.compute_portfolio_returns(
            self.factor_returns,
            net_of_costs=True,
            turnover_per_factor=turnovers if turnovers else None,
        )

        backtest = backtest_portfolio(self.composite_returns)
        logger.info(f"  Composite (Gross): Ann. Return={backtest['ann_return']:.2%}, "
                    f"Sharpe={backtest['sharpe_ratio']:.3f}")

    def _stage4_validation(self) -> None:
        """Stage 4: Statistical Validation."""
        logger.info("")
        logger.info("STAGE 4: Statistical Validation")
        logger.info("-" * 40)

        validator = FactorValidator(
            confidence_level=1 - self.config["validation"]["significance_level"],
            n_bootstrap=self.config["validation"]["bootstrap_samples"],
            n_trials=len(self.factor_returns),
        )

        benchmark = self.factor_returns.get("MKT")

        self.validation_results = validator.validate_all(
            factor_returns=self.factor_returns,
            benchmark_returns=benchmark,
            ic_series_dict=self.factor_ic,
        )

        logger.info("\n" + self.validation_results.to_string())

        # Save
        self.validation_results.to_csv(self.output_dir / "validation_summary.csv")

        # Build numeric metrics dataframe
        metrics_rows = []
        for name, returns in self.factor_returns.items():
            m = compute_factor_metrics(returns, benchmark)
            m["factor"] = name
            metrics_rows.append(m)
        self.metrics_df = pd.DataFrame(metrics_rows).set_index("factor")
        save_dataframe(self.metrics_df, self.data_dir / "metrics", format="csv")

    def _stage5_risk(self) -> None:
        """Stage 5: Risk Analysis and Alpha Decomposition."""
        logger.info("")
        logger.info("STAGE 5: Risk Analysis")
        logger.info("-" * 40)

        # Correlation analysis
        corr_analyst = FactorCorrelationAnalysis(method="pearson")
        self.corr_matrix = corr_analyst.compute_correlation_matrix(self.factor_returns)
        redundancy = corr_analyst.redundancy_report(self.corr_matrix, threshold=0.7)

        if len(redundancy) > 0:
            logger.info("\n  Redundant factor pairs:")
            logger.info(redundancy.to_string())
        else:
            logger.info("  No highly correlated factor pairs found (threshold=0.7).")

        # PCA
        self.pca_results = corr_analyst.pca_analysis(self.factor_returns)
        logger.info(f"\n  PCA: {self.pca_results['n_components_95']} PCs explain 95% of variance")
        for i, ev in enumerate(self.pca_results["explained_variance"].values[:4]):
            logger.info(f"    PC{i+1}: {ev:.1%}")

        # Alpha decomposition
        if len(self.factor_returns) > 1:
            risk_model = RiskModel(model_type="ff3", rolling_window=252)
            try:
                self.risk_results = risk_model.decompose_all(self.factor_returns)
                if not self.risk_results.empty:
                    logger.info("\n  Alpha Decomposition (FF3):")
                    logger.info(self.risk_results.to_string())
                    self.risk_results.to_csv(self.output_dir / "alpha_decomposition.csv")
            except Exception as e:
                logger.warning(f"  Alpha decomposition failed: {e}")

    def _stage6_visualization(self) -> None:
        """Stage 6: Generate All Research Visualizations."""
        logger.info("")
        logger.info("STAGE 6: Visualization")
        logger.info("-" * 40)

        if not self.factor_returns:
            logger.warning("No factor returns to visualize.")
            return

        # 1. Cumulative returns
        plot_cumulative_returns(
            self.factor_returns,
            title="Factor Zoo — Cumulative Returns",
            output_path=str(self.figures_dir / "cumulative_returns.png"),
        )
        logger.info("  ✓ Cumulative returns")

        # 2. Drawdowns
        plot_drawdowns(
            self.factor_returns,
            output_path=str(self.figures_dir / "drawdowns.png"),
        )
        logger.info("  ✓ Drawdown chart")

        # 3. Rolling Sharpe
        plot_rolling_sharpe(
            self.factor_returns,
            output_path=str(self.figures_dir / "rolling_sharpe.png"),
        )
        logger.info("  ✓ Rolling Sharpe")

        # 4. Correlation heatmap
        if hasattr(self, "corr_matrix"):
            plot_correlation_heatmap(
                self.corr_matrix,
                output_path=str(self.figures_dir / "correlation_heatmap.png"),
            )
            logger.info("  ✓ Correlation heatmap")

        # 5. PCA analysis
        if hasattr(self, "pca_results"):
            plot_pca_analysis(
                self.pca_results,
                output_path=str(self.figures_dir / "pca_analysis.png"),
            )
            logger.info("  ✓ PCA analysis")

        # 6. Factor comparison (Sharpe)
        if self.metrics_df is not None:
            plot_factor_comparison(
                self.metrics_df,
                metric="sharpe_ratio",
                title="Factor Sharpe Ratio Comparison",
                output_path=str(self.figures_dir / "sharpe_comparison.png"),
            )
            plot_factor_comparison(
                self.metrics_df,
                metric="ann_return",
                title="Factor Annualized Return Comparison",
                output_path=str(self.figures_dir / "return_comparison.png"),
            )
            logger.info("  ✓ Factor comparison charts")

        # 7. Individual tear sheets
        for name, returns in self.factor_returns.items():
            q_rets = self.factor_quantile_returns.get(name)
            ic = self.factor_ic.get(name)
            try:
                plot_factor_tearsheet(
                    factor_name=name,
                    returns=returns,
                    quantile_returns=q_rets,
                    ic_series=ic,
                    output_path=str(self.tearsheets_dir / f"tearsheet_{name}.png"),
                )
                logger.info(f"  ✓ Tear sheet: {name}")
            except Exception as e:
                logger.warning(f"  Tear sheet failed for {name}: {e}")

    def _generate_summary_report(self) -> None:
        """Generate a text summary report."""
        logger.info("")
        logger.info("SUMMARY REPORT")
        logger.info("=" * 70)

        if self.metrics_df is not None:
            print("\n" + "=" * 70)
            print("  FACTOR ZOO PERFORMANCE SUMMARY")
            print("=" * 70)
            display_cols = [
                "ann_return", "ann_volatility", "sharpe_ratio",
                "sortino_ratio", "max_drawdown", "win_rate"
            ]
            available = [c for c in display_cols if c in self.metrics_df.columns]
            formatted = self.metrics_df[available].copy()
            for col in ["ann_return", "ann_volatility", "max_drawdown", "win_rate"]:
                if col in formatted.columns:
                    formatted[col] = formatted[col].map(lambda x: f"{x:.2%}")
            for col in ["sharpe_ratio", "sortino_ratio"]:
                if col in formatted.columns:
                    formatted[col] = formatted[col].map(lambda x: f"{x:.3f}")
            print(formatted.to_string())

        if self.validation_results is not None:
            print("\n" + "=" * 70)
            print("  STATISTICAL VALIDATION SUMMARY")
            print("=" * 70)
            print(self.validation_results.to_string())

        print(f"\n  Output directory: {self.output_dir.absolute()}")
        print("=" * 70)


# ── CLI Interface ─────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Factor Zoo Replication and Alpha Validation Framework",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/run_full_pipeline.py --synthetic
  python scripts/run_full_pipeline.py --synthetic --factors MKT SMB HML MOM
  python scripts/run_full_pipeline.py --config config/config.yaml --output reports/
        """,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="Path to configuration YAML file.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="reports",
        help="Output directory for results and figures.",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        default=True,
        help="Use synthetic data (no data provider required).",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        default=False,
        help="Use live yfinance data.",
    )
    parser.add_argument(
        "--factors",
        nargs="+",
        default=None,
        help="Subset of factors to compute (e.g., MKT SMB HML MOM).",
    )
    return parser.parse_args()


def main() -> None:
    """Main entry point."""
    args = parse_args()

    use_synthetic = not args.live  # Default to synthetic unless --live

    # Normalize factor names to lowercase (registry uses lowercase)
    factors_to_run = None
    if args.factors:
        factor_map = {
            "MKT": "market", "SMB": "size", "HML": "value",
            "MOM": "momentum", "STR": "reversal", "LVOL": "low_volatility",
            "QMJ": "quality", "RMW": "profitability", "CMA": "investment",
        }
        factors_to_run = []
        for f in args.factors:
            normalized = factor_map.get(f.upper(), f.lower())
            factors_to_run.append(normalized)

    pipeline = FactorZooPipeline(
        config_path=args.config,
        output_dir=args.output,
        use_synthetic=use_synthetic,
        factors_to_run=factors_to_run,
    )
    pipeline.run()


if __name__ == "__main__":
    main()
