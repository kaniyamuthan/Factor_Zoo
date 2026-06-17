# Factor Zoo — Replication and Alpha Validation Framework

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Code Style](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![Tests](https://img.shields.io/badge/tests-pytest-orange.svg)](https://pytest.org/)

> **Institutional-grade replication of 9 canonical equity factors with rigorous statistical validation, multi-model alpha decomposition, and portfolio construction — no API keys required.**

---

## Overview

This framework replicates the nine most widely-cited equity risk factors from the academic literature and subjects each to a battery of statistical tests designed to distinguish genuine alpha from data-mining artifacts. It implements:

- **9 academic factors** with faithful signal construction matching the original papers
- **Newey-West HAC t-statistics** correcting for autocorrelation and heteroskedasticity
- **Deflated Sharpe Ratio (DSR)** and **Probabilistic Sharpe Ratio (PSR)** for robust evaluation
- **Benjamini-Hochberg FDR correction** for multiple hypothesis testing
- **4 risk models** (CAPM, FF3, FF5, Carhart4) for alpha decomposition
- **4 portfolio construction methods** with explicit transaction-cost modeling
- **Synthetic data generator** — runs out-of-the-box without any data subscriptions

---

## Factor Library

| Code | Name | Signal Definition | Primary Reference |
|------|------|-------------------|-------------------|
| `MKT` | Market | Value-weighted excess return over risk-free rate | Sharpe (1964); Lintner (1965) |
| `SMB` | Size | Negative log market capitalization | Fama & French (1993) |
| `HML` | Value | Log book-to-market ratio (6-month lag) | Fama & French (1993) |
| `MOM` | Momentum | Cumulative log return, months −12 to −2 | Jegadeesh & Titman (1993) |
| `STR` | Short-Term Reversal | Inverted 1-month return | Jegadeesh (1990); Lehmann (1990) |
| `LVOL` | Low Volatility | Inverted 21-day realized volatility | Ang et al. (2006); Baker et al. (2011) |
| `QMJ` | Quality | Composite: ROE + ROA + Gross Margin − Accruals | Asness, Frazzini & Pedersen (2019) |
| `RMW` | Profitability | (Revenue − COGS) / Total Assets | Novy-Marx (2013); Fama & French (2015) |
| `CMA` | Investment | Inverted YoY asset growth | Fama & French (2015); Titman et al. (2004) |

---

## Repository Structure

```
factor_zoo/
├── config/
│   ├── config.yaml              # Universe, factor, portfolio, validation settings
│   └── factors.yaml             # Factor definitions with academic references
├── research/
│   ├── data/
│   │   └── loader.py            # SyntheticDataGenerator, DataCleaner, DataPipeline
│   ├── factors/
│   │   ├── base.py              # FactorBase abstract class (Template Method pattern)
│   │   └── implementations.py   # All 9 factor classes + FACTOR_REGISTRY
│   ├── validation/
│   │   └── statistics.py        # Newey-West, bootstrap CI, DSR, PSR, IC stats, BH
│   ├── risk/
│   │   └── analysis.py          # CAPM/FF3/FF5/Carhart4 + FactorCorrelationAnalysis
│   ├── portfolio/
│   │   └── construction.py      # EW, InvVol, RiskParity, MeanVariance, TCM
│   └── visualization/
│       └── plots.py             # 9 plot types, institutional dark theme, tear sheets
├── scripts/
│   └── run_full_pipeline.py     # 6-stage orchestrator with CLI
├── tests/                       # Full pytest suite (200+ assertions)
│   ├── conftest.py
│   ├── test_data.py
│   ├── test_factors.py
│   ├── test_validation.py
│   ├── test_portfolio.py
│   └── test_risk.py
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_factor_construction.ipynb
│   ├── 03_validation_and_statistics.ipynb
│   ├── 04_risk_analysis.ipynb
│   └── 05_portfolio_construction.ipynb
├── reports/
│   └── research_report_template.tex   # LaTeX report template (AQR style)
└── requirements.txt
```

---

## Quick Start

### 1. Clone and install

```bash
git clone https://github.com/your-username/factor_zoo.git
cd factor_zoo
pip install -r requirements.txt
```

### 2. Run the full pipeline (synthetic data — no API key needed)

```bash
python scripts/run_full_pipeline.py --synthetic
```

Output saved to `reports/`:
- `factor_performance.csv` — all factor statistics
- `validation_results.json` — DSR, PSR, IC stats, BH correction
- `portfolio_summary.csv` — net-of-cost portfolio performance
- `*.png` — institutional-style figures

### 3. Run with live data (requires yfinance)

```bash
python scripts/run_full_pipeline.py --live --factors MKT SMB HML MOM
```

### 4. Inspect individual factors

```python
from research.data.loader import SyntheticDataGenerator
from research.factors.implementations import build_factor

# Generate data
gen = SyntheticDataGenerator(n_assets=200, n_periods=756, seed=42)
data = gen.generate()

# Build and analyze momentum factor
mom = build_factor(
    "MOM",
    returns=data["returns"],
    market_caps=data["market_caps"],
)

ls_returns = mom.compute_ls_returns()
stats = mom.compute_stats()

print(f"Annualized return : {stats['annualized_return']:.2%}")
print(f"Sharpe ratio      : {stats['sharpe_ratio']:.2f}")
print(f"Max drawdown      : {stats['max_drawdown']:.2%}")
```

### 5. Run statistical validation

```python
from research.validation.statistics import (
    FactorValidator,
    deflated_sharpe_ratio,
    benjamini_hochberg,
)
import numpy as np

# Validate a factor
validator = FactorValidator(returns=ls_returns)
result = validator.validate()

print(f"NW t-stat : {result['nw_t_stat']:.2f}")
print(f"DSR       : {deflated_sharpe_ratio(ls_returns, n_trials=9):.3f}")

# Multiple testing across all factors
p_values = np.array([result["p_value"] for result in all_results.values()])
rejected = benjamini_hochberg(p_values, alpha=0.05)
```

### 6. Portfolio construction

```python
from research.portfolio.construction import (
    RiskParityPortfolio,
    TransactionCostModel,
)
import pandas as pd

# Build risk-parity portfolio
factor_returns_df = pd.DataFrame(all_ls_returns)
portfolio = RiskParityPortfolio(factor_returns=factor_returns_df)
gross_returns = portfolio.compute_returns()

# Apply transaction costs
tc = TransactionCostModel(commission_bps=5, market_impact_bps=10, slippage_bps=3)
turnover = pd.Series(0.15, index=gross_returns.index)  # 15% monthly
net_returns = tc.apply_costs(gross_returns, turnover)
```

---

## Methodology

### Universe Construction

Survivorship-bias-mitigated universe following Hou, Xue & Zhang (2020):

- Minimum price: $5.00 (penny-stock exclusion)
- Minimum market cap: $100M (micro-cap exclusion)
- Minimum history: 126 trading days
- **Delisting treatment**: −30% terminal return (Shumway 1997)
- Return winsorization: 1%/99% cross-sectional

### Factor Construction

All factors follow a **Template Method** design pattern. `FactorBase` handles quantile assignment, long-short construction, IC computation, and turnover tracking. Subclasses implement only `_compute_signal()`:

```python
class MomentumFactor(FactorBase):
    def _compute_signal(self) -> pd.DataFrame:
        # 12-1 cumulative log return, 1-month skip
        return self.returns.rolling(self.lookback).sum().shift(self.skip)
```

All factors are **dollar-neutral long-short** portfolios, value-weighted within legs.

### Statistical Validation

#### Newey-West HAC t-statistic

For a factor with daily returns $r_t$, the NW estimator with $L$ lags:

$$\hat{V}_{NW} = \hat{\Gamma}_0 + \sum_{l=1}^{L} \left(1 - \frac{l}{L+1}\right)\left(\hat{\Gamma}_l + \hat{\Gamma}_l^\top\right)$$

$$t_{NW} = \frac{\bar{r}}{\sqrt{\hat{V}_{NW}/T}}$$

with $L = 6$ lags (default, configurable in `config.yaml`).

#### Deflated Sharpe Ratio (Bailey & López de Prado 2014)

Corrects for the expected maximum Sharpe ratio from $N$ IID trials:

$$\text{DSR}(\text{SR}^*) = \Phi\left[\frac{(\widehat{\text{SR}} - \text{SR}^*)\sqrt{T-1}}{\sqrt{1 - \hat{\gamma}_3 \widehat{\text{SR}} + \frac{\hat{\gamma}_4-1}{4}\widehat{\text{SR}}^2}}\right]$$

where $\text{SR}^* = \sqrt{\text{Var}[\max_k \text{SR}_k]}$ under the null.

#### Multiple Testing — Benjamini-Hochberg FDR

Controls False Discovery Rate at $q = 5\%$ across all $N = 9$ factor hypotheses, more powerful than Bonferroni correction while maintaining strong FDR control.

### Risk Model Alpha Decomposition

Four models estimated via OLS with HAC standard errors:

| Model | Regressors |
|-------|-----------|
| CAPM | MKT |
| FF3 | MKT, SMB, HML |
| Carhart4 | MKT, SMB, HML, MOM |
| FF5 | MKT, SMB, HML, RMW, CMA |

### Portfolio Construction

| Method | Objective | Solver |
|--------|-----------|--------|
| Equal Weight | $w_i = 1/N$ | Closed-form |
| Inverse Volatility | $w_i \propto 1/\hat{\sigma}_i$ | Closed-form |
| Risk Parity (ERC) | $w_i (\Sigma w)_i = \text{const}\ \forall i$ | SLSQP |
| Mean-Variance | $\min w^\top \Sigma w$ s.t. $w^\top \mu \geq r^*$ | SLSQP + Ledoit-Wolf $\Sigma$ |

**Transaction cost model**: $c = (\text{commission} + \text{market impact} + \text{slippage}) \times \text{turnover}$

Default: 5 bps + 10 bps + 3 bps = 18 bps per unit turnover.

---

## Running Tests

```bash
# Full test suite
pytest

# Fast unit tests only (exclude integration)
pytest -m "not integration"

# Specific module
pytest tests/test_factors.py -v

# With coverage report
pytest --cov=research --cov-report=html
```

The test suite includes 200+ assertions covering:

- Signal computation for all 9 factors
- FactorBase API contract (parametrized across all implementations)
- Newey-West t-stat correctness (vs IID and AR(1) series)
- Bootstrap CI coverage properties
- DSR/PSR boundary conditions
- Portfolio weight constraints (sum-to-one, non-negative)
- Risk-parity equal risk contributions
- Benjamini-Hochberg FDR control simulation

---

## Notebooks

Five Jupyter notebooks provide a guided tour of the framework:

| Notebook | Topic |
|----------|-------|
| `01_data_exploration.ipynb` | Universe construction, return distributions, quality filters |
| `02_factor_construction.ipynb` | Signal construction, cumulative returns, IC analysis, quantile spreads |
| `03_validation_and_statistics.ipynb` | NW t-stats, DSR, PSR, multiple testing, statistical dashboard |
| `04_risk_analysis.ipynb` | CAPM/FF3/FF5/Carhart alpha decomposition, PCA, correlation clustering |
| `05_portfolio_construction.ipynb` | Multi-factor portfolios, transaction costs, net-of-cost attribution |

Launch:
```bash
cd notebooks
jupyter lab
```

---

## Configuration

All parameters are set in `config/config.yaml`:

```yaml
universe:
  min_price: 5.0
  min_market_cap: 1e8
  min_history_days: 126
  winsorize_pct: 0.01

factors:
  n_quantiles: 5
  rebalance_freq: "monthly"
  dollar_neutral: true

validation:
  nw_lags: 6
  bootstrap_n: 1000
  confidence_level: 0.95
  fdr_alpha: 0.05

portfolio:
  target_vol: 0.10
  transaction_costs:
    commission_bps: 5
    market_impact_bps: 10
    slippage_bps: 3
```

---

## Extending the Framework

### Adding a new factor

```python
# In research/factors/implementations.py

class EarningsRevisionFactor(FactorBase):
    """SUE — Standardized Unexpected Earnings."""

    def _compute_signal(self) -> pd.DataFrame:
        # Implement signal logic here
        # Must return DataFrame with same index/columns as self.returns
        earnings_surprise = ...  # your computation
        return earnings_surprise

# Register it
FACTOR_REGISTRY["SUE"] = EarningsRevisionFactor
```

The base class automatically handles quantile assignment, L/S returns, IC, and turnover.

### Adding a new portfolio method

```python
# In research/portfolio/construction.py

class BlackLittermanPortfolio(PortfolioBase):
    def compute_returns(self) -> pd.Series:
        ...

    def get_weights(self) -> pd.Series:
        ...
```

---

## Key References

- Ang, A., Hodrick, R. J., Xing, Y., & Zhang, X. (2006). The cross-section of volatility and expected returns. *Journal of Finance*, 61(1), 259–299.
- Asness, C., Frazzini, A., & Pedersen, L. H. (2019). Quality minus junk. *Review of Accounting Studies*, 24(1), 34–112.
- Bailey, D. H., & López de Prado, M. (2014). The deflated Sharpe ratio. *Journal of Portfolio Management*, 40(5), 94–107.
- Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery rate. *JRSS-B*, 57(1), 289–300.
- Fama, E. F., & French, K. R. (1993). Common risk factors in the returns on stocks and bonds. *JFE*, 33(1), 3–56.
- Fama, E. F., & French, K. R. (2015). A five-factor asset pricing model. *JFE*, 116(1), 1–22.
- Harvey, C. R., Liu, Y., & Zhu, H. (2016). …and the cross-section of expected returns. *RFS*, 29(1), 5–68.
- Hou, K., Xue, C., & Zhang, L. (2020). Replicating anomalies. *RFS*, 33(5), 2019–2133.
- Jegadeesh, N., & Titman, S. (1993). Returns to buying winners and selling losers. *JF*, 48(1), 65–91.
- Maillard, S., Roncalli, T., & Teïletche, J. (2010). The properties of equally weighted risk contributions portfolios. *JPM*, 36(4), 60–70.
- Newey, W. K., & West, K. D. (1987). A simple HAC covariance matrix. *Econometrica*, 55(3), 703–708.
- Novy-Marx, R. (2013). The other side of value. *JFE*, 108(1), 1–28.
- Shumway, T. (1997). The delisting bias in CRSP data. *JF*, 52(1), 327–340.

---

## License

MIT License. See [LICENSE](LICENSE) for details.

---

## Disclaimer

This framework is for **educational and research purposes only**. Nothing herein constitutes investment advice. Past performance of simulated factors does not guarantee future results. Always test on out-of-sample data before drawing conclusions.
