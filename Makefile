# ============================================================
# Makefile — Factor Zoo Replication and Alpha Validation
# ============================================================
# Usage:
#   make install      Install all dependencies
#   make run          Run full pipeline (synthetic data)
#   make test         Run full test suite
#   make lint         Check code style
#   make format       Auto-format code (black + isort)
#   make notebooks    Launch JupyterLab
#   make clean        Remove generated artifacts
#   make report       Build the LaTeX research report
# ============================================================

PYTHON      := python
PIP         := pip
PYTEST      := pytest
BLACK       := black
ISORT       := isort
FLAKE8      := flake8

SRC_DIRS    := research scripts tests
REPORTS_DIR := reports
NOTEBOOKS_DIR := notebooks

.DEFAULT_GOAL := help

# ---- Help -------------------------------------------------------

.PHONY: help
help:
	@echo ""
	@echo "  Factor Zoo — Developer Workflow"
	@echo "  ================================"
	@echo ""
	@echo "  Setup"
	@echo "    make install        Install all dependencies (including dev extras)"
	@echo "    make install-dev    Install editable package with dev tools"
	@echo ""
	@echo "  Pipeline"
	@echo "    make run            Run full pipeline (synthetic data)"
	@echo "    make run-live       Run pipeline with yfinance live data"
	@echo "    make run-factor F=MOM  Run a single factor"
	@echo ""
	@echo "  Testing"
	@echo "    make test           Full test suite"
	@echo "    make test-fast      Unit tests only (no integration)"
	@echo "    make test-cov       Tests with HTML coverage report"
	@echo "    make test-factor    Factor implementation tests only"
	@echo "    make test-validation  Validation statistics tests only"
	@echo ""
	@echo "  Code Quality"
	@echo "    make lint           Flake8 + isort check"
	@echo "    make format         Auto-format with black + isort"
	@echo "    make typecheck      Mypy static type checking"
	@echo ""
	@echo "  Notebooks"
	@echo "    make notebooks      Launch JupyterLab"
	@echo "    make nb-run         Execute all notebooks headlessly (nbconvert)"
	@echo ""
	@echo "  Documentation"
	@echo "    make report         Build LaTeX research report (PDF)"
	@echo "    make docs           Build Sphinx HTML documentation"
	@echo ""
	@echo "  Maintenance"
	@echo "    make clean          Remove generated files and caches"
	@echo "    make clean-all      Deep clean including virtual environments"
	@echo ""

# ---- Setup ------------------------------------------------------

.PHONY: install
install:
	$(PIP) install -r requirements.txt

.PHONY: install-dev
install-dev:
	$(PIP) install -e ".[dev,live,notebooks]"

# ---- Pipeline ---------------------------------------------------

.PHONY: run
run:
	$(PYTHON) scripts/run_full_pipeline.py --synthetic

.PHONY: run-live
run-live:
	$(PYTHON) scripts/run_full_pipeline.py --live

.PHONY: run-factor
run-factor:
	$(PYTHON) scripts/run_full_pipeline.py --synthetic --factors $(F)

.PHONY: run-verbose
run-verbose:
	$(PYTHON) scripts/run_full_pipeline.py --synthetic --verbose

# ---- Testing ----------------------------------------------------

.PHONY: test
test:
	$(PYTEST) tests/ -q

.PHONY: test-fast
test-fast:
	$(PYTEST) tests/ -q -m "not integration and not slow"

.PHONY: test-cov
test-cov:
	$(PYTEST) tests/ --cov=research --cov-report=html --cov-report=term-missing -q
	@echo "\nCoverage report: htmlcov/index.html"

.PHONY: test-factor
test-factor:
	$(PYTEST) tests/test_factors.py -v

.PHONY: test-validation
test-validation:
	$(PYTEST) tests/test_validation.py -v

.PHONY: test-portfolio
test-portfolio:
	$(PYTEST) tests/test_portfolio.py -v

.PHONY: test-risk
test-risk:
	$(PYTEST) tests/test_risk.py -v

.PHONY: test-data
test-data:
	$(PYTEST) tests/test_data.py -v

.PHONY: test-watch
test-watch:
	$(PYTEST) tests/ -f -q  # Requires pytest-watch

# ---- Code Quality -----------------------------------------------

.PHONY: lint
lint:
	@echo "Running flake8..."
	$(FLAKE8) $(SRC_DIRS) --max-line-length=100 --ignore=E203,W503
	@echo "Checking import order (isort)..."
	$(ISORT) --check-only --diff $(SRC_DIRS)
	@echo "Lint passed ✓"

.PHONY: format
format:
	@echo "Formatting with black..."
	$(BLACK) $(SRC_DIRS) --line-length=100
	@echo "Sorting imports with isort..."
	$(ISORT) $(SRC_DIRS)
	@echo "Format complete ✓"

.PHONY: typecheck
typecheck:
	@echo "Running mypy..."
	mypy research/ --ignore-missing-imports --no-strict-optional
	@echo "Type check passed ✓"

.PHONY: check
check: lint typecheck test-fast
	@echo "\nAll checks passed ✓"

# ---- Notebooks --------------------------------------------------

.PHONY: notebooks
notebooks:
	@echo "Launching JupyterLab..."
	cd $(NOTEBOOKS_DIR) && jupyter lab

.PHONY: nb-run
nb-run:
	@echo "Executing all notebooks headlessly..."
	@for nb in $(NOTEBOOKS_DIR)/*.ipynb; do \
		echo "  Running $$nb..."; \
		jupyter nbconvert --to notebook --execute --inplace "$$nb"; \
	done
	@echo "All notebooks executed ✓"

.PHONY: nb-clear
nb-clear:
	@echo "Clearing notebook outputs..."
	@for nb in $(NOTEBOOKS_DIR)/*.ipynb; do \
		jupyter nbconvert --to notebook --ClearOutputPreprocessor.enabled=True --inplace "$$nb"; \
	done
	@echo "Notebook outputs cleared ✓"

# ---- Reports & Documentation ------------------------------------

.PHONY: report
report:
	@echo "Building LaTeX report..."
	@if command -v pdflatex > /dev/null 2>&1; then \
		cd $(REPORTS_DIR) && \
		pdflatex -interaction=nonstopmode research_report_template.tex && \
		pdflatex -interaction=nonstopmode research_report_template.tex && \
		echo "Report built: $(REPORTS_DIR)/research_report_template.pdf"; \
	else \
		echo "pdflatex not found. Install a LaTeX distribution (e.g. TeX Live)."; \
		exit 1; \
	fi

.PHONY: docs
docs:
	@echo "Building Sphinx documentation..."
	@if [ -d docs/ ] && [ -f docs/conf.py ]; then \
		cd docs && make html; \
		echo "Docs built: docs/_build/html/index.html"; \
	else \
		echo "Sphinx docs not configured (docs/conf.py missing)."; \
	fi

# ---- Figures (regenerate all plots) ----------------------------

.PHONY: figures
figures:
	@echo "Regenerating all figures..."
	$(PYTHON) -c "\
from research.data.loader import SyntheticDataGenerator; \
from research.factors.implementations import build_factor, FACTOR_REGISTRY; \
from research.visualization.plots import FactorPlotter; \
gen = SyntheticDataGenerator(n_assets=150, n_periods=756, seed=42); \
data = gen.generate(); \
factors = {}; \
[factors.update({n: build_factor(n, returns=data['returns'], market_caps=data['market_caps'], fundamentals=data['fundamentals'])}) for n in FACTOR_REGISTRY]; \
plotter = FactorPlotter(output_dir='reports'); \
plotter.plot_all(factors); \
print('Figures saved to reports/');\
"

# ---- Profiling --------------------------------------------------

.PHONY: profile
profile:
	$(PYTHON) -m cProfile -o reports/pipeline.prof scripts/run_full_pipeline.py --synthetic
	$(PYTHON) -c "import pstats; p = pstats.Stats('reports/pipeline.prof'); p.sort_stats('cumulative'); p.print_stats(20)"

# ---- Cleaning ---------------------------------------------------

.PHONY: clean
clean:
	@echo "Cleaning generated artifacts..."
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name "htmlcov" -exec rm -rf {} + 2>/dev/null || true
	find . -name ".coverage" -delete 2>/dev/null || true
	find $(REPORTS_DIR) -name "*.png" -delete 2>/dev/null || true
	find $(REPORTS_DIR) -name "*.csv" -delete 2>/dev/null || true
	find $(REPORTS_DIR) -name "*.json" -delete 2>/dev/null || true
	find $(REPORTS_DIR) -name "*.aux" -delete 2>/dev/null || true
	find $(REPORTS_DIR) -name "*.log" -delete 2>/dev/null || true
	find $(REPORTS_DIR) -name "*.toc" -delete 2>/dev/null || true
	@echo "Clean complete ✓"

.PHONY: clean-all
clean-all: clean
	@echo "Deep cleaning..."
	find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name "dist" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name "build" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".mypy_cache" -exec rm -rf {} + 2>/dev/null || true
	find $(REPORTS_DIR) -name "*.pdf" -delete 2>/dev/null || true
	@echo "Deep clean complete ✓"

# ---- Git helpers ------------------------------------------------

.PHONY: git-summary
git-summary:
	@echo "Git status:"
	@git status --short
	@echo ""
	@echo "Recent commits:"
	@git log --oneline -10
