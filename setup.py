"""
setup.py — Package configuration for factor_zoo.

Install in development mode:
    pip install -e .

Install from source:
    pip install .
"""

from setuptools import setup, find_packages
import os

# Read the long description from README
here = os.path.abspath(os.path.dirname(__file__))
try:
    with open(os.path.join(here, "README.md"), encoding="utf-8") as f:
        long_description = f.read()
except FileNotFoundError:
    long_description = "Factor Zoo Replication and Alpha Validation Framework"

# Read requirements
try:
    with open(os.path.join(here, "requirements.txt"), encoding="utf-8") as f:
        install_requires = [
            line.strip()
            for line in f
            if line.strip() and not line.startswith("#")
        ]
except FileNotFoundError:
    install_requires = []

setup(
    # ------------------------------------------------------------------
    # Identity
    # ------------------------------------------------------------------
    name="factor_zoo",
    version="1.0.0",
    description=(
        "Replication and alpha validation framework for 9 canonical equity "
        "risk factors with institutional-grade statistical testing."
    ),
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/your-username/factor_zoo",
    author="Quantitative Research",
    author_email="quant@example.com",
    license="MIT",

    # ------------------------------------------------------------------
    # Classifiers (PyPI metadata)
    # ------------------------------------------------------------------
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Financial and Insurance Industry",
        "Intended Audience :: Science/Research",
        "Topic :: Office/Business :: Financial :: Investment",
        "Topic :: Scientific/Engineering :: Mathematics",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Operating System :: OS Independent",
    ],

    # ------------------------------------------------------------------
    # Packages
    # ------------------------------------------------------------------
    packages=find_packages(exclude=["tests*", "notebooks*", "docs*", "reports*"]),
    python_requires=">=3.10",
    install_requires=install_requires,

    # ------------------------------------------------------------------
    # Optional extras
    # ------------------------------------------------------------------
    extras_require={
        "dev": [
            "pytest>=7.0",
            "pytest-cov>=4.0",
            "black>=23.0",
            "isort>=5.0",
            "flake8>=6.0",
            "mypy>=1.0",
        ],
        "live": [
            "yfinance>=0.2.0",
        ],
        "notebooks": [
            "jupyter>=1.0",
            "jupyterlab>=4.0",
            "nbformat>=5.0",
        ],
        "docs": [
            "sphinx>=7.0",
            "sphinx-rtd-theme>=1.0",
        ],
    },

    # ------------------------------------------------------------------
    # Entry points (CLI)
    # ------------------------------------------------------------------
    entry_points={
        "console_scripts": [
            "factor-zoo=scripts.run_full_pipeline:main",
        ],
    },

    # ------------------------------------------------------------------
    # Package data
    # ------------------------------------------------------------------
    package_data={
        "factor_zoo": [
            "config/*.yaml",
        ],
    },
    include_package_data=True,

    # ------------------------------------------------------------------
    # Project URLs
    # ------------------------------------------------------------------
    project_urls={
        "Bug Reports": "https://github.com/your-username/factor_zoo/issues",
        "Source": "https://github.com/your-username/factor_zoo",
        "Documentation": "https://factor-zoo.readthedocs.io/",
    },
)
