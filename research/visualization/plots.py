"""
visualization/plots.py — Factor Research Visualization Suite

Generates publication-quality research charts for factor analysis:

    1. Cumulative return plots (individual + combined)
    2. Rolling performance (Sharpe, volatility, returns)
    3. Drawdown charts
    4. Factor correlation heatmaps
    5. Quantile bar charts
    6. IC decay plots
    7. PCA scree plots and biplots
    8. Factor tear sheets (multi-panel summary)

All plots use a consistent institutional-style dark theme.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib
import matplotlib.dates as mdates
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import seaborn as sns

from ..utils import TRADING_DAYS_PER_YEAR, compute_max_drawdown, ensure_dir, setup_logger

warnings.filterwarnings("ignore")
matplotlib.rcParams["figure.max_open_warning"] = 50
logger = setup_logger(__name__)

# ── Style Configuration ───────────────────────────────────────────────────────

COLORS = {
    "primary": "#00B4D8",
    "secondary": "#90E0EF",
    "positive": "#2DC653",
    "negative": "#E63946",
    "neutral": "#ADB5BD",
    "background": "#0D1117",
    "surface": "#161B22",
    "text": "#E6EDF3",
    "grid": "#21262D",
    "factors": [
        "#00B4D8", "#2DC653", "#E63946", "#FFB700",
        "#9D4EDD", "#FB5607", "#06D6A0", "#118AB2", "#EF476F"
    ],
}

FACTOR_COLOR_MAP = {
    "MKT":  COLORS["factors"][0],
    "SMB":  COLORS["factors"][1],
    "HML":  COLORS["factors"][2],
    "MOM":  COLORS["factors"][3],
    "STR":  COLORS["factors"][4],
    "LVOL": COLORS["factors"][5],
    "QMJ":  COLORS["factors"][6],
    "RMW":  COLORS["factors"][7],
    "CMA":  COLORS["factors"][8],
}


def setup_style() -> None:
    """Configure matplotlib for institutional-quality research plots."""
    plt.style.use("dark_background")
    plt.rcParams.update({
        "figure.facecolor": COLORS["background"],
        "axes.facecolor": COLORS["surface"],
        "axes.edgecolor": COLORS["grid"],
        "axes.labelcolor": COLORS["text"],
        "axes.titlecolor": COLORS["text"],
        "axes.titlesize": 14,
        "axes.labelsize": 11,
        "axes.grid": True,
        "grid.color": COLORS["grid"],
        "grid.linewidth": 0.5,
        "grid.alpha": 0.7,
        "xtick.color": COLORS["neutral"],
        "ytick.color": COLORS["neutral"],
        "text.color": COLORS["text"],
        "legend.facecolor": COLORS["surface"],
        "legend.edgecolor": COLORS["grid"],
        "legend.fontsize": 9,
        "lines.linewidth": 1.5,
        "figure.dpi": 120,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
        "savefig.facecolor": COLORS["background"],
    })


setup_style()


def _save_or_show(
    fig: plt.Figure,
    output_path: Optional[str],
    close: bool = True,
) -> None:
    """Save figure to disk or display, then optionally close."""
    if output_path:
        ensure_dir(Path(output_path).parent)
        fig.savefig(output_path, dpi=150, bbox_inches="tight",
                    facecolor=COLORS["background"])
        logger.info(f"Saved figure: {output_path}")
    else:
        plt.show()
    if close:
        plt.close(fig)


def _get_factor_color(factor_name: str, idx: int = 0) -> str:
    """Get a consistent color for a factor name."""
    name_upper = factor_name.upper()
    return FACTOR_COLOR_MAP.get(name_upper, COLORS["factors"][idx % len(COLORS["factors"])])


# ── 1. Cumulative Returns ─────────────────────────────────────────────────────

def plot_cumulative_returns(
    factor_returns: Dict[str, pd.Series],
    title: str = "Cumulative Factor Returns",
    log_scale: bool = False,
    output_path: Optional[str] = None,
    figsize: Tuple[int, int] = (14, 7),
) -> plt.Figure:
    """
    Plot cumulative returns for multiple factors.

    Parameters
    ----------
    factor_returns : Dict[str, pd.Series]
        Factor return series.
    title : str
        Plot title.
    log_scale : bool
        Use logarithmic y-axis.
    output_path : str, optional
        Save path. If None, display.
    figsize : Tuple[int, int]
        Figure dimensions.

    Returns
    -------
    plt.Figure
        Matplotlib figure object.
    """
    fig, ax = plt.subplots(figsize=figsize, facecolor=COLORS["background"])

    for i, (name, returns) in enumerate(factor_returns.items()):
        clean = returns.dropna()
        if len(clean) == 0:
            continue
        cumulative = (1 + clean).cumprod() - 1
        color = _get_factor_color(name, i)
        ax.plot(
            cumulative.index,
            cumulative.values,
            label=name,
            color=color,
            linewidth=1.5,
            alpha=0.9,
        )

    ax.axhline(y=0, color=COLORS["neutral"], linewidth=0.8, linestyle="--", alpha=0.5)
    ax.set_title(title, fontsize=15, fontweight="bold", color=COLORS["text"], pad=15)
    ax.set_ylabel("Cumulative Return", color=COLORS["text"])
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_major_locator(mdates.YearLocator(2))

    if log_scale:
        ax.set_yscale("log")

    ax.legend(loc="upper left", ncol=3, fontsize=9)
    ax.set_facecolor(COLORS["surface"])
    fig.tight_layout()

    _save_or_show(fig, output_path, close=False)
    return fig


# ── 2. Drawdown Chart ─────────────────────────────────────────────────────────

def plot_drawdowns(
    factor_returns: Dict[str, pd.Series],
    title: str = "Factor Drawdowns",
    output_path: Optional[str] = None,
    figsize: Tuple[int, int] = (14, 6),
) -> plt.Figure:
    """
    Plot underwater (drawdown) chart for factor returns.

    Parameters
    ----------
    factor_returns : Dict[str, pd.Series]
        Factor return series.
    title : str
        Plot title.
    output_path : str, optional
        Save path.
    figsize : Tuple[int, int]
        Figure dimensions.

    Returns
    -------
    plt.Figure
        Matplotlib figure object.
    """
    fig, ax = plt.subplots(figsize=figsize, facecolor=COLORS["background"])

    for i, (name, returns) in enumerate(factor_returns.items()):
        clean = returns.dropna()
        if len(clean) == 0:
            continue
        cumulative = (1 + clean).cumprod()
        rolling_max = cumulative.cummax()
        drawdown = (cumulative - rolling_max) / rolling_max

        color = _get_factor_color(name, i)
        ax.plot(
            drawdown.index,
            drawdown.values,
            label=name,
            color=color,
            linewidth=1.2,
            alpha=0.85,
        )
        ax.fill_between(
            drawdown.index,
            drawdown.values,
            0,
            color=color,
            alpha=0.05,
        )

    ax.axhline(y=0, color=COLORS["neutral"], linewidth=0.8, linestyle="-", alpha=0.5)
    ax.set_title(title, fontsize=15, fontweight="bold", pad=15)
    ax.set_ylabel("Drawdown", color=COLORS["text"])
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.legend(loc="lower left", ncol=3, fontsize=9)
    ax.set_facecolor(COLORS["surface"])
    fig.tight_layout()

    _save_or_show(fig, output_path, close=False)
    return fig


# ── 3. Rolling Sharpe ─────────────────────────────────────────────────────────

def plot_rolling_sharpe(
    factor_returns: Dict[str, pd.Series],
    window: int = 252,
    title: str = "Rolling 1-Year Sharpe Ratio",
    output_path: Optional[str] = None,
    figsize: Tuple[int, int] = (14, 6),
) -> plt.Figure:
    """
    Plot rolling Sharpe ratio for multiple factors.

    Parameters
    ----------
    factor_returns : Dict[str, pd.Series]
        Factor return series.
    window : int
        Rolling window in trading days.
    title : str
        Plot title.
    output_path : str, optional
        Save path.
    figsize : Tuple[int, int]
        Figure dimensions.

    Returns
    -------
    plt.Figure
        Matplotlib figure object.
    """
    fig, ax = plt.subplots(figsize=figsize, facecolor=COLORS["background"])

    for i, (name, returns) in enumerate(factor_returns.items()):
        clean = returns.dropna()
        if len(clean) < window:
            continue

        rolling_sharpe = (
            clean.rolling(window).mean()
            / clean.rolling(window).std()
            * np.sqrt(TRADING_DAYS_PER_YEAR)
        )

        color = _get_factor_color(name, i)
        ax.plot(
            rolling_sharpe.index,
            rolling_sharpe.values,
            label=name,
            color=color,
            linewidth=1.3,
            alpha=0.85,
        )

    ax.axhline(y=0, color=COLORS["neutral"], linewidth=0.8, linestyle="--", alpha=0.7)
    ax.axhline(y=1.0, color=COLORS["positive"], linewidth=0.6, linestyle=":", alpha=0.5,
               label="SR = 1.0")
    ax.set_title(f"{title} ({window}-day window)", fontsize=15, fontweight="bold", pad=15)
    ax.set_ylabel("Sharpe Ratio", color=COLORS["text"])
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.legend(loc="upper left", ncol=3, fontsize=9)
    ax.set_facecolor(COLORS["surface"])
    fig.tight_layout()

    _save_or_show(fig, output_path, close=False)
    return fig


# ── 4. Correlation Heatmap ────────────────────────────────────────────────────

def plot_correlation_heatmap(
    correlation_matrix: pd.DataFrame,
    title: str = "Factor Return Correlation Matrix",
    output_path: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 8),
    annotate: bool = True,
) -> plt.Figure:
    """
    Plot factor return correlation heatmap.

    Parameters
    ----------
    correlation_matrix : pd.DataFrame
        Pairwise correlation matrix.
    title : str
        Plot title.
    output_path : str, optional
        Save path.
    figsize : Tuple[int, int]
        Figure dimensions.
    annotate : bool
        Show correlation values in cells.

    Returns
    -------
    plt.Figure
        Matplotlib figure object.
    """
    fig, ax = plt.subplots(figsize=figsize, facecolor=COLORS["background"])

    cmap = sns.diverging_palette(220, 10, as_cmap=True)

    mask = np.triu(np.ones_like(correlation_matrix, dtype=bool), k=1)

    sns.heatmap(
        correlation_matrix,
        ax=ax,
        cmap=cmap,
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
        linecolor=COLORS["background"],
        annot=annotate,
        fmt=".2f",
        annot_kws={"size": 10, "color": COLORS["text"]},
        cbar_kws={"shrink": 0.8},
    )

    ax.set_title(title, fontsize=14, fontweight="bold", pad=15, color=COLORS["text"])
    ax.set_facecolor(COLORS["surface"])
    ax.tick_params(colors=COLORS["text"])

    fig.tight_layout()
    _save_or_show(fig, output_path, close=False)
    return fig


# ── 5. Quantile Bar Chart ─────────────────────────────────────────────────────

def plot_quantile_returns(
    quantile_returns: pd.DataFrame,
    factor_name: str,
    output_path: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 5),
) -> plt.Figure:
    """
    Plot annualized return by quantile portfolio.

    A good factor shows monotonically increasing (or decreasing)
    returns across quantiles.

    Parameters
    ----------
    quantile_returns : pd.DataFrame
        Per-quantile portfolio returns (cols=Q1..Q5).
    factor_name : str
        Factor name for labeling.
    output_path : str, optional
        Save path.
    figsize : Tuple[int, int]
        Figure dimensions.

    Returns
    -------
    plt.Figure
        Matplotlib figure object.
    """
    fig, ax = plt.subplots(figsize=figsize, facecolor=COLORS["background"])

    ann_ret = quantile_returns.mean() * TRADING_DAYS_PER_YEAR
    colors = [
        COLORS["negative"] if r < 0 else COLORS["positive"]
        for r in ann_ret.values
    ]

    bars = ax.bar(
        ann_ret.index,
        ann_ret.values,
        color=colors,
        edgecolor=COLORS["background"],
        linewidth=0.5,
        alpha=0.85,
        width=0.6,
    )

    # Value labels on bars
    for bar, val in zip(bars, ann_ret.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.001,
            f"{val:.1%}",
            ha="center",
            va="bottom",
            color=COLORS["text"],
            fontsize=10,
        )

    ax.axhline(y=0, color=COLORS["neutral"], linewidth=0.8, linestyle="--")
    ax.set_title(
        f"{factor_name}: Annualized Return by Quantile Portfolio",
        fontsize=14, fontweight="bold", pad=12,
    )
    ax.set_xlabel("Quantile Portfolio", color=COLORS["text"])
    ax.set_ylabel("Annualized Return", color=COLORS["text"])
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    ax.set_facecolor(COLORS["surface"])
    fig.tight_layout()

    _save_or_show(fig, output_path, close=False)
    return fig


# ── 6. IC Decay Plot ──────────────────────────────────────────────────────────

def plot_ic_decay(
    ic_decay_dict: Dict[str, pd.Series],
    title: str = "IC Decay by Factor (1-12 Month Horizons)",
    output_path: Optional[str] = None,
    figsize: Tuple[int, int] = (12, 5),
) -> plt.Figure:
    """
    Plot Information Coefficient (IC) decay across forward horizons.

    Parameters
    ----------
    ic_decay_dict : Dict[str, pd.Series]
        IC decay series per factor (index=horizon in months).
    title : str
        Plot title.
    output_path : str, optional
        Save path.
    figsize : Tuple[int, int]
        Figure dimensions.

    Returns
    -------
    plt.Figure
        Matplotlib figure object.
    """
    fig, ax = plt.subplots(figsize=figsize, facecolor=COLORS["background"])

    for i, (name, decay) in enumerate(ic_decay_dict.items()):
        color = _get_factor_color(name, i)
        ax.plot(
            decay.index,
            decay.values,
            label=name,
            color=color,
            linewidth=1.5,
            marker="o",
            markersize=4,
            alpha=0.85,
        )

    ax.axhline(y=0, color=COLORS["neutral"], linewidth=0.8, linestyle="--", alpha=0.6)
    ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Forward Horizon (Months)", color=COLORS["text"])
    ax.set_ylabel("Mean IC (Rank Correlation)", color=COLORS["text"])
    ax.legend(loc="upper right", ncol=2, fontsize=9)
    ax.set_facecolor(COLORS["surface"])
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    fig.tight_layout()

    _save_or_show(fig, output_path, close=False)
    return fig


# ── 7. PCA Scree Plot ─────────────────────────────────────────────────────────

def plot_pca_analysis(
    pca_results: Dict[str, Any],
    title: str = "Factor Zoo PCA Analysis",
    output_path: Optional[str] = None,
    figsize: Tuple[int, int] = (14, 5),
) -> plt.Figure:
    """
    Plot PCA scree plot and component loadings.

    Parameters
    ----------
    pca_results : Dict[str, Any]
        Output from FactorCorrelationAnalysis.pca_analysis().
    title : str
        Plot title.
    output_path : str, optional
        Save path.
    figsize : Tuple[int, int]
        Figure dimensions.

    Returns
    -------
    plt.Figure
        Matplotlib figure object.
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize, facecolor=COLORS["background"])

    # Scree plot
    ax1 = axes[0]
    ev = pca_results["explained_variance"]
    cumev = pca_results["cumulative_variance"]

    x = range(1, len(ev) + 1)
    ax1.bar(x, ev.values, color=COLORS["primary"], alpha=0.8, label="Individual")
    ax1.plot(x, cumev.values, color=COLORS["positive"], linewidth=2,
             marker="o", markersize=4, label="Cumulative")
    ax1.axhline(y=0.95, color=COLORS["negative"], linestyle="--",
                linewidth=1, alpha=0.7, label="95% threshold")

    ax1.set_title("Explained Variance (Scree Plot)", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Principal Component", color=COLORS["text"])
    ax1.set_ylabel("Explained Variance Ratio", color=COLORS["text"])
    ax1.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    ax1.legend(fontsize=9)
    ax1.set_facecolor(COLORS["surface"])

    # Loadings heatmap (first 3 PCs)
    ax2 = axes[1]
    loadings = pca_results["loadings"].iloc[:, :min(4, len(pca_results["loadings"].columns))]

    cmap = sns.diverging_palette(220, 10, as_cmap=True)
    sns.heatmap(
        loadings,
        ax=ax2,
        cmap=cmap,
        center=0,
        vmin=-1,
        vmax=1,
        square=False,
        linewidths=0.5,
        linecolor=COLORS["background"],
        annot=True,
        fmt=".2f",
        annot_kws={"size": 9},
    )
    ax2.set_title("PC Loadings (First 4 Components)", fontsize=12, fontweight="bold")
    ax2.set_facecolor(COLORS["surface"])

    fig.suptitle(title, fontsize=15, fontweight="bold", y=1.02, color=COLORS["text"])
    fig.tight_layout()

    _save_or_show(fig, output_path, close=False)
    return fig


# ── 8. Factor Tear Sheet ──────────────────────────────────────────────────────

def plot_factor_tearsheet(
    factor_name: str,
    returns: pd.Series,
    quantile_returns: Optional[pd.DataFrame] = None,
    ic_series: Optional[pd.Series] = None,
    output_path: Optional[str] = None,
    figsize: Tuple[int, int] = (16, 20),
) -> plt.Figure:
    """
    Generate a comprehensive single-factor tear sheet.

    Layout (6 panels):
        Row 1: Cumulative return | Drawdown
        Row 2: Rolling Sharpe | Return distribution
        Row 3: Quantile returns | Monthly IC

    Parameters
    ----------
    factor_name : str
        Factor name.
    returns : pd.Series
        Daily factor returns.
    quantile_returns : pd.DataFrame, optional
        Per-quantile portfolio returns.
    ic_series : pd.Series, optional
        Monthly IC series.
    output_path : str, optional
        Save path.
    figsize : Tuple[int, int]
        Figure dimensions.

    Returns
    -------
    plt.Figure
        Multi-panel tear sheet figure.
    """
    fig = plt.figure(figsize=figsize, facecolor=COLORS["background"])
    gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.35, wspace=0.25)

    color = _get_factor_color(factor_name)
    clean = returns.dropna()

    # ── Panel 1: Cumulative Return ────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    cumulative = (1 + clean).cumprod() - 1
    ax1.plot(cumulative.index, cumulative.values, color=color, linewidth=1.5)
    ax1.fill_between(cumulative.index, cumulative.values, 0,
                     color=color, alpha=0.1)
    ax1.axhline(y=0, color=COLORS["neutral"], linewidth=0.8, linestyle="--", alpha=0.5)
    ax1.set_title("Cumulative Return", fontsize=11, fontweight="bold")
    ax1.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    ax1.set_facecolor(COLORS["surface"])

    # ── Panel 2: Drawdown ─────────────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    cum_val = (1 + clean).cumprod()
    rolling_max = cum_val.cummax()
    drawdown = (cum_val - rolling_max) / rolling_max
    ax2.fill_between(drawdown.index, drawdown.values, 0,
                     color=COLORS["negative"], alpha=0.4)
    ax2.plot(drawdown.index, drawdown.values, color=COLORS["negative"], linewidth=1.0)
    ax2.axhline(y=0, color=COLORS["neutral"], linewidth=0.8, linestyle="-", alpha=0.5)
    ax2.set_title("Drawdown", fontsize=11, fontweight="bold")
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    ax2.set_facecolor(COLORS["surface"])

    # ── Panel 3: Rolling Sharpe ───────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, 0])
    window = min(252, len(clean) // 3)
    rolling_sharpe = (
        clean.rolling(window).mean()
        / clean.rolling(window).std()
        * np.sqrt(TRADING_DAYS_PER_YEAR)
    )
    ax3.plot(rolling_sharpe.index, rolling_sharpe.values, color=color, linewidth=1.3)
    ax3.axhline(y=0, color=COLORS["neutral"], linewidth=0.8, linestyle="--", alpha=0.7)
    ax3.axhline(y=1.0, color=COLORS["positive"], linewidth=0.6, linestyle=":", alpha=0.5)
    ax3.set_title(f"Rolling {window}-Day Sharpe Ratio", fontsize=11, fontweight="bold")
    ax3.set_facecolor(COLORS["surface"])

    # ── Panel 4: Return Distribution ──────────────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.hist(
        clean.values * 100,
        bins=80,
        color=color,
        alpha=0.7,
        edgecolor="none",
        density=True,
    )
    ax4.axvline(x=0, color=COLORS["neutral"], linewidth=0.8, linestyle="--", alpha=0.7)
    ax4.axvline(x=clean.mean() * 100, color=COLORS["positive"],
                linewidth=1.2, linestyle="-", label=f"Mean: {clean.mean()*100:.3f}%")

    # Normal distribution overlay
    x_range = np.linspace(clean.min() * 100, clean.max() * 100, 200)
    from scipy.stats import norm as scipy_norm
    ax4.plot(
        x_range,
        scipy_norm.pdf(x_range, clean.mean() * 100, clean.std() * 100),
        color=COLORS["secondary"],
        linewidth=1.2,
        linestyle="--",
        label="Normal",
    )
    ax4.set_title("Daily Return Distribution", fontsize=11, fontweight="bold")
    ax4.set_xlabel("Daily Return (%)", color=COLORS["text"])
    ax4.legend(fontsize=8)
    ax4.set_facecolor(COLORS["surface"])

    # ── Panel 5: Quantile Returns ─────────────────────────────────────────────
    ax5 = fig.add_subplot(gs[2, 0])
    if quantile_returns is not None and len(quantile_returns.columns) > 0:
        ann_q = quantile_returns.mean() * TRADING_DAYS_PER_YEAR
        q_colors = [
            COLORS["negative"] if r < 0 else COLORS["positive"]
            for r in ann_q.values
        ]
        bars = ax5.bar(
            ann_q.index, ann_q.values,
            color=q_colors, alpha=0.8,
            edgecolor=COLORS["background"], width=0.6,
        )
        for bar, val in zip(bars, ann_q.values):
            ax5.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + (0.001 if val >= 0 else -0.003),
                f"{val:.1%}",
                ha="center",
                va="bottom" if val >= 0 else "top",
                color=COLORS["text"],
                fontsize=9,
            )
    ax5.axhline(y=0, color=COLORS["neutral"], linewidth=0.8, linestyle="--")
    ax5.set_title("Annualized Return by Quantile", fontsize=11, fontweight="bold")
    ax5.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    ax5.set_facecolor(COLORS["surface"])

    # ── Panel 6: Monthly IC ───────────────────────────────────────────────────
    ax6 = fig.add_subplot(gs[2, 1])
    if ic_series is not None and len(ic_series.dropna()) > 0:
        ic_clean = ic_series.dropna()
        ic_colors = [
            COLORS["positive"] if v >= 0 else COLORS["negative"]
            for v in ic_clean.values
        ]
        ax6.bar(ic_clean.index, ic_clean.values,
                color=ic_colors, alpha=0.7, width=20)
        ax6.plot(ic_clean.index,
                 ic_clean.rolling(6, min_periods=1).mean(),
                 color=color, linewidth=1.5, label="6M Rolling Mean")
        ax6.axhline(y=0, color=COLORS["neutral"], linewidth=0.8, linestyle="--")
        ax6.axhline(y=ic_clean.mean(), color=COLORS["secondary"],
                    linewidth=1.0, linestyle=":", label=f"Mean: {ic_clean.mean():.3f}")
        ax6.legend(fontsize=8)
    else:
        ax6.text(0.5, 0.5, "IC not computed",
                 ha="center", va="center", transform=ax6.transAxes,
                 color=COLORS["neutral"], fontsize=11)
    ax6.set_title("Monthly Information Coefficient (IC)", fontsize=11, fontweight="bold")
    ax6.set_facecolor(COLORS["surface"])

    # ── Main Title ────────────────────────────────────────────────────────────
    fig.suptitle(
        f"Factor Analysis Tear Sheet: {factor_name}",
        fontsize=16,
        fontweight="bold",
        color=COLORS["text"],
        y=0.98,
    )

    _save_or_show(fig, output_path, close=False)
    return fig


# ── 9. Summary Bar Chart ──────────────────────────────────────────────────────

def plot_factor_comparison(
    metrics_df: pd.DataFrame,
    metric: str = "sharpe_ratio",
    title: Optional[str] = None,
    output_path: Optional[str] = None,
    figsize: Tuple[int, int] = (12, 5),
) -> plt.Figure:
    """
    Horizontal bar chart comparing a metric across all factors.

    Parameters
    ----------
    metrics_df : pd.DataFrame
        Metrics DataFrame (rows=factors, cols=metrics).
    metric : str
        Column name to plot.
    title : str, optional
        Plot title.
    output_path : str, optional
        Save path.
    figsize : Tuple[int, int]
        Figure dimensions.

    Returns
    -------
    plt.Figure
        Matplotlib figure object.
    """
    if metric not in metrics_df.columns:
        logger.warning(f"Metric '{metric}' not found in metrics_df.")
        return None

    data = metrics_df[metric].sort_values(ascending=True)
    colors = [
        COLORS["positive"] if v >= 0 else COLORS["negative"]
        for v in data.values
    ]

    fig, ax = plt.subplots(figsize=figsize, facecolor=COLORS["background"])
    bars = ax.barh(data.index, data.values, color=colors, alpha=0.8,
                   edgecolor=COLORS["background"], height=0.6)

    for bar, val in zip(bars, data.values):
        ax.text(
            bar.get_width() + (0.001 if val >= 0 else -0.001),
            bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}",
            va="center",
            ha="left" if val >= 0 else "right",
            color=COLORS["text"],
            fontsize=9,
        )

    ax.axvline(x=0, color=COLORS["neutral"], linewidth=0.8, linestyle="--", alpha=0.7)
    plot_title = title or f"Factor Comparison: {metric.replace('_', ' ').title()}"
    ax.set_title(plot_title, fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel(metric.replace("_", " ").title(), color=COLORS["text"])
    ax.set_facecolor(COLORS["surface"])
    fig.tight_layout()

    _save_or_show(fig, output_path, close=False)
    return fig
