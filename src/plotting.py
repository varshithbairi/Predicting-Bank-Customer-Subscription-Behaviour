"""Shared chart style and helpers.

Colours follow a colour-blind-validated categorical palette used in a fixed
order, so the same entity (a model, a class, a metric) keeps the same colour in
every figure.  Every figure has a CSV twin in ``results/tables`` (the table
view of the chart).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from . import config

# --------------------------------------------------------------------------- #
# Palette
# --------------------------------------------------------------------------- #
SURFACE = "#fcfcfb"
INK = "#0b0b0b"          # titles, values
INK_2 = "#52514e"        # axis labels, legend text
MUTED = "#898781"        # tick labels, reference lines
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
DEEMPH = "#d9d8d2"       # background / de-emphasised marks

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]

# Entity -> colour (colour follows the entity, never its rank).
MODEL_COLORS = {
    "Logistic Regression": SERIES[0],
    "K-Nearest Neighbors": SERIES[1],
    "Naive Bayes": SERIES[2],
    "SVM (RBF kernel)": SERIES[3],
    "Decision Tree": SERIES[4],
    "Random Forest": SERIES[5],
    "Gradient Boosting": SERIES[6],
    "Baseline (majority class)": MUTED,
}
CLASS_COLORS = {0: SERIES[0], 1: SERIES[1]}
CLASS_NAMES = {0: "Did not subscribe", 1: "Subscribed"}
METRIC_COLORS = {"precision": SERIES[0], "recall": SERIES[1], "f1": SERIES[2]}

SEQUENTIAL = LinearSegmentedColormap.from_list(
    "seq_blue", ["#f4f8fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])
DIVERGING = LinearSegmentedColormap.from_list(
    "div_blue_red", ["#0d366b", "#2a78d6", "#9ec5f4", "#f0efec", "#f3a5a4", "#e34948", "#8f1d1c"])


def apply_style() -> None:
    """Quiet, report-ready matplotlib defaults."""
    plt.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "figure.dpi": 110,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size": 9.5,
        "text.color": INK,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.labelcolor": INK_2,
        "axes.labelsize": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "semibold",
        "axes.titlecolor": INK,
        "axes.titlelocation": "left",
        "axes.titlepad": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.7,
        "grid.linestyle": "-",
        "xtick.color": AXIS,
        "ytick.color": AXIS,
        "xtick.labelcolor": MUTED,
        "ytick.labelcolor": MUTED,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.prop_cycle": plt.cycler(color=SERIES),
        "lines.linewidth": 1.6,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "lines.markersize": 5,
        "legend.frameon": False,
        "legend.fontsize": 8.5,
        "legend.labelcolor": INK_2,
        "figure.titlesize": 12.5,
        "figure.titleweight": "semibold",
    })


def save(fig: plt.Figure, name: str, close: bool = True) -> Path:
    """Save a figure to ``results/figures/<name>.png`` and return the path."""
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = config.FIGURES_DIR / f"{name}.png"
    fig.savefig(path)
    if close:
        plt.close(fig)
    return path


def suptitle(fig: plt.Figure, title: str, subtitle: str | None = None) -> None:
    """Left-aligned figure title with an optional muted subtitle.

    Offsets are expressed in inches so spacing is identical for every figure size
    (call after ``tight_layout``).
    """
    height = fig.get_size_inches()[1]
    sub_y = 1.0 + 0.06 / height
    title_y = sub_y + (0.30 / height if subtitle else 0.0)
    fig.suptitle(title, x=0.01, y=title_y, ha="left", va="bottom", color=INK)
    if subtitle:
        fig.text(0.01, sub_y, subtitle, ha="left", va="bottom", color=INK_2, fontsize=9.5)


def thousands(ax: plt.Axes, axis: str = "x") -> None:
    """Format tick labels with thousands separators (10,000)."""
    from matplotlib.ticker import FuncFormatter
    fmt = FuncFormatter(lambda v, _: f"{v:,.0f}")
    (ax.xaxis if axis == "x" else ax.yaxis).set_major_formatter(fmt)


def hbar(ax: plt.Axes, labels, values, color: str = SERIES[0], fmt: str = "{:.2f}",
         label_values: bool = True, xerr=None) -> None:
    """Horizontal bar chart (largest at top) with values at the bar tips."""
    y = np.arange(len(labels))[::-1]
    ax.barh(y, values, height=0.62, color=color, xerr=xerr,
            error_kw={"ecolor": INK_2, "elinewidth": 0.8, "capsize": 0})
    ax.set_yticks(y, labels)
    ax.tick_params(axis="y", length=0, labelcolor=INK_2)
    ax.grid(axis="y", visible=False)
    if label_values:
        span = max(np.nanmax(np.abs(values)), 1e-12)
        for yi, v in zip(y, values):
            ax.text(v + span * 0.01, yi, fmt.format(v), va="center", ha="left", fontsize=8, color=INK_2)


def grouped_hbar(ax: plt.Axes, categories, series: dict[str, np.ndarray], colors: dict[str, str],
                 labels: dict[str, str] | None = None, fmt: str | None = "{:.2f}") -> None:
    """Grouped horizontal bars: one group per category, one bar per series.

    Bars inside a group are separated by a thin surface-coloured gap.
    """
    n = len(series)
    height = min(0.8 / n, 0.3)
    y0 = np.arange(len(categories))[::-1]
    for i, (key, values) in enumerate(series.items()):
        offset = (n - 1) / 2 * height - i * height
        ax.barh(y0 + offset, values, height=height, color=colors[key], edgecolor=SURFACE, linewidth=1.0,
                label=(labels or {}).get(key, key))
        if fmt:
            for yi, v in zip(y0 + offset, values):
                ax.text(v + 0.005, yi, fmt.format(v), va="center", ha="left", fontsize=7, color=INK_2)
    ax.set_yticks(y0, categories)
    ax.tick_params(axis="y", length=0, labelcolor=INK_2)
    ax.grid(axis="y", visible=False)


def dot_plot(ax: plt.Axes, categories, series: dict[str, np.ndarray], colors: dict[str, str],
             labels: dict[str, str] | None = None) -> None:
    """Cleveland dot plot - for scores whose axis does not start at zero (e.g. ROC-AUC).

    Each row shows one dot per series joined by a thin connector, so the gap
    between series is easy to read.  Series are nudged vertically so equal
    values never hide each other.
    """
    y = np.arange(len(categories))[::-1]
    stacked = np.vstack(list(series.values()))
    ax.hlines(y, np.nanmin(stacked, axis=0), np.nanmax(stacked, axis=0), color=DEEMPH, linewidth=2.0, zorder=1)
    offsets = np.linspace(0.13, -0.13, len(series)) if len(series) > 1 else [0.0]
    for (key, values), dy in zip(series.items(), offsets):
        ax.scatter(values, y + dy, s=52, color=colors[key], edgecolor=SURFACE, linewidth=1.5, zorder=3,
                   label=(labels or {}).get(key, key))
    ax.set_yticks(y, categories)
    ax.tick_params(axis="y", length=0, labelcolor=INK_2)
    ax.grid(axis="y", visible=False)


def reference_line(ax: plt.Axes, value: float, label: str, orientation: str = "v") -> None:
    """Thin muted reference line (e.g. overall subscription rate) with a label."""
    if orientation == "v":
        ax.axvline(value, color=MUTED, linewidth=1.0, zorder=3)
        ax.text(value, 1.0, f" {label}", transform=ax.get_xaxis_transform(), va="bottom", ha="left",
                fontsize=7.5, color=MUTED)
    else:
        ax.axhline(value, color=MUTED, linewidth=1.0, zorder=3)
        ax.text(1.0, value, f"{label} ", transform=ax.get_yaxis_transform(), va="bottom", ha="right",
                fontsize=7.5, color=MUTED)


def annotate_heatmap(ax: plt.Axes, matrix: np.ndarray, fmt: str, cmap, norm) -> None:
    """Write each cell's value in white or near-black depending on the fill."""
    for (i, j), v in np.ndenumerate(matrix):
        r, g, b, _ = cmap(norm(v))
        luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b
        ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=7.5,
                color="#ffffff" if luminance < 0.5 else INK)
