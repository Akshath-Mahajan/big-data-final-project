"""Shared Matplotlib style so every notebook's charts look like one report.

    from tools import plotting as P
    P.use_style()
    fig, ax = plt.subplots(figsize=P.SIZE)
    ax.barh(names, values, color=P.BLUE)
    P.save(fig, "obj1_best_sellers")      # -> reports/figures/obj1_best_sellers.png

Bars and areas use soft fills with a charcoal border. Lines and dots use a darker
shade of the same colour, because the soft ones are too pale to read as thin lines.
"""

import matplotlib as mpl
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from tools.config import FIGURES_DIR

SIZE = (7.2, 4.0)  # every chart is one panel of this size, unless it needs more rows

INK = "#36393D"    # text and borders
INK_2 = "#5D6268"  # axis labels and notes
GRID = "#E6E6E6"

# soft fills, for bars and areas
BLUE, PEACH, GREEN = "#99CCFF", "#FFCE9F", "#B9E0A5"
YELLOW, LAVENDER, GREY = "#FFF4C3", "#E5CCFF", "#E6E6E6"

# darker shades of the same colours, for lines and dots
BLUE_LINE, PEACH_LINE, GREEN_LINE = "#2E75B6", "#D9722A", "#4E8F35"

SEASON_COLOURS = {"Winter": BLUE, "Summer": PEACH, "All-year": GREEN}

# Blue = below average, white = average, orange = above average
DIVERGING = LinearSegmentedColormap.from_list(
    "hm_diverging", [BLUE_LINE, BLUE, "#FFFFFF", PEACH, PEACH_LINE])


def use_style():
    mpl.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 220,
        "savefig.bbox": "tight",
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": INK_2,
        "axes.edgecolor": INK,
        "axes.linewidth": 1.0,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 12,
        "axes.titlecolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.prop_cycle": mpl.cycler(color=[BLUE_LINE, PEACH_LINE, GREEN_LINE]),
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.labelsize": 10.5,
        "ytick.labelsize": 10.5,
        "legend.frameon": False,
        "legend.fontsize": 10.5,
        "lines.linewidth": 2.2,
        "lines.solid_capstyle": "round",
        # the charcoal border on every bar and area
        "patch.linewidth": 1.1,
        "patch.edgecolor": INK,
        "patch.force_edgecolor": True,
    })


def save(fig, name: str):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / f"{name}.png", facecolor="white")


def pct_axis(ax, axis: str = "x", decimals: int = 0):
    fmt = mpl.ticker.PercentFormatter(xmax=1, decimals=decimals)
    (ax.xaxis if axis == "x" else ax.yaxis).set_major_formatter(fmt)


def log_index_norm(lo: float = 0.25, hi: float = 4.0):
    """Colour norm for an index centred on 1.0 (log scale, so 0.5x and 2x are equally far)."""
    return mpl.colors.LogNorm(vmin=lo, vmax=hi)


def index_heatmap(ax, matrix, row_labels, col_labels, lo=0.25, hi=4.0, annotate=False):
    """Heatmap of an index (1.0 = average) on the diverging scale; returns the image."""
    data = np.clip(np.asarray(matrix, dtype=float), lo, hi)
    im = ax.imshow(data, cmap=DIVERGING, norm=log_index_norm(lo, hi), aspect="auto")
    ax.set_xticks(range(len(col_labels)), col_labels)
    ax.set_yticks(range(len(row_labels)), row_labels)
    ax.tick_params(length=0)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    if annotate:
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                v = np.asarray(matrix, dtype=float)[i, j]
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=8.5,
                        color="white" if (v >= 2.8 or v <= 0.35) else INK)
    return im
