"""
Shared plot styling: palette tokens and the small helpers every figure module uses.

Kept apart from the plotting functions so a new module (pairs, alpha, portfolio) can
reuse the same look without importing a plotting module it does not need.

Nothing here draws a complete figure. ``eda.py`` and ``factors.py`` import from this file
and never the other way round, so there is no import cycle.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap


# Design rules used by every module in this package:
#   - one measure per axis (no dual axes); series that need comparing are laid out as
#     small multiples or a grid instead of 8 overlapping lines
#   - signed quantities (IC, return spreads, correlation) use a diverging pair
#     (COLORS["primary"] for + and COLORS["negative"] for -) around a neutral grey
#   - text always wears an ink token, never a series colour; marks carry the colour
#   - every chart has a table twin: the notebook prints the same numbers next to it

SURFACE = "#fcfcfb"   # chart surface
INK     = "#0b0b0b"   # primary text
INK_2   = "#52514e"   # secondary text
MUTED   = "#898781"   # axis / tick labels
GRID    = "#e1e0d9"   # hairline grid
AXIS    = "#c3c2b7"   # baseline / axis rule
NEUTRAL = "#f0efec"   # diverging midpoint

# Colours that identify the train / val / test split. Taken from the dataviz reference
# palette (slots 1-3), which passes the all-pairs colour-vision-deficiency and normal-vision
# checks on a #fcfcfb surface. They are NOT taken from config.COLORS on purpose:
# COLORS["primary"] (#3d9dfc) and COLORS["secondary"] (#d852fa) are only 1.3 delta-E apart
# under deuteranopia, i.e. the same colour to roughly 1 in 20 men.
SPLIT_COLORS = {"train": "#2a78d6", "val": "#eb6834", "test": "#1baf7a"}


def style_axes(ax, grid_axis: str = "y") -> None:
    """Recessive chrome: no top/right spines, hairline solid grid, muted ticks."""
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=MUTED, labelsize=8, length=3, width=0.8)
    ax.grid(axis=grid_axis, color=GRID, lw=0.6, ls="-")
    ax.set_axisbelow(True)


def signed(value: float, digits: int = 1) -> str:
    """Signed fixed-point text with a real minus sign and no negative zero ("-0.0" -> "+0.0")."""
    return format(round(float(value), digits) + 0.0, f"+.{digits}f").replace("-", "−")


def panel_title(ax, left: str, right: str | None = None) -> None:
    """Factor name on the left in ink, a one-line statistic on the right in secondary ink."""
    ax.set_title(left, loc="left", fontsize=9.5, fontweight="bold", color=INK, pad=6)
    if right:
        ax.set_title(right, loc="right", fontsize=8, color=INK_2, pad=6)


def figure_header(fig, title: str, subtitle: str | None = None) -> None:
    """Left-aligned figure title + one-line reading instruction."""
    fig.text(0.012, 0.985, title, ha="left", va="top", fontsize=12, fontweight="bold", color=INK)
    if subtitle:
        fig.text(0.012, 0.945, subtitle, ha="left", va="top", fontsize=8.5, color=INK_2)


def diverging_cmap(colors: dict) -> LinearSegmentedColormap:
    """negative colour -> neutral grey -> primary colour, equal arms."""
    return LinearSegmentedColormap.from_list("factor_diverging", [colors["negative"], NEUTRAL, colors["primary"]])


def ink_for(rgba) -> str:
    """White or ink, whichever has the higher WCAG contrast on this fill."""
    lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in rgba[:3]]
    lum = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
    contrast_white = 1.05 / (lum + 0.05)
    contrast_ink = (lum + 0.05) / 0.0533      # luminance of #0b0b0b is ~0.0033
    return "white" if contrast_white > contrast_ink else INK


def grid_axes(n: int, ncols: int, panel_w: float, panel_h: float, top: float = 0.9, **kw):
    """Small-multiples grid; returns (fig, flat list of the n used axes). Unused cells are hidden."""
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(panel_w * ncols, panel_h * nrows + top), squeeze=False, **kw)
    fig.patch.set_facecolor(SURFACE)
    flat = list(axes.ravel())
    for ax in flat[n:]:
        ax.set_visible(False)
    return fig, flat[:n]