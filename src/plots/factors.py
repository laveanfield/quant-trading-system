"""Factor-research plots: rolling IC, IC decay, quantile returns, turnover, and splits.

Factor correlation and IC by split charts are also provided.

Design rules (shared with every other module through ``style.py``):
  - one measure per axis (no dual axes); factors that need comparing are laid out as small
    multiples or a grid instead of 8 overlapping lines
  - signed quantities (IC, return spreads, correlation) use a diverging pair
    (COLORS["primary"] for + and COLORS["negative"] for -) around a neutral grey
  - text always wears an ink token, never a series colour; marks carry the colour
  - every chart has a table twin: the notebook prints the same numbers next to it
"""

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

from src.plots.style import (
    AXIS,
    INK_2,
    MUTED,
    SPLIT_COLORS,
    SURFACE,
    diverging_cmap,
    figure_header,
    grid_axes,
    ink_for,
    panel_title,
    signed,
    style_axes,
)


def plot_rolling_ic(
    ic: pd.DataFrame,
    colors: dict,
    window: int = 63,
    horizon: int = 1,
    split_ends: dict | None = None,
    ncols: int = 2,
) -> plt.Figure:
    """Rolling mean of the daily rank IC, one small panel per factor.

    The line answers "is this factor working NOW, or did it work once": a factor
    whose IC sits above zero in every year is a different animal from one whose
    full-sample average comes from a single good stretch. The grey band is the
    +-2 standard-error range of a ``window``-day mean when the true IC is zero, so
    a stretch where the line leaves the band is distinguishable from noise and a
    stretch inside it is not. All panels share both axes, so a weak factor looks
    weak.

    Args:
        ic (pd.DataFrame): Daily IC, dates x factors (one column per factor).
        colors (dict): Requires "primary", "negative".
        window (int, optional): Rolling window in days. Defaults to 63 (~1 quarter).
        horizon (int, optional): Forward-return horizon the IC was measured against.
            Overlapping windows make the rolling mean noisier by ~sqrt(horizon), and
            the band is widened to match. Defaults to 1.
        split_ends (dict | None, optional): label -> date, drawn as thin vertical
            rules, e.g. ``{"train end": TRAIN_END}``. Defaults to None.
        ncols (int, optional): Panels per row. Defaults to 2.

    Returns:
        plt.Figure: The matplotlib Figure object containing the plots.
    """
    names = list(ic.columns)
    fig, axes = grid_axes(len(names), ncols, panel_w=6.0, panel_h=2.15, sharex=True, sharey=True)

    for k, (ax, name) in enumerate(zip(axes, names)):
        s = ic[name].dropna()
        roll = s.rolling(window).mean().dropna()
        band = 2 * s.std() * np.sqrt(horizon / window)

        style_axes(ax)
        ax.fill_between(roll.index, -band, band, color=MUTED, alpha=0.16, lw=0)
        ax.axhline(0, color=AXIS, lw=0.9)
        ax.fill_between(
            roll.index,
            0,
            roll.to_numpy(),
            where=roll.to_numpy() >= 0,
            interpolate=True,
            color=colors["primary"],
            alpha=0.14,
            lw=0,
        )
        ax.fill_between(
            roll.index,
            0,
            roll.to_numpy(),
            where=roll.to_numpy() < 0,
            interpolate=True,
            color=colors["negative"],
            alpha=0.14,
            lw=0,
        )
        ax.plot(
            roll.index, roll.to_numpy(), color=colors["primary"], lw=1.5, solid_capstyle="round"
        )

        for label, date in (split_ends or {}).items():
            ax.axvline(pd.Timestamp(date), color=AXIS, lw=0.8)
            if k < ncols:
                ax.annotate(
                    f" {label}",
                    xy=(pd.Timestamp(date), 1.0),
                    xycoords=("data", "axes fraction"),
                    ha="left",
                    va="top",
                    fontsize=7,
                    color=MUTED,
                )

        ax.xaxis.set_major_locator(mdates.YearLocator(2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        panel_title(ax, name, f"mean IC {signed(s.mean(), 3)}")
        if k % ncols == 0:
            ax.set_ylabel("rolling rank IC", fontsize=8, color=MUTED)

    figure_header(
        fig,
        "Rolling information coefficient",
        f"{window}-day rolling mean of the daily rank IC (forward horizon {horizon}d). "
        f"Grey band = ±2 s.e. when the true IC is zero.",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))

    return fig


def plot_ic_decay(
    mean_ic: pd.DataFrame,
    t_stat: pd.DataFrame,
    colors: dict,
    t_threshold: float = 2.0,
) -> plt.Figure:
    """Heatmap of mean rank IC by factor (rows) and forward horizon (columns).

    Reads as a signal's "half-life": a short-term reversal factor lights up at
    1-5 days and fades or flips sign beyond a month; a momentum factor is weak at
    1 day and strengthens with the horizon. The horizon where a factor peaks is
    the horizon its label and its rebalancing frequency should be built around.
    Bold cells have an overlap-adjusted |t| above the threshold, so a pretty
    number that is statistically indistinguishable from zero is not bold.

    Args:
        mean_ic (pd.DataFrame): Mean IC, factors x horizons (e.g. the ``mean_ic``
            column of ``factors.ic_decay`` stacked per factor).
        t_stat (pd.DataFrame): Newey-West t-stat, same shape as ``mean_ic``.
        colors (dict): Requires "primary", "negative".
        t_threshold (float, optional): |t| above which a cell is set in bold.
            Defaults to 2.0.

    Returns:
        plt.Figure: The matplotlib Figure object containing the plot.
    """
    data = mean_ic.to_numpy(dtype=float)
    bold = np.abs(t_stat.reindex_like(mean_ic).to_numpy(dtype=float)) >= t_threshold
    nrow, ncol = data.shape

    vmax = np.nanmax(np.abs(data)) if np.isfinite(data).any() else 1.0
    vmax = vmax if vmax > 0 else 1.0
    cmap = diverging_cmap(colors)

    fig, ax = plt.subplots(figsize=(1.05 * ncol + 3.4, 0.5 * nrow + 2.1))
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    mesh = ax.pcolormesh(
        np.arange(ncol + 1),
        np.arange(nrow + 1),
        np.ma.masked_invalid(data),
        cmap=cmap,
        vmin=-vmax,
        vmax=vmax,
        edgecolors=SURFACE,
        linewidth=2,
    )
    ax.set_ylim(nrow, 0)
    ax.set_xticks(np.arange(ncol) + 0.5)
    ax.set_xticklabels([f"{h}d" for h in mean_ic.columns], fontsize=9, color=INK_2)
    ax.set_yticks(np.arange(nrow) + 0.5)
    ax.set_yticklabels(mean_ic.index, fontsize=9, color=INK_2)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_xlabel("forward return horizon", fontsize=8.5, color=MUTED)

    norm = plt.Normalize(-vmax, vmax)
    for i in range(nrow):
        for j in range(ncol):
            if np.isfinite(data[i, j]):
                ax.text(
                    j + 0.5,
                    i + 0.5,
                    signed(100 * data[i, j], 1),
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    fontweight="bold" if bold[i, j] else "normal",
                    color=ink_for(cmap(norm(data[i, j]))),
                )

    cbar = fig.colorbar(mesh, ax=ax, fraction=0.035, pad=0.02, aspect=16)
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(colors=MUTED, labelsize=8, length=0)
    cbar.formatter = FuncFormatter(lambda v, _: signed(100 * v, 0))
    cbar.update_ticks()
    cbar.set_label("mean rank IC × 100", fontsize=8, color=MUTED)

    figure_header(
        fig,
        "IC decay by forward horizon",
        f"Cell = mean rank IC × 100.  Bold = |t| ≥ {t_threshold:g} (Newey-West, overlap-adjusted).",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.9))

    return fig


def plot_quantile_returns(
    qr_mean: pd.DataFrame,
    spreads: pd.DataFrame,
    colors: dict,
    horizon: int = 1,
    ncols: int = 4,
) -> plt.Figure:
    """Mean forward return per factor quantile, one small panel per factor.

    A factor is worth something when the bars climb from Q1 to Qn like a staircase.
    A top bar that towers over a flat middle is one extreme bucket, not a ranking
    signal, and a spread that lives entirely in Q1 is a short-only story. Returns
    are shown relative to the equal-weight average of all quantiles on the same day,
    which removes the market drift (otherwise every bar is positive in a bull
    market and the comparison is unreadable). All panels share the y-axis.

    Args:
        qr_mean (pd.DataFrame): Factors x quantiles (Q1..Qn): mean annualised return
            in excess of the cross-quantile average, as a fraction (0.05 = 5% p.a.).
        spreads (pd.DataFrame): Factors x ["spread", "t_stat"]: the top-minus-bottom
            spread and its overlap-adjusted t-stat (``factors.quantile_spread_summary``).
        colors (dict): Requires "primary".
        horizon (int, optional): Horizon used for the forward returns; only shown in
            the header. Defaults to 1.
        ncols (int, optional): Panels per row. Defaults to 4.

    Returns:
        plt.Figure: The matplotlib Figure object containing the plots.
    """
    names = list(qr_mean.index)
    n_q = qr_mean.shape[1]
    vals = qr_mean.to_numpy(dtype=float)
    lim = 1.25 * float(np.nanmax(np.abs(vals))) * 100 if np.isfinite(vals).any() else 1.0
    lim = lim if lim > 0 else 1.0
    fig, axes = grid_axes(len(names), ncols, panel_w=3.2, panel_h=2.3, sharey=True)

    for k, (ax, name) in enumerate(zip(axes, names)):
        style_axes(ax)
        ax.bar(
            np.arange(n_q),
            100 * qr_mean.loc[name].to_numpy(dtype=float),
            width=0.6,
            color=colors["primary"],
        )
        ax.axhline(0, color=AXIS, lw=0.9)
        ax.set_ylim(-lim, lim)
        ax.set_xticks(np.arange(n_q))
        ax.set_xticklabels(qr_mean.columns, fontsize=8)

        sp = spreads.loc[name]
        panel_title(
            ax,
            name,
            (
                f"{qr_mean.columns[-1]} − {qr_mean.columns[0]} "
                f"{signed(100 * sp['spread'], 1)}%  (t {signed(sp['t_stat'], 1)})"
            ),
        )
        if k % ncols == 0:
            ax.set_ylabel("excess return (% p.a.)", fontsize=8, color=MUTED)

    figure_header(
        fig,
        "Return by factor quantile",
        (
            f"{qr_mean.columns[0]} = lowest factor score, {qr_mean.columns[-1]} = highest. "
            f"Mean {horizon}d-forward return minus the average of all quantiles that day, "
            "annualised. Title = top-minus-bottom spread."
        ),
    )
    fig.tight_layout(rect=(0, 0, 1, 0.9))

    return fig


def plot_factor_turnover(turnover: pd.Series, colors: dict, n_quantiles: int = 5) -> plt.Figure:
    """Average daily turnover of each factor's top quantile, as a sorted bar chart.

    A factor with a real but small edge can be worthless after costs if the book
    keeps turning over. Turnover is two-sided (entries plus exits over names held):
    0 means nothing changes, 2.0 means the whole top quantile was replaced, and the
    vertical rule marks a random re-draw (``2 * (1 - 1/n_quantiles)``, 1.6 for
    quintiles), i.e. a factor with no persistence at all at this frequency. The
    typical holding period is about ``2 / turnover`` days; it is printed at the end
    of each bar.

    Args:
        turnover (pd.Series): Mean top-quantile turnover per factor (from
            ``factors.factor_turnover(...).mean()``).
        colors (dict): Requires "primary".
        n_quantiles (int, optional): Quantile count used to compute the turnover;
            only positions the random-re-draw rule. Defaults to 5.

    Returns:
        plt.Figure: The matplotlib Figure object containing the plot.
    """
    s = turnover.sort_values()
    n = len(s)
    random_redraw = 2 * (1 - 1 / n_quantiles)

    fig, ax = plt.subplots(figsize=(8.5, 0.42 * n + 1.8))
    fig.patch.set_facecolor(SURFACE)
    style_axes(ax, grid_axis="x")
    ax.barh(np.arange(n), s.to_numpy(), height=0.5, color=colors["primary"])
    ax.set_yticks(np.arange(n))
    ax.set_yticklabels(s.index, fontsize=9, color=INK_2)
    ax.tick_params(axis="y", length=0)

    xmax = float(s.max()) if n else 1.0
    ax.set_xlim(0, max(xmax * 1.55, random_redraw * 1.12))
    ax.axvline(random_redraw, color=MUTED, lw=0.9)
    ax.annotate(
        "random re-draw",
        xy=(random_redraw, 1.0),
        xycoords=("data", "axes fraction"),
        ha="right",
        va="bottom",
        fontsize=7.5,
        color=MUTED,
        xytext=(-3, 2),
        textcoords="offset points",
    )
    for i, v in enumerate(s.to_numpy()):
        hold = f"holds ~{2 / v:.0f} d" if v > 0.002 else "static"
        ax.text(
            v + 0.012 * xmax,
            i,
            f"{v:.3f}   {hold}",
            va="center",
            ha="left",
            fontsize=8.5,
            color=INK_2,
        )

    ax.set_xlabel(
        "two-sided top-quantile turnover  "
        "(entries + exits ÷ names held;  2.0 = whole book replaced)",
        fontsize=8.5,
        color=MUTED,
    )
    figure_header(
        fig, "Factor turnover", "How fast the long leg changes. Shorter bar = cheaper to hold."
    )
    fig.tight_layout(rect=(0, 0, 1, 0.9))

    return fig


def plot_factor_correlation(corr: pd.DataFrame, colors: dict) -> plt.Figure:
    """Lower-triangle heatmap of the average daily cross-sectional rank correlation between factors.

    Two factors that rank the stocks the same way carry the same information, so
    stacking them in a model or a composite adds weight, not diversification. The scale
    is fixed to [-1, 1] so a +0.2 cell is visibly weak instead of being stretched to look
    strong.

    Args:
        corr (pd.DataFrame): Square factor x factor matrix from
            ``factors.factor_correlation_matrix``.
        colors (dict): Requires "primary", "negative".

    Returns:
        plt.Figure: The matplotlib Figure object containing the plot.
    """
    n = len(corr)
    data = corr.to_numpy(dtype=float).copy()
    data[np.triu_indices(n)] = np.nan  # keep strictly-lower triangle
    data = data[1:, :-1]  # drop the all-empty first row and last column
    rows, cols = list(corr.index[1:]), list(corr.columns[:-1])
    cmap = diverging_cmap(colors)

    fig, ax = plt.subplots(figsize=(0.78 * len(cols) + 3.6, 0.62 * len(rows) + 2.0))
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    mesh = ax.pcolormesh(
        np.arange(len(cols) + 1),
        np.arange(len(rows) + 1),
        np.ma.masked_invalid(data),
        cmap=cmap,
        vmin=-1,
        vmax=1,
        edgecolors=SURFACE,
        linewidth=2,
    )
    ax.set_ylim(len(rows), 0)
    ax.set_xticks(np.arange(len(cols)) + 0.5)
    ax.set_xticklabels(cols, rotation=35, ha="right", fontsize=9, color=INK_2)
    ax.set_yticks(np.arange(len(rows)) + 0.5)
    ax.set_yticklabels(rows, fontsize=9, color=INK_2)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)

    norm = plt.Normalize(-1, 1)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            if np.isfinite(data[i, j]):
                ax.text(
                    j + 0.5,
                    i + 0.5,
                    signed(data[i, j], 2),
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    color=ink_for(cmap(norm(data[i, j]))),
                )

    cbar = fig.colorbar(mesh, ax=ax, fraction=0.04, pad=0.02, aspect=16)
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(colors=MUTED, labelsize=8, length=0)
    cbar.set_label("rank correlation", fontsize=8, color=MUTED)

    figure_header(
        fig,
        "Factor overlap",
        "Average daily cross-sectional rank correlation between factor scores.",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.9))

    return fig


def plot_ic_by_split(
    table: pd.DataFrame,
    colors: dict,
    splits: tuple = ("train", "val"),
    split_colors: dict | None = None,
    order: list | None = None,
) -> plt.Figure:
    """Mean IC per factor with +-2 s.e. whiskers, one marker per data split.

    The stability check: a factor that is positive in train and negative (or
    indistinguishable from zero) in validation is a regime bet, not a signal. Look
    for markers of every colour on the same side of zero with whiskers that exclude it.
    Pass only ("train", "val") while selecting factors; the test split should stay
    out of any decision until the final report.

    Args:
        table (pd.DataFrame): Output of ``factors.ic_by_split``: MultiIndex
            (factor, split) with columns ``mean_ic`` and ``ic_se``.
        colors (dict): Unused for marks; kept so every plot takes the same project
            colour dict.
        splits (tuple, optional): Splits to draw, in order. Defaults to ("train", "val").
        split_colors (dict | None, optional): split -> hex. Defaults to ``SPLIT_COLORS``.
        order (list | None, optional): Factor names, top to bottom. Defaults to the
            order in which factors first appear in ``table``.

    Returns:
        plt.Figure: The matplotlib Figure object containing the plot.
    """
    split_colors = split_colors or SPLIT_COLORS
    factors = (
        list(order)
        if order is not None
        else list(dict.fromkeys(table.index.get_level_values("factor")))
    )
    present = [s for s in splits if s in set(table.index.get_level_values("split"))]
    m = len(present)

    fig, ax = plt.subplots(figsize=(8.8, 0.62 * len(factors) + 2.0))
    fig.patch.set_facecolor(SURFACE)
    style_axes(ax, grid_axis="y")
    ax.axvline(0, color=AXIS, lw=0.9)

    for k, split in enumerate(present):
        offset = (k - (m - 1) / 2) * 0.24
        xs, ys, es = [], [], []
        for i, name in enumerate(factors):
            if (name, split) not in table.index:
                continue
            row = table.loc[(name, split)]
            xs.append(row["mean_ic"])
            ys.append(i + offset)
            es.append(2 * row["ic_se"])
        ax.hlines(
            ys,
            np.array(xs) - np.array(es),
            np.array(xs) + np.array(es),
            color=split_colors[split],
            lw=1.6,
            zorder=2,
        )
        ax.scatter(
            xs,
            ys,
            s=52,
            color=split_colors[split],
            edgecolors=SURFACE,
            linewidths=1.5,
            zorder=3,
            label=split,
        )

    ax.set_yticks(np.arange(len(factors)))
    ax.set_yticklabels(factors, fontsize=9, color=INK_2)
    ax.set_ylim(len(factors) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("mean rank IC  (whiskers = ±2 s.e., overlap-adjusted)", fontsize=8.5, color=MUTED)
    leg = ax.legend(
        loc="lower right",
        bbox_to_anchor=(1.0, 1.0),
        ncol=m,
        frameon=False,
        fontsize=8.5,
        handletextpad=0.3,
        columnspacing=1.2,
        borderaxespad=0.2,
    )
    for text in leg.get_texts():
        text.set_color(INK_2)

    figure_header(
        fig,
        "Does the signal survive across splits?",
        (
            "Same sign and whiskers clear of zero in every split = stable. "
            "Different signs = regime-dependent."
        ),
    )
    fig.tight_layout(rect=(0, 0, 1, 0.9))

    return fig
