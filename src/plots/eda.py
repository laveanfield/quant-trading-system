"""Reusable plotting functions."""

from collections.abc import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.graphics.tsaplots import plot_acf


def plot_return_distribution(returns: pd.Series, colors: dict) -> plt.Figure:
    """Plots a histogram of returns compared to a normal distribution fit.

    Useful for observing fat tails and skewness by comparing the empirical distribution with
    a normal distribution having the same mean and standard deviation.

    Args:
        returns (pd.Series): A pandas Series of returns.
        colors (dict): A dictionary containing color codes (requires "primary"
            and "negative" keys).

    Returns:
        plt.Figure: The matplotlib Figure object containing the plot.
    """
    fig, ax = plt.subplots(figsize=(12, 6))

    ax.hist(returns, bins=80, density=True, alpha=0.6, color=colors["primary"], label="empirical")
    x = np.linspace(returns.min(), returns.max(), 200)
    ax.plot(
        x,
        stats.norm.pdf(x, returns.mean(), returns.std()),
        color=colors["negative"],
        lw=2,
        label="fitted normal",
    )

    ax.set_title("Log return distribution vs normal fit")
    ax.legend()

    return fig


def plot_correlation_heatmap(
    returns_df: pd.DataFrame, cluster: bool = True, annotate: bool | None = None
) -> plt.Figure:
    """Plots a correlation heatmap of returns between different tickers.

    This function calculates the Pearson correlation matrix from a returns DataFrame and
    visualizes it as a heatmap. It supports hierarchical clustering to group highly correlated
    tickers together, making it easier to identify sector or factor blocks rather than a
    randomized alphabetical order.

    Args:
        returns_df (pd.DataFrame): DataFrame containing returns data (columns are tickers).
        cluster (bool, optional): If True, reorders tickers using hierarchical clustering based on
            the distance metric `1 - |corr|`. Defaults to True.
        annotate (bool | None, optional): Whether to annotate each cell with its correlation value.
            If None, it automatically evaluates to True when the number of tickers is <= 15. This
            avoids overlapping and unreadable text for large matrices. Defaults to None.

    Returns:
        plt.Figure: The Matplotlib Figure object containing the generated heatmap.
    """
    corr = returns_df.corr()
    n = len(corr)

    if cluster and n > 2:
        from scipy.cluster.hierarchy import dendrogram, linkage
        from scipy.spatial.distance import squareform

        dist = (1 - corr.abs()).to_numpy(copy=True)
        np.fill_diagonal(dist, 0)
        dist = (dist + dist.T) / 2  # Force absolute symmetry to avoid float inaccuracies
        condensed = squareform(dist, checks=False)
        order = dendrogram(linkage(condensed, method="average"), no_plot=True)["leaves"]
        corr = corr.iloc[order, order]

    if annotate is None:
        annotate = n <= 15

    side = max(5, min(18, n * 0.28))
    fig, ax = plt.subplots(figsize=(side, side * 0.85))
    im = ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r")

    fontsize = 9 if n <= 20 else max(3, 180 / n)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(corr.columns, rotation=90, fontsize=fontsize)
    ax.set_yticklabels(corr.columns, fontsize=fontsize)

    if annotate:
        for i in range(n):
            for j in range(n):
                ax.text(
                    j,
                    i,
                    f"{corr.iloc[i, j]:.2f}",
                    ha="center",
                    va="center",
                    color="white" if abs(corr.iloc[i, j]) > 0.6 else "black",
                    fontsize=8,
                )

    fig.colorbar(im, ax=ax, label="Pearson correlation", shrink=0.8)
    suffix = " (clustered)" if cluster else ""
    ax.set_title(f"Return correlation between {n} tickers{suffix}")
    fig.tight_layout()
    return fig


def plot_outlier_zscore(returns: pd.Series, colors: dict, z_thresh: float = 3.0) -> plt.Figure:
    """Marks days where the return's |z-score| > z_thresh on a timeline.

    Args:
        returns (pd.Series): A pandas Series of returns.
        colors (dict): A dictionary containing color codes (requires "gray" and "negative" keys).
        z_thresh (float, optional): The z-score threshold for defining an outlier. Defaults to 3.0.

    Returns:
        plt.Figure: The matplotlib Figure object containing the plot.
    """
    z = (returns - returns.mean()) / returns.std()
    outliers = returns[z.abs() > z_thresh]

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.plot(returns.index, returns.values, color=colors["gray"], alpha=0.6, lw=0.8, label="return")
    ax.scatter(
        outliers.index,
        outliers.values,
        color=colors["negative"],
        zorder=5,
        label=f"|z| > {z_thresh} ({len(outliers)} days, {len(outliers) / len(returns) * 100:.1f}%)",
    )

    ax.axhline(0, color="black", lw=0.5)
    ax.set_title(f"Return outliers by z-score (threshold {z_thresh})")
    ax.legend()

    return fig


def plot_rolling_volatility(
    returns: pd.Series, colors: dict, window: int = 21, periods_per_year: int = 252
) -> plt.Figure:
    """Plots rolling annualized volatility.

    Allows visualizing volatility clustering and regime changes over time, rather than relying on
    a single average number.

    Args:
        returns (pd.Series): A pandas Series of returns.
        colors (dict): A dictionary containing color codes (requires "secondary" and "gray" keys).
        window (int, optional): Rolling window size in days. Defaults to 21.
        periods_per_year (int, optional): Number of trading periods in a year for annualization.
            Defaults to 252.

    Returns:
        plt.Figure: The matplotlib Figure object containing the plot.
    """
    roll_vol = returns.rolling(window).std() * np.sqrt(periods_per_year)

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.plot(roll_vol.index, roll_vol.values, color=colors["secondary"])
    ax.axhline(
        roll_vol.mean(),
        color=colors["gray"],
        ls="--",
        lw=1,
        label=f"average = {roll_vol.mean():.2f}",
    )

    ax.set_title(f"Rolling {window}-day annualized volatility")
    ax.set_ylabel("Volatility (annualized)")
    ax.legend()

    return fig


def plot_acf_comparison(returns: pd.Series, colors: dict, lags: int = 30) -> plt.Figure:
    """Plots the Autocorrelation Function (ACF) of returns vs squared returns.

    Returns typically exhibit almost no autocorrelation (weak-form efficiency), but squared returns
    OFTEN show clear positive autocorrelation. This indicates volatility clustering and is the
    reason returns shouldn't be assumed perfectly i.i.d. when annualizing the Sharpe ratio.

    Args:
        returns (pd.Series): A pandas Series of returns.
        colors (dict): A dictionary containing color codes (requires "primary" and "negative" keys).
        lags (int, optional): Number of lags to include in the ACF plot. Defaults to 30.

    Returns:
        plt.Figure: The matplotlib Figure object containing the plots.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))

    plot_acf(returns, lags=lags, ax=axes[0], color=colors["primary"])
    axes[0].set_title("ACF(return)")

    plot_acf(returns**2, lags=lags, ax=axes[1], color=colors["negative"])
    axes[1].set_title("ACF(return^2) - volatility clustering")

    fig.tight_layout()

    return fig


def plot_universe_acf_comparison(
    returns_df: pd.DataFrame, colors: dict, lags: int = 30
) -> plt.Figure:
    """Plots universe-wide raw vs. squared-return autocorrelation across all tickers.

    Compares the cross-sectional distribution of lag-1 autocorrelation magnitude and the
    universe-mean ACF curve over multiple lags to separate negligible linear return
    predictability from persistent volatility clustering.

    Args:
        returns_df (pd.DataFrame): Wide DataFrame of daily returns (dates x tickers).
        colors (dict): Dictionary of theme colors (requires "primary", "negative", and "gray").
        lags (int, optional): Number of lags to include in the mean ACF curve. Defaults to 30.

    Returns:
        plt.Figure: The matplotlib Figure object containing the two-panel comparison plot.
    """
    n_tickers = returns_df.shape[1]
    wn_bound = 1.96 / np.sqrt(len(returns_df))
    acf1_ret = returns_df.apply(lambda s: s.autocorr(lag=1)).abs()
    acf1_ret2 = returns_df.apply(lambda s: (s**2).autocorr(lag=1))

    lag_grid = np.arange(1, lags + 1)
    mean_acf_ret = np.array(
        [returns_df.apply(lambda s: s.autocorr(lag=int(k))).mean() for k in lag_grid]
    )
    mean_acf_ret2 = np.array(
        [returns_df.apply(lambda s: (s**2).autocorr(lag=int(k))).mean() for k in lag_grid]
    )

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    bins = np.linspace(0, max(float(acf1_ret2.max()), 0.55), 28)
    axes[0].hist(
        acf1_ret,
        bins=bins,
        alpha=0.65,
        color=colors["primary"],
        label=f"|ACF1(r)|  median = {acf1_ret.median():.3f}",
    )
    axes[0].hist(
        acf1_ret2,
        bins=bins,
        alpha=0.65,
        color=colors["negative"],
        label=f"ACF1(r^2) median = {acf1_ret2.median():.3f}",
    )
    axes[0].axvline(
        wn_bound,
        color=colors["gray"],
        ls="--",
        lw=1.2,
        label=f"95% noise bound ({wn_bound:.3f})",
    )
    axes[0].set_title(f"Lag-1 effect size across all {n_tickers} tickers: raw return vs. r^2")
    axes[0].set_xlabel("Autocorrelation magnitude")
    axes[0].set_ylabel("Number of tickers")
    axes[0].legend(frameon=False, fontsize=8.5)
    axes[0].grid(alpha=0.25)

    axes[1].axhspan(
        -wn_bound,
        wn_bound,
        color=colors["gray"],
        alpha=0.15,
        label=f"95% white-noise band (+/-{wn_bound:.3f})",
    )
    axes[1].axhline(0.0, color="black", lw=0.7)
    axes[1].plot(
        lag_grid,
        mean_acf_ret,
        marker="o",
        ms=3.5,
        lw=1.4,
        color=colors["primary"],
        label="Universe mean ACF(r)",
    )
    axes[1].plot(
        lag_grid,
        mean_acf_ret2,
        marker="s",
        ms=3.5,
        lw=1.4,
        color=colors["negative"],
        label="Universe mean ACF(r^2)",
    )
    axes[1].set_title(f"Mean ACF across all {n_tickers} tickers (lags 1-{lags})")
    axes[1].set_xlabel("Lag (trading days)")
    axes[1].set_ylabel("Mean autocorrelation")
    axes[1].legend(frameon=False, fontsize=8.5)
    axes[1].grid(alpha=0.25)

    fig.tight_layout()

    return fig


def plot_time_split(
    train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame, price_col: str, colors: dict
) -> plt.Figure:
    """Visualizes the time-based data split.

    Shows 3 non-overlapping regions over time (train, validation, and test).

    Args:
        train (pd.DataFrame): Training dataset.
        val (pd.DataFrame): Validation dataset.
        test (pd.DataFrame): Testing dataset.
        price_col (str): The column name representing the price to plot.
        colors (dict): A dictionary containing color codes (requires "primary", "secondary",
            and "negative" keys).

    Returns:
        plt.Figure: The matplotlib Figure object containing the plot.
    """
    fig, ax = plt.subplots(figsize=(12, 6))

    ax.plot(train.index, train[price_col], color=colors["primary"], label="train")
    ax.plot(val.index, val[price_col], color=colors["secondary"], label="val")
    ax.plot(test.index, test[price_col], color=colors["negative"], label="test")

    ax.set_title("Time-based split (train is in the past, test is in the future)")
    ax.legend()

    return fig


def plot_missing_matrix(panel: pd.DataFrame, colors: dict) -> plt.Figure:
    """Missingno-style matrix of the raw return panel.

    Rows are dates, columns are tickers, dark cells are present and light cells are missing.
    Vertical light bars at the left edge are late listings; an isolated light streak in the
    middle is the dangerous case, because a single such day is what `dropna()` charges the
    whole cross-section for.

    Args:
        panel (pd.DataFrame): Raw return panel with NaNs kept.
        colors (dict): Requires the "primary" key.

    Returns:
        plt.Figure: The matplotlib Figure object containing the plot.
    """
    from matplotlib.colors import ListedColormap

    present = panel.notna().to_numpy().astype(float)
    n = panel.shape[1]

    fig, ax = plt.subplots(figsize=(max(10, min(18, n * 0.22)), 6))
    ax.imshow(
        present,
        aspect="auto",
        interpolation="nearest",
        cmap=ListedColormap(["#f0f0f0", colors["primary"]]),
        vmin=0,
        vmax=1,
    )

    ax.set_xticks(range(n))
    ax.set_xticklabels(panel.columns, rotation=90, fontsize=max(3, 180 / n))

    tick_rows = np.linspace(0, len(panel) - 1, 8).astype(int)
    ax.set_yticks(tick_rows)
    ax.set_yticklabels([str(panel.index[i].date()) for i in tick_rows], fontsize=8)

    total_missing = int(panel.isna().sum().sum())
    ax.set_title(f"Data availability ({total_missing} missing cells, light = missing)")
    fig.tight_layout()

    return fig


def plot_pca_scree(pca: dict, colors: dict, n_show: int = 20) -> plt.Figure:
    """Scree plot with the cumulative explained-variance curve.

    The height of PC1 is the number to read: it is the share of everything that happens to the
    universe that is one common move. The dashed line marks the share each component would get
    if the tickers were independent.

    Args:
        pca (dict): Output of `diagnostics.pca_returns`.
        colors (dict): Requires "primary", "secondary" and "gray" keys.
        n_show (int, optional): Number of components to display. Defaults to 20.

    Returns:
        plt.Figure: The matplotlib Figure object containing the plot.
    """
    ratio = pca["explained_variance_ratio"].iloc[:n_show]
    cumulative = pca["cumulative"].iloc[:n_show]
    n_total = len(pca["explained_variance_ratio"])

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.bar(
        range(1, len(ratio) + 1),
        100 * ratio.to_numpy(),
        color=colors["primary"],
        label="explained variance",
    )
    ax.axhline(
        100 / n_total,
        color=colors["gray"],
        ls=":",
        lw=1,
        label=f"uncorrelated baseline ({100 / n_total:.1f}%)",
    )
    ax.set_xlabel("Principal component")
    ax.set_ylabel("Explained variance (%)")
    ax.set_xticks(range(1, len(ratio) + 1))

    twin = ax.twinx()
    twin.plot(
        range(1, len(cumulative) + 1),
        100 * cumulative.to_numpy(),
        "o-",
        color=colors["secondary"],
        lw=1.5,
    )
    twin.set_ylabel("Cumulative (%)", color=colors["secondary"])
    twin.set_ylim(0, 100)

    ax.set_title(
        f"Scree plot - PC1 (market factor) explains {100 * ratio.iloc[0]:.1f}% of {n_total} tickers"
    )
    ax.legend(loc="upper right")
    fig.tight_layout()

    return fig


def plot_pc_loadings(
    loadings: pd.DataFrame, colors: dict, component: str = "PC1", sector_map: dict | None = None
) -> plt.Figure:
    """Loadings of one principal component, ticker by ticker.

    For PC1 the loadings are effectively relative market betas. For PC2 and beyond the sign split
    is the interesting part: it usually separates two groups that move against each other, which
    is where pair candidates and cross-sectional features come from.

    Args:
        loadings (pd.DataFrame): `pca["loadings"]`, tickers x components.
        colors (dict): Requires "primary", "negative" and "gray" keys.
        component (str, optional): Which component to plot. Defaults to "PC1".
        sector_map (dict | None, optional): ticker -> sector, used to label the x-axis ticks.
            Defaults to None.

    Returns:
        plt.Figure: The matplotlib Figure object containing the plot.
    """
    series = loadings[component].sort_values()
    bar_colors = [colors["negative"] if v < 0 else colors["primary"] for v in series]

    fig, ax = plt.subplots(figsize=(max(9, len(series) * 0.24), 4.5))
    ax.bar(range(len(series)), series.to_numpy(), color=bar_colors)
    ax.axhline(0, color="black", lw=0.6)

    if sector_map:
        labels = [f"{t} ({sector_map.get(t, '?')[:4]})" for t in series.index]
    else:
        labels = list(series.index)

    ax.set_xticks(range(len(series)))
    ax.set_xticklabels(labels, rotation=90, fontsize=max(4, 170 / len(series)))
    ax.set_ylabel(f"{component} loading")
    ax.set_title(f"{component} loadings by ticker (sorted)")
    fig.tight_layout()

    return fig


def plot_correlation_dendrogram(
    linkage_matrix: np.ndarray,
    labels: Iterable[str],
    colors: dict,
    sector_map: dict | None = None,
    color_threshold: float | None = None,
) -> plt.Figure:
    """Dendrogram over the Mantegna correlation distance.

    Merge height is distance, so the lower two tickers join, the more tightly they move
    together. Reading it against the declared sectors is the point: branches that mix
    sectors are telling you the sector label is not what drives the co-movement.

    Args:
        linkage_matrix (np.ndarray): Output of `diagnostics.correlation_linkage`.
        labels (Iterable[str]): Ticker labels in linkage order.
        colors (dict): Requires the "gray" key.
        sector_map (dict | None, optional): ticker -> sector, appended to each
            leaf label. Defaults to None.
        color_threshold (float | None, optional): Distance at which to stop
            colouring branches. Defaults to None (scipy's own heuristic).

    Returns:
        plt.Figure: The matplotlib Figure object containing the plot.
    """
    from scipy.cluster.hierarchy import dendrogram

    labels = list(labels)
    leaf_labels = [f"{t} | {sector_map.get(t, '?')}" for t in labels] if sector_map else labels

    fig, ax = plt.subplots(figsize=(max(9, len(labels) * 0.26), 6))
    dendrogram(
        linkage_matrix,
        labels=leaf_labels,
        ax=ax,
        color_threshold=color_threshold,
        above_threshold_color=colors["gray"],
    )

    ax.set_ylabel("Distance  sqrt(2(1 - rho))")
    ax.set_title("Hierarchical clustering of return co-movement")
    ax.tick_params(axis="x", labelsize=max(4, 170 / len(labels)), rotation=90)
    fig.tight_layout()

    return fig


def plot_stat_histogram(
    values: pd.Series, colors: dict, title: str, xlabel: str, threshold: float | None = None
) -> plt.Figure:
    """Distribution of one statistic across the whole universe.

    Args:
        values (pd.Series): One value per ticker.
        colors (dict): Requires "primary", "negative" and "gray" keys.
        title (str): Plot title.
        xlabel (str): Label for the x-axis.
        threshold (float | None, optional): Vertical reference line, e.g. 0.05
            for a p-value. Defaults to None.

    Returns:
        plt.Figure: The matplotlib Figure object containing the plot.
    """
    fig, ax = plt.subplots(figsize=(12, 6))

    ax.hist(values.dropna(), bins=30, color=colors["primary"], alpha=0.8, edgecolor="white")
    ax.axvline(
        values.median(),
        color=colors["gray"],
        ls="--",
        lw=1,
        label=f"median = {values.median():.4g}",
    )

    if threshold is not None:
        share = 100 * (values < threshold).mean()
        ax.axvline(
            threshold,
            color=colors["negative"],
            ls="-",
            lw=1.5,
            label=f"{threshold:g} ({share:.0f}% of tickers below)",
        )

    ax.set_xlabel(xlabel)
    ax.set_ylabel("Number of tickers")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()

    return fig


def plot_qq(returns: pd.Series, colors: dict) -> plt.Figure:
    """Normal QQ plot of returns.

    Complements the histogram: the histogram is dominated by the centre where normality looks fine,
    while the QQ plot shows the tails, where it fails. The S-shape bending away from the line at
    both ends is the fat-tail signature.

    Args:
        returns (pd.Series): A pandas Series of returns.
        colors (dict): Requires "primary" and "negative" keys.

    Returns:
        plt.Figure: The matplotlib Figure object containing the plot.
    """
    r = returns.dropna()
    standardized = (r - r.mean()) / r.std()
    quantiles = stats.norm.ppf((np.arange(1, len(r) + 1) - 0.5) / len(r))

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(quantiles, np.sort(standardized), s=6, color=colors["primary"], alpha=0.6)

    limit = max(abs(quantiles).max(), abs(standardized).max()) * 1.05
    ax.plot([-limit, limit], [-limit, limit], color=colors["negative"], lw=1.5, label="normal")

    ax.set_xlabel("Theoretical quantile")
    ax.set_ylabel("Empirical quantile (standardized)")
    ax.set_title(f"QQ plot vs normal - {returns.name}")
    ax.legend()
    fig.tight_layout()

    return fig


def plot_scaler_comparison(variants: dict, colors: dict, x_limit: float = 8.0) -> plt.Figure:
    """Compares scaler variants on the same series: distribution and tail behaviour.

    The left panel overlays the output distributions, the right panel reports the residual
    excess kurtosis and the share of observations beyond 3 sigma. The aim is not to make
    outliers disappear (they carry regime information) but to stop one crash day from owning
    the loss function.

    Args:
        variants (dict): Mapping of label -> scaled pd.Series.
        colors (dict): Requires "primary", "secondary", "negative" and "gray" keys.
        x_limit (float, optional): x-axis clamp for the density panel. Defaults to 8.0.

    Returns:
        plt.Figure: The matplotlib Figure object containing the plots.
    """
    palette = [colors["primary"], colors["secondary"], colors["negative"], colors["gray"]]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    summary = []
    for i, (label, series) in enumerate(variants.items()):
        s = series.dropna()
        axes[0].hist(
            s,
            bins=120,
            range=(-x_limit, x_limit),
            density=True,
            histtype="step",
            lw=1.6,
            color=palette[i % len(palette)],
            label=label,
        )
        summary.append(
            {
                "variant": label,
                "excess_kurtosis": s.kurtosis(),
                "pct_beyond_3": 100 * (s.abs() > 3).mean(),
                "max_abs": s.abs().max(),
            }
        )

    axes[0].set_xlim(-x_limit, x_limit)
    axes[0].set_title("Distribution after scaling")
    axes[0].set_xlabel("Scaled value")
    axes[0].legend(fontsize=8)

    table = pd.DataFrame(summary).set_index("variant")
    positions = np.arange(len(table))
    axes[1].barh(positions, table["pct_beyond_3"], color=palette[: len(table)])
    axes[1].set_yticks(positions)
    axes[1].set_yticklabels(table.index, fontsize=8)
    axes[1].set_xlabel("% of observations beyond 3 sigma")
    axes[1].set_title("Tail mass retained")

    for pos, (kurt, max_abs) in enumerate(zip(table["excess_kurtosis"], table["max_abs"])):
        axes[1].text(0.2, pos, f"exkurt={kurt:.1f}  max|z|={max_abs:.1f}", va="center", fontsize=8)

    fig.tight_layout()

    return fig


def plot_rolling_cross_section(cs_stats: pd.DataFrame, colors: dict) -> plt.Figure:
    """Rolling market-factor share and average pairwise correlation.

    Both series spike together during crises. That is the regime signal a single
    full-sample correlation number cannot show, and it is the reason a model
    fitted on a calm stretch misprices a stressed one.

    Args:
        cs_stats (pd.DataFrame): Output of `diagnostics.rolling_cross_section_stats`.
        colors (dict): Requires "primary", "secondary" and "gray" keys.

    Returns:
        plt.Figure: The matplotlib Figure object containing the plot.
    """
    fig, ax = plt.subplots(figsize=(12, 6))

    ax.plot(
        cs_stats.index,
        100 * cs_stats["pc1_share"],
        color=colors["primary"],
        label="PC1 share of variance",
    )
    ax.plot(
        cs_stats.index,
        100 * cs_stats["avg_pairwise_corr"],
        color=colors["secondary"],
        label="average pairwise correlation",
    )
    ax.axhline(
        100 * cs_stats["avg_pairwise_corr"].mean(),
        color=colors["gray"],
        ls="--",
        lw=1,
        label=f"full-sample average corr = {100 * cs_stats['avg_pairwise_corr'].mean():.1f}%",
    )

    ax.set_ylabel("%")
    ax.set_title("Cross-sectional cohesion over time (rolling window)")
    ax.legend(fontsize=8)
    fig.tight_layout()

    return fig


def plot_split_regimes(
    portfolio_returns: pd.Series, train_end: str, val_end: str, colors: dict
) -> plt.Figure:
    """Equal-weight portfolio equity curve, shaded by train / validation / test.

    Makes the regime mismatch visible: a training window that is one long bull
    market followed by a validation window that is a drawdown is not a sampling
    accident, it is the thing that will explain the gap between train and
    validation scores later.

    Args:
        portfolio_returns (pd.Series): Daily portfolio log returns.
        train_end (str): Last date of the training window.
        val_end (str): Last date of the validation window.
        colors (dict): Requires "primary", "secondary", "negative" and "gray" keys.

    Returns:
        plt.Figure: The matplotlib Figure object containing the plot.
    """
    equity = 100 * np.exp(portfolio_returns.cumsum())
    bounds = [
        equity.index.min(),
        pd.Timestamp(train_end),
        pd.Timestamp(val_end),
        equity.index.max(),
    ]
    names = ["train", "val", "test"]
    shades = [colors["primary"], colors["secondary"], colors["negative"]]

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(equity.index, equity.to_numpy(), color=colors["gray"], lw=1.2)

    for (start, end), name, shade in zip(zip(bounds[:-1], bounds[1:]), names, shades):
        ax.axvspan(start, end, color=shade, alpha=0.16)
        block = portfolio_returns[
            (portfolio_returns.index > start) & (portfolio_returns.index <= end)
        ]
        if block.empty:
            continue
        annual = block.mean() * 252
        vol = block.std(ddof=1) * np.sqrt(252)
        ax.text(
            start + (end - start) / 2,
            equity.max() * 0.98,
            f"{name}\n{annual:+.1%} p.a.\nvol {vol:.1%}",
            ha="center",
            va="top",
            fontsize=9,
        )

    ax.set_yscale("log")
    ax.set_ylabel("Equal-weight portfolio (log scale, start = 100)")
    ax.set_title("Each split is a different market regime")
    fig.tight_layout()

    return fig


def plot_label_balance(
    balance: pd.DataFrame, colors: dict, train_end: str | None = None
) -> plt.Figure:
    """Share of class 1 per year, with the 50% reference line.

    The overall ratio is close to 50/50 by construction and says nothing. The
    drift between years is the real finding, because it is a base-rate shift
    between the training years and the evaluation years.

    Args:
        balance (pd.DataFrame): Output of `diagnostics.label_balance_by_year`.
        colors (dict): Requires "primary", "gray" and "negative" keys.
        train_end (str | None, optional): Draws a boundary after the last
            training year. Defaults to None.

    Returns:
        plt.Figure: The matplotlib Figure object containing the plot.
    """
    fig, ax = plt.subplots(figsize=(12, 6))

    ax.bar(balance.index.astype(str), balance["pct_class1"], color=colors["primary"], alpha=0.85)
    ax.axhline(50, color=colors["gray"], ls="--", lw=1, label="50% (no directional edge)")
    ax.set_ylim(min(35, balance["pct_class1"].min() - 3), max(65, balance["pct_class1"].max() + 3))

    if train_end is not None:
        train_year = pd.Timestamp(train_end).year
        if train_year in balance.index:
            ax.axvline(
                list(balance.index).index(train_year) + 0.5,
                color=colors["negative"],
                lw=1.5,
                label=f"train ends {train_year}",
            )

    ax.set_ylabel("Share of class 1 (%)")
    ax.set_title("Label base rate by year")
    ax.legend(fontsize=8)
    fig.tight_layout()

    return fig
