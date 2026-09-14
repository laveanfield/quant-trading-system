"""
Reusable plotting functions.

"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from statsmodels.graphics.tsaplots import plot_acf


def plot_return_distribution(returns: pd.Series, colors: dict) -> plt.Figure:
    """
    Plots a histogram of returns compared to a normal distribution fit.

    Useful for observing fat tails and skewness by comparing the empirical
    distribution with a normal distribution having the same mean and standard
    deviation.

    Args:
        returns (pd.Series): A pandas Series of returns.
        colors (dict): A dictionary containing color codes (requires "primary"
            and "negative" keys).

    Returns:
        plt.Figure: The matplotlib Figure object containing the plot.
    """
    fig, ax = plt.subplots(figsize=(9, 4))
    
    ax.hist(returns, bins=80, density=True, alpha=0.6, color=colors["primary"], label="empirical")
    x = np.linspace(returns.min(), returns.max(), 200)
    ax.plot(x, stats.norm.pdf(x, returns.mean(), returns.std()), color=colors["negative"], lw=2, label="fitted normal")
    
    ax.set_title("Log return distribution vs normal fit")
    ax.legend()
    
    return fig


def plot_correlation_heatmap(returns_df: pd.DataFrame, colors: dict) -> plt.Figure:
    """
    Plots a correlation heatmap of returns between different tickers.

    Common factors (like the overall market) tend to drive correlations
    positive, as expected with stocks in the same group.

    Args:
        returns_df (pd.DataFrame): A pandas DataFrame containing returns of
            multiple tickers (columns are tickers).
        colors (dict): A dictionary of colors (passed for consistency, though
            cmap is explicitly defined).

    Returns:
        plt.Figure: The matplotlib Figure object containing the heatmap.
    """
    corr = returns_df.corr()
    fig, ax = plt.subplots(figsize=(6, 5))
    
    im = ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r")
    
    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right")
    ax.set_yticklabels(corr.columns)
    
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center",
                    color="white" if abs(corr.iloc[i, j]) > 0.6 else "black", fontsize=9)
            
    fig.colorbar(im, ax=ax, label="Pearson correlation")
    ax.set_title("Return correlation between tickers")
    fig.tight_layout()
    
    return fig


def plot_outlier_zscore(returns: pd.Series, colors: dict, z_thresh: float = 3.0) -> plt.Figure:
    """
    Marks days where the return's |z-score| > z_thresh on a timeline.

    Args:
        returns (pd.Series): A pandas Series of returns.
        colors (dict): A dictionary containing color codes (requires "gray"
            and "negative" keys).
        z_thresh (float, optional): The z-score threshold for defining an
            outlier. Defaults to 3.0.

    Returns:
        plt.Figure: The matplotlib Figure object containing the plot.
    """
    z = (returns - returns.mean()) / returns.std()
    outliers = returns[z.abs() > z_thresh]

    fig, ax = plt.subplots(figsize=(9, 4))
    
    ax.plot(returns.index, returns.values, color=colors["gray"], alpha=0.6, lw=0.8, label="return")
    ax.scatter(
        outliers.index, outliers.values, color=colors["negative"], zorder=5,
        label=f"|z| > {z_thresh} ({len(outliers)} days, {len(outliers)/len(returns)*100:.1f}%)"
    )
    
    ax.axhline(0, color="black", lw=0.5)
    ax.set_title(f"Return outliers by z-score (threshold {z_thresh})")
    ax.legend()
    
    return fig


def plot_rolling_volatility(
    returns: pd.Series,
    colors: dict,
    window: int = 21,
    periods_per_year: int = 252
) -> plt.Figure:
    """
    Plots rolling annualized volatility.

    Allows visualizing volatility clustering and regime changes over time,
    rather than relying on a single average number.

    Args:
        returns (pd.Series): A pandas Series of returns.
        colors (dict): A dictionary containing color codes (requires "secondary"
            and "gray" keys).
        window (int, optional): Rolling window size in days. Defaults to 21.
        periods_per_year (int, optional): Number of trading periods in a year
            for annualization. Defaults to 252.

    Returns:
        plt.Figure: The matplotlib Figure object containing the plot.
    """
    roll_vol = returns.rolling(window).std() * np.sqrt(periods_per_year)
    
    fig, ax = plt.subplots(figsize=(9, 4))
    
    ax.plot(roll_vol.index, roll_vol.values, color=colors["secondary"])
    ax.axhline(roll_vol.mean(), color=colors["gray"], ls="--", lw=1, label=f"average = {roll_vol.mean():.2f}")
    
    ax.set_title(f"Rolling {window}-day annualized volatility")
    ax.set_ylabel("Volatility (annualized)")
    ax.legend()
    
    return fig


def plot_acf_comparison(
    returns: pd.Series,
    colors: dict,
    lags: int = 30
) -> plt.Figure:
    """
    Plots the Autocorrelation Function (ACF) of returns vs squared returns.

    Returns typically exhibit almost no autocorrelation (weak-form efficiency),
    but squared returns OFTEN show clear positive autocorrelation. This
    indicates volatility clustering and is the reason returns shouldn't be
    assumed perfectly i.i.d. when annualizing the Sharpe ratio.

    Args:
        returns (pd.Series): A pandas Series of returns.
        colors (dict): A dictionary containing color codes (requires "primary"
            and "negative" keys).
        lags (int, optional): Number of lags to include in the ACF plot. Defaults to 30.

    Returns:
        plt.Figure: The matplotlib Figure object containing the plots.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    plot_acf(returns, lags=lags, ax=axes[0], color=colors["primary"])
    axes[0].set_title("ACF(return)")
    
    plot_acf(returns ** 2, lags=lags, ax=axes[1], color=colors["negative"])
    axes[1].set_title("ACF(return^2) - volatility clustering")
    
    fig.tight_layout()
    
    return fig


def plot_time_split(
        train: pd.DataFrame,
        val: pd.DataFrame,
        test: pd.DataFrame,
        price_col: str, colors: dict
) -> plt.Figure:
    """
    Visualizes the time-based data split.

    Shows 3 non-overlapping regions over time (train, validation, and test).

    Args:
        train (pd.DataFrame): Training dataset.
        val (pd.DataFrame): Validation dataset.
        test (pd.DataFrame): Testing dataset.
        price_col (str): The column name representing the price to plot.
        colors (dict): A dictionary containing color codes (requires "primary",
            "secondary", and "negative" keys).

    Returns:
        plt.Figure: The matplotlib Figure object containing the plot.
    """
    fig, ax = plt.subplots(figsize=(9, 4))
    
    ax.plot(train.index, train[price_col], color=colors["primary"], label="train")
    ax.plot(val.index, val[price_col], color=colors["secondary"], label="val")
    ax.plot(test.index, test[price_col], color=colors["negative"], label="test")
    
    ax.set_title("Time-based split (train is in the past, test is in the future)")
    ax.legend()
    
    return fig