"""Panel-level diagnostics for a multi-asset return matrix."""

from __future__ import annotations

import warnings
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from src.analysis.stats import (
    adf_regression_stat,
    arch_lm_test,
    jarque_bera_test,
    ljung_box_test,
    max_drawdown,
)

# ///////////////////////////////////////////
# Loading & data integrity
# ///////////////////////////////////////////


def load_returns_panel(
    paths: Iterable[Path], price_col: str = "Close", log: bool = True
) -> pd.DataFrame:
    """Loads every ticker into one aligned return panel without dropping anything.

    Args:
        paths (Iterable[Path]): Parquet files, one per ticker. The file stem is used as the
            column name.
        price_col (str, optional): Price column to read. Defaults to "Close".
        log (bool, optional): If True compute log returns, else simple returns. Defaults to True.

    Returns:
        pd.DataFrame: Returns indexed by date, one column per ticker, NaNs kept.
    """
    series = {}
    for f in paths:
        s = pd.read_parquet(f)[price_col]
        series[f.stem] = np.log(s / s.shift(1)) if log else s / s.shift(1) - 1

    panel = pd.DataFrame(series).sort_index()

    return panel


def missing_report(panel: pd.DataFrame) -> pd.DataFrame:
    """Per-ticker missing-data audit against the union calendar.

    The first observation of every ticker is NaN by construction (the shift used to build returns),
    so it is excluded from the missing count. What remains is genuine absence:
    late listings, delistings, halts, bad vendor rows.

    Args:
        panel (pd.DataFrame): Raw return panel from `load_returns_panel` (NaNs kept).

    Returns:
        pd.DataFrame: One row per ticker with first/last valid date, observation count,
            missing count inside its own listed range, and the missing percentage.
            Sorted worst-first.
    """
    rows = []
    calendar = panel.index

    for col in panel.columns:
        s = panel[col]
        first, last = s.first_valid_index(), s.last_valid_index()
        inside = s.loc[first:last] if first is not None else s

        # first_valid_index() already skips the leading return-shift NaN.
        interior_missing = int(inside.isna().sum()) if first is not None else 0

        rows.append(
            {
                "ticker": col,
                "first_obs": first,
                "last_obs": last,
                "n_obs": int(s.notna().sum()),
                "missing_in_range": interior_missing,
                "missing_pct": 100 * interior_missing / max(len(inside), 1),
                "days_before_listing": int((calendar < first).sum())
                if first is not None
                else len(calendar),
                "days_after_delisting": int((calendar > last).sum())
                if last is not None
                else len(calendar),
            }
        )

    report = pd.DataFrame(rows).set_index("ticker")

    return report.sort_values(["missing_pct", "days_before_listing"], ascending=False)


def dropna_impact(panel: pd.DataFrame) -> dict:
    """Quantifies exactly what `panel.dropna()` throws away.

    This is the measurement that justifies (or condemns) the one-line dropna.
    If `rows_lost_interior` is ~0, dropna is safe for this universe and can stay;
    if it is large, the panel needs a per-ticker mask instead.

    Args:
        panel (pd.DataFrame): Raw return panel with NaNs kept.

    Returns:
        dict: Row counts before/after, rows lost at the start of the sample
            (unavoidable, caused by the return shift and late listings) versus rows lost in the
            interior, and the tickers responsible for the interior losses.
    """
    clean = panel.dropna()
    complete_from = panel.notna().all(axis=1)
    first_complete = complete_from.idxmax() if complete_from.any() else None

    interior = panel.loc[first_complete:] if first_complete is not None else panel
    interior_lost = interior.index.difference(clean.index)

    culprits = (
        panel.loc[interior_lost].isna().sum().sort_values(ascending=False)
        if len(interior_lost)
        else pd.Series(dtype=int)
    )

    return {
        "rows_before": len(panel),
        "rows_after": len(clean),
        "rows_lost_total": len(panel) - len(clean),
        "first_complete_date": first_complete,
        "rows_lost_warmup": len(panel) - len(interior),
        "rows_lost_interior": len(interior_lost),
        "interior_dates_lost": interior_lost,
        "culprits": culprits[culprits > 0],
    }


# ///////////////////////////////////////////
# Per-ticker summary statistics
# ///////////////////////////////////////////


def summary_table(returns_df: pd.DataFrame, periods_per_year: int = 252) -> pd.DataFrame:
    """Descriptive statistics for every ticker in one table.

    Args:
        returns_df (pd.DataFrame): Clean log-return panel (no NaNs).
        periods_per_year (int, optional): Annualization factor. Defaults to 252.

    Returns:
        pd.DataFrame: One row per ticker, sorted by annualized volatility.
    """
    rows = []
    for col in returns_df.columns:
        r = returns_df[col].dropna()
        equity = np.exp(r.cumsum()).to_numpy()
        vol_ann = r.std(ddof=1) * np.sqrt(periods_per_year)

        rows.append(
            {
                "ticker": col,
                "n": len(r),
                "mean_ann": r.mean() * periods_per_year,
                "vol_ann": vol_ann,
                "sharpe_ann": (r.mean() * periods_per_year) / vol_ann if vol_ann else np.nan,
                "skew": r.skew(),
                "excess_kurtosis": r.kurtosis(),
                "max_drawdown": max_drawdown(equity),
                "worst_day": r.min(),
                "best_day": r.max(),
                "pct_up_days": 100 * (r > 0).mean(),
                "pct_beyond_3sd": 100 * (((r - r.mean()) / r.std()).abs() > 3).mean(),
            }
        )

    return pd.DataFrame(rows).set_index("ticker").sort_values("vol_ann", ascending=False)


# ///////////////////////////////////////////
# Statistical tests, run across the whole universe
# ///////////////////////////////////////////


def stationarity_table(
    returns_df: pd.DataFrame, maxlag: int | None = 20, autolag: str | None = "AIC"
) -> pd.DataFrame:
    """ADF test on log prices and on log returns, for every ticker.

    The point is the contrast, not either column alone: log prices should fail to reject the
    unit root (I(1)) while returns should reject it decisively (I(0)). That contrast is the
    prerequisite for cointegration-based pair selection.

    Args:
        returns_df (pd.DataFrame): Clean log-return panel.
        maxlag (int | None, optional): Cap on lag search, keeps the 69-ticker loop
            fast. Defaults to 20.
        autolag (str | None, optional): Lag selection criterion. Defaults to "AIC".

    Returns:
        pd.DataFrame: ADF statistic and p-value for the log price and the log
            return of each ticker, plus boolean stationarity verdicts at 5%.
    """
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        for col in returns_df.columns:
            r = returns_df[col].dropna()
            log_price = r.cumsum()

            adf_p = adf_regression_stat(log_price.to_numpy(), maxlag=maxlag, autolag=autolag)
            adf_r = adf_regression_stat(r.to_numpy(), maxlag=maxlag, autolag=autolag)

            rows.append(
                {
                    "ticker": col,
                    "adf_stat_price": adf_p["statistic"],
                    "adf_pvalue_price": adf_p["p_value"],
                    "adf_stat_return": adf_r["statistic"],
                    "adf_pvalue_return": adf_r["p_value"],
                    "price_stationary_5pct": adf_p["p_value"] < 0.05,
                    "return_stationary_5pct": adf_r["p_value"] < 0.05,
                }
            )

    return pd.DataFrame(rows).set_index("ticker")


def heteroskedasticity_table(returns_df: pd.DataFrame, lags: int = 10) -> pd.DataFrame:
    """ARCH-LM, Ljung-Box and Jarque-Bera for every ticker.

    Turns the ACF eyeball test into numbers: Ljung-Box on the raw return should mostly fail to
    reject (no linear predictability), while ARCH-LM and Ljung-Box on the squared return should
    reject nearly everywhere (volatility clustering).

    Args:
        returns_df (pd.DataFrame): Clean log-return panel.
        lags (int, optional): Number of lags for the LM and Ljung-Box tests.
            Defaults to 10.

    Returns:
        pd.DataFrame: One row per ticker with p-values for each test and
            boolean verdicts at 5%.
    """
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        for col in returns_df.columns:
            r = returns_df[col].dropna().to_numpy()
            demeaned = r - r.mean()

            arch = arch_lm_test(demeaned, lags=lags)
            lb_r = ljung_box_test(demeaned, lags=lags)
            lb_r2 = ljung_box_test(demeaned**2, lags=lags)
            jb = jarque_bera_test(r)

            rows.append(
                {
                    "ticker": col,
                    "arch_lm_pvalue": arch["lm_pvalue"],
                    "ljungbox_return_pvalue": lb_r["p_value"],
                    "ljungbox_return2_pvalue": lb_r2["p_value"],
                    "jarque_bera_pvalue": jb["p_value"],
                    "has_arch_effect_5pct": arch["lm_pvalue"] < 0.05,
                    "return_autocorrelated_5pct": lb_r["p_value"] < 0.05,
                    "return2_autocorrelated_5pct": lb_r2["p_value"] < 0.05,
                    "rejects_normal_5pct": jb["p_value"] < 0.05,
                }
            )

    return pd.DataFrame(rows).set_index("ticker")


# ///////////////////////////////////////////
# Cross-sectional structure: PCA & clustering
# ///////////////////////////////////////////


def pca_returns(
    returns_df: pd.DataFrame, standardize: bool = True, n_components: int | None = None
) -> dict:
    """Eigen-decomposition of the return covariance (or correlation) matrix.

    PC1 is the market factor. Its explained-variance share answers the question the average
    pairwise correlation only hints at: how much of everything that happens to these tickers
    is one common move. If PC1 is large, absolute-return features are mostly learning beta
    and cross-sectional (daily-demeaned) features are needed instead.

    Args:
        returns_df (pd.DataFrame): Clean return panel (rows = dates, cols = tickers).
        standardize (bool, optional): If True decompose the correlation matrix so
            high-volatility tickers do not dominate. Defaults to True.
        n_components (int | None, optional): Keep only the top components. Defaults to None.

    Returns:
        dict: ``explained_variance_ratio`` (pd.Series), ``cumulative`` (pd.Series), ``loadings``
            (pd.DataFrame, tickers x PCs) and ``scores`` (pd.DataFrame, dates x PCs — the factor
            return time series).
    """
    x = returns_df.dropna()
    centered = x - x.mean()
    if standardize:
        centered = centered / x.std(ddof=1)

    matrix = np.cov(centered.to_numpy(), rowvar=False, ddof=1)
    eigvals, eigvecs = np.linalg.eigh(matrix)

    order = np.argsort(eigvals)[::-1]
    eigvals, eigvecs = eigvals[order], eigvecs[:, order]

    for k in range(eigvecs.shape[1]):
        if eigvecs[:, k].sum() < 0:
            eigvecs[:, k] *= -1

    k = n_components or len(eigvals)
    names = [f"PC{i + 1}" for i in range(k)]
    ratio = pd.Series(eigvals[:k] / eigvals.sum(), index=names, name="explained_variance_ratio")

    return {
        "explained_variance_ratio": ratio,
        "cumulative": ratio.cumsum().rename("cumulative"),
        "loadings": pd.DataFrame(eigvecs[:, :k], index=x.columns, columns=names),
        "scores": pd.DataFrame(centered.to_numpy() @ eigvecs[:, :k], index=x.index, columns=names),
        "eigenvalues": pd.Series(eigvals[:k], index=names),
    }


def correlation_linkage(
    returns_df: pd.DataFrame, method: str = "average"
) -> tuple[np.ndarray, pd.DataFrame]:
    """Hierarchical clustering on the Mantegna correlation distance.

    Uses ``d = sqrt(2 * (1 - rho))``, which satisfies the triangle inequality and is therefore
    a proper metric, unlike ``1 - rho`` or ``0.5 * (1 - rho)``, which are monotone dissimilarities
    but distort the tree geometry.

    Args:
        returns_df (pd.DataFrame): Clean return panel.
        method (str, optional): scipy linkage method. Defaults to "average".

    Returns:
        tuple[np.ndarray, pd.DataFrame]: The linkage matrix and the square
            distance matrix (labelled by ticker).
    """
    corr = returns_df.corr()
    dist = np.sqrt(2 * np.clip(1 - corr.to_numpy(), 0.0, None))
    np.fill_diagonal(dist, 0.0)
    dist = (dist + dist.T) / 2  # avoiding floating-point error

    z = linkage(squareform(dist, checks=False), method=method)

    return z, pd.DataFrame(dist, index=corr.index, columns=corr.columns)


def cluster_vs_sector(
    linkage_matrix: np.ndarray,
    tickers: Iterable[str],
    n_clusters: int,
    sector_map: dict | None = None,
) -> pd.DataFrame:
    """Cuts the dendrogram and lines the result up against the declared sectors.

    Clusters that recover the sector labels are evidence that sector membership is a usable
    feature; clusters that cut across sectors mean the co-movement is driven by something
    else (factor exposure, size, rate sensitivity) and a sector dummy would be the wrong
    abstraction.

    Args:
        linkage_matrix (np.ndarray): Output of `correlation_linkage`.
        tickers (Iterable[str]): Ticker labels in the order used for the linkage.
        n_clusters (int): Number of flat clusters to cut into.
        sector_map (dict | None, optional): ticker -> sector. Defaults to None.

    Returns:
        pd.DataFrame: ticker, assigned cluster, and declared sector if supplied.
    """
    labels = fcluster(linkage_matrix, t=n_clusters, criterion="maxclust")
    out = pd.DataFrame({"ticker": list(tickers), "cluster": labels}).set_index("ticker")

    if sector_map:
        out["sector"] = [sector_map.get(t, "Unknown") for t in out.index]

    return out.sort_values(["cluster", "sector"] if sector_map else "cluster")


def rolling_cross_section_stats(
    returns_df: pd.DataFrame, window: int = 252, step: int = 5
) -> pd.DataFrame:
    """Rolling market-factor share and average pairwise correlation.

    A single average correlation number for the whole sample hides the thing that
    matters: correlation spikes in crises, which is exactly when diversification
    stops working and when a model trained on calm periods breaks. Both series are
    computed in one pass over the same correlation matrices.

    Args:
        returns_df (pd.DataFrame): Clean return panel.
        window (int, optional): Lookback in trading days. Defaults to 252.
        step (int, optional): Evaluate every `step` days to keep this cheap.
            Defaults to 5.

    Returns:
        pd.DataFrame: Indexed by the window end date, with ``pc1_share``
            (largest eigenvalue / n) and ``avg_pairwise_corr``.
    """
    x = returns_df.dropna()
    values = x.to_numpy()
    n_assets = values.shape[1]
    off_diag_count = n_assets * (n_assets - 1)

    dates, pc1, avg_corr = [], [], []
    for end in range(window, len(x) + 1, step):
        chunk = values[end - window : end]
        corr = np.corrcoef(chunk, rowvar=False)
        corr = np.nan_to_num(corr, nan=0.0)

        eigvals = np.linalg.eigvalsh(corr)
        pc1.append(eigvals[-1] / n_assets)
        avg_corr.append((corr.sum() - np.trace(corr)) / off_diag_count)
        dates.append(x.index[end - 1])

    return pd.DataFrame(
        {"pc1_share": pc1, "avg_pairwise_corr": avg_corr}, index=pd.Index(dates, name="date")
    )


# ///////////////////////////////////////////
# Split regimes
# ///////////////////////////////////////////


def equal_weight_portfolio(returns_df: pd.DataFrame) -> pd.Series:
    """Daily equal-weight (rebalanced) portfolio log return.

    Args:
        returns_df (pd.DataFrame): Clean log-return panel.

    Returns:
        pd.Series: Portfolio log return per day.
    """
    simple = np.expm1(returns_df)

    return np.log1p(simple.mean(axis=1)).rename("equal_weight")


def split_regime_table(
    returns_df: pd.DataFrame, train_end: str, val_end: str, periods_per_year: int = 252
) -> pd.DataFrame:
    """Characterizes train / validation / test as market regimes.

    A chronological split is correct methodology but it silently hands the model
    three different worlds. Quantifying the gap up front explains, in advance,
    why validation performance will not look like training performance.

    Args:
        returns_df (pd.DataFrame): Clean log-return panel.
        train_end (str): Last date of the training window.
        val_end (str): Last date of the validation window.
        periods_per_year (int, optional): Annualization factor. Defaults to 252.

    Returns:
        pd.DataFrame: One row per split with span, length, annualized return and
            volatility, Sharpe, max drawdown, up-day share and average pairwise
            correlation inside the split.
    """
    port = equal_weight_portfolio(returns_df)
    splits = {
        "train": returns_df.index <= pd.Timestamp(train_end),
        "val": (returns_df.index > pd.Timestamp(train_end))
        & (returns_df.index <= pd.Timestamp(val_end)),
        "test": returns_df.index > pd.Timestamp(val_end),
    }

    rows = []
    for name, mask in splits.items():
        r = port[mask]
        block = returns_df[mask]
        if r.empty:
            continue

        vol_ann = r.std(ddof=1) * np.sqrt(periods_per_year)
        corr = block.corr().to_numpy()
        n_assets = corr.shape[0]

        rows.append(
            {
                "split": name,
                "start": r.index.min().date(),
                "end": r.index.max().date(),
                "n_days": len(r),
                "return_ann": r.mean() * periods_per_year,
                "vol_ann": vol_ann,
                "sharpe_ann": (r.mean() * periods_per_year) / vol_ann if vol_ann else np.nan,
                "max_drawdown": max_drawdown(np.exp(r.cumsum()).to_numpy()),
                "pct_up_days": 100 * (r > 0).mean(),
                "avg_pairwise_corr": (corr.sum() - np.trace(corr)) / (n_assets * (n_assets - 1)),
            }
        )

    return pd.DataFrame(rows).set_index("split")


# ///////////////////////////////////////////
# Label design
# ///////////////////////////////////////////


def make_forward_labels(
    returns_df: pd.DataFrame, horizon: int = 1, mode: str = "sign", quantile: float = 0.2
) -> pd.DataFrame:
    """Builds forward-looking classification labels without leaking the present.

    The forward return over ``[t+1, t+horizon]`` is assigned to row ``t``, so a feature observed at
    ``t`` predicts something strictly in the future. The last `horizon` rows become NaN, which is
    correct — they are not yet knowable.

    Modes:
        - ``sign``: 1 if the forward return is positive. Naturally lands near 50/50 and has very low
          signal-to-noise at a 1-day horizon.
        - ``cross_sectional``: 1 for the top `quantile` of that day's cross-section,
          0 for the bottom, NaN in between. Balanced by construction and
          market-neutral, which is usually the better target for a universe this size.

    Args:
        returns_df (pd.DataFrame): Clean log-return panel.
        horizon (int, optional): Forward horizon in days. Defaults to 1.
        mode (str, optional): "sign" or "cross_sectional". Defaults to "sign".
        quantile (float, optional): Tail size for cross-sectional mode.
            Defaults to 0.2.

    Returns:
        pd.DataFrame: Same shape as `returns_df`, values in {0, 1, NaN}.

    Raises:
        ValueError: If `mode` is not recognised.
    """
    forward = returns_df.rolling(horizon).sum().shift(-horizon)

    if mode == "sign":
        labels = (forward > 0).astype(float).where(forward.notna())
    elif mode == "cross_sectional":
        ranks = forward.rank(axis=1, ascending=True, method="first")
        n_valid = forward.notna().sum(axis=1)
        k = (n_valid * quantile).round().astype(int).clip(lower=1)

        labels = pd.DataFrame(np.nan, index=forward.index, columns=forward.columns)
        labels = labels.mask(ranks.le(k, axis=0), 0.0)
        labels = labels.mask(ranks.gt(n_valid - k, axis=0), 1.0)
        labels = labels.where(n_valid >= 2, axis=0)
    else:
        raise ValueError("mode must be 'sign' or 'cross_sectional'")

    return labels


def label_balance_by_year(labels: pd.DataFrame) -> pd.DataFrame:
    """Class balance per calendar year.

    The overall ratio is nearly useless, daily direction is always close to 50/50. What matters
    is whether the base rate drifts between the training years and the evaluation years, which is
    a distribution shift the model cannot learn its way out of.

    Args:
        labels (pd.DataFrame): Output of `make_forward_labels`.

    Returns:
        pd.DataFrame: Per year, the number of labelled observations and the share of class 1.
    """
    stacked = labels.stack().dropna()
    year = stacked.index.get_level_values(0).year

    out = stacked.groupby(year).agg(["count", "mean"])
    out.columns = ["n_labels", "pct_class1"]
    out["pct_class1"] *= 100
    out.index.name = "year"

    return out
