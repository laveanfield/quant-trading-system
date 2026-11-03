"""
Factor construction and cross-sectional validation.

Every public function in this module is either:

  - a **builder** that takes a price/return/volume panel and returns a
    factor DataFrame (same shape: dates x tickers, values are raw scores),
  - a **validator** that takes one or more factor DataFrames and returns
    performance statistics (IC, IR, quantile returns, turnover), or
  - a **combiner** that merges multiple single-factor DataFrames into a
    composite alpha.

None of these functions plots anything. All of them respect the look-ahead
constraint: every output at time t is computed exclusively from data up to and
including t.

Factors returned are raw (un-ranked, un-scaled). Rank-standardise before
combining or passing to a model:

    factor_ranked = factor.rank(axis=1, pct=True) - 0.5   # zero-centred

Reference timeline (for a factor defined at day t):
  - Signal observed at close of t
  - Position taken at open of t+1  (1-day delay to avoid microstructure bias)
  - Return measured from open t+1 to open t+2  (horizon=1)
  OR
  - Return measured from open t+1 to open t+H  (horizon=H)

All validators here use **close-to-close** returns shifted by 1 day, which
slightly over-estimates achievable performance but is the accepted convention
for large-cap daily factor research.
"""

from __future__ import annotations

import warnings
from typing import Callable, Sequence

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats


# ///////////////////////////////////////////
# Builders
# ///////////////////////////////////////////

def momentum(
    prices: pd.DataFrame,
    lookback: int = 252,
    skip: int = 21,
) -> pd.DataFrame:
    """
    Classical price momentum (12-1 month by default).

    Computes the cumulative log return over ``[t - lookback, t - skip]``,
    skipping the most recent ``skip`` days to avoid the well-documented
    1-month short-term reversal that would otherwise partially cancel the
    signal.

    The skip is not optional styling — Jegadeesh & Titman (1993) and every
    replication since document that the reversal effect at lag 1 is large
    enough to flip the sign of a no-skip momentum strategy on daily data.

    **Autocorrelation note (this 69-ticker universe):** Ljung-Box tests on raw
    daily returns found that 64/69 tickers reject the null of zero
    autocorrelation at lag 1 (p < 0.05). This is unusual — standard large-cap
    universes show near-zero serial correlation. In this universe it means:
      - Multi-horizon momentum features (1d, 5d, 21d) are more justified than
        typical; the autocorrelation structure supports persistence signals.
      - Short-horizon momentum (``lookback=5, skip=0``) may be additive rather
        than pure reversal. Check IC at each horizon before discarding.
      - Likely cause: survivorship bias in the 69-ticker selection biases the
        pool toward historically strong-performing names with persistent trends.

    Args:
        prices (pd.DataFrame): Adjusted close prices, dates x tickers.
        lookback (int, optional): Total lookback in trading days. Defaults to
            252 (≈12 months).
        skip (int, optional): Days to skip at the recent end. Defaults to 21
            (≈1 month). Pass 0 to disable.

    Returns:
        pd.DataFrame: Factor scores, same shape as ``prices``. NaN for the
            first ``lookback`` rows of each ticker.
    """
    log_p = np.log(prices)
    past  = log_p.shift(skip)          # price skip days ago
    start = log_p.shift(lookback)      # price lookback days ago
    return past - start


def short_term_reversal(
    prices: pd.DataFrame,
    lookback: int = 5,
) -> pd.DataFrame:
    """
    Short-term price reversal (negative of recent return).

    Stocks that fell sharply over the past ``lookback`` days tend to mean-revert
    at daily/weekly horizons. The factor is negated so that a higher score still
    means "expect higher return" — consistent with all other factors in this
    module.

    Args:
        prices (pd.DataFrame): Adjusted close prices, dates x tickers.
        lookback (int, optional): Lookback in trading days. Defaults to 5 (≈1 week).

    Returns:
        pd.DataFrame: Factor scores (negated log return). NaN for the first
            ``lookback`` rows.
    """
    log_p = np.log(prices)
    return -(log_p - log_p.shift(lookback))


def low_volatility(
    returns: pd.DataFrame,
    window: int = 63,
) -> pd.DataFrame:
    """
    Low-volatility factor: negative of rolling realised volatility.

    Negated so that lower-vol stocks get higher scores, consistent with the
    low-vol anomaly (Baker, Bradley & Wurgler 2011): low-volatility stocks
    earn risk-adjusted returns equal to or above high-volatility stocks despite
    naive theory predicting the opposite.

    Args:
        returns (pd.DataFrame): Log returns, dates x tickers.
        window (int, optional): Rolling window in trading days. Defaults to 63
            (≈3 months). Shorter windows react to regime changes faster;
            longer windows are more stable.

    Returns:
        pd.DataFrame: Factor scores (negated rolling vol). NaN for the first
            ``window - 1`` rows.
    """
    return -returns.rolling(window, min_periods=window).std()


def size_proxy(
    prices: pd.DataFrame,
    shares_outstanding: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Size factor: negative log of market cap (or price if shares unavailable).

    **Do not use the price fallback for selection or as a model feature.** It is
    not a size measure, and with vendor-adjusted prices (``auto_adjust=True``, as
    in ``data_infra.py``) it carries look-ahead:

      - An adjusted price LEVEL at date t is the quoted price divided by every
        split and dividend factor that happens AFTER t. A stock that splits next
        year already looks "cheap" today; the future is baked into the data. The
        look-ahead test in ``lookahead_check`` cannot see this, because it is in
        the input panel, not in the code. Ratios of adjusted prices (returns,
        momentum, z-scores within one stock's own window) are unaffected.
      - Even without that, the level mostly encodes cumulative past return plus an
        arbitrary starting price, so the factor behaves like a long-term reversal.

    A usable size factor needs ``shares_outstanding`` and UNADJUSTED prices, as
    point-in-time market cap. If ``shares_outstanding`` is provided the proper
    market cap is used.

    The factor is negated: small-cap stocks get higher scores (small-minus-big
    convention from Fama & French).

    Args:
        prices (pd.DataFrame): Adjusted close prices, dates x tickers.
        shares_outstanding (pd.DataFrame | None, optional): Shares outstanding
            panel. If None, price is used as a proxy. Defaults to None.

    Returns:
        pd.DataFrame: Factor scores (negated log market cap / price).
    """
    if shares_outstanding is not None:
        cap = np.log(prices * shares_outstanding)
    else:
        cap = np.log(prices)
    return -cap


def dollar_volume(
    prices: pd.DataFrame,
    volume: pd.DataFrame,
    window: int = 63,
) -> pd.DataFrame:
    """
    Average traded value (price x volume) over the last ``window`` days.

    The only size/liquidity measure available without shares outstanding. Big, liquid
    names trade many dollars a day, so it ranks the universe by size well enough for a
    cross-sectional factor even though it is not market cap.

    ``volume`` must be on the same split basis as ``prices``. If the data source does not
    adjust volume for splits, the product jumps at each split date (for example NVDA on
    2021-07-20, 4:1, and 2024-06-10, 10:1): plot it around a known split before trusting
    it. Using the ADJUSTED close also bakes later dividends into the level (a few percent
    per year of yield, tiny next to the spread of dollar volume across names).

    Args:
        prices (pd.DataFrame): Close prices, dates x tickers.
        volume (pd.DataFrame): Share volume, same shape.
        window (int, optional): Averaging window. Defaults to 63 (≈3 months).

    Returns:
        pd.DataFrame: Average dollar volume; NaN until ``window`` observations exist.
    """
    return (prices * volume).rolling(window, min_periods=window).mean()


def size_liquidity(
    prices: pd.DataFrame,
    volume: pd.DataFrame,
    window: int = 63,
) -> pd.DataFrame:
    """
    Size/liquidity factor: smaller average dollar volume scores higher.

    Small-minus-big convention (like ``size_proxy``) with a measure that is usable
    here: ``-log(dollar_volume)``. Unlike ``size_proxy`` it does not use the adjusted
    price level as a size measure. Read the caveats of ``dollar_volume`` about split
    adjustment first.

    Args:
        prices (pd.DataFrame): Close prices, dates x tickers.
        volume (pd.DataFrame): Share volume, same shape.
        window (int, optional): Averaging window. Defaults to 63.

    Returns:
        pd.DataFrame: Factor scores (negated log dollar volume).
    """
    return -np.log(dollar_volume(prices, volume, window))


def rolling_beta(
    returns: pd.DataFrame,
    market_returns: pd.Series | None = None,
    window: int = 252,
) -> pd.DataFrame:
    """
    Rolling OLS beta of each ticker on the market, from past data only.

    ``beta_t = Cov(r_i, r_m) / Var(r_m)`` over the ``window`` rows ending at ``t``
    (included), so row ``t`` is known at the close of ``t``. NaN until ``window``
    observations exist.

    The default market is the equal-weight portfolio of the panel itself (compounded from
    simple returns). It contains the stock being measured, about 1/N of the market:
    harmless with 69 names, but pass an external index when the panel is small.

    Args:
        returns (pd.DataFrame): Log returns, dates x tickers.
        market_returns (pd.Series | None, optional): Market log return per day.
            Defaults to the equal-weight portfolio of ``returns``.
        window (int, optional): Lookback in trading days. Defaults to 252.

    Returns:
        pd.DataFrame: Beta panel, same shape as ``returns``.
    """
    if market_returns is None:
        market_returns = np.log1p(np.expm1(returns).mean(axis=1))
    mkt = market_returns.reindex(returns.index)

    roll   = dict(window=window, min_periods=window)
    mean_xy = returns.mul(mkt, axis=0).rolling(**roll).mean()
    mean_x  = returns.rolling(**roll).mean()
    mean_y  = mkt.rolling(**roll).mean()
    var_y   = mkt.rolling(**roll).var(ddof=0)

    cov = mean_xy - mean_x.mul(mean_y, axis=0)

    return cov.div(var_y, axis=0)


def low_beta(
    returns: pd.DataFrame,
    market_returns: pd.Series | None = None,
    window: int = 252,
) -> pd.DataFrame:
    """
    Betting-against-beta factor: lower 12-month beta scores higher.

    Frazzini & Pedersen (2014): leverage-constrained investors overpay for high-beta
    stocks, so low-beta names earn more per unit of risk. Beware that a long-short book
    on this factor is not market-neutral in beta terms (it is long low-beta and short
    high-beta, so net SHORT the market): judge it with ``signal_eval.capm_alpha``.

    Args:
        returns (pd.DataFrame): Log returns, dates x tickers.
        market_returns (pd.Series | None, optional): See ``rolling_beta``.
        window (int, optional): Beta window. Defaults to 252.

    Returns:
        pd.DataFrame: Factor scores (negated rolling beta).
    """
    return -rolling_beta(returns, market_returns, window)


def value_proxy(
    prices: pd.DataFrame,
    window: int = 252,
) -> pd.DataFrame:
    """
    Value factor: negative of normalised price level relative to its own history.

    A proper value factor requires book value or earnings, which are not
    available in price feeds. This proxy uses the deviation of the current log
    price from its rolling mean — a stock trading far above its own historical
    average is expensive; one trading below is cheap. This is a mean-reversion
    signal in disguise, not a fundamental value factor, and should be labelled
    as such in any writeup.

    Args:
        prices (pd.DataFrame): Adjusted close prices, dates x tickers.
        window (int, optional): Rolling window to compute the historical average.
            Defaults to 252 (1 year).

    Returns:
        pd.DataFrame: Factor scores (negated z-score of log price vs history).
            NaN for the first ``window - 1`` rows.
    """
    log_p  = np.log(prices)
    roll   = log_p.rolling(window, min_periods=window)
    z      = (log_p - roll.mean()) / roll.std()
    return -z


def volume_trend(
    volume: pd.DataFrame,
    short_window: int = 5,
    long_window: int = 63,
) -> pd.DataFrame:
    """
    Volume trend: ratio of recent to historical average volume, log-scaled.

    Rising volume ahead of a move is a classical filter for confirming momentum
    signals (Blume, Easley & O'Hara 1994). As a standalone factor the
    predictive power is weak — it is most useful as an interaction with
    momentum: high momentum + rising volume is more reliable than high momentum
    + shrinking volume.

    Args:
        volume (pd.DataFrame): Raw volume panel, dates x tickers.
        short_window (int, optional): Recent window. Defaults to 5.
        long_window (int, optional): Historical baseline window. Defaults to 63.

    Returns:
        pd.DataFrame: log(short_avg_vol / long_avg_vol). Positive means volume
            is picking up relative to the baseline.
    """
    v_short = volume.rolling(short_window, min_periods=short_window).mean()
    v_long  = volume.rolling(long_window,  min_periods=long_window).mean()
    return np.log(v_short / v_long)


def idiosyncratic_momentum(
    returns: pd.DataFrame,
    market_returns: pd.Series | None = None,
    lookback: int = 252,
    skip: int = 21,
) -> pd.DataFrame:
    """
    Momentum on the residual after removing the market component.

    Standard price momentum mixes the stock's own information with the common
    market move. Stripping the market factor (PC1 from EDA) leaves the part of
    the momentum that is specific to the stock — this is a cleaner signal
    because it is orthogonal to the beta of each name.

    If ``market_returns`` is None the equal-weight cross-section mean is used
    as the market proxy (cheap, no leakage: only uses the 69-ticker universe).

    Args:
        returns (pd.DataFrame): Log returns, dates x tickers.
        market_returns (pd.Series | None, optional): Market return per day.
            Defaults to None (uses equal-weight mean of the panel).
        lookback (int, optional): Cumulative return window. Defaults to 252.
        skip (int, optional): Recency skip. Defaults to 21.

    Returns:
        pd.DataFrame: Factor scores (cumulative idiosyncratic log return).
    """
    if market_returns is None:
        market_returns = returns.mean(axis=1)

    # Vectorised rolling beta via rolling covariance / rolling variance.
    #
    # This replaces the previous O(N × T) double loop which was extremely slow
    # for N=69 tickers × T≈2800 trading days (≈193 000 inner iterations).
    #
    # The pandas rolling engine computes these in C and is ~100× faster:
    #
    #   beta_t = Cov(r_stock, r_mkt) / Var(r_mkt)
    #
    # over a rolling window of length ``lookback``. Using min_periods=60 mirrors
    # the original validity guard (skip if fewer than 60 finite observations).
    mkt = market_returns.reindex(returns.index)

    # Rolling variance of the market (scalar series)
    mkt_var = mkt.rolling(lookback, min_periods=60).var()

    # Rolling covariance of each stock with the market (DataFrame × Series)
    # pandas .rolling().cov(other) computes element-wise cov per column.
    mkt_cov = returns.rolling(lookback, min_periods=60).cov(mkt)

    # Beta DataFrame: same shape as returns
    betas = mkt_cov.div(mkt_var, axis=0)

    # Idiosyncratic return = actual return − beta × market return
    residuals = returns.sub(betas.mul(mkt, axis=0))

    # Cumulative idiosyncratic return over [t-lookback, t-skip]
    # (mirrors the skip convention in momentum())
    cum      = residuals.rolling(lookback, min_periods=lookback).sum()
    skip_cum = residuals.rolling(skip,     min_periods=skip    ).sum()
    return cum - skip_cum


def cross_sectional_zscore(factor: pd.DataFrame) -> pd.DataFrame:
    """
    Rank-normalises a raw factor to a daily cross-sectional z-score.

    This is the standard pre-processing step before IC computation or model
    input: it removes the time-series level and scale of the factor so that
    only the cross-sectional ordering is preserved.

    Args:
        factor (pd.DataFrame): Raw factor scores, dates x tickers.

    Returns:
        pd.DataFrame: Daily cross-sectional z-score. Each row has mean 0 and
            std 1 (approximately — rank transform is used so outliers don't
            distort it). NaN positions are preserved.
    """
    ranked = factor.rank(axis=1, pct=True, na_option="keep")
    return (ranked - 0.5).div(ranked.std(axis=1), axis=0)


def sector_neutralize(
    panel: pd.DataFrame,
    sector_map: dict[str, str],
    min_names: int = 2,
) -> pd.DataFrame:
    """
    Subtracts the same-day sector average from every score.

    What remains ranks a stock against its own sector, so a long-short book built on the
    result does not turn into a sector bet (for example long all of Utilities for a
    low-volatility factor). Only information of the same date is used.

    Args:
        panel (pd.DataFrame): Factor scores, dates x tickers.
        sector_map (dict[str, str]): Ticker -> sector, e.g. ``config.SECTOR_MAP``. Every
            column of ``panel`` must be in it: silently grouping unmapped names together
            would demean unrelated stocks against each other.
        min_names (int, optional): Minimum number of names with a score in a sector on a
            date. Below it the sector's scores are NaN that day, because demeaning a
            single name leaves exactly 0 and says nothing. Defaults to 2.

    Returns:
        pd.DataFrame: Sector-demeaned scores, same shape as ``panel``.

    Raises:
        ValueError: If a column of ``panel`` has no sector.
    """
    missing = [c for c in panel.columns if c not in sector_map]
    if missing:
        raise ValueError(f"no sector for tickers: {missing[:10]}{' ...' if len(missing) > 10 else ''}")

    out = pd.DataFrame(np.nan, index=panel.index, columns=panel.columns)
    sectors = pd.Series({c: sector_map[c] for c in panel.columns})
    for _, cols in sectors.groupby(sectors):
        block = panel[list(cols.index)]
        demeaned = block.sub(block.mean(axis=1), axis=0)
        out[list(cols.index)] = demeaned.where(block.notna().sum(axis=1) >= min_names, axis=0)

    return out


# ═══════════════════════════════════════════════════════════════
# Validators
# ═══════════════════════════════════════════════════════════════

def forward_returns(returns: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
    """
    Cumulative log return over the NEXT ``horizon`` days: ``sum(r[t+1 .. t+horizon])``.

    Row ``t`` holds what is earned AFTER the signal observed at the close of
    ``t`` — the only thing a factor at ``t`` is allowed to predict. The last
    ``horizon`` rows are NaN (the window is incomplete), which also means a panel
    truncated at some date cannot leak anything past that date into an IC.

    Args:
        returns (pd.DataFrame): Log returns, dates x tickers.
        horizon (int, optional): Forward window in trading days. Defaults to 1.

    Returns:
        pd.DataFrame: Forward returns, same shape as ``returns``.
    """
    return returns.rolling(horizon).sum().shift(-horizon)


def _rowwise_corr(
    a: pd.DataFrame,
    b: pd.DataFrame,
    method: str = "spearman",
    min_obs: int = 10,
) -> pd.Series:
    """
    Cross-sectional correlation of two panels, one value per date.

    Vectorised replacement for a per-date ``scipy.stats.spearmanr`` loop (about
    100x faster, same numbers: ties get average ranks). Both panels are masked to
    the names present in BOTH on that date before ranking, so a ticker that has a
    factor value but no forward return is excluded from the ranks, not just from
    the sum.

    Args:
        a, b (pd.DataFrame): Panels with the same kind of axes (dates x tickers).
        method (str, optional): "spearman" (rank) or "pearson". Defaults to "spearman".
        min_obs (int, optional): Minimum common names for a date to count.
            Defaults to 10.

    Returns:
        pd.Series: Correlation per date. Dates with fewer than ``min_obs`` common
            names, or a constant row, are dropped.
    """
    a, b = a.align(b, join="inner")
    mask = a.notna() & b.notna()
    a, b = a.where(mask), b.where(mask)

    if method == "spearman":
        a, b = a.rank(axis=1), b.rank(axis=1)

    a = a.sub(a.mean(axis=1), axis=0)
    b = b.sub(b.mean(axis=1), axis=0)
    num = (a * b).sum(axis=1)
    den = np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))
    corr = num / den.where(den > 0)

    return corr.where(mask.sum(axis=1) >= min_obs).dropna()


def _newey_west_se(x: np.ndarray, lags: int) -> float:
    """
    Standard error of the mean of ``x`` using a Newey-West (Bartlett) variance.

    With ``lags = 0`` this is exactly ``std(ddof=1) / sqrt(n)``. Overlapping
    h-day forward returns make consecutive daily ICs share h-1 days of outcome, so
    the IC series is serially correlated by construction. Bartlett weights
    ``1 - k/(lags+1)`` match the autocorrelation that an h-1 day overlap implies,
    so ``lags = h - 1`` is the matching correction (roughly: naive t / sqrt(h)).

    Args:
        x (np.ndarray): Observations (non-finite values are ignored).
        lags (int): Number of autocovariance lags to include.

    Returns:
        float: Standard error of the mean, or NaN if fewer than 3 observations.
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return np.nan

    d = x - x.mean()
    lrv = d @ d / (n - 1)
    for k in range(1, min(lags, n - 2) + 1):
        lrv += 2 * (1 - k / (lags + 1)) * (d[k:] @ d[:-k]) / (n - 1)

    return float(np.sqrt(max(lrv, 0.0) / n))


def information_coefficient(
    factor: pd.DataFrame,
    forward_returns: pd.DataFrame,
    method: str = "spearman",
) -> pd.Series:
    """
    Information Coefficient (IC): daily cross-sectional rank correlation
    between factor scores and subsequent returns.

    IC is the single most important number in factor research. A factor with
    IC = 0 has no predictive power. Anything above 0.02 consistently is
    considered useful in practice (the bar is low because markets are
    competitive). The sign convention here is: positive IC means high factor
    score predicts high return.

    The IC is computed **per day** and returned as a time series — the mean
    and the information ratio (IR = mean/std) are the summary statistics, but
    the series itself is needed for regime analysis.

    Args:
        factor (pd.DataFrame): Raw or pre-processed factor scores, dates x tickers.
        forward_returns (pd.DataFrame): Returns to predict (same shape).
            Typically ``returns.shift(-1)`` for 1-day-ahead predictions.
        method (str, optional): Correlation method. "spearman" is standard and
            robust to outliers. "pearson" is faster but influenced by extremes.
            Defaults to "spearman".

    Returns:
        pd.Series: Daily IC values indexed by date.

    Raises:
        ValueError: If ``method`` is not "spearman" or "pearson".
    """
    if method not in ("spearman", "pearson"):
        raise ValueError("method must be 'spearman' or 'pearson'")

    return _rowwise_corr(factor, forward_returns, method=method).rename("IC")


def ic_summary(ic_series: pd.Series, horizon: int = 1) -> dict:
    """
    Summarises an IC series into the standard factor scorecard metrics.

    ``horizon`` matters for the significance numbers. When the IC is measured
    against an h-day forward return, ICs on consecutive days overlap by h-1 days,
    so the naive t-stat (which treats them as independent) is inflated by about
    sqrt(h). For ``horizon > 1`` the standard error is therefore Newey-West with
    ``h - 1`` lags and the p-value uses ``n / h`` effective observations. For
    ``horizon = 1`` the output is identical to the plain one-sample t-test.

    Args:
        ic_series (pd.Series): Daily IC values from ``information_coefficient``.
        horizon (int, optional): Forward-return horizon the IC was computed
            against, in trading days. Defaults to 1.

    Returns:
        dict: ``n_days``, ``n_eff`` (n / horizon), ``mean_ic``, ``ic_std``,
            ``ic_se`` (standard error of the mean, overlap-adjusted), ``ir``
            (= mean/std), ``ic_t_stat`` (= mean / ic_se), ``ic_p_value`` (two-sided)
            and ``pct_positive`` (fraction of days with IC > 0).
    """
    horizon = max(int(horizon), 1)
    clean = ic_series.dropna()
    n     = len(clean)
    mean  = clean.mean()
    std   = clean.std(ddof=1)
    se    = _newey_west_se(clean.to_numpy(), lags=horizon - 1)

    t_stat = mean / se if np.isfinite(se) and se > 0 else np.nan
    n_eff  = n / horizon
    p_val  = 2 * scipy_stats.t.sf(abs(t_stat), df=max(n_eff - 1, 1)) if np.isfinite(t_stat) else np.nan

    return {
        "n_days"       : n,
        "n_eff"        : n_eff,
        "mean_ic"      : mean,
        "ic_std"       : std,
        "ic_se"        : se,
        "ir"           : mean / std if std > 0 else np.nan,
        "ic_t_stat"    : t_stat,
        "ic_p_value"   : p_val,
        "pct_positive" : (clean > 0).mean(),
    }


def quantile_returns(
    factor: pd.DataFrame,
    returns: pd.DataFrame,
    n_quantiles: int = 5,
    horizon: int = 1,
) -> pd.DataFrame:
    """
    Computes average forward returns per factor quantile.

    Stocks are sorted into ``n_quantiles`` buckets each day based on their
    factor score (Q1 = lowest scores, Q5 = highest). The daily equal-weight
    return of each bucket is averaged across time. A factor with good
    cross-sectional predictive power should show a monotonic relationship
    between quantile and average return.

    Args:
        factor (pd.DataFrame): Raw factor scores, dates x tickers.
        returns (pd.DataFrame): Log returns, dates x tickers.
        n_quantiles (int, optional): Number of quantile buckets. Defaults to 5.
        horizon (int, optional): Forward horizon in days. Defaults to 1.

    Buckets are equal-count (sizes differ by at most one name) and are formed
    only from names that have BOTH a factor value and a forward return that day.
    Ties are broken by column order.

    Returns:
        pd.DataFrame: Annualised forward return per quantile (rows = dates,
            columns = Q1..Qn), scaled by ``252 / horizon`` so that horizons are
            comparable (an h-day return is not an annual return times h). Call
            ``.mean()`` for the summary bar chart.
    """
    fwd = forward_returns(returns, horizon)
    f, r = factor.align(fwd, join="inner")
    valid = f.notna() & r.notna()
    f, r = f.where(valid), r.where(valid)

    n_valid = valid.sum(axis=1)
    ranks   = f.rank(axis=1, method="first")
    bucket  = np.ceil(ranks.div(n_valid.where(n_valid > 0), axis=0) * n_quantiles)

    result = pd.DataFrame({
        f"Q{k}": r.where(bucket == k).mean(axis=1) for k in range(1, n_quantiles + 1)
    })
    result = result[n_valid >= n_quantiles * 2].dropna(how="all")

    return result * (252 / horizon)


def factor_turnover(factor: pd.DataFrame, n_quantiles: int = 5) -> pd.Series:
    """
    Average daily turnover of the extreme quantiles.

    Turnover measures what fraction of the portfolio changes each day.
    A factor with 100% daily turnover requires trading every name every day —
    which is fine on paper but expensive in practice. High IC + high turnover
    means the gross alpha is real but the net alpha after transaction costs
    may not be.

    Args:
        factor (pd.DataFrame): Raw factor scores, dates x tickers.
        n_quantiles (int, optional): Number of quantile buckets. Defaults to 5.

    The measure is two-sided: every name that enters OR leaves the top quantile
    counts once, divided by the number of names held. In steady state entries
    equal exits, so ``turnover = 2 * entries / n_held`` and a name stays in the
    portfolio for about ``2 / turnover`` periods. Scale: 0 = nothing changes,
    2.0 = the whole book was replaced (every name left and a disjoint set came
    in), and ``2 * (1 - 1/n_quantiles)`` (1.6 for quintiles) = the book was
    re-drawn at random, i.e. the factor has no persistence at this frequency.

    The first valid day (nothing to compare against) and any day that follows a
    day with no factor values are NaN, not 1.0.

    Returns:
        pd.Series: Daily two-sided turnover of the top quantile (Q5 long leg).
            Take ``.mean()`` for the summary number.
    """
    # Top quantile membership: NaN ranks compare False, so missing names are never "in".
    # Plain numpy booleans on purpose: shift()+fillna(False) on a bool frame gives an
    # object-dtype frame in pandas 3, where ~ is a bitwise int inversion, not a negation.
    threshold = 1 - 1 / n_quantiles
    top = (factor.rank(axis=1, pct=True, na_option="keep") >= threshold).to_numpy()

    n_top   = top.sum(axis=1)
    valid   = n_top > 0
    prev    = np.vstack([np.zeros((1, top.shape[1]), dtype=bool), top[:-1]])
    changed = (top != prev).sum(axis=1)
    prev_ok = np.concatenate([[False], valid[:-1]])

    turnover = np.where(valid & prev_ok, changed / np.where(valid, n_top, 1), np.nan)
    return pd.Series(turnover, index=factor.index, name="top_q_turnover")


def ic_decay(
    factor: pd.DataFrame,
    returns: pd.DataFrame,
    horizons: Sequence[int] = (1, 5, 10, 21, 42, 63),
    method: str = "spearman",
) -> pd.DataFrame:
    """
    IC as a function of forward horizon (IC decay curve).

    A factor whose IC at horizon 5 is almost as high as at horizon 1 is
    likely capturing a persistent style exposure. One that decays quickly
    is a short-lived technical signal. The decay curve is the right way to
    choose the ``horizon`` argument in ``quantile_returns``.

    Args:
        factor (pd.DataFrame): Raw factor scores, dates x tickers.
        returns (pd.DataFrame): Log returns, dates x tickers.
        horizons (Sequence[int], optional): Horizons to evaluate. Defaults to
            (1, 5, 10, 21, 42, 63).
        method (str, optional): Correlation method. Defaults to "spearman".

    Returns:
        pd.DataFrame: IC summary (mean, IR) for each horizon. Rows = horizons,
            columns = keys from ``ic_summary``.
    """
    rows = []
    for h in horizons:
        ic  = information_coefficient(factor, forward_returns(returns, h), method=method)
        row = ic_summary(ic, horizon=h)    # overlap-adjusted t-stat / p-value
        row["horizon"] = h
        rows.append(row)
    return pd.DataFrame(rows).set_index("horizon")


def validate_factor(
    factor: pd.DataFrame,
    returns: pd.DataFrame,
    prices: pd.DataFrame | None = None,
    n_quantiles: int = 5,
    horizons: Sequence[int] = (1, 5, 21),
) -> dict:
    """
    Full factor report: IC summary, IC decay, quantile returns, turnover.

    One-stop function that assembles the standard factor scorecard.

    Args:
        factor (pd.DataFrame): Raw factor scores, dates x tickers.
        returns (pd.DataFrame): Log returns panel.
        prices (pd.DataFrame | None, optional): Only used for the turnover
            calculation. Not needed if factor is already available. Defaults
            to None.
        n_quantiles (int, optional): Quantile buckets. Defaults to 5.
        horizons (Sequence[int], optional): IC decay horizons. Defaults to
            (1, 5, 21).

    Returns:
        dict: Keys ``ic_series``, ``ic_summary``, ``ic_decay``,
            ``quantile_returns_mean``, ``turnover_mean``.
    """
    fwd_1d = returns.shift(-1)
    ic_s   = information_coefficient(factor, fwd_1d)
    qr     = quantile_returns(factor, returns, n_quantiles=n_quantiles, horizon=1)
    to     = factor_turnover(factor, n_quantiles=n_quantiles)
    decay  = ic_decay(factor, returns, horizons=horizons)

    return {
        "ic_series"           : ic_s,
        "ic_summary"          : ic_summary(ic_s),
        "ic_decay"            : decay,
        "quantile_returns_mean": qr.mean(),
        "turnover_mean"       : to.mean(),
    }


def split_dates(
    index: pd.Index,
    train_end: str,
    val_end: str,
    horizon: int = 0,
) -> dict[str, pd.DatetimeIndex]:
    """
    Date sets for train / val / test, purged so no forward-return window crosses a boundary.

    An IC dated ``t`` is computed against returns up to ``t + horizon``. Without a
    purge, the last ``horizon`` ICs of the train split are partly determined by
    validation-period returns (and likewise val -> test). Dropping the last
    ``horizon`` dates of every split removes that overlap.

    Args:
        index (pd.Index): All available dates.
        train_end (str): Last date of the training split.
        val_end (str): Last date of the validation split.
        horizon (int, optional): Forward-return horizon in days. Defaults to 0
            (no purge).

    Returns:
        dict[str, pd.DatetimeIndex]: Keys "train", "val", "test".
    """
    idx = pd.DatetimeIndex(index).sort_values()
    t_end, v_end = pd.Timestamp(train_end), pd.Timestamp(val_end)

    parts = {
        "train": idx[idx <= t_end],
        "val"  : idx[(idx > t_end) & (idx <= v_end)],
        "test" : idx[idx > v_end],
    }
    return {k: v[: max(len(v) - horizon, 0)] for k, v in parts.items()}


def ic_by_split(
    ic: pd.DataFrame,
    splits: dict[str, pd.Index],
    horizon: int = 1,
    min_obs: int = 60,
) -> pd.DataFrame:
    """
    IC scorecard per factor and per split (the stability check).

    A factor that works only in one split is a regime bet, not a signal. This
    puts every factor's mean IC, its overlap-adjusted standard error and t-stat
    side by side across splits.

    Args:
        ic (pd.DataFrame): Daily IC, dates x factors (one column per factor).
        splits (dict[str, pd.Index]): Split name -> dates, e.g. from ``split_dates``.
        horizon (int, optional): Forward-return horizon the ICs were computed
            against; drives the Newey-West correction. Defaults to 1.
        min_obs (int, optional): Minimum IC days for a (factor, split) cell to be
            reported. Defaults to 60.

    Returns:
        pd.DataFrame: MultiIndex (factor, split) with the keys of ``ic_summary``.
    """
    rows = []
    for split, dates in splits.items():
        sub = ic.reindex(pd.DatetimeIndex(dates))
        for name in ic.columns:
            s = sub[name].dropna()
            if len(s) < min_obs:
                continue
            rows.append({"factor": name, "split": split, **ic_summary(s, horizon=horizon)})

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).set_index(["factor", "split"])


def quantile_spread_summary(
    qr: pd.DataFrame,
    horizon: int = 1,
    top: str | None = None,
    bottom: str | None = None,
) -> dict:
    """
    Long-short spread and monotonicity of a quantile-return table.

    A good factor is not just "Q5 beats Q1": the middle quantiles should sit in
    between. ``monotonicity`` is the Spearman correlation between quantile number
    and mean return (+1 = perfectly increasing, -1 = perfectly decreasing); a
    spread that comes from one extreme bucket with a flat middle is much weaker
    evidence than a staircase.

    Args:
        qr (pd.DataFrame): Output of ``quantile_returns`` (dates x Q1..Qn).
        horizon (int, optional): Horizon used to build ``qr``; drives the
            Newey-West correction of the spread's t-stat. Defaults to 1.
        top, bottom (str | None, optional): Columns to difference. Default to the
            last and first column.

    Returns:
        dict: ``spread`` (mean top-minus-bottom, annualised), ``t_stat``
            (overlap-adjusted), ``monotonicity``, ``n_days``.
    """
    top    = top or qr.columns[-1]
    bottom = bottom or qr.columns[0]
    spread = (qr[top] - qr[bottom]).dropna()

    se   = _newey_west_se(spread.to_numpy(), lags=max(int(horizon) - 1, 0))
    mean = float(spread.mean()) if len(spread) else np.nan
    mono = scipy_stats.spearmanr(np.arange(qr.shape[1]), qr.mean().to_numpy())[0]

    return {
        "spread"      : mean,
        "t_stat"      : mean / se if np.isfinite(se) and se > 0 else np.nan,
        "monotonicity": float(mono),
        "n_days"      : len(spread),
    }


def lookahead_check(
    builders: dict[str, Callable],
    prices: pd.DataFrame,
    returns: pd.DataFrame,
    volume: pd.DataFrame | None = None,
    cut: str | pd.Timestamp | None = None,
    atol: float = 1e-12,
) -> pd.DataFrame:
    """
    Empirical look-ahead test for factor builders.

    Every factor must satisfy: its value at date ``t`` depends only on data up
    to ``t``. This checks it directly. Each builder is run twice, on the full
    panel and on a panel truncated at ``cut``; on dates ``<= cut`` the two
    results must be identical. A factor that peeks forward (a shift(-k), a
    full-sample mean, a scaler fitted on all dates) changes when the future is
    removed, and shows up here.

    Args:
        builders (dict[str, Callable]): Name -> ``fn(prices, returns, volume)``
            returning a dates x tickers factor DataFrame.
        prices, returns (pd.DataFrame): Full-sample panels.
        volume (pd.DataFrame | None, optional): Volume panel passed through to
            builders (may be None). Defaults to None.
        cut (str | pd.Timestamp | None, optional): Truncation date. Defaults to
            the date 60% of the way through the sample.
        atol (float, optional): Largest tolerated absolute difference.
            Defaults to 1e-12.

    Returns:
        pd.DataFrame: One row per factor with ``max_abs_diff``, ``nan_mismatch``
            (cells valid in one run but not the other), ``compared_cells`` and
            a boolean ``causal``.
    """
    cut = pd.Timestamp(cut) if cut is not None else prices.index[int(len(prices) * 0.6)]
    p_cut, r_cut = prices.loc[:cut], returns.loc[:cut]
    v_cut = volume.loc[:cut] if volume is not None else None

    rows = []
    for name, fn in builders.items():
        full = fn(prices, returns, volume).loc[:cut]
        part = fn(p_cut, r_cut, v_cut)
        both = full.notna() & part.notna()
        diff = (full - part).where(both).abs().to_numpy()
        rows.append({
            "factor"         : name,
            "max_abs_diff"   : float(np.nanmax(diff)) if both.to_numpy().any() else np.nan,
            "nan_mismatch"   : int((full.notna() != part.reindex_like(full).notna()).sum().sum()),
            "compared_cells" : int(both.sum().sum()),
        })

    out = pd.DataFrame(rows).set_index("factor")
    out["causal"] = (out["max_abs_diff"] <= atol) & (out["nan_mismatch"] == 0)
    return out


# ═══════════════════════════════════════════════════════════════
# Combiners
# ═══════════════════════════════════════════════════════════════

def _winsorized_zscore(panel: pd.DataFrame, q: float = 0.01) -> pd.DataFrame:
    """Clips each row at its own ``q`` / ``1 - q`` quantiles, then z-scores it (mean 0, std 1)."""
    clipped = panel.clip(panel.quantile(q, axis=1), panel.quantile(1 - q, axis=1), axis=0)
    return clipped.sub(clipped.mean(axis=1), axis=0).div(clipped.std(axis=1), axis=0)


def combine_factors(
    factors: dict[str, pd.DataFrame],
    weights: dict[str, float] | None = None,
    zscore_first: bool = True,
    method: str = "rank",
    skipna: bool = False,
    winsor_q: float = 0.01,
) -> pd.DataFrame:
    """
    Linearly combines multiple single-factor DataFrames into a composite alpha.

    Raw factor levels are incomparable (vol is negative and in std units;
    momentum is in log-return units; size is in log-dollar units). Rank-
    standardising each factor first removes the unit problem and equalises
    the contribution of outliers across factors.

    Weights may be negative (see ``ic_weights(signed=True)``): they are scaled so that
    their ABSOLUTE values sum to 1, which for positive weights is the same as before.
    A factor with weight 0 is left out entirely, so its NaNs cannot blank the composite.

    Args:
        factors (dict[str, pd.DataFrame]): Named factor DataFrames, all with the
            same shape (dates x tickers).
        weights (dict[str, float] | None, optional): Per-factor weights. Must
            match keys of ``factors``. If None, equal weights are used.
            Weights are internally normalised so that ``sum(abs(w)) == 1``.
        zscore_first (bool, optional): If True, cross-sectional normalise each
            factor before combining. Strongly recommended unless factors are
            already in the same units. Defaults to True.
        method (str, optional): The normalisation used when ``zscore_first`` is True.
            "rank" (default): rank-based z-score (``cross_sectional_zscore``), immune to
            outliers. "winsor": clip each row at the ``winsor_q`` / ``1 - winsor_q``
            quantiles and z-score it, which keeps the size of moves inside the tails.
        skipna (bool, optional): If True, a (date, ticker) where some factors are NaN
            is scored from the factors that exist, with their weights renormalised. A
            factor still in warm-up (a 252-day beta) then does not blank the composite
            for the first year. If False, any NaN factor makes the composite NaN there.
            Defaults to False.
        winsor_q (float, optional): Tail share clipped by ``method="winsor"``. Defaults to 0.01.

    Returns:
        pd.DataFrame: Composite factor scores, same shape as each input.

    Raises:
        ValueError: If ``method`` is unknown or every weight is zero.
    """
    if method not in ("rank", "winsor"):
        raise ValueError("method must be 'rank' or 'winsor'")

    if weights is None:
        weights = {k: 1.0 for k in factors}

    if set(weights) != set(factors):
        raise ValueError(f"weights and factors must have the same keys: {sorted(set(weights) ^ set(factors))}")
    total = sum(abs(v) for v in weights.values())
    if total == 0:
        raise ValueError("all weights are zero: there is nothing to combine")
    w = {k: weights[k] / total for k in factors if weights[k] != 0}

    scored = {}
    for name in w:
        f = factors[name]
        if not zscore_first:
            scored[name] = f
        elif method == "rank":
            scored[name] = cross_sectional_zscore(f)
        else:
            scored[name] = _winsorized_zscore(f, winsor_q)

    if not skipna:
        return sum(scored[k] * w[k] for k in scored)

    num = sum(scored[k].fillna(0.0) * w[k] for k in scored)
    den = sum(scored[k].notna() * abs(w[k]) for k in scored)
    return num / den.where(den > 0)


def ic_weights(
    ic_means: dict[str, float],
    floor: float = 0.0,
    signed: bool = False,
) -> dict[str, float]:
    """
    Turns per-factor mean IC into composite weights (``combine_factors``).

    Estimate the ICs on the TRAIN window only. A weight fitted on the same period it is
    judged on is in-sample, so the composite's train numbers are optimistic by construction
    and only its validation numbers mean anything.

    By default a factor with an IC below ``floor`` gets zero weight: its textbook sign is
    kept and a factor that failed in-sample is dropped, which respects the one-sided
    hypothesis of each factor. With ``signed=True`` the weight is the IC itself, so a
    factor that worked BACKWARDS in train is flipped. That is a data-driven choice
    (nothing in theory said to flip it) and must be confirmed out of sample before it is
    believed.

    Args:
        ic_means (dict[str, float]): Factor name -> mean IC on the training window.
        floor (float, optional): Minimum IC to receive weight (unsigned mode). Defaults to 0.0.
        signed (bool, optional): Allow negative weights. Defaults to False.

    Returns:
        dict[str, float]: Weights whose absolute values sum to 1 (all zero if nothing qualifies).
    """
    if signed:
        raw = dict(ic_means)
    else:
        raw = {k: max(v - floor, 0.0) for k, v in ic_means.items()}
    total = sum(abs(v) for v in raw.values())

    return {k: v / total if total else 0.0 for k, v in raw.items()}


def factor_correlation_matrix(
    factors: dict[str, pd.DataFrame],
    method: str = "spearman",
) -> pd.DataFrame:
    """
    Average daily cross-sectional rank correlation between factor pairs.

    Highly correlated factors carry redundant information — combining them
    does not diversify the composite. Orthogonal factors (low pairwise
    correlation) add independent information even when each one has modest
    IC on its own.

    Args:
        factors (dict[str, pd.DataFrame]): Named raw factor DataFrames.
        method (str, optional): Correlation method. Defaults to "spearman".

    Returns:
        pd.DataFrame: Square matrix (factors x factors) of average pairwise
            IC between each factor pair.
    """
    names   = list(factors.keys())
    mat     = pd.DataFrame(np.eye(len(names)), index=names, columns=names)

    for i, n1 in enumerate(names):
        for n2 in names[i + 1:]:
            daily = _rowwise_corr(factors[n1], factors[n2], method=method)
            avg   = float(daily.mean()) if len(daily) else np.nan
            mat.loc[n1, n2] = avg
            mat.loc[n2, n1] = avg

    return mat