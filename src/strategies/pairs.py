"""Pairs trading: cointegration screening and strategy execution.

Pipeline:
    1. ``cointegration_table`` — test EVERY candidate pair (correlation / sector /
                                cluster pre-filter first) and keep all the raw
                                statistics, selected or not.
    2. ``select_pairs``       — flag the table: Engle-Granger p-value corrected for
                                the number of tests (Benjamini-Hochberg), ADF on
                                the spread, half-life and hedge-ratio filters.
                                ``specs_from_table`` turns the rows you keep into
                                PairSpecs; ``screen_pairs`` runs 1 + 2 + that and
                                returns them.
    3. ``estimate_spread``    — OLS hedge ratio + spread time series.
    4. ``half_life``          — mean-reversion speed of the spread via OU model.
    5. ``PairsStrategy``      — z-score entry/exit signal generator.
    6. ``backtest_pair``      — single-pair P&L simulator (no transaction costs,
                                then with costs for robustness check).
    7. ``pairs_summary``      — aggregates results across all traded pairs.
    8. ``stability_check``    — do the selected pairs still mean-revert out of
                                sample, with the hedge ratio frozen?
    9. ``pairs_portfolio``    — all pairs in one per-ticker weight panel, ready for
                                ``signal_eval`` (same yardstick as factors and ML).
   10. ``rolling_pairs``      — Gatev-style walk-forward: re-select the pairs on
                                each formation window, trade them out of sample.

Leakage discipline
──────────────────
All screening (cointegration tests, hedge ratio estimation) must be done on
the TRAINING set only. The same pair might not be cointegrated out-of-sample,
which is the central challenge of statistical arbitrage. The pipeline enforces
this by accepting a ``train_end`` argument and refusing to look past it during
the screening phase.

Labelling convention
────────────────────
"Long the spread" means long ticker_a and short ticker_b by the hedge ratio
amount. The spread is defined as:

    spread_t = log(P_a,t) - hedge * log(P_b,t)

When the z-score of the spread exceeds +entry_z, the spread is high → short.
When it falls below -entry_z, the spread is low → long.

Economic interpretation
───────────────────────
A cointegrated pair shares a common stochastic trend: deviations from their
long-run equilibrium (the spread) are transient. The strategy bets that the
spread will revert to its mean — it is NOT directional in either stock.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from itertools import combinations
from typing import Iterable, Iterator

import numpy as np
import pandas as pd
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.multitest import multipletests
from statsmodels.tools import add_constant
from statsmodels.tsa.stattools import adfuller, coint

# ═══════════════════════════════════════════════════════════════
# Data structures
# ═══════════════════════════════════════════════════════════════


@dataclass
class PairSpec:
    """Immutable description of a cointegrated pair.

    All parameters are estimated on the training set and then held fixed during
    the trading phase. Using the full-sample estimates during trading would be a
    severe form of look-ahead bias.

    Attributes:
        ticker_a (str): First ticker (the "price" leg).
        ticker_b (str): Second ticker (the "hedge" leg).
        hedge_ratio (float): OLS coefficient of log(P_a) on log(P_b),
            estimated on the training window.
        spread_mean (float): In-sample mean of the spread.
        spread_std (float): In-sample std of the spread.
        half_life_days (float): Estimated Ornstein-Uhlenbeck half-life.
        adf_pvalue (float): ADF p-value of the spread on the training window.
            The spread is itself estimated (the hedge ratio was fitted on the
            same data), so the textbook ADF null distribution does not apply and
            this number is anti-conservative: use it as a second filter, not as
            a p-value. ``coint_pvalue`` is the valid one.
        coint_pvalue (float): Engle-Granger cointegration p-value
            (``statsmodels.tsa.stattools.coint``), whose critical values account
            for the estimated hedge ratio.
        train_corr (float): Pearson correlation of the log prices over the
            training window.
    """

    ticker_a: str
    ticker_b: str
    hedge_ratio: float
    spread_mean: float
    spread_std: float
    half_life_days: float
    adf_pvalue: float
    coint_pvalue: float
    train_corr: float


@dataclass
class TradeRecord:
    """Single round-trip trade record."""

    ticker_a: str
    ticker_b: str
    entry_date: pd.Timestamp
    exit_date: pd.Timestamp | None
    direction: str  # "long_spread" or "short_spread"
    entry_z: float
    exit_z: float | None
    gross_pnl: float  # log return of the spread position
    cost_bps: float
    net_pnl: float  # after costs


# ═══════════════════════════════════════════════════════════════
# Spread estimation
# ═══════════════════════════════════════════════════════════════


def estimate_spread(
    prices: pd.DataFrame,
    ticker_a: str,
    ticker_b: str,
    end: str | None = None,
    start: str | None = None,
) -> tuple[float, pd.Series]:
    """OLS hedge ratio and spread time series.

    Regresses log(P_a) on log(P_b) to find the hedge ratio h such that:

        spread_t = log(P_a,t) - h * log(P_b,t)

    is (approximately) stationary. Note that OLS is not symmetric:
    ``estimate_spread(P_a, P_b)`` and ``estimate_spread(P_b, P_a)`` give
    different hedge ratios. The convention here is that ``ticker_a`` is the
    "left-hand side" stock.

    The regression is run only on data up to ``end`` (training period) to
    prevent look-ahead bias. The returned spread series covers the full price
    history using the in-training hedge ratio.

    Args:
        prices (pd.DataFrame): Log prices or adjusted prices, dates x tickers.
        ticker_a (str): LHS ticker.
        ticker_b (str): RHS (hedge) ticker.
        end (str | None, optional): Last date of the estimation window.
            Defaults to None (use all data — only safe for EDA).
        start (str | None, optional): First date of the estimation window, for a
            rolling formation window. Defaults to None (from the first row).

    Returns:
        tuple[float, pd.Series]: (hedge_ratio, spread_series)
    """
    log_a = np.log(prices[ticker_a].dropna())
    log_b = np.log(prices[ticker_b].dropna())
    common = log_a.index.intersection(log_b.index)

    train_idx = common
    if start is not None:
        train_idx = train_idx[train_idx >= pd.Timestamp(start)]
    if end is not None:
        train_idx = train_idx[train_idx <= pd.Timestamp(end)]

    X = add_constant(log_b.loc[train_idx].to_numpy())
    y = log_a.loc[train_idx].to_numpy()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = OLS(y, X).fit()

    hedge = float(result.params[1])
    spread = log_a.loc[common] - hedge * log_b.loc[common]

    return hedge, spread


def half_life(spread: pd.Series) -> float:
    """Ornstein-Uhlenbeck half-life of mean reversion.

    Fits the AR(1) model:

        Δspread_t = a + κ * spread_{t-1} + ε_t        (κ = φ - 1)

    by OLS and recovers the half-life exactly from the autoregressive
    coefficient φ = 1 + κ:

        HL = -log(2) / log(1 + κ)

    (the common shortcut -log(2) / κ is only a first-order approximation: it
    overstates the half-life by about 7% at 5 days and 2% at 20 days).

    A half-life of 1 is not tradeable (the spread reverts in 1 day — bid-ask
    will eat the profit). A half-life above 250 is too slow (the position
    ties up capital for a year). Practically useful range: 5–60 days.

    Args:
        spread (pd.Series): Spread time series.

    Returns:
        float: Half-life in trading days. Returns ``np.nan`` if the fit does
            not imply monotone mean reversion (κ ≥ 0, or κ ≤ -1 where the
            spread flips sign every day and a half-life is meaningless).
    """
    clean = spread.dropna()
    delta = clean.diff().dropna()
    lagged = clean.shift(1).dropna()
    common = delta.index.intersection(lagged.index)

    X = add_constant(lagged.loc[common].to_numpy())
    y = delta.loc[common].to_numpy()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        kappa = OLS(y, X).fit().params[1]  # coefficient on lagged spread

    if not (-1.0 < kappa < 0.0):
        return np.nan  # not mean-reverting (or oscillating)
    return float(-np.log(2) / np.log1p(kappa))


# ═══════════════════════════════════════════════════════════════
# Screening
# ═══════════════════════════════════════════════════════════════


def _candidate_pairs(
    tickers: list[str],
    returns: pd.DataFrame,
    min_corr: float,
    sector_map: dict | None,
    same_sector_only: bool,
    cluster_map: dict | None = None,
    same_cluster_only: bool = False,
) -> Iterator[tuple[str, str]]:
    """Yields (a, b) pairs that pass the correlation pre-filter.

    Two complementary grouping filters are available and can be combined:

    ``same_sector_only``
        Restricts to GICS sector pairs (e.g. Technology–Technology). Useful
        when you want to enforce economic homogeneity, but empirically misses
        many cointegrated cross-sector pairs (EDA cluster 2 spans
        Energy/Financials/Industrials/Materials with 30/69 tickers).

    ``same_cluster_only``
        Restricts to pairs within the same empirical correlation cluster,
        derived from the Mantegna-distance dendrogram in the EDA. This is
        more data-driven: it captures cross-sector names that move together
        (e.g. TSLA in cluster 2 with energy names) while avoiding
        structurally unrelated pairs.

    You can use both filters together (AND logic) or either alone.
    Passing neither is the default: all pairs above ``min_corr`` are
    considered.

    A ticker that is missing from the map belongs to no group, so any pair
    containing it is excluded while the corresponding filter is on (two
    unmapped tickers do NOT count as "the same group").

    Args:
        tickers (list[str]): Candidate tickers to form pairs from.
        returns (pd.DataFrame): Log returns panel for correlation filtering.
        min_corr (float): Minimum return correlation threshold.
        sector_map (dict | None): Mapping of ticker to GICS sector.
        same_sector_only (bool): If True, restrict to pairs in the same sector.
        cluster_map (dict | None): ticker → cluster label (int or str).
            Obtain from ``diagnostics.correlation_linkage`` results.
            Defaults to None.
        same_cluster_only (bool): If True, only pairs in the same empirical
            cluster are considered; requires ``cluster_map``
            (``screen_pairs`` raises if it is missing). Defaults to False.

    Yields:
        tuple[str, str]: Candidate ticker pair ``(a, b)`` passing all filters.
    """
    corr = returns.corr()
    for a, b in combinations(tickers, 2):
        # ── GICS sector filter ────────────────────────────────────────────
        if same_sector_only:
            if a not in sector_map or b not in sector_map or sector_map[a] != sector_map[b]:
                continue
        # ── empirical cluster filter ──────────────────────────────────────
        if same_cluster_only:
            if a not in cluster_map or b not in cluster_map or cluster_map[a] != cluster_map[b]:
                continue
        if a not in corr.index or b not in corr.index:
            continue
        if corr.loc[a, b] >= min_corr:
            yield a, b


def cointegration_table(
    prices: pd.DataFrame,
    returns: pd.DataFrame,
    train_end: str,
    min_corr: float = 0.70,
    sector_map: dict | None = None,
    same_sector_only: bool = False,
    cluster_map: dict | None = None,
    same_cluster_only: bool = False,
    train_start: str | None = None,
    min_obs: int = 252,
) -> pd.DataFrame:
    """Runs the cointegration tests on EVERY candidate pair and keeps all the statistics.

    A candidate is a pair that passes the cheap pre-filter: daily-return correlation
    at least ``min_corr`` and, if asked, same sector / same empirical cluster (see
    ``_candidate_pairs``). Each candidate then gets an Engle-Granger p-value, an OLS
    hedge ratio, an ADF p-value on the estimated spread and a half-life. Nothing is
    dropped for failing a test: the table is the whole "family" of hypotheses that was
    tested, which is what a multiple-testing correction needs, and it lets a notebook
    show the funnel (tested -> cointegrated -> mean-reverting -> tradeable).
    ``select_pairs`` turns the table into a decision.

    The Engle-Granger test is run in ONE direction on purpose: ``ticker_a`` on
    ``ticker_b``, in the column order of ``prices``. The direction is fixed before
    looking at any data, so the p-value is valid. Taking the lower p-value of the two
    directions looks like extra power but inflates false positives (about 30% more
    pairs than the nominal level in a simulation on random walks), and a correction
    applied afterwards then protects less than it claims.

    **All statistics use only data in ``[train_start, train_end]``.**

    Args:
        prices (pd.DataFrame): Adjusted close prices, dates x tickers.
        returns (pd.DataFrame): Log returns (used for the correlation pre-filter only).
        train_end (str): Last date of the training window.
        min_corr (float, optional): Minimum daily-return correlation. Defaults to 0.70.
        sector_map (dict | None, optional): ticker -> sector, for ``same_sector_only``.
        same_sector_only (bool, optional): Only pairs inside one sector. Defaults to False.
        cluster_map (dict | None, optional): ticker -> cluster label, for ``same_cluster_only``.
        same_cluster_only (bool, optional): Only pairs inside one empirical cluster.
            Defaults to False.
        train_start (str | None, optional): First date of the window (None = from the
            first row). Set it for rolling formation windows. Defaults to None.
        min_obs (int, optional): Minimum common observations for a pair to be tested.
            Defaults to 252.

    Returns:
        pd.DataFrame: One row per tested pair with ``ticker_a``, ``ticker_b``,
            ``ret_corr`` (return correlation of the pre-filter), ``price_corr`` (of the
            log prices), ``n_obs``, ``coint_p`` (Engle-Granger), ``hedge_ratio``,
            ``spread_mean``, ``spread_std``, ``adf_p`` (anti-conservative, see
            ``PairSpec.adf_pvalue``) and ``half_life``.

    Raises:
        ValueError: If ``same_cluster_only`` is True without ``cluster_map``, or
            ``same_sector_only`` is True without ``sector_map``. Silently ignoring the
            filter would test a different set of pairs than the one asked for.
    """
    if same_cluster_only and not cluster_map:
        raise ValueError("same_cluster_only=True requires a non-empty cluster_map")
    if same_sector_only and not sector_map:
        raise ValueError("same_sector_only=True requires a non-empty sector_map")

    end_ts = pd.Timestamp(train_end)
    start_ts = pd.Timestamp(train_start) if train_start is not None else None

    def in_window(df: pd.DataFrame) -> pd.DataFrame:
        keep = df.index <= end_ts
        if start_ts is not None:
            keep = keep & (df.index >= start_ts)
        return df[keep].dropna(how="all")

    train_prices = in_window(prices)
    train_returns = in_window(returns)
    tickers = [t for t in prices.columns if t in train_prices.columns]
    ret_corr = train_returns.corr()

    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        for a, b in _candidate_pairs(
            tickers,
            train_returns,
            min_corr,
            sector_map,
            same_sector_only,
            cluster_map,
            same_cluster_only,
        ):
            pa = np.log(train_prices[a].dropna())
            pb = np.log(train_prices[b].dropna())
            common_idx = pa.index.intersection(pb.index)
            if len(common_idx) < min_obs:
                continue

            pa_train = pa.loc[common_idx].to_numpy()
            pb_train = pb.loc[common_idx].to_numpy()

            try:
                coint_p = float(coint(pa_train, pb_train)[1])
            except Exception:
                continue

            hedge, spread_full = estimate_spread(prices, a, b, end=train_end, start=train_start)
            s_train = spread_full.loc[common_idx]

            try:
                adf_p = float(adfuller(s_train.dropna().to_numpy(), maxlag=20, autolag="AIC")[1])
            except Exception:
                adf_p = np.nan

            rows.append(
                {
                    "ticker_a": a,
                    "ticker_b": b,
                    "ret_corr": float(ret_corr.loc[a, b]),
                    "price_corr": float(np.corrcoef(pa_train, pb_train)[0, 1]),
                    "n_obs": len(common_idx),
                    "coint_p": coint_p,
                    "hedge_ratio": hedge,
                    "spread_mean": float(s_train.mean()),
                    "spread_std": float(s_train.std(ddof=1)),
                    "adf_p": adf_p,
                    "half_life": half_life(s_train),
                }
            )

    columns = [
        "ticker_a",
        "ticker_b",
        "ret_corr",
        "price_corr",
        "n_obs",
        "coint_p",
        "hedge_ratio",
        "spread_mean",
        "spread_std",
        "adf_p",
        "half_life",
    ]
    return pd.DataFrame(rows, columns=columns)


def select_pairs(
    table: pd.DataFrame,
    fdr: float | None = 0.05,
    coint_pvalue_threshold: float = 0.05,
    adf_pvalue_threshold: float = 0.05,
    min_half_life: float = 5.0,
    max_half_life: float = 120.0,
    min_hedge_ratio: float | None = 0.2,
) -> pd.DataFrame:
    """Applies the selection rules to a ``cointegration_table`` and records every step.

    Why the correction: testing 190 pairs at 5% produces about 9 "cointegrated" pairs
    by chance alone, and nothing in a single p-value tells them apart from the real
    ones. The Benjamini-Hochberg step controls the expected share of false discoveries
    among the pairs it accepts (``fdr``), and its family is the WHOLE table, not just
    the pairs that happened to look good. Under the global null (no pair truly
    cointegrated) the chance of accepting anything at all is about ``fdr``.

    Filters, all of which must pass (``selected``):
        - ``pass_coint``: raw Engle-Granger p-value at most ``coint_pvalue_threshold``.
        - ``pass_fdr``: BH-adjusted p-value (``p_adj``) at most ``fdr``. Off if ``fdr`` is None.
        - ``pass_adf``: ADF p-value of the spread at most ``adf_pvalue_threshold``
          (anti-conservative second filter, not a p-value).
        - ``pass_half_life``: half-life inside ``[min_half_life, max_half_life]`` days (a
          NaN half-life, i.e. no mean reversion, fails). Too short is noise that costs
          eat, too long ties up capital.
        - ``pass_hedge``: ``hedge_ratio >= min_hedge_ratio``. A ratio near zero means the
          "pair" is one stock and a negative one means both legs are long. Off if None.

    Args:
        table (pd.DataFrame): Output of ``cointegration_table``.
        fdr (float | None, optional): Benjamini-Hochberg false discovery rate. None
            disables the correction (raw p-values only). Defaults to 0.05.
        coint_pvalue_threshold (float, optional): Raw Engle-Granger level. Defaults to 0.05.
        adf_pvalue_threshold (float, optional): ADF level. Defaults to 0.05.
        min_half_life (float, optional): Minimum half-life in days. Defaults to 5.
        max_half_life (float, optional): Maximum half-life in days. Defaults to 120.
        min_hedge_ratio (float | None, optional): Minimum hedge ratio. Defaults to 0.2.

    Returns:
        pd.DataFrame: The table plus ``p_adj`` and the boolean ``pass_*`` columns and
            ``selected``, sorted by Engle-Granger p-value (ADF p-value breaks ties).
    """
    out = table.copy()
    flags = ["pass_coint", "pass_fdr", "pass_adf", "pass_half_life", "pass_hedge", "selected"]
    if out.empty:
        for col in ["p_adj"] + flags:
            out[col] = pd.Series(dtype=float if col == "p_adj" else bool)
        return out

    out["p_adj"] = multipletests(out["coint_p"].to_numpy(), method="fdr_bh")[1]

    out["pass_coint"] = out["coint_p"] <= coint_pvalue_threshold
    out["pass_fdr"] = (out["p_adj"] <= fdr) if fdr is not None else True
    out["pass_adf"] = out["adf_p"] <= adf_pvalue_threshold
    out["pass_half_life"] = out["half_life"].between(min_half_life, max_half_life)
    out["pass_hedge"] = (
        (out["hedge_ratio"] >= min_hedge_ratio) if min_hedge_ratio is not None else True
    )
    out["selected"] = (
        out["pass_coint"]
        & out["pass_fdr"]
        & out["pass_adf"]
        & out["pass_half_life"]
        & out["pass_hedge"]
    )

    return out.sort_values(["coint_p", "adf_p"], kind="stable").reset_index(drop=True)


def specs_from_table(selected: pd.DataFrame, max_pairs: int | None = None) -> list[PairSpec]:
    """PairSpecs from the rows of a ``select_pairs`` table, in the order given.

    Pass the rows you want to trade: ``table[table["selected"]]``, or any other subset (the
    list a notebook builds with raw p-values, say). The ``pass_*`` flags are not looked at.

    Args:
        selected (pd.DataFrame): Rows of a ``select_pairs`` table.
        max_pairs (int | None, optional): Keep only the first ``max_pairs`` rows (the table is
            sorted by Engle-Granger p-value). None keeps all of them. Defaults to None.

    Returns:
        list[PairSpec]: One spec per row, with the hedge ratio, mean and std frozen from the
            window the table was computed on.
    """
    rows = selected if max_pairs is None else selected.head(max_pairs)
    return [
        PairSpec(
            ticker_a=r.ticker_a,
            ticker_b=r.ticker_b,
            hedge_ratio=r.hedge_ratio,
            spread_mean=r.spread_mean,
            spread_std=r.spread_std,
            half_life_days=r.half_life,
            adf_pvalue=r.adf_p,
            coint_pvalue=r.coint_p,
            train_corr=r.price_corr,
        )
        for r in rows.itertuples()
    ]


_specs_from_table = specs_from_table  # the name this function had before it became public


def screen_pairs(
    prices: pd.DataFrame,
    returns: pd.DataFrame,
    train_end: str,
    min_corr: float = 0.70,
    adf_pvalue_threshold: float = 0.05,
    coint_pvalue_threshold: float = 0.05,
    min_half_life: float = 5.0,
    max_half_life: float = 120.0,
    sector_map: dict | None = None,
    same_sector_only: bool = False,
    cluster_map: dict | None = None,
    same_cluster_only: bool = False,
    max_pairs: int = 50,
    fdr: float | None = 0.05,
    min_hedge_ratio: float | None = 0.2,
    train_start: str | None = None,
) -> list[PairSpec]:
    """Screens all candidate pairs for cointegration on the training window.

    Five-stage filter (``cointegration_table`` runs the tests, ``select_pairs`` applies
    the rules):
        1. Correlation pre-filter (cheap) — discard pairs whose daily-return
           correlation is below ``min_corr`` before running any statistical
           tests.
        2. Engle-Granger cointegration test (moderate cost), corrected for the number of
           pairs tested (Benjamini-Hochberg, ``fdr``).
        3. ADF on the estimated spread (a second, anti-conservative check:
           see ``PairSpec.adf_pvalue``).
        4. Half-life filter — removes pairs that revert too fast or too slowly
           to trade profitably at daily frequency.
        5. Hedge-ratio filter — a ratio below ``min_hedge_ratio`` is not a hedge.

    Passing a screen on the training window is a necessary condition, not
    evidence of a tradeable pair: some pass by chance even after the correction.
    Confirm the survivors out of sample with ``stability_check``.

    **All tests run exclusively on data up to ``train_end``.** This is the most
    important invariant in the function — violating it contaminates the
    backtest.

    To see the whole funnel (how many pairs were tested and where each one failed) call
    ``cointegration_table`` and ``select_pairs`` yourself. To reproduce the previous
    behaviour of this function (raw p-values, no hedge-ratio filter) pass
    ``fdr=None, min_hedge_ratio=None``.

    Grouping filters (see ``_candidate_pairs`` for full explanation):

    ``same_sector_only=True``
        Restricts to GICS-sector-matched pairs. Strong economic prior but misses
        cross-sector cointegration. In the 69-ticker EDA, empirical cluster 2
        spans Energy/Financials/Industrials/Materials (30 tickers), so
        ``same_sector_only=True`` would skip all cross-sector pairs within that
        cluster — use with care.

    ``same_cluster_only=True`` (requires ``cluster_map``)
        Restricts to empirically co-clustered pairs from the Mantegna-distance
        dendrogram. More data-driven, captures cross-sector comovement.

    Both can be combined (AND logic).

    Args:
        prices (pd.DataFrame): Adjusted close prices, dates x tickers.
        returns (pd.DataFrame): Log returns panel (used for correlation only).
        train_end (str): Last date of the training window.
        min_corr (float, optional): Minimum Pearson correlation to pass stage 1.
            Defaults to 0.70. Lower values increase recall but add noise.
        adf_pvalue_threshold (float, optional): ADF significance level.
            Defaults to 0.05.
        coint_pvalue_threshold (float, optional): Engle-Granger significance
            level. Defaults to 0.05.
        min_half_life (float, optional): Minimum half-life in days. Defaults
            to 5.
        max_half_life (float, optional): Maximum half-life in days. Defaults
            to 120.
        sector_map (dict | None, optional): ticker → GICS sector string. Used
            with ``same_sector_only=True``. Defaults to None.
        same_sector_only (bool, optional): Restrict search to intra-sector
            pairs. Defaults to False.
        cluster_map (dict | None, optional): ticker → cluster label (int/str).
            Derived from ``diagnostics.correlation_linkage``. Used with
            ``same_cluster_only=True``. Defaults to None.
        same_cluster_only (bool, optional): Restrict search to pairs within
            the same empirical correlation cluster. Defaults to False.
        max_pairs (int, optional): Maximum number of pairs to return, ranked
            by Engle-Granger p-value (ADF p-value breaks ties). Defaults to 50.
        fdr (float | None, optional): Benjamini-Hochberg false discovery rate over all
            pairs tested; None keeps raw p-values. Defaults to 0.05.
        min_hedge_ratio (float | None, optional): Minimum hedge ratio; None disables
            the filter. Defaults to 0.2.
        train_start (str | None, optional): First date of the window, for rolling
            formation windows. Defaults to None (from the first row).

    Returns:
        list[PairSpec]: Surviving pairs sorted by Engle-Granger p-value
            ascending.
    """
    table = cointegration_table(
        prices,
        returns,
        train_end,
        min_corr,
        sector_map,
        same_sector_only,
        cluster_map,
        same_cluster_only,
        train_start=train_start,
    )
    chosen = select_pairs(
        table,
        fdr,
        coint_pvalue_threshold,
        adf_pvalue_threshold,
        min_half_life,
        max_half_life,
        min_hedge_ratio,
    )

    return specs_from_table(chosen[chosen["selected"]], max_pairs)


# ═══════════════════════════════════════════════════════════════
# Strategy & backtest
# ═══════════════════════════════════════════════════════════════


class PairsStrategy:
    """Z-score-based entry/exit signal generator for a single pair.

    By default the spread z-score is computed using the in-training mean and
    std from the ``PairSpec`` — these are fixed and never updated. This is a
    deliberate simplification that removes any possibility of look-ahead bias,
    but it cannot follow a spread whose level drifts: out of sample the spread
    often settles around a new mean, and a z-score measured from the old one then
    sits beyond the entry band for months (see ``stability_check``, ``drift_z``).

    ``z_window`` switches to a rolling baseline: mean and std of the PREVIOUS
    ``z_window`` bars (the current bar is excluded). That exclusion matters. If the
    current bar is part of its own baseline, |z| can never exceed (n - 1) / sqrt(n)
    (4.25 for n = 20), so a stop at 4 sigma would almost never fire.

    Entry rules (only when flat, and only inside the band entry_z < |z| < stop_z):
        - Short spread (short a, long b * hedge) when z > +entry_z
        - Long spread  (long a, short b * hedge) when z < -entry_z

    Exit rules:
        - Close when the spread has come back to within exit_z of its mean
          (mean reversion)
        - Stop-loss when |z| >= stop_z  (spread is diverging, cut the loss)
        - Close at ``max_holding`` days unconditionally

    After a stop-loss or a time-out the strategy stays flat until |z| is back
    inside the entry band. Without that cool-down a spread that keeps diverging
    would be re-entered on the same bar (z is still beyond entry_z), so neither
    exit would ever take effect.

    Args:
        spec (PairSpec): In-training pair parameters.
        entry_z (float, optional): Z-score threshold to open a position. Defaults to 2.0.
        exit_z (float, optional): Z-score threshold to close a profitable position. Defaults to 0.5.
        stop_z (float, optional): Z-score threshold for stop-loss. Defaults to 3.5.
        max_holding (int, optional): Maximum days to hold an open position. Defaults to 63.
        lag (int, optional): Rows between the bar a signal is computed on and the bar its
            position earns. 1 (default) means execution at the close of the
            signal day; 2 means execution at the next close, the conservative
            choice because the z-score is built from the same close. Defaults to 1.
        z_window (int | None, optional): Rolling baseline length in bars, or None for the
            frozen in-training mean/std. Defaults to None.

    Raises:
        ValueError: If thresholds do not satisfy ``0 <= exit_z < entry_z < stop_z``,
            ``lag < 1``, or ``z_window < 5``.
    """

    def __init__(
        self,
        spec: PairSpec,
        entry_z: float = 2.0,
        exit_z: float = 0.5,
        stop_z: float = 3.5,
        max_holding: int = 63,
        lag: int = 1,
        z_window: int | None = None,
    ):
        if not (0 <= exit_z < entry_z < stop_z):
            raise ValueError("need 0 <= exit_z < entry_z < stop_z")
        if lag < 1:
            raise ValueError("lag must be >= 1 (a signal cannot earn the return of its own bar)")
        if z_window is not None and z_window < 5:
            raise ValueError("z_window must be at least 5 bars (or None for the frozen baseline)")
        self.spec = spec
        self.entry_z = entry_z
        self.exit_z = exit_z
        self.stop_z = stop_z
        self.max_holding = max_holding
        self.lag = lag
        self.z_window = z_window

    def z_score(self, spread: pd.Series) -> pd.Series:
        """Standardises the spread.

        Frozen baseline (``z_window`` None): the in-training mean and std of the
        ``PairSpec``. Rolling baseline: mean and std of the previous ``z_window`` bars,
        shifted by one so the current bar is not part of its own baseline. NaN until a
        full window exists.
        """
        if self.z_window is None:
            return (spread - self.spec.spread_mean) / self.spec.spread_std
        base = spread.shift(1).rolling(self.z_window, min_periods=self.z_window)
        return (spread - base.mean()) / base.std()

    def positions_from_z(self, z: pd.Series) -> pd.Series:
        """The entry/exit state machine on a z-score series: +1, -1 or 0.

        The position at row ``t`` is DECIDED with ``z_t``, at the close of ``t``, and is
        not shifted: see ``signals`` for the version that already carries the execution
        lag. The machine starts flat at the first row it is given. A NaN z-score closes
        the position.

        Args:
            z (pd.Series): Spread z-score.

        Returns:
            pd.Series: Position decided at each close.
        """
        values = z.to_numpy(dtype=float)
        pos = np.zeros(len(values))
        state = 0  # current position
        holding_days = 0
        cooling = False  # True after a forced exit, until |z| is back inside the entry band

        for i, zi in enumerate(values):
            if np.isnan(zi):
                pos[i] = 0
                continue

            # Close conditions
            if state != 0:
                holding_days += 1
                mean_rev = (state == 1 and zi >= -self.exit_z) or (
                    state == -1 and zi <= self.exit_z
                )
                stop = abs(zi) >= self.stop_z
                timeout = holding_days >= self.max_holding

                if mean_rev or stop or timeout:
                    cooling = cooling or (
                        not mean_rev
                    )  # stop or time-out: do not re-enter straight away
                    state = 0
                    holding_days = 0

            if cooling and abs(zi) < self.entry_z:
                cooling = False

            # Entry conditions (only when flat, not cooling, and not already beyond the stop level)
            if state == 0 and not cooling and abs(zi) < self.stop_z:
                if zi < -self.entry_z:
                    state = 1  # long spread
                    holding_days = 0
                elif zi > self.entry_z:
                    state = -1  # short spread
                    holding_days = 0

            pos[i] = state

        return pd.Series(pos, index=z.index, dtype=float)

    def raw_positions(self, spread: pd.Series) -> pd.Series:
        """Position decided at the close of each bar, BEFORE the execution lag.

        This is the convention of ``signal_eval``, whose ``portfolio_returns`` applies the
        one-day delay itself: feed it these positions (through ``pair_weights``), not
        ``signals``, or the delay is applied twice.

        Args:
            spread (pd.Series): Spread series.

        Returns:
            pd.Series: +1 = long spread, -1 = short spread, 0 = flat.
        """
        return self.positions_from_z(self.z_score(spread))

    def signals(self, spread: pd.Series) -> pd.Series:
        """Generates daily position signals: +1, -1, or 0.

        The signal decided at the close of bar t is held during bar t + ``lag``
        (see the ``lag`` attribute): the output is already shifted, so it can be
        multiplied directly with the same-bar spread return.

        Args:
            spread (pd.Series): Out-of-sample spread series.

        Returns:
            pd.Series: +1 = long spread, -1 = short spread, 0 = flat.
        """
        return self.raw_positions(spread).shift(self.lag).fillna(0)


def backtest_pair(
    prices: pd.DataFrame,
    spec: PairSpec,
    strategy: PairsStrategy,
    start: str,
    end: str,
    cost_bps: float = 5.0,
) -> dict:
    """Simulates the P&L of one pair from ``start`` to ``end``.

    The spread and z-score are computed using the fixed ``spec`` parameters
    (in-training hedge ratio, mean, std; or the rolling baseline of the strategy if
    it has a ``z_window``). Daily P&L of the spread position is:

        PnL_t = position_t * (r_a,t - hedge * r_b,t)

    where ``position`` is +1, -1, or 0 and already carries the execution lag of
    ``strategy`` (the position decided at the close of bar t-1 earns bar t).
    The P&L is per unit of leg-a notional, in log-return terms (a small-return
    approximation of the long/short return). Transaction costs are charged on
    the bar the position changes.

    Args:
        prices (pd.DataFrame): Adjusted close prices, dates x tickers.
        spec (PairSpec): In-training pair parameters.
        strategy (PairsStrategy): Signal generator.
        start (str): First date of the evaluation window.
        end (str): Last date of the evaluation window.
        cost_bps (float, optional): Round-trip cost of ONE leg, in basis
            points; 5 bps is aggressive for liquid large-caps, 10 bps
            conservative. An entry or an exit trades both legs (1 unit of a,
            |hedge| units of b) and each leg-event pays cost_bps / 2, so one
            event costs cost_bps * (1 + |hedge|) / 2 per unit of position
            (= cost_bps when the hedge ratio is 1); a flip from +1 to -1 pays
            for two units. Market impact and borrow costs are not modelled.
            Defaults to 5.

    Returns:
        dict: Contains ``pnl`` (daily net P&L Series), ``cumulative_pnl``,
            ``sharpe``, ``max_drawdown``, ``n_trades`` (including a trade still
            open on the last bar), ``win_rate``, ``avg_holding_days``,
            ``gross_sharpe`` (before costs) and ``cost_bps``.
    """
    mask = (prices.index >= pd.Timestamp(start)) & (prices.index <= pd.Timestamp(end))
    p_a = np.log(prices.loc[mask, spec.ticker_a].dropna())
    p_b = np.log(prices.loc[mask, spec.ticker_b].dropna())
    common = p_a.index.intersection(p_b.index)

    spread = p_a.loc[common] - spec.hedge_ratio * p_b.loc[common]
    if strategy.z_window is None:
        pos = strategy.signals(spread)
    else:
        # A rolling baseline needs the bars before ``start``; the state machine itself
        # still starts flat at ``start``, so no position is carried in from before it.
        hist = prices.loc[prices.index <= pd.Timestamp(end)]
        z = strategy.z_score(
            np.log(hist[spec.ticker_a]) - spec.hedge_ratio * np.log(hist[spec.ticker_b])
        )
        pos = strategy.positions_from_z(z.reindex(common)).shift(strategy.lag).fillna(0)

    r_a = p_a.loc[common].diff()
    r_b = p_b.loc[common].diff()
    spread_return = pos * (r_a - spec.hedge_ratio * r_b)

    # Transaction cost: proportional to position traded (1 unit per entry/exit, 2 for a flip),
    # on both legs: 1 unit of a plus |hedge| units of b, each leg-event paying cost_bps / 2.
    units_traded = pos.diff().abs().fillna(0)
    cost_per_day = units_traded * (cost_bps / 10_000) * (1 + abs(spec.hedge_ratio)) / 2

    gross_pnl = spread_return.fillna(0)
    net_pnl = gross_pnl - cost_per_day

    cum = net_pnl.cumsum()
    cum_arr = np.exp(np.concatenate([[0.0], cum.to_numpy()]))  # equity starts at 1.0

    running_max = np.maximum.accumulate(cum_arr)
    dd_arr = (cum_arr - running_max) / running_max
    mdd = float(dd_arr.min())

    # Trade statistics
    trades = _extract_trades(pos, net_pnl)
    n_trades = len(trades)
    win_rate = float(np.mean([t["pnl"] > 0 for t in trades])) if trades else np.nan
    avg_hold = float(np.mean([t["days"] for t in trades])) if trades else np.nan

    vol = net_pnl.std(ddof=1) * np.sqrt(252)
    sr = net_pnl.mean() * 252 / vol if vol > 0 else np.nan
    gvol = gross_pnl.std(ddof=1) * np.sqrt(252)
    gsr = gross_pnl.mean() * 252 / gvol if gvol > 0 else np.nan

    return {
        "pnl": net_pnl,
        "cumulative_pnl": cum,
        "sharpe": sr,
        "gross_sharpe": gsr,
        "max_drawdown": mdd,
        "n_trades": n_trades,
        "win_rate": win_rate,
        "avg_holding_days": avg_hold,
        "cost_bps": cost_bps,
    }


def _extract_trades(pos: pd.Series, net_pnl: pd.Series) -> list[dict]:
    """Extracts round-trip trade records from a position series.

    A trade's P&L is net of costs: the entry cost sits on the first bar of the
    trade, and the exit cost on the bar the position returns to zero, which is
    added to the trade (a bar that flips straight into the opposite position
    belongs to the new trade). A trade still open on the last bar is closed
    there at the last mark.
    """
    trades = []
    in_trade = False
    start_idx = None
    direction = 0
    n = len(pos)

    def record(first: int, last: int, include_next: bool) -> None:
        stop = last + 2 if include_next and last + 1 < n else last + 1
        trades.append(
            {
                "entry": pos.index[first],
                "exit": pos.index[last],
                "days": last - first + 1,
                "dir": direction,
                "pnl": net_pnl.iloc[first:stop].sum(),
            }
        )

    for i, p in enumerate(pos.to_numpy()):
        if not in_trade and p != 0:
            in_trade = True
            start_idx = i
            direction = p
        elif in_trade and (p == 0 or p != direction):
            record(
                start_idx, i - 1, include_next=(p == 0)
            )  # p == 0: bar i holds only the exit cost
            in_trade = False
            if p != 0:
                in_trade = True
                start_idx = i
                direction = p

    if in_trade:
        record(start_idx, n - 1, include_next=False)

    return trades


# ═══════════════════════════════════════════════════════════════
# Portfolio-level aggregation
# ═══════════════════════════════════════════════════════════════


def pairs_summary(
    prices: pd.DataFrame,
    pairs: list[PairSpec],
    start: str,
    end: str,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
    stop_z: float = 3.5,
    cost_bps: float = 5.0,
    max_holding: int = 63,
    lag: int = 1,
) -> pd.DataFrame:
    """Runs the backtest for every pair and returns a summary DataFrame.

    Each pair is backtested independently (``backtest_pair``). Combining the
    pairs into a portfolio is left to the caller: take the ``pnl`` Series that
    ``backtest_pair`` returns for each pair and average them.

    Args:
        prices (pd.DataFrame): Adjusted close prices, dates x tickers.
        pairs (list[PairSpec]): Surviving pairs from ``screen_pairs``.
        start (str): First date of the evaluation window.
        end (str): Last date of the evaluation window.
        entry_z (float, optional): Entry z-score. Defaults to 2.0.
        exit_z (float, optional): Exit z-score. Defaults to 0.5.
        stop_z (float, optional): Stop z-score. Defaults to 3.5.
        cost_bps (float, optional): Round-trip cost of one leg in bps (see
            ``backtest_pair``). Defaults to 5.
        max_holding (int, optional): Time-out in bars. Defaults to 63.
        lag (int, optional): Execution lag in bars (see ``PairsStrategy``).
            Defaults to 1.

    Returns:
        pd.DataFrame: One row per pair with Sharpe, max drawdown, win rate,
            trade count, half-life, ADF and Engle-Granger p-values, and the
            in-sample correlation of the log prices.
    """
    rows = []
    for spec in pairs:
        strat = PairsStrategy(
            spec, entry_z=entry_z, exit_z=exit_z, stop_z=stop_z, max_holding=max_holding, lag=lag
        )
        try:
            result = backtest_pair(prices, spec, strat, start, end, cost_bps=cost_bps)
        except Exception as exc:
            rows.append({"pair": f"{spec.ticker_a}/{spec.ticker_b}", "error": str(exc)})
            continue

        rows.append(
            {
                "pair": f"{spec.ticker_a}/{spec.ticker_b}",
                "ticker_a": spec.ticker_a,
                "ticker_b": spec.ticker_b,
                "sharpe": result["sharpe"],
                "gross_sharpe": result["gross_sharpe"],
                "max_drawdown": result["max_drawdown"],
                "n_trades": result["n_trades"],
                "win_rate": result["win_rate"],
                "avg_holding": result["avg_holding_days"],
                "half_life_days": spec.half_life_days,
                "adf_pvalue": spec.adf_pvalue,
                "coint_pvalue": spec.coint_pvalue,
                "train_corr": spec.train_corr,
                "hedge_ratio": spec.hedge_ratio,
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.set_index("pair")
    return df.sort_values("sharpe", ascending=False) if "sharpe" in df else df


# ═══════════════════════════════════════════════════════════════
# Out-of-sample stability
# ═══════════════════════════════════════════════════════════════


def stability_check(
    prices: pd.DataFrame,
    pairs: list[PairSpec],
    start: str,
    end: str | None = None,
) -> pd.DataFrame:
    """Does each selected pair still mean-revert out of sample, with the hedge ratio frozen?

    Selection on the training window is a necessary condition only. This looks at a later
    window (validation, say) from three angles:

        - ``adf_p_frozen``: ADF p-value of the spread built with the FROZEN training hedge
          ratio, which is exactly the series the strategy trades. The hedge ratio is not
          re-estimated here, so the usual Dickey-Fuller distribution applies and this IS a
          valid p-value (unlike the in-sample ADF, which uses a fitted spread).
        - ``coint_p_refit``: fresh Engle-Granger p-value on the new window: is the
          relationship still there at all, whatever the old ratio says?
        - ``half_life_oos``: half-life of the frozen spread on the new window.

    and measures how far the spread level moved:

        - ``drift_z``: new mean of the spread minus the training mean, in training standard
          deviations. A frozen z-score is built from the training mean, so a ``drift_z``
          of 2 means the strategy sees |z| near the entry threshold all the time.
        - ``std_ratio``: new spread std over the training std.

    Args:
        prices (pd.DataFrame): Adjusted close prices, dates x tickers.
        pairs (list[PairSpec]): Pairs selected on an earlier window.
        start (str): First date of the out-of-sample window.
        end (str | None, optional): Last date. Defaults to the end of ``prices``.

    Returns:
        pd.DataFrame: One row per pair (index ``"A/B"``) with the columns above and
            ``n_obs``. Statistics that cannot be computed are NaN.
    """
    window = prices.loc[pd.Timestamp(start) : (pd.Timestamp(end) if end is not None else None)]

    rows = {}
    for spec in pairs:
        la = np.log(window[spec.ticker_a].dropna())
        lb = np.log(window[spec.ticker_b].dropna())
        idx = la.index.intersection(lb.index)
        spread = la.loc[idx] - spec.hedge_ratio * lb.loc[idx]

        row = {
            "n_obs": len(idx),
            "adf_p_frozen": np.nan,
            "coint_p_refit": np.nan,
            "half_life_oos": np.nan,
            "drift_z": np.nan,
            "std_ratio": np.nan,
        }
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if len(idx) >= 60:
                try:
                    row["adf_p_frozen"] = float(adfuller(spread.to_numpy(), autolag="AIC")[1])
                    row["coint_p_refit"] = float(
                        coint(la.loc[idx].to_numpy(), lb.loc[idx].to_numpy())[1]
                    )
                except Exception:
                    pass
                row["half_life_oos"] = half_life(spread)
                row["drift_z"] = float((spread.mean() - spec.spread_mean) / spec.spread_std)
                row["std_ratio"] = float(spread.std(ddof=1) / spec.spread_std)
        rows[f"{spec.ticker_a}/{spec.ticker_b}"] = row

    return pd.DataFrame.from_dict(rows, orient="index")


# ═══════════════════════════════════════════════════════════════
# Portfolio of pairs
# ═══════════════════════════════════════════════════════════════


def pair_weights(
    positions: pd.Series,
    spec: PairSpec,
    columns: Iterable[str],
) -> pd.DataFrame:
    """Per-ticker weights of one pair: ``w_a = pos / (1 + |h|)``, ``w_b = -pos * h / (1 + |h|)``.

    Gross exposure is 1 while the pair is open. The leg ratio ``h`` hedges the pair in
    log-price terms (it is dollar-neutral only when ``h = 1``). All other tickers get 0,
    so the panels of several pairs can simply be added.

    Args:
        positions (pd.Series): Position per bar: +1 long spread, -1 short spread, 0 flat.
            For ``signal_eval`` pass the positions DECIDED at each close
            (``PairsStrategy.raw_positions``), see ``pairs_portfolio``.
        spec (PairSpec): The pair (uses ``ticker_a``, ``ticker_b``, ``hedge_ratio``).
        columns (Iterable[str]): All tickers of the panel.

    Returns:
        pd.DataFrame: Weights, dates x tickers.
    """
    scale = 1 + abs(spec.hedge_ratio)
    w = pd.DataFrame(0.0, index=positions.index, columns=list(columns))
    w[spec.ticker_a] = positions / scale
    w[spec.ticker_b] = -positions * spec.hedge_ratio / scale

    return w


def pairs_portfolio(
    prices: pd.DataFrame,
    pairs: list[PairSpec],
    start: str | None = None,
    end: str | None = None,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
    stop_z: float = 3.5,
    max_holding: int = 63,
    lag: int = 1,
    window_mult: float | None = None,
    hold_mult: float | None = None,
    min_window: int = 20,
) -> dict:
    """Trades every pair with ``PairsStrategy`` and combines them into ONE weight panel.

    This is the bridge to ``signal_eval``: the panel is on the same footing as a factor
    or an ML signal, so Sharpe (with its interval), beta, alpha and costs are measured by
    the same code::

        res = pairs_portfolio(prices, pairs, start=VAL_START, end=VAL_END)
        signal_eval.evaluate_weights(res["weights"], returns)

    Capital is split equally between the pairs (each pair's weights are divided by the
    number of pairs, so gross exposure is at most 1); a pair that is flat leaves its share
    in cash. Weights are the TARGET decided at each close and are not shifted:
    ``signal_eval`` applies the one-day delay. A ``lag`` above 1 is honoured by shifting
    the target by ``lag - 1`` extra bars, so the total delay is ``lag``.

    Two things differ from ``backtest_pair``. Its P&L is per unit of leg-a notional, in
    log returns, with its own cost model (``cost_bps`` is the round-trip cost of ONE leg:
    each leg-event pays half of it); here the P&L is a simple return per unit of gross
    exposure and ``signal_eval.evaluate_weights(cost_bps=...)`` charges that many bps per
    unit of traded notional (one side). A ``backtest_pair`` cost of 5 bps corresponds to
    ``cost_bps=2.5`` there. Also, the weights are treated as rebalanced to target every
    day, so the small drift of the legs inside a trade is not charged.

    Each pair's state machine starts flat at ``start``. With a rolling z-score the bars
    before ``start`` feed the baseline but never a position.

    Args:
        prices (pd.DataFrame): Adjusted close prices, dates x tickers.
        pairs (list[PairSpec]): Pairs with frozen hedge ratio, mean and std.
        start (str | None, optional): First bar that may hold a position. Defaults to
            the first row.
        end (str | None, optional): Last bar. Defaults to the last row.
        entry_z (float, optional): Z-score threshold to enter a trade. Defaults to 2.0.
        exit_z (float, optional): Z-score threshold to exit on mean reversion. Defaults to 0.5.
        stop_z (float, optional): Z-score threshold for stop-loss. Defaults to 3.5.
        max_holding (int, optional): Time-out in bars. Defaults to 63.
        lag (int, optional): Execution lag in bars (see ``PairsStrategy``). Defaults to 1.
        window_mult (float | None, optional): If set, use a rolling z-score with window
            ``max(min_window, round(window_mult * half_life))`` per pair instead of the
            frozen baseline. Defaults to None (frozen).
        hold_mult (float | None, optional): If set, time-out = ``round(hold_mult *
            half_life)`` bars per pair instead of ``max_holding``: a pair that reverts in
            5 days should not be held for 63. Defaults to None.
        min_window (int, optional): Floor of the rolling window. Defaults to 20.

    Returns:
        dict: ``weights`` (combined target weights, same index and columns as ``prices``,
            zero outside ``[start, end]``), ``positions`` (decided position per pair),
            ``zscores`` (per pair), ``pair_weights`` (dict "A/B" -> weight panel) and
            ``specs``.
    """
    idx = prices.index
    end_ts = pd.Timestamp(end) if end is not None else idx[-1]
    start_ts = pd.Timestamp(start) if start is not None else idx[0]
    hist = prices.loc[idx <= end_ts]
    log_hist = np.log(hist)

    positions, zscores, per_pair = {}, {}, {}
    for spec in pairs:
        hl = spec.half_life_days if np.isfinite(spec.half_life_days) else None
        z_window = (
            max(min_window, int(round(window_mult * hl)))
            if window_mult and hl
            else (min_window if window_mult else None)
        )
        hold = max(1, int(round(hold_mult * hl))) if hold_mult and hl else max_holding

        strat = PairsStrategy(spec, entry_z, exit_z, stop_z, hold, lag, z_window)
        spread = log_hist[spec.ticker_a] - spec.hedge_ratio * log_hist[spec.ticker_b]
        z_all = strat.z_score(spread)
        z = z_all[z_all.index >= start_ts]

        raw = strat.positions_from_z(z)  # decided at each close, flat at `start`
        target = raw.shift(lag - 1).fillna(0.0)  # signal_eval adds the last day of delay

        name = f"{spec.ticker_a}/{spec.ticker_b}"
        positions[name], zscores[name] = raw, z
        per_pair[name] = pair_weights(target, spec, prices.columns)

    if per_pair:
        combined = sum(per_pair.values()) / len(per_pair)
        combined = combined.reindex(idx).fillna(0.0)
    else:
        combined = pd.DataFrame(0.0, index=idx, columns=prices.columns)

    return {
        "weights": combined,
        "positions": pd.DataFrame(positions),
        "zscores": pd.DataFrame(zscores),
        "pair_weights": per_pair,
        "specs": list(pairs),
    }


# ═══════════════════════════════════════════════════════════════
# Walk-forward re-selection
# ═══════════════════════════════════════════════════════════════


def rolling_pairs(
    prices: pd.DataFrame,
    returns: pd.DataFrame,
    formation: int = 504,
    trading: int = 126,
    max_pairs: int = 10,
    first_trade: str | None = None,
    screen_kwargs: dict | None = None,
    select_kwargs: dict | None = None,
    **portfolio_kwargs,
) -> dict:
    """Walk-forward pairs trading (Gatev, Goetzmann & Rouwenhorst).

    Re-selects the pairs on the last ``formation`` bars, trades them for the next
    ``trading`` bars, and repeats.

    A static pair list is chosen once on the training window, so its numbers on that window
    are in-sample and its out-of-sample life is whatever the relationship does next. Here
    every traded bar is out of sample with respect to the pair list, the hedge ratio and the
    z-score baseline, in every window, so even the early years give an honest estimate.
    The price is that a window may find no pair that survives the correction, and then the
    book stays flat.

    Each window starts flat: a position is never carried in from the formation bars, since
    the pair was not known then. When a window ends its positions are dropped at the first
    bar of the next one (the next window's pairs decide from there).

    Args:
        prices (pd.DataFrame): Adjusted close prices, dates x tickers.
        returns (pd.DataFrame): Log returns (correlation pre-filter).
        formation (int, optional): Formation window in bars. Defaults to 504 (2 years).
        trading (int, optional): Trading window in bars. Defaults to 126 (6 months).
        max_pairs (int, optional): Most pairs traded per window (lowest p-values first).
            Defaults to 10.
        first_trade (str | None, optional): Do not trade before this date. Defaults to
            the first date with a full formation window.
        screen_kwargs (dict | None, optional): Passed to ``cointegration_table``
            (``min_corr``, ``sector_map``, ``same_sector_only``, ...).
        select_kwargs (dict | None, optional): Passed to ``select_pairs`` (``fdr``,
            half-life limits, ...).
        **portfolio_kwargs: Passed to ``pairs_portfolio`` (``entry_z``, ``window_mult``, ...).

    Returns:
        dict: ``weights`` (target weights over the whole history, zero before the first
            window; feed it to ``signal_eval.evaluate_weights``) and ``windows`` (one row
            per window: ``trade_start``, ``trade_end``, ``n_tested``, ``n_selected``,
            ``pairs``).
    """
    screen_kwargs = screen_kwargs or {}
    select_kwargs = select_kwargs or {}
    idx = prices.index
    n = len(idx)

    first = formation
    if first_trade is not None:
        first = max(first, int(idx.searchsorted(pd.Timestamp(first_trade))))

    blocks, log_rows = [], []
    for t in range(first, n, trading):
        stop = min(t + trading, n)
        table = cointegration_table(
            prices, returns, train_end=idx[t - 1], train_start=idx[t - formation], **screen_kwargs
        )
        chosen = select_pairs(table, **select_kwargs)
        specs = specs_from_table(chosen[chosen["selected"]], max_pairs)

        log_rows.append(
            {
                "trade_start": idx[t],
                "trade_end": idx[stop - 1],
                "n_tested": len(table),
                "n_selected": len(specs),
                "pairs": ", ".join(f"{s.ticker_a}/{s.ticker_b}" for s in specs),
            }
        )
        if not specs:
            continue

        res = pairs_portfolio(prices, specs, start=idx[t], end=idx[stop - 1], **portfolio_kwargs)
        blocks.append(res["weights"].iloc[t:stop])

    if blocks:
        weights = pd.concat(blocks).reindex(idx).fillna(0.0)
    else:
        weights = pd.DataFrame(0.0, index=idx, columns=prices.columns)

    return {"weights": weights, "windows": pd.DataFrame(log_rows)}
