"""One yardstick for every alpha signal: factors, pairs trading and ML scores.

``factors.py`` judges a factor at the IC level (does the score rank tomorrow's returns?).
This module judges the same signal as a PORTFOLIO: weights are built from the score,
traded from the next day, charged a cost, and summarised with Sharpe (with a confidence
interval), turnover, drawdown, beta and CAPM alpha. Running every signal through the same
code is what makes their numbers comparable.

Conventions
───────────
- A signal is a (dates x tickers) score or weight panel. Row ``t`` may use data up to the
  close of ``t`` and is traded from ``t + 1``: weights are shifted by one day before they
  are multiplied by returns (``portfolio_returns``). Do NOT shift them again.
- ``ret`` / ``returns`` are LOG returns; portfolios are compounded as simple returns.
- Costs are a flat ``cost_bps`` per unit of turnover. This is a research evaluator, not
  the backtest engine: weights are held at target between rebalances and there is no
  borrow cost, market impact or capacity limit.
- The test split is excluded by default (``default_splits``): it is opened exactly once,
  after every choice has been made.

The portfolio side follows the shared ``signal_eval`` design of the group (teammate A's
version) and is checked to give the same numbers on identical inputs. Two deliberate
differences: IC significance reuses ``factors.ic_summary`` (Newey-West with ``h - 1`` lags,
``n / h`` effective observations) so one IC series has one t-stat across the project, and
``evaluate_signal`` purges the last ``horizon`` IC dates of each split (see ``purge``).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant

from src.analysis.stats import max_drawdown
from src.config.config import TRADING_DAYS_PER_YEAR, TRAIN_END, VAL_END
from src.factors.factors import forward_returns, ic_summary, information_coefficient

# ═══════════════════════════════════════════════════════════════
# Weights from a score
# ═══════════════════════════════════════════════════════════════


def _hold_between_rebalances(weights: pd.DataFrame, rebalance: int) -> pd.DataFrame:
    """Keeps weights fixed between rebalance dates (every ``rebalance`` rows from first active)."""
    if rebalance <= 1:
        return weights
    active = weights.ne(0.0).any(axis=1)
    if not active.any():
        return weights
    origin = int(np.flatnonzero(active.to_numpy())[0])
    pos = np.arange(len(weights)) - origin
    keep = (pos >= 0) & (pos % rebalance == 0)
    held = weights.where(pd.Series(keep, index=weights.index), axis=0)

    return held.ffill().fillna(0.0)


def long_short_weights(score: pd.DataFrame, q: float = 0.2, rebalance: int = 1) -> pd.DataFrame:
    """Equal-weight long the top ``q`` and short the bottom ``q`` of each day's cross-section.

    Each leg sums to 1 in absolute value (gross exposure 2, net 0), so the portfolio
    return equals "mean return of the top bucket minus mean of the bottom bucket".
    Tickers without a score on a date get no weight.

    Args:
        score (pd.DataFrame): Signal panel, higher = expected to outperform.
        q (float, optional): Share of tickers in each leg. Defaults to 0.2.
        rebalance (int, optional): Rebalance every N rows, holding the weights in
            between. Defaults to 1 (daily).

    Returns:
        pd.DataFrame: Target weights, same shape as ``score``.

    Raises:
        ValueError: If ``q`` is not in ``(0, 0.5]``.
    """
    if not 0 < q <= 0.5:
        raise ValueError(f"q must be in (0, 0.5], got {q}")

    pct = score.rank(axis=1, pct=True)
    long = (pct > 1 - q).astype(float)
    short = (pct <= q).astype(float)

    w = long.div(long.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0) - short.div(
        short.sum(axis=1).replace(0, np.nan), axis=0
    ).fillna(0.0)
    has_both = (long.sum(axis=1) > 0) & (short.sum(axis=1) > 0)
    w = w.where(has_both, 0.0)

    return _hold_between_rebalances(w, rebalance)


def quantile_weights(
    score: pd.DataFrame,
    n_q: int = 5,
    rebalance: int = 1,
) -> dict[int, pd.DataFrame]:
    """Equal-weight long-only portfolio for each score quantile (1 = lowest score).

    Args:
        score (pd.DataFrame): Signal panel.
        n_q (int, optional): Number of buckets. Defaults to 5.
        rebalance (int, optional): Rebalance every N rows. Defaults to 1.

    Returns:
        dict[int, pd.DataFrame]: Bucket number -> target weights.
    """
    pct = score.rank(axis=1, pct=True)
    bucket = np.ceil(pct * n_q).clip(1, n_q)

    out = {}
    for b in range(1, n_q + 1):
        m = (bucket == b).astype(float)
        w = m.div(m.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
        out[b] = _hold_between_rebalances(w, rebalance)

    return out


# ═══════════════════════════════════════════════════════════════
# Weights to returns
# ═══════════════════════════════════════════════════════════════


def portfolio_returns(weights: pd.DataFrame, ret: pd.DataFrame) -> pd.Series:
    """Daily simple return of a weight panel, trading the weights from the NEXT day.

    ``weights`` are the targets decided at the close of each row. They earn the return
    of the following row, so a weight that "knows" row ``t``'s return cannot profit
    from it. Weights are aligned to ``ret``: tickers or dates missing from ``weights``
    count as zero weight.

    Args:
        weights (pd.DataFrame): Target weights decided at the close of each row.
        ret (pd.DataFrame): Log-return panel.

    Returns:
        pd.Series: Portfolio simple return per day, indexed like ``ret``.
    """
    weights, ret = weights.align(ret, join="right")
    simple = np.expm1(ret).fillna(0.0)

    return (weights.shift(1).fillna(0.0) * simple).sum(axis=1).rename("portfolio")


def quantile_portfolio_returns(
    score: pd.DataFrame,
    ret: pd.DataFrame,
    n_q: int = 5,
    rebalance: int = 1,
) -> pd.DataFrame:
    """Daily return of each quantile portfolio (columns ``Q1..Qn``), traded from the next day.

    Not the same thing as ``factors.quantile_returns``, which averages the h-day FORWARD
    return of each bucket (a signal statistic). This one is a tradable return series, so
    it includes the one-day delay and the rebalance frequency.

    Args:
        score (pd.DataFrame): Signal panel.
        ret (pd.DataFrame): Log-return panel.
        n_q (int, optional): Number of buckets. Defaults to 5.
        rebalance (int, optional): Rebalance every N rows. Defaults to 1.

    Returns:
        pd.DataFrame: One column per bucket.
    """
    return pd.DataFrame(
        {
            f"Q{b}": portfolio_returns(w, ret)
            for b, w in quantile_weights(score, n_q, rebalance).items()
        }
    )


def turnover(weights: pd.DataFrame) -> pd.Series:
    """Daily traded notional per unit of capital: ``sum_i |w_i,t - w_i,t-1|``.

    A full daily rebalance of a long-short book (gross 2) is up to 4 on one day: each leg
    sells its old names and buys its new ones.

    Args:
        weights (pd.DataFrame): Target weights.

    Returns:
        pd.Series: Turnover per row (the first row is 0).
    """
    return weights.fillna(0.0).diff().abs().sum(axis=1).rename("turnover")


def net_returns(
    gross: pd.Series,
    turnover_series: pd.Series,
    cost_bps: float = 5.0,
) -> pd.Series:
    """Subtracts a flat cost of ``cost_bps`` per unit of turnover.

    Turnover decided at the close of ``t`` is paid on the return of ``t + 1``, matching
    the one-day shift in ``portfolio_returns``.

    Args:
        gross (pd.Series): Gross portfolio return.
        turnover_series (pd.Series): Output of ``turnover``.
        cost_bps (float, optional): Cost in basis points per unit traded. Defaults to 5.

    Returns:
        pd.Series: Net return.
    """
    cost = turnover_series.shift(1).fillna(0.0) * cost_bps / 1e4

    return (gross - cost.reindex(gross.index).fillna(0.0)).rename("net")


# ═══════════════════════════════════════════════════════════════
# Sharpe with uncertainty, and CAPM alpha
# ═══════════════════════════════════════════════════════════════


def sharpe_ci(
    r: pd.Series,
    alpha: float = 0.05,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
    n_boot: int = 0,
    block: int = 21,
    seed: int = 0,
) -> dict:
    """Annualised Sharpe ratio with a confidence interval.

    The analytic interval is Lo (2002): ``SE(SR) ~= sqrt((1 + SR^2 / 2) / T)`` on the
    per-period Sharpe, valid for i.i.d. returns. The optional moving-block bootstrap keeps
    the autocorrelation and volatility clustering that i.i.d. ignores.

    A Sharpe of 1 measured over 2 years has a 95% interval of roughly [-0.4, 2.4]: always
    read the interval, not just the point estimate.

    Args:
        r (pd.Series): Per-period returns (NaNs dropped).
        alpha (float, optional): 1 - confidence level. Defaults to 0.05.
        periods_per_year (int, optional): Annualisation factor. Defaults to 252.
        n_boot (int, optional): Bootstrap draws, 0 to skip. Defaults to 0.
        block (int, optional): Bootstrap block length in periods. Defaults to 21.
        seed (int, optional): RNG seed of the bootstrap. Defaults to 0.

    Returns:
        dict: ``sharpe``, ``lo``, ``hi`` (analytic) and, with ``n_boot``, ``boot_lo`` and
            ``boot_hi``. All NaN if there are fewer than 3 observations or zero variance.
    """
    x = r.dropna().to_numpy()
    T = len(x)
    if T < 3 or x.std(ddof=1) == 0:
        return {"sharpe": np.nan, "lo": np.nan, "hi": np.nan}

    ann = np.sqrt(periods_per_year)
    sr = x.mean() / x.std(ddof=1)
    se = np.sqrt((1 + 0.5 * sr**2) / T)
    z = scipy_stats.norm.ppf(1 - alpha / 2)
    out = {"sharpe": sr * ann, "lo": (sr - z * se) * ann, "hi": (sr + z * se) * ann}

    if n_boot:
        block = min(block, T)
        rng = np.random.default_rng(seed)
        n_blocks = int(np.ceil(T / block))
        starts = rng.integers(0, T - block + 1, size=(n_boot, n_blocks))
        idx = (starts[..., None] + np.arange(block)).reshape(n_boot, -1)[:, :T]
        sample = x[idx]
        sd = sample.std(axis=1, ddof=1)
        boot = np.where(sd > 0, sample.mean(axis=1) / np.where(sd > 0, sd, 1.0) * ann, np.nan)
        if np.isfinite(boot).any():
            out["boot_lo"], out["boot_hi"] = np.nanquantile(boot, [alpha / 2, 1 - alpha / 2])
        else:
            out["boot_lo"], out["boot_hi"] = np.nan, np.nan

    return out


def market_returns(ret: pd.DataFrame) -> pd.Series:
    """Equal-weight market of the universe as a simple return (the benchmark for ``capm_alpha``)."""
    return np.expm1(ret).mean(axis=1).rename("market")


def capm_alpha(
    r: pd.Series,
    market: pd.Series,
    lags: int = 5,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> dict:
    """Regresses a strategy's returns on the market: ``r_t = alpha + beta * m_t + e_t``.

    A "dollar-neutral" long-short book is not automatically market-neutral: long low-vol /
    short high-vol is net SHORT beta, so in a bull market it loses money for reasons that
    have nothing to do with the factor. Likewise an ML long-short book that loads on beta
    looks good in a rally for the wrong reason. Alpha is what is left after removing that
    bet, and its t-statistic is the evidence that there is stock selection at all.

    Args:
        r (pd.Series): Strategy simple returns.
        market (pd.Series): Market simple returns.
        lags (int, optional): Newey-West lags for the alpha t-stat. Defaults to 5.
        periods_per_year (int, optional): Annualisation factor. Defaults to 252.

    Returns:
        dict: ``beta``, ``alpha_ann`` and ``alpha_t_nw``; NaN with fewer than 30 common days.
    """
    d = pd.concat([r, market], axis=1, join="inner").dropna()
    if len(d) < 30 or d.iloc[:, 1].std(ddof=1) == 0:
        return {"beta": np.nan, "alpha_ann": np.nan, "alpha_t_nw": np.nan}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        fit = OLS(d.iloc[:, 0].to_numpy(), add_constant(d.iloc[:, 1].to_numpy())).fit(
            cov_type="HAC", cov_kwds={"maxlags": lags}
        )
        tval = float(fit.tvalues[0])

    return {
        "beta": float(fit.params[1]),
        "alpha_ann": float(fit.params[0]) * periods_per_year,
        "alpha_t_nw": tval,
    }


# ═══════════════════════════════════════════════════════════════
# One-row summaries
# ═══════════════════════════════════════════════════════════════


def default_splits(include_test: bool = False, start: str | None = None) -> dict[str, tuple]:
    """Train / val (and optionally test) date ranges from ``config.TRAIN_END`` / ``VAL_END``.

    Test is excluded by default: it is opened exactly once, after every choice is made.

    Args:
        include_test (bool, optional): Add the test split. Defaults to False.
        start (str | None, optional): Start of the train split (None = from the first row).
            Defaults to None.

    Returns:
        dict[str, tuple]: Split name -> (start, end); ``None`` means open-ended.
    """
    splits = {
        "train": (start, TRAIN_END),
        "val": (pd.Timestamp(TRAIN_END) + pd.Timedelta(days=1), VAL_END),
    }
    if include_test:
        splits["test"] = (pd.Timestamp(VAL_END) + pd.Timedelta(days=1), None)

    return splits


def portfolio_stats(
    gross: pd.Series,
    turnover_series: pd.Series,
    cost_bps: float = 5.0,
    market: pd.Series | None = None,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> dict:
    """Return, risk, Sharpe (with CI), net Sharpe, turnover, drawdown and (optionally) CAPM alpha.

    Args:
        gross (pd.Series): Gross daily returns.
        turnover_series (pd.Series): Daily turnover on the same index.
        cost_bps (float, optional): Flat cost per unit traded. Defaults to 5.
        market (pd.Series | None, optional): Market returns; adds beta and alpha. Defaults to None.
        periods_per_year (int, optional): Annualisation factor. Defaults to 252.

    Returns:
        dict: ``ret_ann``, ``vol_ann``, ``sharpe`` with ``sharpe_lo`` / ``sharpe_hi``,
            ``sharpe_net``, ``turnover_ann``, ``max_dd`` and, with ``market``, ``beta``,
            ``alpha_ann``, ``alpha_t_nw``.
    """
    net = net_returns(gross, turnover_series, cost_bps)
    traded = turnover_series.shift(1).reindex(gross.index).fillna(0.0)
    ci = sharpe_ci(gross, periods_per_year=periods_per_year)
    capm = (
        capm_alpha(gross, market, periods_per_year=periods_per_year) if market is not None else {}
    )

    return {
        "ret_ann": gross.mean() * periods_per_year,
        "vol_ann": gross.std() * np.sqrt(periods_per_year),
        "sharpe": ci["sharpe"],
        "sharpe_lo": ci["lo"],
        "sharpe_hi": ci["hi"],
        "sharpe_net": sharpe_ci(net, periods_per_year=periods_per_year)["sharpe"],
        "turnover_ann": traded.mean() * periods_per_year,
        "max_dd": max_drawdown(np.cumprod(1 + gross.fillna(0).to_numpy()))
        if len(gross)
        else np.nan,
        **capm,
    }


def evaluate_weights(
    weights: pd.DataFrame,
    ret: pd.DataFrame,
    splits: dict[str, tuple] | None = None,
    cost_bps: float = 5.0,
    market: pd.Series | None = None,
) -> pd.DataFrame:
    """Portfolio statistics of a weight panel, one row per split.

    Beta and alpha are measured against ``market`` (default: the equal-weight market of
    ``ret``). Days before the first position (signal warm-up) are excluded, otherwise a
    run of zero returns would dilute the mean, volatility and turnover of the first split.

    Use this for signals that are already positions (pairs trading); ``evaluate_signal``
    calls it after turning scores into long-short weights. ``weights`` must be the target
    decided at the close of each row (NOT already shifted): the one-day delay is applied here.

    Args:
        weights (pd.DataFrame): Target weights.
        ret (pd.DataFrame): Log-return panel.
        splits (dict[str, tuple] | None, optional): name -> (start, end). Defaults to train/val.
        cost_bps (float, optional): Flat cost per unit traded. Defaults to 5.
        market (pd.Series | None, optional): Benchmark simple returns for beta/alpha. Needed
            when ``ret`` is not a stock panel (e.g. allocating across strategies).
            Defaults to None.

    Returns:
        pd.DataFrame: One row per split, with ``n_days`` and the ``portfolio_stats`` columns.
    """
    splits = splits or default_splits()
    gross = portfolio_returns(weights, ret)
    to = turnover(weights).reindex(gross.index).fillna(0.0)
    market = market_returns(ret) if market is None else market

    # Start counting returns the day after the first non-zero target weight, while keeping
    # the un-sliced turnover series so entry and split-boundary shifts remain intact.
    active = weights.reindex(gross.index).fillna(0.0).ne(0).any(axis=1)
    if active.any():
        live = gross.index > active.idxmax()
        gross = gross[live]

    rows = {}
    for name, (start, end) in splits.items():
        g = gross.loc[start:end]
        rows[name] = {"n_days": len(g), **portfolio_stats(g, to, cost_bps, market)}

    out = pd.DataFrame(rows).T
    out["n_days"] = out["n_days"].astype(int)

    return out


def evaluate_signal(
    score: pd.DataFrame,
    ret: pd.DataFrame,
    horizon: int = 5,
    q: float = 0.2,
    rebalance: int = 5,
    cost_bps: float = 5.0,
    splits: dict[str, tuple] | None = None,
    purge: bool = True,
) -> pd.DataFrame:
    """IC statistics plus long-short portfolio statistics, one row per split.

    Choose ``horizon`` and ``rebalance`` together from the IC-decay table of the signal
    (a slow signal evaluated at a 5-day rebalance pays turnover for nothing).

    Args:
        score (pd.DataFrame): Signal panel.
        ret (pd.DataFrame): Log-return panel.
        horizon (int, optional): Forward horizon of the IC, in days. Defaults to 5.
        q (float, optional): Leg size of the long-short portfolio. Defaults to 0.2.
        rebalance (int, optional): Rebalance every N days. Defaults to 5.
        cost_bps (float, optional): Flat cost per unit traded. Defaults to 5.
        splits (dict[str, tuple] | None, optional): name -> (start, end). Defaults to train/val.
        purge (bool, optional): Drop the last ``horizon`` IC dates of every split that has
            an end date: an IC dated ``t`` uses returns up to ``t + horizon``, so those
            ICs are partly decided by the NEXT split's returns. Same rule as
            ``factors.split_dates``. Only the IC columns are affected. Defaults to True.

    Returns:
        pd.DataFrame: One row per split. IC columns (``mean_ic``, ``ic_std``, ``ir``,
            ``ic_t_stat``, ``ic_p_value``, ``pct_positive``) come from ``factors.ic_summary``;
            the rest from ``evaluate_weights``.
    """
    splits = splits or default_splits()
    ic = information_coefficient(score, forward_returns(ret, horizon))
    port = evaluate_weights(long_short_weights(score, q, rebalance), ret, splits, cost_bps)

    ret_dates = ret.index.sort_values()
    ic_rows = {}
    for name, (start, end) in splits.items():
        mask = pd.Series(True, index=ret_dates)
        if start is not None:
            mask &= ret_dates >= pd.Timestamp(start)
        if end is not None:
            mask &= ret_dates <= pd.Timestamp(end)
        split_ix = ret_dates[mask.to_numpy()]
        if purge and end is not None:
            split_ix = split_ix[: max(len(split_ix) - horizon, 0)]
        part = ic.reindex(split_ix).dropna()
        ic_rows[name] = ic_summary(part, horizon)

    ic_df = pd.DataFrame(ic_rows).T.drop(columns=["n_days", "n_eff", "ic_se"])

    return ic_df.join(port)


def compare_signals(
    scores: dict[str, pd.DataFrame] | None,
    ret: pd.DataFrame,
    weights: dict[str, pd.DataFrame] | None = None,
    horizon: int = 5,
    q: float = 0.2,
    rebalance: int = 5,
    cost_bps: float = 5.0,
    splits: dict[str, tuple] | None = None,
    purge: bool = True,
) -> pd.DataFrame:
    """Every signal through the same yardstick, stacked into one table.

    Score signals (factors, ML) go through ``evaluate_signal``; signals that already are
    positions (pairs) go through ``evaluate_weights`` and have no IC columns. All of them
    get the same costs, splits and benchmark.

    Args:
        scores (dict[str, pd.DataFrame] | None): Name -> score panel.
        ret (pd.DataFrame): Log-return panel.
        weights (dict[str, pd.DataFrame] | None, optional): Name -> weight panel (target
            weights decided at the close, NOT shifted). Defaults to None.
        horizon (int, optional): Forward-return horizon in trading days. Defaults to 5.
        q (float, optional): Quantile tail fraction. Defaults to 0.2.
        rebalance (int, optional): Rebalance period in trading days. Defaults to 5.
        cost_bps (float, optional): One-way transaction cost in bps. Defaults to 5.0.
        splits (dict[str, tuple] | None, optional): Split definitions. Defaults to None.
        purge (bool, optional): Whether to purge split boundaries. Defaults to True.

    Returns:
        pd.DataFrame: MultiIndex (signal, split).
    """
    splits = splits or default_splits()
    tables = {
        name: evaluate_signal(s, ret, horizon, q, rebalance, cost_bps, splits, purge)
        for name, s in (scores or {}).items()
    }
    for name, w in (weights or {}).items():
        tables[name] = evaluate_weights(w, ret, splits, cost_bps)

    return pd.concat(tables, names=["signal", "split"])


def random_scores(like: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Generates random scores on the same grid as ``like``.

    Shows what "no skill" looks like through the same pipeline (costs, rebalance, splits).

    Every signal should be read against this row. A real signal has a Sharpe interval that
    clears the random one; with a handful of tickers and a few years, even random scores
    can show a Sharpe of +-0.5.

    Args:
        like (pd.DataFrame): Panel whose index, columns and NaN pattern are copied.
        seed (int, optional): RNG seed. Defaults to 0.

    Returns:
        pd.DataFrame: Standard-normal scores where ``like`` is not NaN.
    """
    rng = np.random.default_rng(seed)
    out = pd.DataFrame(rng.standard_normal(like.shape), index=like.index, columns=like.columns)

    return out.where(like.notna())
