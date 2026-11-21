"""From signals to portfolio weights: covariance, expected returns and optimizers.

``signal_eval`` sizes positions in the simplest way (equal weight, long the top quintile and short
the bottom one). This module is the other way to do it: estimate the covariance of the universe,
turn a score into an expected return, and let an optimizer trade the two off under constraints
(budget, caps, dollar and beta neutrality). What comes out is a (dates x tickers) weight panel,
which goes through ``signal_eval.evaluate_weights`` exactly like the quantile books and the pairs,
so every number stays comparable.

Conventions
───────────
- ``ret`` is the LOG-return panel used across the project. Covariances and expected returns are
  DAILY and estimated on log returns (over one day the difference from simple returns is second
  order); annualise only for display.
- Row ``t`` of a weight panel is decided with data up to the close of ``t`` and traded from
  ``t + 1``: ``signal_eval.portfolio_returns`` applies the one-day delay. Do NOT shift it again.
- Rebalance rows are the rows whose position from the start of ``ret`` is a multiple of
  ``rebalance``, once a full ``window`` of history exists: the schedule ``long_short_weights``
  uses. Weights are held at target in between (no drift), the same simplification as
  ``signal_eval``.
- Every solver works on a RESCALED problem (covariance divided by its mean variance). Daily
  variances are around 1e-4 and the tolerances of SLSQP are absolute, so on the raw numbers it
  stops early: the minimum-variance weights were off by up to 4e-3 against the closed form.
  Rescaled they match to about 1e-8.
- A solver that does not converge raises ``SolverError``; it never returns weights it could not
  verify. ``rolling_weights`` catches it, keeps the previous weights and says so.
- The test split is only reached through the data you pass in. Windows are trailing, so a ``ret``
  cut at ``VAL_END`` (what the notebooks do while ``USE_TEST = False``) keeps it closed.

The estimators and optimizers follow the portfolio module of teammate A. On identical inputs the
covariances, ``equal_weight``, ``inverse_vol`` and ``risk_parity`` give the same numbers; the other
optimizers solve the same problems but reach the optimum, which A's tolerances stop short of (up to
4e-3 in a weight). Differences, all deliberate: rescaled solvers with a checked exit status,
``alpha`` aligned to ``ret`` by date (A read it by row position), NaN alpha meaning "no signal" (no
rebalance) instead of a zero alpha, the rebalance grid above, and the hand-off from
``selected.json``. Scipy is enough at 69 variables, so there is no cvxpy dependency.
"""

from __future__ import annotations

import inspect
import warnings
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from statsmodels.regression.linear_model import OLS

try:
    from sklearn.covariance._shrunk_covariance import LedoitWolf
except ImportError:  # pragma: no cover
    from sklearn.covariance import LedoitWolf

from src.config.config import PROCESSED_DIR, TRADING_DAYS_PER_YEAR, TRAIN_END, VAL_END
from src.evaluation import signal_eval as se
from src.evaluation.signal_store import load_selection, load_signals
from src.factors.factors import forward_returns, information_coefficient, split_dates

# Where portfolio.ipynb writes the books that go on to the backtest, next to the signals it read.
PORTFOLIO_DIR = PROCESSED_DIR / "portfolios"

# SLSQP precision goals, strictest first. The strictest one is within a few ulps of what a
# line search can resolve, so a solve that stops there on a line-search error is retried looser.
SLSQP_FTOLS = (1e-14, 1e-12, 1e-10)


class SolverError(RuntimeError):
    """An optimizer did not converge to a solution that satisfies its constraints."""


# ═══════════════════════════════════════════════════════════════
# Covariance estimation
# ═══════════════════════════════════════════════════════════════


def sample_cov(ret: pd.DataFrame) -> pd.DataFrame:
    """Plain sample covariance. Noisy when the window is short relative to the number of assets."""
    return ret.cov()


def ledoit_wolf_cov(ret: pd.DataFrame) -> pd.DataFrame:
    """Ledoit-Wolf shrinkage towards a scaled identity.

    With 69 assets and a 252-day window the sample covariance has 2,415 free parameters estimated
    from 252 observations; its smallest eigenvalues are badly underestimated and an optimizer
    piles into exactly those directions. Shrinkage pulls the eigenvalues together.

    Args:
        ret (pd.DataFrame): Returns window without NaNs.

    Returns:
        pd.DataFrame: Shrunk covariance.
    """
    lw = LedoitWolf().fit(ret.to_numpy())

    return pd.DataFrame(lw.covariance_, index=ret.columns, columns=ret.columns)


def ewma_cov(ret: pd.DataFrame, halflife: float = 63) -> pd.DataFrame:
    """Exponentially weighted covariance (recent days count more).

    Args:
        ret (pd.DataFrame): Returns window without NaNs (at least 2 rows).
        halflife (float, optional): Half-life in days (must be positive). Defaults to 63.

    Returns:
        pd.DataFrame: EWMA covariance.

    Raises:
        ValueError: If ``halflife <= 0``, fewer than 2 rows, or degenerate weights.
    """
    if halflife <= 0:
        raise ValueError(f"halflife must be positive, got {halflife}")
    x = ret.to_numpy()
    if len(x) < 2:
        raise ValueError(f"need at least 2 rows for EWMA covariance, got {len(x)}")
    w = 0.5 ** (np.arange(len(x))[::-1] / halflife)
    w /= w.sum()
    denom = float(1.0 - (w**2).sum())
    if not denom > 0:
        raise ValueError("EWMA effective sample size denominator is non-positive")
    centered = x - w @ x
    cov = (centered * w[:, None]).T @ centered / denom

    return pd.DataFrame(cov, index=ret.columns, columns=ret.columns)


COV_ESTIMATORS: dict[str, Callable[[pd.DataFrame], pd.DataFrame]] = {
    "sample": sample_cov,
    "ledoit_wolf": ledoit_wolf_cov,
    "ewma": ewma_cov,
}


def estimate_cov(ret: pd.DataFrame, method: str = "ledoit_wolf") -> pd.DataFrame:
    """Dispatches to one of ``COV_ESTIMATORS`` on the NaN-free rows of ``ret``.

    Args:
        ret (pd.DataFrame): Returns window.
        method (str, optional): Key of ``COV_ESTIMATORS``. Defaults to "ledoit_wolf".

    Returns:
        pd.DataFrame: Daily covariance.

    Raises:
        ValueError: Unknown ``method``, or fewer than 2 complete rows.
    """
    if method not in COV_ESTIMATORS:
        raise ValueError(f"method must be one of {list(COV_ESTIMATORS)}")
    clean = ret.dropna()
    if len(clean) < 2:
        raise ValueError(
            f"need at least 2 complete rows to estimate a covariance, got {len(clean)}"
        )

    return COV_ESTIMATORS[method](clean)


# ═══════════════════════════════════════════════════════════════
# Expected returns
# ═══════════════════════════════════════════════════════════════


def equilibrium_returns(
    cov: pd.DataFrame, w_mkt: pd.Series | None = None, risk_aversion: float = 2.5
) -> pd.Series:
    """Implied (reverse-optimized) returns ``pi = delta * Sigma * w_mkt`` (Black-Litterman prior).

    The returns that would make ``w_mkt`` the optimal portfolio. A neutral starting point: a
    stock's expected return is proportional to its covariance with the market, nothing more.

    Args:
        cov (pd.DataFrame): Daily covariance.
        w_mkt (pd.Series | None, optional): Market weights. Defaults to equal weight (no market
            caps in the dataset).
        risk_aversion (float, optional): delta. Defaults to 2.5.

    Returns:
        pd.Series: Daily implied expected returns.
    """
    if w_mkt is None:
        w_mkt = pd.Series(1 / len(cov), index=cov.index)

    return risk_aversion * cov @ w_mkt.reindex(cov.index).fillna(0.0)


def signal_alpha(
    score: pd.Series, vol: pd.Series, ic: float = 0.03, horizon: int = 21
) -> pd.Series:
    """Turns a cross-sectional score into a daily expected excess return (Grinold-Kahn).

    ``alpha_h = IC * sigma_h * z``: a stock one standard deviation above average on the score is
    expected to beat the average by IC times its own volatility over the horizon. Converted to
    daily units with ``sigma_h = sigma_d * sqrt(h)`` and ``alpha_d = alpha_h / h``. Total
    volatility stands in for the residual volatility of the original formula.

    Args:
        score (pd.Series): Signal values on one date.
        vol (pd.Series): Daily volatility per ticker.
        ic (float, optional): Information coefficient of the signal at ``horizon``.
            Defaults to 0.03.
        horizon (int, optional): Horizon the IC was measured on. Defaults to 21.

    Returns:
        pd.Series: Daily alpha; NaN where the score is constant/missing or volatility is missing
            (the optimizers read that as "no view" and use 0).

    Raises:
        ValueError: If ``horizon < 1``.
    """
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    sd = float(score.std())
    scale = max(1.0, float(score.abs().max())) if score.notna().any() else 1.0
    if not np.isfinite(sd) or sd <= 1e-12 * scale:
        return pd.Series(np.nan, index=score.index)
    z = (score - score.mean()) / sd

    return ic * vol.reindex(score.index) * z / np.sqrt(horizon)


def signal_alpha_panel(
    score: pd.DataFrame,
    ret: pd.DataFrame,
    ic: float = 0.03,
    horizon: int = 21,
    vol_window: int = 63,
) -> pd.DataFrame:
    """Computes ``signal_alpha`` for every date using trailing ``vol_window`` volatility.

    The volatility at row ``t`` uses returns up to the close of ``t``, so the alpha is as
    available as the score is. NaN stays NaN: a date without a score (or with a constant
    cross-section) is a date without a view, which ``rolling_weights`` treats differently from a
    view of zero.

    Args:
        score (pd.DataFrame): Signal panel (e.g. a file from ``data/processed/signals``).
        ret (pd.DataFrame): Log-return panel.
        ic (float, optional): Information coefficient of the score at ``horizon``; see
            ``estimate_ic``. Defaults to 0.03.
        horizon (int, optional): Horizon of that IC. Defaults to 21.
        vol_window (int, optional): Volatility lookback. Defaults to 63.

    Returns:
        pd.DataFrame: Daily alpha aligned to ``score``; NaN where unavailable.

    Raises:
        ValueError: If ``horizon < 1`` or ``vol_window < 2``.
    """
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    if vol_window < 2:
        raise ValueError(f"vol_window must be >= 2, got {vol_window}")
    vol = ret.rolling(vol_window, min_periods=vol_window).std().reindex_like(score)
    sd = score.std(axis=1)
    scale = score.abs().max(axis=1).clip(lower=1.0)
    sd = sd.where(sd > 1e-12 * scale)
    z = score.sub(score.mean(axis=1), axis=0).div(sd, axis=0)

    return ic * vol * z / np.sqrt(horizon)


def estimate_ic(
    score: pd.DataFrame,
    ret: pd.DataFrame,
    horizon: int = 21,
    end: str | None = TRAIN_END,
) -> float:
    """Mean daily rank IC of a score up to ``end``: the ``ic`` that ``signal_alpha_panel`` needs.

    When ``end`` is given, only dates up to ``end`` count and the last ``horizon`` of them are
    dropped (their forward window reaches past ``end``): the same purge as ``factors.split_dates``.
    It is ONE number fitted on train and then held fixed, so the train part of an evaluation is
    in-sample for that scalar. When ``alpha`` is the only source of expected returns it only sizes
    ``mean_variance`` against its risk term: ``max_sharpe`` and ``long_short_neutral`` return the
    same weights whatever its value, as long as it is positive.

    Args:
        score (pd.DataFrame): Signal panel.
        ret (pd.DataFrame): Log-return panel.
        horizon (int, optional): Forward horizon of the IC, in days. Defaults to 21.
        end (str | None, optional): Last date allowed, or None for all available IC dates.
            Defaults to ``TRAIN_END``.

    Returns:
        float: Mean IC.

    Raises:
        ValueError: If ``horizon < 1`` or no IC date is available up to ``end``.
    """
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    ic = information_coefficient(score, forward_returns(ret, horizon))
    dates = (
        ret.index.sort_values()
        if end is None
        else split_dates(ret.index, end, end, horizon)["train"]
    )
    mean = ic.reindex(dates).mean()
    if not np.isfinite(mean):
        raise ValueError(f"no IC dates up to {end}: the score has no history that early")

    return float(mean)


# ═══════════════════════════════════════════════════════════════
# Optimizers
# ═══════════════════════════════════════════════════════════════


def _scaled_cov(cov: pd.DataFrame) -> tuple[np.ndarray, float]:
    """Covariance divided by its mean variance (order-1 numbers for the solvers), and that scale."""
    S = cov.to_numpy(dtype=float)
    if S.ndim != 2 or S.shape[0] != S.shape[1] or S.shape[0] == 0:
        raise ValueError("cov must be a non-empty square matrix")
    if not np.isfinite(S).all():
        raise ValueError("cov contains NaN or infinite values")
    scale = float(np.mean(np.diag(S)))
    if not scale > 0:
        raise ValueError("cov has no positive variance")

    return S / scale, scale


def _aligned(x: pd.Series, index: pd.Index, fill: float = 0.0) -> np.ndarray:
    """``x`` on ``index`` as an array; tickers it does not cover get ``fill``."""
    return x.reindex(index).fillna(fill).to_numpy(dtype=float)


def _bounds(n: int, w_max: float | None, long_only: bool) -> list[tuple]:
    """Per-asset bounds; raises when the cap makes ``sum w = 1`` impossible."""
    if w_max is not None and w_max <= 0:
        raise ValueError(f"w_max must be positive, got {w_max}")
    if w_max is not None and w_max * n < 1 - 1e-12:
        raise ValueError(
            f"w_max={w_max} with {n} assets cannot sum to 1 (need w_max >= {1 / n:.4f})"
        )
    lo = 0.0 if long_only else (-w_max if w_max is not None else None)

    return [(lo, w_max)] * n


def _as_series(w: np.ndarray, index) -> pd.Series:
    w = np.where(np.abs(w) < 1e-10, 0.0, w)

    return pd.Series(w, index=index, name="weight")


def _solve_budget(
    fun: Callable[[np.ndarray], float],
    jac: Callable[[np.ndarray], np.ndarray],
    bounds: list[tuple],
    label: str,
    x0: np.ndarray | None = None,
    extra: list[dict] | None = None,
) -> np.ndarray:
    """SLSQP for ``min fun(w)`` s.t. ``sum(w) = 1``, ``bounds`` and any ``extra`` constraints.

    ``fun`` must already be rescaled to order 1. A solve that ends without success, or with a
    broken budget, is retried at the next looser precision of ``SLSQP_FTOLS``.

    Args:
        fun (Callable[[np.ndarray], float]): Objective function.
        jac (Callable[[np.ndarray], np.ndarray]): Objective gradient.
        bounds (list[tuple]): Per-asset weight bounds.
        label (str): Label for solver error messages.
        x0 (np.ndarray | None, optional): Initial guess. Defaults to None.
        extra (list[dict] | None, optional): Additional SLSQP constraints. Defaults to None.

    Returns:
        np.ndarray: Optimal weight vector.

    Raises:
        SolverError: Every precision failed.
    """
    n = len(bounds)
    constraints = [
        {"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: np.ones(n)},
        *(extra or []),
    ]
    start = np.full(n, 1.0 / n) if x0 is None else x0

    message = ""
    for ftol in SLSQP_FTOLS:
        res = minimize(
            fun,
            start,
            jac=jac,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 500, "ftol": ftol},
        )
        if res.success and np.isfinite(res.x).all() and abs(res.x.sum() - 1.0) < 1e-6:
            return res.x
        message = str(res.message)

    raise SolverError(f"{label}: SLSQP did not converge ({message})")


def equal_weight(cov: pd.DataFrame, **_) -> pd.Series:
    """1/N: the benchmark every optimizer has to beat (DeMiguel et al., 2009)."""
    n = len(cov)

    return pd.Series(1 / n, index=cov.index, name="weight")


def inverse_vol(cov: pd.DataFrame, **_) -> pd.Series:
    """Weights proportional to 1 / volatility; risk parity when all correlations are equal."""
    var = np.diag(cov.to_numpy(dtype=float))
    if not (np.isfinite(var).all() and (var > 0).all()):
        raise ValueError("every variance must be positive and finite")
    inv = 1 / np.sqrt(var)

    return _as_series(inv / inv.sum(), cov.index)


def min_variance(
    cov: pd.DataFrame, w_max: float | None = 0.10, long_only: bool = True, **_
) -> pd.Series:
    """Global minimum-variance portfolio: ``min w' S w`` s.t. ``sum w = 1`` and bounds.

    Needs no expected returns, which is why it is often the most robust Markowitz portfolio
    out of sample.

    Args:
        cov (pd.DataFrame): Daily covariance.
        w_max (float | None, optional): Per-asset cap. Defaults to 0.10.
        long_only (bool, optional): Forbid short positions. Defaults to True.

    Returns:
        pd.Series: Weights.
    """
    Z, _ = _scaled_cov(cov)
    n = len(Z)
    w = _solve_budget(
        lambda w: w @ Z @ w, lambda w: 2 * Z @ w, _bounds(n, w_max, long_only), "min_variance"
    )

    return _as_series(w, cov.index)


def mean_variance(
    mu: pd.Series,
    cov: pd.DataFrame,
    risk_aversion: float = 5.0,
    w_max: float | None = 0.10,
    long_only: bool = True,
    **_,
) -> pd.Series:
    """Markowitz utility: ``max mu'w - (lambda / 2) w' S w`` s.t. ``sum w = 1`` and bounds.

    Args:
        mu (pd.Series): Daily expected returns (tickers it misses count as 0).
        cov (pd.DataFrame): Daily covariance.
        risk_aversion (float, optional): lambda. Defaults to 5.0.
        w_max (float | None, optional): Per-asset cap. Defaults to 0.10.
        long_only (bool, optional): Forbid short positions. Defaults to True.

    Returns:
        pd.Series: Weights.

    Raises:
        ValueError: Non-positive ``risk_aversion``.
    """
    if not risk_aversion > 0:
        raise ValueError(f"risk_aversion must be positive, got {risk_aversion}")
    Z, scale = _scaled_cov(cov)
    n = len(Z)
    m = _aligned(mu, cov.index) / scale  # the utility divided by the mean variance: same argmax

    w = _solve_budget(
        lambda w: -(m @ w) + 0.5 * risk_aversion * w @ Z @ w,
        lambda w: -m + risk_aversion * Z @ w,
        _bounds(n, w_max, long_only),
        "mean_variance",
    )

    return _as_series(w, cov.index)


def _max_capped_weights(m: np.ndarray, w_max: float | None) -> np.ndarray:
    """Long-only capped portfolio that maximizes ``m @ w`` s.t. ``sum w = 1``."""
    n = len(m)
    _bounds(n, w_max, True)
    cap = 1.0 if w_max is None else w_max
    w = np.zeros(n)
    left = 1.0
    for i in np.argsort(m)[::-1]:
        w[i] = min(cap, left)
        left -= w[i]
        if left <= 1e-12:
            break
    return w


def max_sharpe(
    mu: pd.Series,
    cov: pd.DataFrame,
    w_max: float | None = 0.10,
    rf: float = 0.0,
    long_only: bool = True,
    **_,
) -> pd.Series:
    """Tangency portfolio: ``max (mu'w - rf) / sqrt(w' S w)`` s.t. ``sum w = 1`` and bounds.

    Falls back to minimum variance when no feasible portfolio beats ``rf`` (maximizing a negative
    ratio would otherwise inflate volatility instead of minimizing risk).

    Args:
        mu (pd.Series): Daily expected returns (tickers it misses count as 0).
        cov (pd.DataFrame): Daily covariance.
        w_max (float | None, optional): Per-asset cap. Defaults to 0.10.
        rf (float, optional): Daily risk-free rate. Defaults to 0.
        long_only (bool, optional): Forbid short positions. Defaults to True.

    Returns:
        pd.Series: Weights.
    """
    Z, scale = _scaled_cov(cov)
    n = len(Z)
    m = (_aligned(mu, cov.index) - rf) / np.sqrt(
        scale
    )  # Sharpe rescaled by a constant: same argmax
    w_mv = min_variance(cov, w_max=w_max, long_only=long_only).to_numpy()
    if long_only:
        w_top = _max_capped_weights(m, w_max)
        if float(m @ w_top) <= 0.0:
            return _as_series(w_mv, cov.index)
        x0 = w_top if float(m @ w_mv) <= 0.0 else w_mv
    else:
        x0 = w_mv

    def neg_sharpe(w):
        v = max(float(w @ Z @ w), 1e-18)
        return -(m @ w) / np.sqrt(v)

    def grad(w):
        v = max(float(w @ Z @ w), 1e-18)
        return -m / np.sqrt(v) + (m @ w) * (Z @ w) / v**1.5

    w = _solve_budget(neg_sharpe, grad, _bounds(n, w_max, long_only), "max_sharpe", x0=x0)

    return _as_series(w, cov.index)


def risk_parity(cov: pd.DataFrame, budget: pd.Series | None = None, **_) -> pd.Series:
    """Equal risk contribution (or a given risk budget), long-only.

    Solves the convex problem ``min 0.5 y' S y - sum_i b_i log y_i`` (Spinu, 2013); at the
    optimum ``y_i (S y)_i = b_i`` for every i, i.e. each asset's risk contribution equals its
    budget. Normalizing ``y`` gives the weights.

    Args:
        cov (pd.DataFrame): Daily covariance.
        budget (pd.Series | None, optional): Risk budget per asset (positive; rescaled to sum
            to 1). Defaults to equal.

    Returns:
        pd.Series: Weights.

    Raises:
        ValueError: A variance or a budget that is not positive and finite.
        SolverError: The first-order condition does not hold at the solver's answer.
    """
    Z, _ = _scaled_cov(cov)
    n = len(Z)
    if not (np.diag(Z) > 0).all():
        raise ValueError("every variance must be positive")

    b = np.full(n, 1 / n) if budget is None else _aligned(budget, cov.index, fill=np.nan)
    if not (np.isfinite(b).all() and (b > 0).all()):
        raise ValueError("risk budgets must be positive and cover every asset")
    b = b / b.sum()

    res = minimize(
        lambda y: 0.5 * y @ Z @ y - b @ np.log(y),
        1 / np.sqrt(np.diag(Z)),
        jac=lambda y: Z @ y - b / y,
        method="L-BFGS-B",
        bounds=[(1e-10, None)] * n,
        options={"maxiter": 2000, "gtol": 1e-12, "ftol": 1e-15},
    )
    # L-BFGS-B stops on a relative change of the objective, which is flat near the optimum: the
    # answer is good to about 1e-6 in the risk contributions. A few Newton steps finish the job,
    # and the answer is accepted on the first-order condition itself: y_i (Z y)_i = b_i.
    y = _newton_polish(Z, b, res.x)
    resid = np.max(np.abs(y * (Z @ y) - b) / b)
    if not (np.isfinite(resid) and resid < 1e-8):
        raise SolverError(
            f"risk_parity: risk contributions off budget by {resid:.1e} ({res.message})"
        )

    return _as_series(y / y.sum(), cov.index)


def _newton_polish(Z: np.ndarray, b: np.ndarray, y: np.ndarray, steps: int = 10) -> np.ndarray:
    """Runs Newton polish steps on the risk-parity objective ``0.5 y' Z y - b' log y``.

    The Hessian ``Z + diag(b / y^2)`` is positive definite, so near the optimum a full step
    converges quadratically. A step is taken only if it keeps ``y`` positive and shrinks the
    gradient; otherwise ``y`` is returned as it is.
    """
    grad = lambda v: Z @ v - b / v  # noqa: E731
    for _ in range(steps):
        g = grad(y)
        step = np.linalg.solve(Z + np.diag(b / y**2), g)
        new = y - step
        if not (new > 0).all() or np.linalg.norm(grad(new)) >= np.linalg.norm(g):
            break
        y = new

    return y


def long_short_neutral(
    mu: pd.Series,
    cov: pd.DataFrame,
    beta: pd.Series,
    target_vol: float = 0.10 / np.sqrt(TRADING_DAYS_PER_YEAR),
    w_max: float = 0.05,
    gross: float = 2.0,
    **_,
) -> pd.Series:
    """Market-neutral alpha portfolio: maximize expected return at a fixed risk budget.

    ``max mu'w`` s.t. ``sum w = 0`` (dollar-neutral), ``beta'w = 0`` (beta-neutral),
    ``w' S w <= target_vol^2``, ``|w_i| <= w_max`` and ``sum |w_i| <= gross``.
    Weights are split into long and short parts so the gross constraint stays smooth.

    Phase 2 showed the quantile long-short books were dollar-neutral but carried beta of 0.4-0.6;
    this optimizer removes that, so what remains is stock selection only. Scaling ``mu`` by a
    positive constant does not change the answer, so the size of the alpha is irrelevant here:
    only its ranking and relative size across names matter.

    Args:
        mu (pd.Series): Daily expected (relative) returns, e.g. ``signal_alpha``.
        cov (pd.DataFrame): Daily covariance.
        beta (pd.Series): Market beta per ticker (missing = 1).
        target_vol (float, optional): Daily ex-ante volatility budget. Defaults to 10% a year.
        w_max (float, optional): Cap on each long or short weight. Defaults to 0.05.
        gross (float, optional): Cap on total long + short exposure. Defaults to 2.0.

    Returns:
        pd.Series: Weights (sum 0). All zero when ``mu`` is all zero.

    Raises:
        ValueError: If ``target_vol <= 0``, ``w_max <= 0``, or ``gross <= 0``.
        SolverError: The solver did not converge, or its answer breaks a constraint.
    """
    if target_vol <= 0 or w_max <= 0 or gross <= 0:
        raise ValueError(
            f"target_vol, w_max and gross must be positive, got {target_vol}, {w_max}, {gross}"
        )
    Z, scale = _scaled_cov(cov)
    n = len(Z)
    m = _aligned(mu, cov.index)
    m_scale = np.abs(m).max()
    if m_scale == 0:
        return _as_series(np.zeros(n), cov.index)
    m = m / m_scale  # order-1 objective; the argmax does not change
    bvec = _aligned(beta, cov.index, fill=1.0)
    risk = target_vol**2 / scale  # the volatility budget in rescaled units
    split = lambda x: x[:n] - x[n:]  # noqa: E731
    J = np.hstack([np.eye(n), -np.eye(n)])  # dw/dx

    constraints = [
        {"type": "eq", "fun": lambda x: split(x).sum(), "jac": lambda x: np.ones(n) @ J},
    ]
    # When every ticker shares the same beta, beta'w = c * sum(w) is already implied by sum(w) = 0;
    # passing both equalities makes the SLSQP Jacobian rank-deficient and stalls convergence.
    if np.ptp(bvec) > 1e-12 * max(1.0, float(np.abs(bvec).max())):
        constraints.append(
            {"type": "eq", "fun": lambda x: bvec @ split(x), "jac": lambda x: bvec @ J}
        )
    constraints.extend(
        [
            {
                "type": "ineq",
                "fun": lambda x: risk - split(x) @ Z @ split(x),
                "jac": lambda x: -2 * (Z @ split(x)) @ J,
            },
            {"type": "ineq", "fun": lambda x: gross - x.sum(), "jac": lambda x: -np.ones(2 * n)},
        ]
    )
    message = ""
    for ftol in SLSQP_FTOLS:
        res = minimize(
            lambda x: -(m @ split(x)),
            np.zeros(2 * n),
            jac=lambda x: -(m @ J),
            method="SLSQP",
            bounds=[(0.0, w_max)] * (2 * n),
            constraints=constraints,
            options={"maxiter": 1000, "ftol": ftol},
        )
        w = split(res.x)
        feasible = (
            np.isfinite(res.x).all()
            and abs(w.sum()) < 1e-6
            and abs(bvec @ w) < 1e-6 * max(1.0, np.abs(bvec).max())
            and w @ Z @ w <= risk * (1 + 1e-6)
            and res.x.sum() <= gross * (1 + 1e-6)
        )
        if res.success and feasible:
            return _as_series(w, cov.index)
        message = str(res.message)

    raise SolverError(f"long_short_neutral: SLSQP did not converge ({message})")


OPTIMIZERS: dict[str, Callable[..., pd.Series]] = {
    "equal_weight": equal_weight,
    "inverse_vol": inverse_vol,
    "min_variance": min_variance,
    "mean_variance": mean_variance,
    "max_sharpe": max_sharpe,
    "risk_parity": risk_parity,
    "long_short_neutral": long_short_neutral,
}
NEEDS_MU = {"mean_variance", "max_sharpe", "long_short_neutral"}


# ═══════════════════════════════════════════════════════════════
# Diagnostics
# ═══════════════════════════════════════════════════════════════


def risk_contributions(w: pd.Series, cov: pd.DataFrame) -> pd.Series:
    """Share of portfolio variance coming from each asset, ``w_i (S w)_i / w' S w`` (sums to 1)."""
    w = w.reindex(cov.index).fillna(0.0)
    marginal = cov @ w
    total = w @ marginal
    if not total > 0:
        return pd.Series(np.nan, index=cov.index, name="risk_contribution")

    return (w * marginal / total).rename("risk_contribution")


def portfolio_profile(w: pd.Series, cov: pd.DataFrame, mu: pd.Series | None = None) -> dict:
    """Ex-ante profile of one weight vector.

    Computes annualized vol (and return / Sharpe if ``mu`` given), gross and net exposure,
    largest weight, number of holdings, effective N (1 / sum w^2, only meaningful for a
    long-only book) and the largest risk contribution.
    """
    w = w.reindex(cov.index).fillna(0.0)
    vol = np.sqrt(w @ cov @ w) * np.sqrt(TRADING_DAYS_PER_YEAR)
    out = {
        "vol_ann": vol,
        "gross": w.abs().sum(),
        "net": w.sum(),
        "max_weight": w.abs().max(),
        "n_holdings": int((w.abs() > 1e-6).sum()),
        "effective_n": 1 / (w**2).sum() if (w**2).sum() else np.nan,
        "max_risk_contrib": risk_contributions(w, cov).max() if w.abs().sum() else np.nan,
    }
    if mu is not None:
        ret = mu.reindex(cov.index).fillna(0.0) @ w * TRADING_DAYS_PER_YEAR
        out.update({"ret_ann": ret, "sharpe": ret / vol if vol else np.nan})

    return out


def efficient_frontier(
    mu: pd.Series,
    cov: pd.DataFrame,
    n_points: int = 25,
    w_max: float | None = 0.10,
) -> pd.DataFrame:
    """Long-only efficient frontier across target returns.

    Computes minimum variance for each target return between the minimum-variance portfolio's
    return and the highest return reachable under the caps.

    The first point is the minimum-variance portfolio and the last is the highest-return
    portfolio the caps allow (a single feasible point, so it is filled in directly rather than
    solved for).

    Args:
        mu (pd.Series): Daily expected returns.
        cov (pd.DataFrame): Daily covariance.
        n_points (int, optional): Points on the frontier (at least 2). Defaults to 25.
        w_max (float | None, optional): Per-asset cap. Defaults to 0.10.

    Returns:
        pd.DataFrame: ``ret_ann``, ``vol_ann``, ``sharpe`` per point.

    Raises:
        ValueError: ``n_points < 2``, or no spread in expected returns to trace a frontier with.
    """
    if n_points < 2:
        raise ValueError("n_points must be at least 2")
    m = _aligned(mu, cov.index)
    S = cov.to_numpy(dtype=float)
    Z, _ = _scaled_cov(cov)
    n = len(S)
    bounds = _bounds(n, w_max, True)
    w_mv = min_variance(cov, w_max=w_max).to_numpy()
    w_top = _max_capped_weights(m, w_max)

    m_scale = np.abs(m).max()
    if m_scale == 0 or (m @ w_top - m @ w_mv) <= 1e-9 * m_scale:
        raise ValueError(
            "the minimum-variance portfolio already earns the highest capped return: no frontier"
        )

    ms, path = m / m_scale, [w_mv]
    for target in np.linspace(m @ w_mv, m @ w_top, n_points)[1:-1]:
        t = target / m_scale
        path.append(
            _solve_budget(
                lambda w: w @ Z @ w,
                lambda w: 2 * Z @ w,
                bounds,
                "efficient_frontier",
                x0=path[-1],
                extra=[{"type": "eq", "fun": lambda w, t=t: ms @ w - t, "jac": lambda w: ms}],
            )
        )
    path.append(w_top)

    rows = []
    for w in path:
        r = float(m @ w * TRADING_DAYS_PER_YEAR)
        v = float(np.sqrt(max(float(w @ S @ w), 0.0) * TRADING_DAYS_PER_YEAR))
        rows.append({"ret_ann": r, "vol_ann": v, "sharpe": r / v if v > 0 else np.nan})

    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════
# Through time
# ═══════════════════════════════════════════════════════════════


def window_beta(ret: pd.DataFrame) -> pd.Series:
    """Beta of each column on the equal-weight window average (NaN if flat)."""
    m = ret.mean(axis=1)
    var = m.var()
    if not var > 0:
        return pd.Series(np.nan, index=ret.columns)

    return ret.apply(lambda c: c.cov(m)) / var


def _optimizer_options() -> set[str]:
    """Names of every option some optimizer accepts beyond ``cov``, ``mu``, and ``beta``."""
    names = set()
    for fn in OPTIMIZERS.values():
        names |= {
            p.name
            for p in inspect.signature(fn).parameters.values()
            if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
        }

    return names - {"cov", "mu", "beta"}


def rolling_weights(
    ret: pd.DataFrame,
    method: str,
    window: int = 252,
    rebalance: int = 21,
    cov_method: str = "ledoit_wolf",
    mu: str | None = None,
    alpha: pd.DataFrame | None = None,
    prior_risk_aversion: float = 2.5,
    start: str | None = None,
    **opt_kwargs,
) -> pd.DataFrame:
    """Re-optimizes every ``rebalance`` days on the trailing ``window``.

    At a rebalance on day ``t`` the window is ``[t-window+1, t]`` and ``alpha`` is read at date
    ``t``, so the weights only use information up to the close of ``t``; ``portfolio_returns``
    then trades them from ``t+1``. Rebalances fall on the rows whose position from the start of
    ``ret`` is a multiple of ``rebalance`` (the grid of ``signal_eval.long_short_weights``).

    Expected returns (for ``max_sharpe`` / ``mean_variance`` / ``long_short_neutral``):
    ``mu="historical"`` uses the window mean, ``mu="prior"`` uses ``equilibrium_returns``;
    ``alpha`` (a daily-alpha panel, e.g. from ``signal_alpha_panel``) is added on top of either.
    Methods that do not use expected returns ignore ``mu`` and ``alpha``.

    Two cases do not produce a new row: with ``alpha`` as the only source of expected returns, a
    date where it has no value at all (the signal has not started yet) is skipped, so no position is
    taken before there is a view; and a solver failure keeps the previous weights. Both are
    listed in the result's ``attrs`` (``skipped`` and ``failed``), and failures raise one warning.
    ``attrs["ex_ante_vol"]`` holds the daily volatility each set of weights had under the
    covariance that produced it, as a plain ``{rebalance date: volatility}`` dict
    (``risk_forecast`` compares it with what happened). It is a dict on purpose: pandas copies the
    attrs onto everything computed from the panel and compares them with ``==`` when two such
    objects are concatenated, and a Series inside ``attrs`` makes that comparison raise.

    Args:
        ret (pd.DataFrame): Log-return panel (dates x assets).
        method (str): Key of ``OPTIMIZERS``.
        window (int, optional): Estimation window in days. Defaults to 252.
        rebalance (int, optional): Days between rebalances. Defaults to 21.
        cov_method (str, optional): Key of ``COV_ESTIMATORS``. Defaults to "ledoit_wolf".
        mu (str | None, optional): "historical", "prior" or None. Defaults to None.
        alpha (pd.DataFrame | None, optional): Daily alpha panel; aligned to ``ret`` by date and
            ticker (anything it does not cover is "no view"). Defaults to None.
        prior_risk_aversion (float, optional): delta for the prior. Defaults to 2.5.
        start (str | None, optional): First date allowed to rebalance. Defaults to the first
            full window.
        **opt_kwargs: Passed to the optimizer (w_max, risk_aversion, target_vol, ...). An option no
            optimizer knows (a typo) raises; one the chosen method does not use is ignored.

    Returns:
        pd.DataFrame: Weights (dates x assets), 0 before the first rebalance.

    Raises:
        ValueError: Unknown ``method`` / ``mu``, ``window < 2``, ``rebalance < 1``, or a method that
            needs expected returns without ``mu`` or ``alpha``.
        TypeError: Unknown optimizer option.
    """
    if method not in OPTIMIZERS:
        raise ValueError(f"method must be one of {list(OPTIMIZERS)}")
    if mu not in (None, "historical", "prior"):
        raise ValueError("mu must be None, 'historical' or 'prior'")
    if method in NEEDS_MU and mu is None and alpha is None:
        raise ValueError(f"{method} needs expected returns: pass mu and/or alpha")
    if window < 2 or rebalance < 1:
        raise ValueError("window must be at least 2 and rebalance at least 1")
    unknown = set(opt_kwargs) - _optimizer_options()
    if unknown:
        raise TypeError(
            f"unknown optimizer option(s) {sorted(unknown)}; known: {sorted(_optimizer_options())}"
        )

    if alpha is not None:
        alpha = alpha.reindex(index=ret.index, columns=ret.columns)

    first = window
    if start is not None:
        first = max(first, int(ret.index.searchsorted(pd.Timestamp(start))))
    first = -(-first // rebalance) * rebalance  # next row on the rebalance grid

    rows, skipped, failed, ex_ante = {}, [], [], {}
    for i in range(first, len(ret), rebalance):
        date = ret.index[i]
        win = ret.iloc[i - window + 1 : i + 1].dropna(axis=1, how="any")
        if win.shape[1] < 2:
            skipped.append(date)
            continue
        cov = estimate_cov(win, cov_method)

        kwargs = dict(opt_kwargs)
        if method in NEEDS_MU:
            exp = pd.Series(0.0, index=cov.index)
            if mu == "historical":
                exp += win.mean()
            elif mu == "prior":
                exp += equilibrium_returns(cov, risk_aversion=prior_risk_aversion)
            if alpha is not None:
                a = alpha.iloc[i].reindex(cov.index)
                if mu is None and not a.notna().any():
                    skipped.append(date)
                    continue
                exp += a.fillna(0.0)
            kwargs["mu"] = exp
        if method == "long_short_neutral":
            kwargs["beta"] = window_beta(win)

        try:
            w_i = OPTIMIZERS[method](cov=cov, **kwargs)
        except SolverError:
            failed.append(date)
            continue
        rows[date] = w_i
        ex_ante[date] = float(np.sqrt(max(w_i @ cov @ w_i, 0.0)))

    if failed:
        warnings.warn(
            f"rolling_weights({method!r}): the solver failed at {len(failed)} of "
            f"{len(rows) + len(failed)} rebalances, keeping previous weights "
            f"(first: {failed[0].date()}). See .attrs['failed'].",
            stacklevel=2,
        )
    if rows:
        # an asset missing from one window must get 0 at that rebalance, not inherit an older weight
        w = (
            pd.DataFrame(rows)
            .T.reindex(columns=ret.columns)
            .fillna(0.0)
            .reindex(ret.index)
            .ffill()
            .fillna(0.0)
        )
    else:
        warnings.warn(
            f"rolling_weights({method!r}): no rebalance produced weights; the panel is all zero.",
            stacklevel=2,
        )
        w = pd.DataFrame(0.0, index=ret.index, columns=ret.columns)
    w.attrs.update(skipped=skipped, failed=failed, ex_ante_vol=ex_ante)

    return w


# ═══════════════════════════════════════════════════════════════
# Checking a book against what happened
# ═══════════════════════════════════════════════════════════════


def risk_forecast(
    weights: pd.DataFrame,
    ret: pd.DataFrame,
    ex_ante_vol: pd.Series | dict | None = None,
) -> pd.DataFrame:
    """Volatility the optimizer expected for each holding period against the one that happened.

    The weights set at rebalance ``t_k`` are held over ``(t_k, t_k+1]`` (the one-day delay of
    ``signal_eval.portfolio_returns``). The expected volatility is ``sqrt(w' S w)`` under the
    covariance that produced those weights; the realised one is the root mean square of the
    book's daily gross return over the period (a mean of zero is assumed, as in ``S`` over a
    day). The last period has no end date yet and is left out.

    A ratio above 1 means the optimizer understated its own risk. That is what an optimizer does
    with a noisy covariance: it leans on the directions where the estimate is too low, and the
    cost shows up as realised risk higher than predicted. Judge it pooled over many periods; one
    21-day period measures volatility to roughly +-15%.

    Args:
        weights (pd.DataFrame): Output of ``rolling_weights`` (dates x assets).
        ret (pd.DataFrame): Log-return panel.
        ex_ante_vol (pd.Series | dict | None, optional): Daily expected volatility by rebalance
            date. Defaults to ``weights.attrs["ex_ante_vol"]``, which ``rolling_weights`` fills;
            it is lost when the panel is rebuilt or read back from disk, and then must be passed
            in.

    Returns:
        pd.DataFrame: One row per holding period, indexed by its first rebalance date: ``end``,
            ``days``, ``pred_vol_ann``, ``real_vol_ann`` and ``ratio`` (realised / predicted).

    Raises:
        ValueError: No expected volatility available.
    """
    if ex_ante_vol is None:
        ex_ante_vol = weights.attrs.get("ex_ante_vol")
    if ex_ante_vol is None:
        raise ValueError(
            "no expected volatility: pass ex_ante_vol or the panel returned by rolling_weights"
        )
    ex_ante_vol = pd.Series(ex_ante_vol, dtype=float).sort_index()

    gross = se.portfolio_returns(weights, ret)
    dates = list(ex_ante_vol.index)
    rows = {}
    for start, end in zip(dates[:-1], dates[1:]):
        held = gross[(gross.index > start) & (gross.index <= end)]
        pred = ex_ante_vol[start] * np.sqrt(TRADING_DAYS_PER_YEAR)
        real = float(np.sqrt((held**2).mean() * TRADING_DAYS_PER_YEAR)) if len(held) else np.nan
        rows[start] = {
            "end": end,
            "days": len(held),
            "pred_vol_ann": pred,
            "real_vol_ann": real,
            "ratio": real / pred if pred > 0 else np.nan,
        }

    return pd.DataFrame.from_dict(
        rows, orient="index", columns=["end", "days", "pred_vol_ann", "real_vol_ann", "ratio"]
    )


def paired_edge(
    net_a: pd.Series,
    net_b: pd.Series,
    *,
    on: tuple | None = None,
    match_on: tuple | None = None,
    lags: int = 5,
) -> dict:
    """Mean daily return of book ``a`` over book ``b``, annualised, with a Newey-West t-stat.

    Two books built from the same signal share most of their noise, so the DIFFERENCE of their
    returns has far less variance than either one: this separates them where two Sharpe
    confidence intervals that overlap cannot. It still needs years of data, and over a two-year
    window it detects only a large edge.

    Books run at different risk (a minimum-variance book against the market), and a plain
    difference would just reward the riskier one. With ``match_on = (start, end)``, ``a`` is first
    multiplied by ``vol_b / vol_a`` measured on those dates, so both have the same volatility.
    Measure the factor on train and read the edge on val: the scale then uses nothing from val.

    Args:
        net_a (pd.Series): Daily net returns of the book under test.
        net_b (pd.Series): Daily net returns of the reference book.
        on (tuple | None, optional): ``(start, end)`` the statistic is computed on.
            Defaults to all days.
        match_on (tuple | None, optional): ``(start, end)`` on which the volatilities are matched.
            Defaults to no scaling.
        lags (int, optional): Newey-West lags, as in ``signal_eval.capm_alpha``. Defaults to 5.

    Returns:
        dict: ``scale`` (leverage applied to ``a``), ``edge_ann``, ``t_nw``, ``corr`` (of the
            unscaled returns) and ``n_days``; NaN with fewer than 30 common days.
    """
    both = pd.concat([net_a, net_b], axis=1, join="inner").dropna().sort_index()
    both.columns = ["a", "b"]
    scale = 1.0
    if match_on is not None:
        ref = both.loc[match_on[0] : match_on[1]]
        va, vb = ref["a"].std(), ref["b"].std()
        scale = vb / va if va > 0 and vb > 0 else np.nan
    if on is not None:
        both = both.loc[on[0] : on[1]]
    if len(both) < 30 or not np.isfinite(scale):
        return {
            "scale": scale,
            "edge_ann": np.nan,
            "t_nw": np.nan,
            "corr": np.nan,
            "n_days": len(both),
        }

    diff = scale * both["a"] - both["b"]
    if diff.std(ddof=1) == 0:
        t_nw = float("nan")
    else:
        fit = OLS(diff.to_numpy(), np.ones(len(diff))).fit(
            cov_type="HAC", cov_kwds={"maxlags": lags}
        )
        t_nw = float(fit.tvalues[0])

    return {
        "scale": float(scale),
        "edge_ann": float(diff.mean() * TRADING_DAYS_PER_YEAR),
        "t_nw": t_nw,
        "corr": float(both["a"].corr(both["b"])),
        "n_days": len(both),
    }


# ═══════════════════════════════════════════════════════════════
# Hand-off from comparison.ipynb
# ═══════════════════════════════════════════════════════════════


def selected_signals(
    directory: str | Path | None = None,
    *,
    use_test: bool = False,
    names: list[str] | None = None,
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """The signals ``comparison.ipynb`` let through, read back from ``selected.json``.

    Scores go to the optimizers through ``signal_alpha_panel`` (blend several with
    ``factors.combine_factors``); weights (pairs) are already positions and go straight to
    ``signal_eval.evaluate_weights``. An empty selection is a valid result: both dicts come
    back empty and the risk-only optimizers (equal weight, minimum variance) remain as baselines.

    The selection must have been made with the test split closed, and every selected signal
    must have been made with the same ``use_test`` as this run. Mixing a signal that has seen
    the test split with one that has not is how the test leaks into a decision.

    With ``names`` the selection on file is not read at all (the exploration mode of
    ``portfolio.ipynb``: look at a signal the gate did not let through). Every other check stays.

    Args:
        directory (str | Path | None, optional): Signal folder. Defaults to
            ``data/processed/signals``.
        use_test (bool, optional): Whether this run has the test split open. Defaults to False.
        names (list[str] | None, optional): Signals to read instead of the selection on file.
            Defaults to None: the selection written by ``comparison.ipynb``.

    Returns:
        tuple[dict, dict]: Scores (name -> panel) and weights (name -> panel).

    Raises:
        ValueError: The selection was made with the test open, a signal was made with a different
            ``use_test``, or (test closed) a signal holds positions after ``VAL_END``.
    """
    if names is None:
        selection = load_selection(directory)
        if selection["use_test"]:
            raise ValueError(
                "the selection on file was made with the test split open: "
                "re-run comparison.ipynb with USE_TEST = False to select again"
            )
        names = selection["selected"]

    panels = load_signals(list(names), directory)
    wrong = [name for name, (_, meta) in panels.items() if bool(meta["use_test"]) != use_test]
    if wrong:
        raise ValueError(
            f"signals {wrong} were made with use_test={not use_test} but this run has "
            f"use_test={use_test}: re-run their notebooks with the same setting"
        )
    if not use_test:
        late = [
            name
            for name, (_, meta) in panels.items()
            if pd.Timestamp(meta["last_date"]) > pd.Timestamp(VAL_END)
        ]
        if late:
            raise ValueError(
                f"signals {late} hold positions after {VAL_END} although the test split is closed"
            )

    scores = {name: panel for name, (panel, meta) in panels.items() if meta["kind"] == "score"}
    weights = {name: panel for name, (panel, meta) in panels.items() if meta["kind"] == "weights"}

    return scores, weights
