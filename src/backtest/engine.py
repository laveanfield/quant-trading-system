"""The backtest engine: what a ``signal_eval`` number becomes once trading costs real friction.

``signal_eval`` is a research yardstick. Weights sit at target every single day, trading costs a
flat number of basis points and nothing else is charged. That is the right tool to RANK signals,
because every signal gets the same treatment, but it cannot say what an account would have earned.
This module runs the account day by day: positions are traded after a delay, drift with prices
between rebalances, pay a fee, market impact and a borrow rate, and cannot be larger than the
market can absorb. The same weight panel goes in (the output of ``portfolio.rolling_weights``,
a quantile book, a pairs sleeve), and what comes out is a net return series with the cost of each
friction kept apart.

Conventions
───────────
- ``ret`` is the LOG-return panel used across the project. Positions earn SIMPLE returns,
  compounded. A NaN return earns nothing (the position stays), as in ``signal_eval``.
- Row ``t`` of ``weights`` is the target decided with data up to the close of ``t``, in fractions
  of NAV. It is EXECUTED at the close of ``t + delay`` and the resulting position earns the return
  of the following row. ``delay = 0`` is the ``signal_eval`` convention (the order fills at the
  very close that produced the signal); ``delay = 1`` is the honest one (decide after the close,
  fill at the next close). Do not shift the weights yourself.
- Between rebalances the engine either keeps the target fixed every day (``drift = False``, what
  ``signal_eval`` does: free daily rebalancing to constant weights) or holds the SHARES
  (``drift = True``): weights drift with prices and the book is brought back to its target only
  on a row where that target moved (a "rebalance": some weight differs from the row before). A
  book whose weights stay constant between rebalances (equal weight) never moves its target and
  would drift forever: set ``rebalance_every`` (rows) to bring everything back to target on a
  fixed grid.
- One account can hold several SLEEVES (a dict of panels, each in fractions of the account's NAV).
  Each sleeve is brought back to target only on ITS OWN rebalances, so a pairs sleeve that opens a
  pair does not re-true the optimized book beside it. Orders are netted by name before they reach
  the market: what two sleeves would buy and sell from each other is crossed for free, and only the
  net order pays fees and impact and has to fit the liquidity of the day. With drift off every
  sleeve is held at constant weights, so the account is the sum of its sleeves.
- The execution cost of a trade made at the close of ``s`` is charged to the return of ``s + 1``,
  matching ``signal_eval.net_returns``. Borrow and financing accrue on the positions held during
  the day they are charged to.
- Costs, each reported apart so the damage can be read component by component:
    fee        ``fee_bps`` per unit of notional traded (spread and commission; the 5 bps here).
    impact     ``impact_coef * sigma * sqrt(trade$ / ADV$)`` per unit traded (the square-root
               law), with ``sigma`` the trailing daily volatility and ADV the trailing average
               dollar volume.
    borrow     ``borrow_bps`` a year on the market value of shorts, accrued daily.
    financing  cash (NAV minus net invested) earns ``cash_bps`` a year; a negative balance
               (leverage) pays ``cash_bps + financing_spread_bps``.
- Capacity: with ``capital`` (dollars) and ``max_participation`` a single order may not exceed that
  share of the name's ADV. The part that does not fit stays on the order and trades the next day,
  until the target is reached or a new target replaces it. A name with no ADV cannot be traded at
  all.
- ADV and ``sigma`` are lagged one row: an order filled at the close of ``s`` is sized with what
  was known at the close of ``s - 1``. ``adv`` is passed UNLAGGED (``dollar_adv`` /
  ``load_liquidity``).
- The test split is only reached through the data you pass in. Every trailing quantity here looks
  backwards, so a ``ret`` cut at ``VAL_END`` (what the notebooks do while ``USE_TEST = False``)
  keeps it closed. The regime tables take the cut-off for their thresholds from ``TRAIN_END``.

What is NOT modelled: intraday paths and the opening auction, shares that cannot be borrowed or
recalled, dividends beyond what the adjusted prices carry, taxes, margin calls, delistings,
permanent impact and the random part of volume. ``signal_eval`` states these gaps for a research
yardstick; they remain gaps here, only smaller. With 69 survivors of a large-cap index every
number is still flattered by survivorship.

Reconciliation: ``BacktestConfig.research()`` switches every friction off but the flat fee and
reproduces ``signal_eval.evaluate_weights`` to machine precision once weights start flat on row 0
(``research_check`` returns the comparison). The only deliberate difference is a position that
already sits in row 0 of ``ret``: ``signal_eval.turnover`` takes ``.diff()`` from row 0 and
therefore never charges the initial entry on row 0, while the engine charges every share traded.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.analysis.stats import max_drawdown
from src.config.config import RAW_DIR, TRADING_DAYS_PER_YEAR, TRAIN_END
from src.evaluation import signal_eval as se
from src.factors.factors import dollar_volume

TOL = 1e-12  # a weight difference below this is "no change"
LEVERAGE_TOL = 0.01  # cash below -1% of NAV counts as borrowing (fees on a full book do not)


def _require_int(value: Any, name: str, *, min_val: int) -> int:
    """Validates that ``value`` is a non-boolean integer >= ``min_val``."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        if (
            isinstance(value, bool)
            or not isinstance(value, (float, np.floating))
            or not np.isfinite(value)
            or int(value) != value
        ):
            raise ValueError(f"{name} must be an integer >= {min_val}, got {value!r}")
    out = int(value)
    if out < min_val:
        raise ValueError(f"{name} must be an integer >= {min_val}, got {value!r}")

    return out


def _require_finite(
    value: Any,
    name: str,
    *,
    min_val: float | None = None,
    strict_min: bool = False,
    max_val: float | None = None,
) -> float:
    """Validates that ``value`` is a finite non-boolean number within optional bounds."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    out = float(value)
    if not np.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if min_val is not None:
        if (out <= min_val) if strict_min else (out < min_val):
            op = ">" if strict_min else ">="
            raise ValueError(f"{name} must be {op} {min_val}, got {value!r}")
    if max_val is not None and out > max_val:
        raise ValueError(f"{name} must be <= {max_val}, got {value!r}")

    return out


# ═══════════════════════════════════════════════════════════════
# Configuration
# ═══════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class BacktestConfig:
    """Every assumption of a run, in one place.

    Attributes:
        capital (float | None): Starting NAV in dollars. Needed for market impact and the ADV cap.
        delay (int): Rows between the decision (close of ``t``) and the fill (``t + delay``).
        drift (bool): True holds shares between rebalances; False keeps target fixed every day.
        rebalance_every (int | None): With ``drift``, also re-true every sleeve every N rows from
            the first active row (None = only when a sleeve's own target moves).
        fee_bps (float): Spread and commission, bps per unit of notional traded.
        impact_coef (float): Coefficient ``Y`` of square-root impact ``Y * sigma * sqrt(Q / ADV)``.
        max_participation (float | None): Largest order as a fraction of ADV (None = no cap).
        borrow_bps (float): Annual borrow fee on the market value of shorts, bps.
        cash_bps (float): Annual rate earned on positive cash and paid on negative cash, bps.
        financing_spread_bps (float): Extra annual spread paid on negative cash (leverage), bps.
        leverage (float): Multiplier applied to every target before anything else.
        max_gross (float | None): Cap on gross exposure of the target (rows above it scale down).
        vol_window (int): Window of the trailing volatility used by the impact model.
        vol_min (int): Minimum observations for that volatility.
        sigma_fallback (float): Daily volatility used while the trailing one does not exist yet.
    """

    capital: float | None = None
    delay: int = 1
    drift: bool = True
    rebalance_every: int | None = None
    fee_bps: float = 5.0
    impact_coef: float = 0.0
    max_participation: float | None = None
    borrow_bps: float = 0.0
    cash_bps: float = 0.0
    financing_spread_bps: float = 0.0
    leverage: float = 1.0
    max_gross: float | None = None
    vol_window: int = 63
    vol_min: int = 21
    sigma_fallback: float = 0.02

    def __post_init__(self) -> None:
        object.__setattr__(self, "delay", _require_int(self.delay, "delay", min_val=0))
        if self.rebalance_every is not None:
            rebal = _require_int(self.rebalance_every, "rebalance_every", min_val=1)
            object.__setattr__(self, "rebalance_every", rebal)
        for name in (
            "fee_bps",
            "impact_coef",
            "borrow_bps",
            "financing_spread_bps",
            "sigma_fallback",
        ):
            val = _require_finite(getattr(self, name), name, min_val=0.0)
            object.__setattr__(self, name, val)
        object.__setattr__(self, "cash_bps", _require_finite(self.cash_bps, "cash_bps"))
        object.__setattr__(
            self,
            "leverage",
            _require_finite(self.leverage, "leverage", min_val=0.0, strict_min=True),
        )
        if self.capital is not None:
            cap = _require_finite(self.capital, "capital", min_val=0.0, strict_min=True)
            object.__setattr__(self, "capital", cap)
        if self.max_gross is not None:
            mg = _require_finite(self.max_gross, "max_gross", min_val=0.0, strict_min=True)
            object.__setattr__(self, "max_gross", mg)
        if self.max_participation is not None:
            mp = _require_finite(
                self.max_participation,
                "max_participation",
                min_val=0.0,
                strict_min=True,
                max_val=1.0,
            )
            object.__setattr__(self, "max_participation", mp)
        vol_window = _require_int(self.vol_window, "vol_window", min_val=2)
        vol_min = _require_int(self.vol_min, "vol_min", min_val=2)
        if vol_min > vol_window:
            raise ValueError("need 2 <= vol_min <= vol_window")
        object.__setattr__(self, "vol_window", vol_window)
        object.__setattr__(self, "vol_min", vol_min)
        if self.capital is None and (self.impact_coef > 0 or self.max_participation is not None):
            raise ValueError(
                "impact_coef and max_participation are in dollars of ADV: set capital too"
            )

    @classmethod
    def research(cls, fee_bps: float = 5.0, **kw: Any) -> BacktestConfig:
        """The ``signal_eval`` world: delay 0, constant weights, a flat fee, nothing else."""
        return cls(delay=0, drift=False, fee_bps=fee_bps, **kw)

    @classmethod
    def realistic(cls, capital: float = 1e8, **kw: Any) -> BacktestConfig:
        """A defensible default for liquid US large caps: next-close fills, drift, costs."""
        base = dict(
            capital=capital,
            delay=1,
            drift=True,
            fee_bps=5.0,
            impact_coef=0.5,
            max_participation=0.10,
            borrow_bps=30.0,
            financing_spread_bps=50.0,
        )
        base.update(kw)
        return cls(**base)


@dataclass(frozen=True)
class BacktestResult:
    """Everything a run produced, all indexed like ``ret``.

    ``net == gross - costs.sum(axis=1)`` holds on every row. ``live`` marks the days that count:
    those after the first day with a non-zero position (the warm-up would dilute every average).

    Attributes:
        gross (pd.Series): Return of the positions held during the day, before any cost.
        net (pd.Series): ``gross`` minus fee, impact, borrow and financing charged to that day.
        costs (pd.DataFrame): One column per component, in return units (positive = paid).
        nav (pd.Series): Relative NAV (1.0 before the first day); ``nav_usd`` scales by capital.
        holdings (pd.DataFrame): Positions after the trades of each close, in fractions of NAV.
        trades (pd.DataFrame): The trades of each close (signed fractions of NAV).
        exposure (pd.DataFrame): ``long``, ``short``, ``gross``, ``net``, ``cash``, ``n_long``,
            and ``n_short``.
        turnover (pd.Series): ``sum(|trades|)`` of each close.
        participation (pd.DataFrame): ``max`` and ``mean`` order size over ADV among traded names.
        unfilled (pd.Series): Gap between targets and holdings still waiting after each close.
        sleeve_gross (pd.DataFrame): Pre-cost return of each sleeve (``book`` for a single panel).
        live (pd.Series): True from the day after the first position.
        config (BacktestConfig): The configuration used.
        diagnostics (dict): ``n_rebalances``, ``blocked_no_adv``, ``first_position``, and
            ``levered_days``.
    """

    gross: pd.Series
    net: pd.Series
    costs: pd.DataFrame
    nav: pd.Series
    holdings: pd.DataFrame
    trades: pd.DataFrame
    exposure: pd.DataFrame
    turnover: pd.Series
    participation: pd.DataFrame
    unfilled: pd.Series
    sleeve_gross: pd.DataFrame
    live: pd.Series
    config: BacktestConfig
    diagnostics: dict

    @property
    def nav_usd(self) -> pd.Series | None:
        """NAV in dollars (None when the run had no ``capital``)."""
        if self.config.capital is None:
            return None
        return (self.nav * self.config.capital).rename("nav_usd")


# ═══════════════════════════════════════════════════════════════
# Inputs
# ═══════════════════════════════════════════════════════════════


def prepare_targets(
    weights: pd.DataFrame | dict[str, pd.DataFrame],
    ret: pd.DataFrame,
    leverage: float = 1.0,
    max_gross: float | None = None,
) -> pd.DataFrame | dict[str, pd.DataFrame]:
    """Aligns weight panels to ``ret`` and applies leverage and the gross cap.

    Rows missing from a panel and NaN weights count as zero. A ticker that carries weight but has
    no returns is an error: dropping it silently would change the portfolio. With several sleeves
    the gross cap is applied to their SUM: on a row that breaks it, every sleeve is scaled by the
    same factor.

    Args:
        weights (pd.DataFrame | dict[str, pd.DataFrame]): Target weights decided at the close of
            each row, one panel or one panel per sleeve (all in fractions of the account's NAV).
        ret (pd.DataFrame): Log-return panel; fixes the index and the columns.
        leverage (float, optional): Multiplier on every weight. Defaults to 1.0.
        max_gross (float | None, optional): Rows whose gross exposure exceeds this are scaled down
            to it. Defaults to None.

    Returns:
        pd.DataFrame | dict[str, pd.DataFrame]: Targets on ``ret.index`` x ``ret.columns``, of the
            same kind as ``weights``.

    Raises:
        ValueError: If ``leverage`` or ``max_gross`` is invalid, weights contain non-finite ``inf``
            values, or non-zero weights sit in tickers missing from ``ret``.
    """
    lev = _require_finite(leverage, "leverage", min_val=0.0, strict_min=True)
    mg = (
        None
        if max_gross is None
        else _require_finite(max_gross, "max_gross", min_val=0.0, strict_min=True)
    )
    single = isinstance(weights, pd.DataFrame)
    sleeves = {"book": weights} if single else dict(weights)
    panels = {}
    for name, w in sleeves.items():
        if np.isinf(w.to_numpy(dtype=float)).any():
            raise ValueError(f"weights {name!r} contain non-finite +/-inf values")
        lost = [c for c in w.columns if c not in ret.columns and w[c].fillna(0.0).ne(0).any()]
        if lost:
            raise ValueError(
                f"weights {name!r} hold positions in tickers with no returns: {lost[:5]}"
            )
        panels[name] = w.reindex(index=ret.index, columns=ret.columns).fillna(0.0) * lev
    if mg is not None and panels:
        gross = sum(panels.values()).abs().sum(axis=1)
        scale = pd.Series(
            np.where(gross > mg, mg / gross.where(gross > 0, 1.0), 1.0),
            index=ret.index,
        )
        panels = {name: w.mul(scale, axis=0) for name, w in panels.items()}

    return panels["book"] if single else panels


def dollar_adv(close: pd.DataFrame, volume: pd.DataFrame, window: int = 21) -> pd.DataFrame:
    """Trailing average dollar volume (price x shares) over ``window`` days, INCLUDING each row.

    Pass it to ``run_backtest`` as is: the engine lags it by one row. It is the project's
    ``factors.dollar_volume`` with a shorter default window (about a month, the usual ADV). Check
    ``volume`` around a known split before trusting it (see ``factors.dollar_volume``).

    Args:
        close (pd.DataFrame): Close prices, dates x tickers.
        volume (pd.DataFrame): Share volume on the same basis.
        window (int, optional): Averaging window. Defaults to 21.

    Returns:
        pd.DataFrame: Average dollar volume; NaN until ``window`` observations exist.
    """
    return dollar_volume(close, volume, window)


def load_liquidity(
    raw_dir: Path | str = RAW_DIR,
    tickers: list[str] | None = None,
    window: int = 21,
    end: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Reads ``Close`` and ``Volume`` from the per-ticker parquet files and returns ``dollar_adv``.

    Args:
        raw_dir (Path | str, optional): Folder of ``<TICKER>.parquet``. Defaults to
            ``config.RAW_DIR``.
        tickers (list[str] | None, optional): Tickers to read (None = every file). Defaults to None.
        window (int, optional): ADV window. Defaults to 21.
        end (str | pd.Timestamp | None, optional): Last date kept; pass ``VAL_END`` while the test
            split is closed. Defaults to None.

    Returns:
        pd.DataFrame: Average dollar volume, dates x tickers (not lagged).
    """
    raw_dir = Path(raw_dir)
    names = tickers if tickers is not None else sorted(p.stem for p in raw_dir.glob("*.parquet"))
    frames = {
        t: pd.read_parquet(raw_dir / f"{t}.parquet", columns=["Close", "Volume"]) for t in names
    }
    close = pd.DataFrame({t: f["Close"] for t, f in frames.items()}).sort_index()
    volume = pd.DataFrame({t: f["Volume"] for t, f in frames.items()}).sort_index()
    if end is not None:
        close, volume = close.loc[:end], volume.loc[:end]

    return dollar_adv(close, volume, window)


# ═══════════════════════════════════════════════════════════════
# The simulation
# ═══════════════════════════════════════════════════════════════


def run_backtest(
    weights: pd.DataFrame | dict[str, pd.DataFrame],
    ret: pd.DataFrame,
    config: BacktestConfig | None = None,
    *,
    adv: pd.DataFrame | None = None,
) -> BacktestResult:
    """Simulates the account day by day (see the module docstring for the conventions).

    Order of events on day ``s``: the positions held since the last close earn their return and pay
    borrow, financing and the execution cost of the last trade; the NAV is updated; the held
    weights drift with prices (``drift``); each sleeve whose target moved today orders the gap
    between its drifted positions and its new target; the sleeves' orders are netted by name and
    the net order is cut to the liquidity of the day; the cost of what trades is held back and
    charged tomorrow.

    Args:
        weights (pd.DataFrame | dict[str, pd.DataFrame]): Targets decided at the close of each row
            (NOT shifted), in fractions of the account's NAV. One panel is one book; a dict is
            several sleeves of the same account, each re-trued on ITS OWN target changes
            (``scale_sleeves`` applies the capital fractions).
        ret (pd.DataFrame): Log-return panel.
        config (BacktestConfig | None, optional): Assumptions. Defaults to ``BacktestConfig()``.
        adv (pd.DataFrame | None, optional): Trailing average dollar volume (``dollar_adv``),
            required when ``config.capital`` is set. Defaults to None.

    Returns:
        BacktestResult: Returns, costs, positions and diagnostics.

    Raises:
        ValueError: On empty/unsorted inputs, missing ADV when ``capital`` is set, non-finite
            returns, or if the NAV is wiped out.
    """
    cfg = config or BacktestConfig()
    idx, cols = ret.index, ret.columns
    T, N = len(idx), len(cols)
    if T == 0 or N == 0:
        raise ValueError("ret must have at least one date and one ticker")
    if not idx.is_monotonic_increasing:
        raise ValueError("ret index must be sorted in ascending order")
    if cfg.capital is not None and adv is None:
        raise ValueError("config.capital is set: pass `adv` (dollar_adv or load_liquidity)")

    simple = np.expm1(ret.to_numpy(dtype=float))
    R = np.where(np.isnan(simple), 0.0, simple)
    panels = prepare_targets(
        {"book": weights} if isinstance(weights, pd.DataFrame) else weights,
        ret,
        cfg.leverage,
        cfg.max_gross,
    )
    if not panels:
        raise ValueError("weights is empty: pass a panel or a dict of sleeves")
    names = list(panels)
    K = len(names)
    target = np.stack([panels[k].to_numpy(dtype=float) for k in names])  # (K, T, N)

    # The targets in force at the close of each row, after the execution delay.
    Wd = np.zeros_like(target)
    if cfg.delay < T:
        Wd[:, cfg.delay :] = target[:, : T - cfg.delay]
    before = np.concatenate([np.zeros((K, 1, N)), Wd[:, :-1]], axis=1)
    moved = (np.abs(Wd - before) > TOL).any(axis=2)  # (K, T): sleeve k's target moved
    held_rows = np.abs(Wd).max(axis=(0, 2)) > TOL
    regrid = np.zeros(T, dtype=bool)  # rows that bring every sleeve back
    if cfg.drift and cfg.rebalance_every and held_rows.any():
        regrid[held_rows.argmax() :: cfg.rebalance_every] = True
    event = moved.any(axis=0) | regrid

    if cfg.capital is not None:
        A = adv.reindex(index=idx, columns=cols).shift(1).to_numpy(dtype=float)
        sigma = (
            pd.DataFrame(simple, index=idx, columns=cols)
            .rolling(cfg.vol_window, min_periods=cfg.vol_min)
            .std()
            .shift(1)
            .to_numpy(dtype=float)
        )
        S = np.where(np.isnan(sigma), cfg.sigma_fallback, sigma)

    TD = TRADING_DAYS_PER_YEAR
    fee_rate, borrow_d = cfg.fee_bps / 1e4, cfg.borrow_bps / 1e4 / TD
    cash_d, spread_d = cfg.cash_bps / 1e4 / TD, cfg.financing_spread_bps / 1e4 / TD

    gross, net = np.zeros(T), np.zeros(T)
    fee_c, imp_c, bor_c, fin_c = np.zeros(T), np.zeros(T), np.zeros(T), np.zeros(T)
    nav_path, turn, unfilled = np.zeros(T), np.zeros(T), np.zeros(T)
    part_max, part_mean = np.full(T, np.nan), np.full(T, np.nan)
    sleeve_gross = np.zeros((T, K))
    H, X = np.zeros((T, N)), np.zeros((T, N))
    h, goal = np.zeros((K, N)), np.zeros((K, N))  # positions and goals, by sleeve
    pending, nav = np.zeros((K, N), dtype=bool), 1.0  # pending[k, i]: still short of its goal
    held_fee = held_imp = 0.0
    blocked = 0

    for s in range(T):
        Rs = R[s]
        pos = h.sum(axis=0)  # the account, by name
        gross[s] = float((pos * Rs).sum())  # not `@`: BLAS sums differ in the last bit
        sleeve_gross[s] = (h * Rs).sum(axis=1)  # with memory alignment, and a rerun must repeat
        cash = 1.0 - pos.sum()
        bor_c[s] = borrow_d * np.maximum(-pos, 0.0).sum()
        fin_c[s] = -cash_d * cash + spread_d * max(-cash, 0.0)
        fee_c[s], imp_c[s] = held_fee, held_imp
        net[s] = gross[s] - fee_c[s] - imp_c[s] - bor_c[s] - fin_c[s]
        if not np.isfinite(net[s]) or 1.0 + net[s] <= 0.0:
            raise ValueError(f"NAV wiped out on {idx[s].date()}: net return {net[s]:.3f}")
        nav *= 1.0 + net[s]
        nav_path[s] = nav

        g = h * (1.0 + Rs) / (1.0 + net[s]) if cfg.drift else h  # weights before today's orders
        if cfg.drift:
            fire = moved[:, s] | regrid[s]  # sleeves brought back to target today
            goal = np.where(fire[:, None], Wd[:, s], goal)
            pending = pending | fire[:, None]
        else:
            goal, pending = Wd[:, s].copy(), np.ones((K, N), dtype=bool)
        xk = np.where(pending, goal - g, 0.0)  # each sleeve's order
        x = xk.sum(axis=0)  # netted by name: this one goes to market

        fill, held_imp = np.ones(N), 0.0  # share of each net order that gets done
        if cfg.capital is not None:
            nav_usd = cfg.capital * nav
            a = A[s]
            usable = np.isfinite(a) & (a > 0)
            blocked += int(((np.abs(x) > TOL) & ~usable).sum())
            a_safe = np.where(usable, a, 1.0)
            cap_frac = cfg.max_participation if cfg.max_participation is not None else np.inf
            room = np.where(usable, cap_frac * a_safe / nav_usd, 0.0)
            big = np.abs(x) > room
            fill = np.where(big, room / np.where(big, np.abs(x), 1.0), 1.0)
        xe = xk * fill  # what each sleeve actually trades
        x_exec = xe.sum(axis=0)
        if cfg.capital is not None:
            traded = np.abs(x_exec) > TOL  # float dust is not an order
            part = np.where(traded, np.abs(x_exec) * nav_usd / a_safe, 0.0)
            if traded.any():
                part_max[s], part_mean[s] = part[traded].max(), part[traded].mean()
            held_imp = float((np.abs(x_exec) * cfg.impact_coef * S[s] * np.sqrt(part)).sum())

        h = g + xe
        pending = pending & (np.abs(goal - h) > TOL)
        held_fee = fee_rate * float(np.abs(x_exec).sum())
        H[s], X[s], turn[s] = h.sum(axis=0), x_exec, np.abs(x_exec).sum()
        unfilled[s] = np.abs(((goal - h) * pending).sum(axis=0)).sum()

    long, short = np.clip(H, 0, None).sum(axis=1), np.clip(-H, 0, None).sum(axis=1)
    exposure = pd.DataFrame(
        {
            "long": long,
            "short": short,
            "gross": long + short,
            "net": long - short,
            "cash": 1.0 - (long - short),
            "n_long": (H > TOL).sum(axis=1),
            "n_short": (H < -TOL).sum(axis=1),
        },
        index=idx,
    )
    active = np.abs(H).max(axis=1) > TOL
    live = pd.Series(
        idx > idx[active.argmax()] if active.any() else np.zeros(T, bool),
        index=idx,
        name="live",
    )

    return BacktestResult(
        gross=pd.Series(gross, idx, name="gross"),
        net=pd.Series(net, idx, name="net"),
        costs=pd.DataFrame(
            {"fee": fee_c, "impact": imp_c, "borrow": bor_c, "financing": fin_c},
            index=idx,
        ),
        nav=pd.Series(nav_path, idx, name="nav"),
        holdings=pd.DataFrame(H, idx, cols),
        trades=pd.DataFrame(X, idx, cols),
        exposure=exposure,
        turnover=pd.Series(turn, idx, name="turnover"),
        participation=pd.DataFrame({"max": part_max, "mean": part_mean}, index=idx),
        unfilled=pd.Series(unfilled, idx, name="unfilled"),
        sleeve_gross=pd.DataFrame(sleeve_gross, idx, names),
        live=live,
        config=cfg,
        diagnostics={
            "n_rebalances": int(event.sum()),
            "blocked_no_adv": blocked,
            "first_position": idx[active.argmax()] if active.any() else None,
            "levered_days": int((exposure["cash"] < -LEVERAGE_TOL).sum()),
        },
    )


# ═══════════════════════════════════════════════════════════════
# The tear sheet
# ═══════════════════════════════════════════════════════════════


def _in_split(
    index: pd.DatetimeIndex,
    start: str | pd.Timestamp | None,
    end: str | pd.Timestamp | None,
) -> np.ndarray:
    """Boolean mask of the dates in ``[start, end]`` (None = open-ended)."""
    mask = np.ones(len(index), dtype=bool)
    if start is not None:
        mask &= np.asarray(index >= pd.Timestamp(start))
    if end is not None:
        mask &= np.asarray(index <= pd.Timestamp(end))

    return mask


def tear_sheet(
    result: BacktestResult,
    ret: pd.DataFrame,
    splits: dict[str, tuple] | None = None,
    market: pd.Series | None = None,
    *,
    n_boot: int = 0,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> pd.DataFrame:
    """One row per split: the net numbers, their uncertainty and where the cost went.

    Every number is on NET returns (after fee, impact, borrow and financing) over the live days of
    the split. Trades are aligned to the day their execution cost settles (shifted one row), so
    ``fee_bps_yr == turnover_ann * fee_bps`` and entry trades are included. Beta and alpha are
    against ``market`` (default: the equal-weight market of ``ret``) with the Newey-West t-stat of
    ``signal_eval``. The cost columns are bps of NAV per year.

    Args:
        result (BacktestResult): Output of ``run_backtest``.
        ret (pd.DataFrame): Log-return panel (for the market benchmark).
        splits (dict[str, tuple] | None, optional): name -> (start, end). Defaults to train/val.
        market (pd.Series | None, optional): Benchmark simple returns. Defaults to None.
        n_boot (int, optional): Moving-block bootstrap draws for the Sharpe interval, 0 to skip.
            Defaults to 0.
        periods_per_year (int, optional): Annualisation factor. Defaults to 252.

    Returns:
        pd.DataFrame: Index = split; columns ``n_days``, ``ret_ann``, ``cagr``, ``vol_ann``,
            ``sharpe`` with ``sharpe_lo`` / ``sharpe_hi``, ``max_dd``, ``calmar``,
            ``turnover_ann``, ``avg_gross``, ``avg_net``, ``beta``, ``alpha_ann``, ``alpha_t_nw``,
            ``gross_ret_ann``, ``cost_bps_yr`` and its parts ``fee_bps_yr``, ``impact_bps_yr``,
            ``borrow_bps_yr``, ``financing_bps_yr``, ``part_p95`` / ``part_max`` and
            ``unfilled_max``.
    """
    splits = splits or se.default_splits()
    market = se.market_returns(ret) if market is None else market
    idx = result.net.index
    traded_turn = result.turnover.shift(1).fillna(0.0)
    traded_part_max = result.participation["max"].shift(1)
    traded_unfilled = result.unfilled.shift(1).fillna(0.0)

    rows = {}
    for name, (start, end) in splits.items():
        m = result.live.to_numpy() & _in_split(idx, start, end)
        net, gross = result.net[m], result.gross[m]
        n = len(net)
        if n < 3:
            rows[name] = {"n_days": n}
            continue

        ci = se.sharpe_ci(net, periods_per_year=periods_per_year, n_boot=n_boot)
        wealth = np.concatenate(([1.0], np.cumprod(1.0 + net.to_numpy())))
        mdd = float(max_drawdown(wealth))
        cagr = float(np.prod(1.0 + net.to_numpy()) ** (periods_per_year / n) - 1.0)
        costs = result.costs[m] * periods_per_year * 1e4
        part = traded_part_max[m].dropna()
        row = {
            "n_days": n,
            "ret_ann": net.mean() * periods_per_year,
            "cagr": cagr,
            "vol_ann": net.std() * np.sqrt(periods_per_year),
            "sharpe": ci["sharpe"],
            "sharpe_lo": ci["lo"],
            "sharpe_hi": ci["hi"],
            **(
                {"sharpe_boot_lo": ci["boot_lo"], "sharpe_boot_hi": ci["boot_hi"]} if n_boot else {}
            ),
            "max_dd": mdd,
            "calmar": cagr / abs(mdd) if mdd < 0 else np.nan,
            "turnover_ann": traded_turn[m].mean() * periods_per_year,
            "avg_gross": result.exposure["gross"][m].mean(),
            "avg_net": result.exposure["net"][m].mean(),
            **se.capm_alpha(net, market, periods_per_year=periods_per_year),
            "gross_ret_ann": gross.mean() * periods_per_year,
            "cost_bps_yr": costs.sum(axis=1).mean(),
            "fee_bps_yr": costs["fee"].mean(),
            "impact_bps_yr": costs["impact"].mean(),
            "borrow_bps_yr": costs["borrow"].mean(),
            "financing_bps_yr": costs["financing"].mean(),
            "part_p95": part.quantile(0.95) if len(part) else np.nan,
            "part_max": part.max() if len(part) else np.nan,
            "unfilled_max": traded_unfilled[m].max(),
        }
        rows[name] = row

    out = pd.DataFrame.from_dict(rows, orient="index")
    out["n_days"] = out["n_days"].astype(int)

    return out


def research_check(
    weights: pd.DataFrame,
    ret: pd.DataFrame,
    splits: dict[str, tuple] | None = None,
    cost_bps: float = 5.0,
) -> pd.DataFrame:
    """Reconciles the engine with ``signal_eval`` on the same weights: the engine must match it.

    Runs ``BacktestConfig.research`` and compares its daily net return with
    ``net_returns(portfolio_returns, turnover)`` over the live days of each split. When
    ``weights`` starts flat on row 0 of ``ret``, ``sharpe_net_engine`` equals
    ``sharpe_net_signal_eval`` and ``max_abs_diff`` sits at machine precision. If row 0 already
    carries a position, ``signal_eval.turnover`` omits that day-0 entry trade;
    ``sharpe_net_engine_adj`` adds that one fee back and matches ``sharpe_net_signal_eval``.

    Args:
        weights (pd.DataFrame): Targets decided at the close of each row.
        ret (pd.DataFrame): Log-return panel.
        splits (dict[str, tuple] | None, optional): name -> (start, end). Defaults to train/val.
        cost_bps (float, optional): Flat fee. Defaults to 5.0.

    Returns:
        pd.DataFrame: One row per split with ``sharpe_net_signal_eval``, ``sharpe_net_engine``,
            ``sharpe_net_engine_adj`` and ``max_abs_diff`` (largest daily net return gap).
    """
    splits = splits or se.default_splits()
    res = run_backtest(weights, ret, BacktestConfig.research(cost_bps))
    w_aligned = prepare_targets(weights, ret)
    gross = se.portfolio_returns(w_aligned, ret)
    ref = se.net_returns(gross, se.turnover(w_aligned).reindex(gross.index).fillna(0.0), cost_bps)
    ev = se.evaluate_weights(w_aligned, ret, splits, cost_bps)
    row0_entry = res.diagnostics["first_position"] == ret.index[0]
    rows = {}
    for name, (start, end) in splits.items():
        m = res.live.to_numpy() & _in_split(ref.index, start, end)
        sharpe_engine = sharpe_adj = np.nan
        if m.sum() >= 3:
            net = res.net[m]
            entry = net.copy()
            if row0_entry and len(ret.index) > 1 and net.index[0] == ret.index[1]:
                # Row-0 non-zero positions are entered for free in signal_eval.turnover().diff().
                entry.iloc[0] += res.costs["fee"][m].iloc[0]
            sharpe_engine, sharpe_adj = se.sharpe_ci(net)["sharpe"], se.sharpe_ci(entry)["sharpe"]
        rows[name] = {
            "sharpe_net_signal_eval": ev.loc[name, "sharpe_net"],
            "sharpe_net_engine": sharpe_engine,
            "sharpe_net_engine_adj": sharpe_adj,
            "max_abs_diff": float((res.net[m] - ref[m]).abs().max()) if m.any() else np.nan,
        }

    return pd.DataFrame.from_dict(rows, orient="index")


# ═══════════════════════════════════════════════════════════════
# Sensitivity
# ═══════════════════════════════════════════════════════════════

_WATERFALL_COLUMNS = ["sharpe", "ret_ann", "cost_bps_yr", "turnover_ann", "max_dd"]


def cost_waterfall(
    weights: pd.DataFrame | dict[str, pd.DataFrame],
    ret: pd.DataFrame,
    config: BacktestConfig,
    *,
    adv: pd.DataFrame | None = None,
    splits: dict[str, tuple] | None = None,
    market: pd.Series | None = None,
) -> pd.DataFrame:
    """Where the Sharpe goes: the ``signal_eval`` world, then one friction at a time to ``config``.

    Steps, each ADDED to the previous one: ``research`` (delay 0, constant weights, flat fee),
    ``+ drift``, ``+ delay``, ``+ borrow``, ``+ financing``, ``+ impact and capacity``. The last
    row is exactly ``config``. A step that only changes the cost of trading shows up in
    ``cost_bps_yr``; one that changes the positions (drift, delay) shows up in ``turnover_ann`` and
    the return.

    Args:
        weights (pd.DataFrame | dict[str, pd.DataFrame]): Targets decided at the close of each row
            (one panel, or one per sleeve).
        ret (pd.DataFrame): Log-return panel.
        config (BacktestConfig): The full set of assumptions to walk towards.
        adv (pd.DataFrame | None, optional): Needed when ``config.capital`` is set. Defaults to
            None.
        splits (dict[str, tuple] | None, optional): name -> (start, end). Defaults to train/val.
        market (pd.Series | None, optional): Benchmark for the tear sheet. Defaults to None.

    Returns:
        pd.DataFrame: Index (step, split); the tear-sheet columns ``sharpe``, ``ret_ann``,
            ``cost_bps_yr``, ``turnover_ann``, ``max_dd`` and the change of ``sharpe`` and
            ``ret_ann`` against the previous step (``d_sharpe``, ``d_ret_ann``).

    Raises:
        ValueError: If ``config.capital`` is set and ``adv`` is missing.
    """
    c = config
    if c.capital is not None and adv is None:
        raise ValueError("config.capital is set: pass `adv` (dollar_adv or load_liquidity)")
    steps = [
        (
            "research",
            dict(
                delay=0,
                drift=False,
                rebalance_every=None,
                borrow_bps=0.0,
                cash_bps=0.0,
                financing_spread_bps=0.0,
                capital=None,
                impact_coef=0.0,
                max_participation=None,
            ),
        ),
        ("+ drift", dict(drift=c.drift, rebalance_every=c.rebalance_every)),
        ("+ delay", dict(delay=c.delay)),
        ("+ borrow", dict(borrow_bps=c.borrow_bps)),
        ("+ financing", dict(cash_bps=c.cash_bps, financing_spread_bps=c.financing_spread_bps)),
        (
            "+ impact and capacity",
            dict(
                capital=c.capital,
                impact_coef=c.impact_coef,
                max_participation=c.max_participation,
            ),
        ),
    ]
    cur, frames = c, []
    for i, (label, change) in enumerate(steps):
        cur = dataclasses.replace(c if i == 0 else cur, **change)
        sheet = tear_sheet(run_backtest(weights, ret, cur, adv=adv), ret, splits, market)
        frames.append(
            pd.concat({label: sheet.reindex(columns=_WATERFALL_COLUMNS)}, names=["step", "split"])
        )
    out = pd.concat(frames)
    out["d_sharpe"] = out.groupby(level="split")["sharpe"].diff()
    out["d_ret_ann"] = out.groupby(level="split")["ret_ann"].diff()

    return out


def sweep(
    weights: pd.DataFrame | dict[str, pd.DataFrame],
    ret: pd.DataFrame,
    base: BacktestConfig,
    field: str,
    values: Sequence[Any],
    *,
    adv: pd.DataFrame | None = None,
    splits: dict[str, tuple] | None = None,
    market: pd.Series | None = None,
) -> pd.DataFrame:
    """Re-runs the engine for each value of one configuration field (fee, delay, borrow, ...).

    Args:
        weights (pd.DataFrame | dict[str, pd.DataFrame]): Targets decided at the close of each row
            (one panel, or one per sleeve).
        ret (pd.DataFrame): Log-return panel.
        base (BacktestConfig): Everything else stays as here.
        field (str): Name of a ``BacktestConfig`` field.
        values (Sequence[Any]): The values to try.
        adv (pd.DataFrame | None, optional): Needed when the configuration has a ``capital``.
            Defaults to None.
        splits (dict[str, tuple] | None, optional): name -> (start, end). Defaults to train/val.
        market (pd.Series | None, optional): Benchmark for the tear sheet. Defaults to None.

    Returns:
        pd.DataFrame: The tear sheet, indexed by (value, split).

    Raises:
        ValueError: If ``field`` is not a ``BacktestConfig`` field.
    """
    if field not in {f.name for f in dataclasses.fields(BacktestConfig)}:
        raise ValueError(f"{field!r} is not a BacktestConfig field")
    frames = {}
    for v in values:
        res = run_backtest(weights, ret, dataclasses.replace(base, **{field: v}), adv=adv)
        frames[v] = tear_sheet(res, ret, splits, market)

    return pd.concat(frames, names=[field, "split"])


def thin_rebalances(weights: pd.DataFrame, k: int, offset: int = 0) -> pd.DataFrame:
    """Keeps every ``k``-th rebalance of a target panel and holds it until the next kept one.

    A rebalance is a row that differs from the row before it by more than ``TOL``. ``k = 1`` returns
    the zero-filled panel unchanged. This slows a book down by dropping rebalances; to speed it up
    the weights have to be solved again (``portfolio.rolling_weights(..., rebalance=...)``). It
    makes little sense for event-driven books (pairs), where dropping an exit keeps a position open.

    Args:
        weights (pd.DataFrame): Target weights.
        k (int): Keep one rebalance out of ``k``.
        offset (int, optional): Which one of each ``k`` to keep (0 .. k-1). Defaults to 0.

    Returns:
        pd.DataFrame: The thinned panel.

    Raises:
        TypeError: If ``weights`` is not a ``pd.DataFrame``.
        ValueError: If ``k`` or ``offset`` are invalid or out of range.
    """
    if not isinstance(weights, pd.DataFrame):
        raise TypeError("thin_rebalances takes one panel: thin each sleeve on its own")
    k_int = _require_int(k, "k", min_val=1)
    off_int = _require_int(offset, "offset", min_val=0)
    if off_int >= k_int:
        raise ValueError("need k >= 1 and 0 <= offset < k")
    w = weights.fillna(0.0)
    changed = (w - w.shift(1).fillna(0.0)).abs().gt(TOL).any(axis=1)
    number = changed.cumsum() - 1  # 0 for the first rebalance
    keep = changed & (number % k_int == off_int)

    return w.where(keep, axis=0).ffill().fillna(0.0)


def rebalance_sweep(
    weights: pd.DataFrame,
    ret: pd.DataFrame,
    base: BacktestConfig,
    ks: Sequence[int] = (1, 2, 3),
    *,
    adv: pd.DataFrame | None = None,
    splits: dict[str, tuple] | None = None,
    market: pd.Series | None = None,
) -> pd.DataFrame:
    """Tear sheet for the panel thinned to every ``k``-th rebalance, one block per ``k``.

    Args:
        weights (pd.DataFrame): Targets decided at the close of each row.
        ret (pd.DataFrame): Log-return panel.
        base (BacktestConfig): The assumptions.
        ks (Sequence[int], optional): Thinning factors to try. Defaults to (1, 2, 3).
        adv (pd.DataFrame | None, optional): Needed when ``base`` has a ``capital``. Defaults to
            None.
        splits (dict[str, tuple] | None, optional): name -> (start, end). Defaults to train/val.
        market (pd.Series | None, optional): Benchmark for the tear sheet. Defaults to None.

    Returns:
        pd.DataFrame: The tear sheet, indexed by (k, split).
    """
    frames = {
        k: tear_sheet(
            run_backtest(thin_rebalances(weights, k), ret, base, adv=adv), ret, splits, market
        )
        for k in ks
    }

    return pd.concat(frames, names=["k", "split"])


def capacity_table(
    weights: pd.DataFrame | dict[str, pd.DataFrame],
    ret: pd.DataFrame,
    adv: pd.DataFrame,
    base: BacktestConfig,
    capitals: Sequence[float] = (1e7, 1e8, 1e9, 1e10),
    *,
    splits: dict[str, tuple] | None = None,
    market: pd.Series | None = None,
) -> pd.DataFrame:
    """How the strategy degrades as the account grows: the same run at several NAVs.

    ``base`` should carry ``impact_coef`` and/or ``max_participation``; without them capital changes
    nothing. Read ``impact_bps_yr`` (cost), ``part_p95`` (how much of the day's volume the orders
    take) and ``unfilled_max`` (orders that could not complete) next to the Sharpe. With a
    participation cap the cost stops growing, and even falls, once the account is so large that the
    book can hardly trade: the money is then sitting in cash, not trading cheaply. ``avg_gross``
    shows how much of the book is really held, and a Sharpe measured on a barely invested book says
    nothing.

    Args:
        weights (pd.DataFrame | dict[str, pd.DataFrame]): Targets decided at the close of each row
            (one panel, or one per sleeve).
        ret (pd.DataFrame): Log-return panel.
        adv (pd.DataFrame): Trailing average dollar volume (``dollar_adv``).
        base (BacktestConfig): The assumptions; its ``capital`` is replaced.
        capitals (Sequence[float], optional): NAVs in dollars. Defaults to (1e7, 1e8, 1e9, 1e10).
        splits (dict[str, tuple] | None, optional): name -> (start, end). Defaults to train/val.
        market (pd.Series | None, optional): Benchmark for the tear sheet. Defaults to None.

    Returns:
        pd.DataFrame: Index (capital, split); columns ``sharpe``, ``ret_ann``, ``cost_bps_yr``,
            ``impact_bps_yr``, ``part_p95``, ``part_max``, ``unfilled_max``, ``avg_gross`` and
            ``turnover_ann``.
    """
    keep = [
        "sharpe",
        "ret_ann",
        "cost_bps_yr",
        "impact_bps_yr",
        "part_p95",
        "part_max",
        "unfilled_max",
        "avg_gross",
        "turnover_ann",
    ]
    sheet = sweep(weights, ret, base, "capital", capitals, adv=adv, splits=splits, market=market)

    return sheet.reindex(columns=keep)


# ═══════════════════════════════════════════════════════════════
# Regimes and stress
# ═══════════════════════════════════════════════════════════════

# Fixed, public market episodes (equal-weight large caps fell in all of them), written down before
# any strategy was run on them. Windows that fall outside the data you pass in (e.g. after VAL_END
# while the test is closed) are dropped by ``stress_table``.
STRESS_WINDOWS = {
    "2018 Q4 sell-off": ("2018-09-21", "2018-12-24"),
    "covid crash": ("2020-02-19", "2020-03-23"),
    "2022 bear market": ("2022-01-03", "2022-10-12"),
    "SVB stress": ("2023-03-08", "2023-03-17"),
}


def _period_stats(r: pd.Series, periods_per_year: int) -> dict:
    """Compounded return, volatility, Sharpe and max drawdown of a block of daily returns."""
    n = len(r)
    vol = r.std() * np.sqrt(periods_per_year) if n > 1 else np.nan
    wealth = np.concatenate(([1.0], np.cumprod(1.0 + r.to_numpy()))) if n else np.empty(0)
    return {
        "n_days": n,
        "ret": float(np.prod(1.0 + r.to_numpy()) - 1.0) if n else np.nan,
        "vol_ann": vol,
        "sharpe": r.mean() * periods_per_year / vol if n > 1 and vol > 0 else np.nan,
        "max_dd": float(max_drawdown(wealth)) if n else np.nan,
    }


def yearly_table(
    net: pd.Series,
    market: pd.Series | None = None,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> pd.DataFrame:
    """Net performance by calendar year (a partial year shows its ``n_days``).

    Args:
        net (pd.Series): Daily net returns of the days to show (pass the live, split-restricted
            series).
        market (pd.Series | None, optional): Benchmark simple returns, adds ``mkt_ret``. Defaults
            to None.
        periods_per_year (int, optional): Annualisation factor. Defaults to 252.

    Returns:
        pd.DataFrame: Index = year; ``n_days``, ``ret``, ``vol_ann``, ``sharpe``, ``max_dd``
            (and ``mkt_ret``).
    """
    rows = {}
    for year, r in net.groupby(net.index.year):
        rows[year] = _period_stats(r, periods_per_year)
        if market is not None:
            mkt = market.reindex(r.index).fillna(0.0).to_numpy()
            rows[year]["mkt_ret"] = float(np.prod(1.0 + mkt) - 1.0)
    if not rows:
        cols = ["n_days", "ret", "vol_ann", "sharpe", "max_dd"]
        if market is not None:
            cols.append("mkt_ret")
        out = pd.DataFrame(columns=cols).astype({"n_days": int})
        out.index.name = "year"
        return out
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = "year"
    out["n_days"] = out["n_days"].astype(int)

    return out


def stress_table(
    net: pd.Series,
    ret: pd.DataFrame,
    windows: dict[str, tuple] | None = None,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> pd.DataFrame:
    """The strategy against the market inside fixed stress windows.

    Windows with no days in ``net`` are dropped, which is how the test split stays out while it is
    closed. A window that is only partly covered is cut to the covered days (``n_days`` says how
    many).

    Args:
        net (pd.Series): Daily net returns of the days to show.
        ret (pd.DataFrame): Log-return panel (the market is its equal-weight simple return).
        windows (dict[str, tuple] | None, optional): name -> (start, end). Defaults to
            ``STRESS_WINDOWS``.
        periods_per_year (int, optional): Annualisation factor. Defaults to 252.

    Returns:
        pd.DataFrame: Index = window; ``start``, ``end``, ``n_days``, ``ret`` (strategy),
            ``mkt_ret``, ``max_dd``, ``worst_day`` (strategy) and ``worst_day_mkt``.
    """
    market = se.market_returns(ret)
    rows = {}
    for name, (a, b) in (windows or STRESS_WINDOWS).items():
        r = net.loc[a:b]
        if r.empty:
            continue
        m = market.reindex(r.index).fillna(0.0)
        stats = _period_stats(r, periods_per_year)
        rows[name] = {
            "start": r.index[0].date(),
            "end": r.index[-1].date(),
            "n_days": stats["n_days"],
            "ret": stats["ret"],
            "mkt_ret": float(np.prod(1.0 + m.to_numpy()) - 1.0),
            "max_dd": stats["max_dd"],
            "worst_day": r.min(),
            "worst_day_mkt": m.min(),
        }

    return pd.DataFrame.from_dict(rows, orient="index")


def market_state_table(
    net: pd.Series,
    ret: pd.DataFrame,
    *,
    fit_end: str | pd.Timestamp = TRAIN_END,
    vol_window: int = 63,
    trend_window: int = 126,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> pd.DataFrame:
    """The strategy by the state the market was in the day before.

    Each day is labelled with information known at the previous close: ``high vol`` when the
    trailing ``vol_window``-day volatility of the equal-weight market is above its median over the
    days up to ``fit_end`` (the training period, so the threshold never sees what it is judged on),
    ``uptrend`` when the trailing ``trend_window``-day market return is positive. The two
    labellings are independent: a day appears once in the volatility rows and once in the trend
    rows.

    Args:
        net (pd.Series): Daily net returns of the days to show.
        ret (pd.DataFrame): Log-return panel, with enough history before ``net`` for the windows.
        fit_end (str | pd.Timestamp, optional): Last day used to set the volatility threshold.
            Defaults to ``TRAIN_END``.
        vol_window (int, optional): Window of the market volatility. Defaults to 63.
        trend_window (int, optional): Window of the market trend. Defaults to 126.
        periods_per_year (int, optional): Annualisation factor. Defaults to 252.

    Returns:
        pd.DataFrame: Index = ``low vol``, ``high vol``, ``uptrend``, ``downtrend``; ``n_days``,
            ``share`` of the days, ``ret_ann`` (strategy) and ``mkt_ret_ann``, ``vol_ann``,
            ``sharpe``, ``hit_rate``.

    Raises:
        ValueError: If no observations exist before ``fit_end`` to set the volatility threshold.
    """
    market = se.market_returns(ret)
    vol = market.rolling(vol_window).std() * np.sqrt(periods_per_year)
    trend = (1.0 + market).rolling(trend_window).apply(np.prod, raw=True) - 1.0
    fit = vol.loc[:fit_end].dropna()
    if fit.empty:
        raise ValueError("no history before fit_end to set the volatility threshold")
    cut = fit.median()
    lag_vol, lag_trend = vol.shift(1).reindex(net.index), trend.shift(1).reindex(net.index)
    states = {
        "low vol": lag_vol <= cut,
        "high vol": lag_vol > cut,
        "uptrend": lag_trend > 0,
        "downtrend": lag_trend <= 0,
    }
    known = lag_vol.notna() & lag_trend.notna()
    rows = {}
    for name, mask in states.items():
        mask = mask & known
        r = net[mask]
        n = len(r)
        vol_r = r.std() * np.sqrt(periods_per_year) if n > 1 else np.nan
        rows[name] = {
            "n_days": n,
            "share": n / max(int(known.sum()), 1),
            "ret_ann": r.mean() * periods_per_year if n else np.nan,
            "mkt_ret_ann": market.reindex(r.index).mean() * periods_per_year if n else np.nan,
            "vol_ann": vol_r,
            "sharpe": r.mean() * periods_per_year / vol_r if n > 1 and vol_r > 0 else np.nan,
            "hit_rate": float((r > 0).mean()) if n else np.nan,
        }
    out = pd.DataFrame.from_dict(rows, orient="index")
    out["n_days"] = out["n_days"].astype(int)

    return out


# ═══════════════════════════════════════════════════════════════
# Putting sleeves in one account
# ═══════════════════════════════════════════════════════════════


def scale_sleeves(
    sleeves: dict[str, pd.DataFrame],
    fractions: dict[str, float] | pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Gives each sleeve its share of the account: ``fraction_k * weights_k``, sleeve by sleeve.

    How much capital each sleeve gets is a decision of the project, not of this function. It takes
    the answer either as constant fractions of NAV, or as a panel of fractions decided at the close
    of each row (any rule: risk budgets, trailing volatility, ...). The result goes straight into
    ``run_backtest``, which keeps the sleeves apart: each is re-trued only on its own rebalances.

    Args:
        sleeves (dict[str, pd.DataFrame]): name -> target weights of that sleeve (fractions of its
            own capital, decided at the close of each row).
        fractions (dict[str, float] | pd.DataFrame): name -> constant share of NAV, or a
            (dates x names) panel of such shares; dates missing from the panel carry forward.

    Returns:
        dict[str, pd.DataFrame]: The scaled panels, all on the union of the dates and tickers.

    Raises:
        ValueError: If ``sleeves`` is empty, a sleeve has no fraction, fractions contain
            non-finite/boolean values, or the fraction panel has gaps before its first row.
    """
    if not sleeves:
        raise ValueError("sleeves is empty")
    frac_cols = fractions.columns if isinstance(fractions, pd.DataFrame) else fractions
    missing = [k for k in sleeves if k not in frac_cols]
    if missing:
        raise ValueError(f"no fraction for sleeves: {missing}")
    index = pd.DatetimeIndex(sorted(set().union(*(w.index for w in sleeves.values()))))
    columns = sorted(set().union(*(w.columns for w in sleeves.values())))
    frac_df = fractions.sort_index() if isinstance(fractions, pd.DataFrame) else None
    scaled = {}
    for name, w in sleeves.items():
        w = w.reindex(index=index, columns=columns).fillna(0.0)
        if frac_df is not None:
            col = frac_df[name]
            if pd.api.types.is_bool_dtype(col):
                raise ValueError(f"fractions[{name!r}] must contain numbers, not booleans")
            f = col.reindex(index.union(frac_df.index)).ffill().reindex(index)
            if f.isna().any():
                raise ValueError(
                    f"fractions of {name!r} are missing from {f.index[f.isna()][0].date()}"
                )
            if not np.isfinite(f.to_numpy(dtype=float)).all():
                raise ValueError(f"fractions[{name!r}] must be finite")
            scaled[name] = w.mul(f, axis=0)
        else:
            frac = _require_finite(fractions[name], f"fractions[{name!r}]")
            scaled[name] = w * frac

    return scaled


def combine_sleeves(
    sleeves: dict[str, pd.DataFrame],
    fractions: dict[str, float] | pd.DataFrame,
) -> pd.DataFrame:
    """Adds the scaled sleeves into ONE target panel (``sum_k fraction_k * weights_k``).

    The engine then treats the sum as a single book: any change of any sleeve counts as a rebalance
    of the whole account, so the other sleeves are traded back to target on that day too. That is
    the right thing for sleeves that rebalance on the same days, or with ``drift = False``. To keep
    sleeves with different rhythms (a monthly optimized book and an event-driven pairs sleeve)
    apart, pass ``scale_sleeves(...)`` to ``run_backtest`` instead.

    Args:
        sleeves (dict[str, pd.DataFrame]): name -> target weights of that sleeve.
        fractions (dict[str, float] | pd.DataFrame): name -> constant share of NAV, or a
            (dates x names) panel of such shares; dates missing from the panel carry forward.

    Returns:
        pd.DataFrame: The summed panel on the union of the dates and tickers.

    Raises:
        ValueError: If ``sleeves`` is empty, a sleeve has no fraction, fractions contain
            non-finite/boolean values, or the fraction panel has gaps before its first row.
    """
    if not sleeves:
        raise ValueError("sleeves is empty")
    scaled = scale_sleeves(sleeves, fractions)
    total = next(iter(scaled.values())).copy()
    for w in list(scaled.values())[1:]:
        total = total + w

    return total
