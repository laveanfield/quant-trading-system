"""
ML alpha model: feature engineering, model training, walk-forward validation.

Architecture
────────────
                  prices / returns / volume
                          │
              ┌───────────▼──────────┐
              │  FeatureBuilder      │  ← pure time-series features, no leakage
              └───────────┬──────────┘
                          │  feature panel (dates × tickers × features)
              ┌───────────▼──────────┐
              │  LabelBuilder        │  ← forward returns → classification labels
              └───────────┬──────────┘
                          │
              ┌───────────▼──────────┐
              │  WalkForwardCV       │  ← train / val windows, purge = label horizon
              └───────────┬──────────┘
                          │  per-fold (X_train, y_train, X_val, y_val)
              ┌───────────▼──────────┐
              │  ModelTrainer        │  ← fit + predict + score per fold
              └───────────┬──────────┘
                          │
              ┌───────────▼──────────┐
              │  result aggregation  │  ← IC, accuracy, feature importance
              └───────────┬──────────┘
                          │
              ┌───────────▼──────────┐
              │  walk_forward_predict│  ← out-of-sample SCORE PANEL (every ticker, every
              └───────────┬──────────┘    validation date) → ``signal_eval``, the same
                          │               yardstick the factors and the pairs go through
                   scores_to_panel

Two ways to run a walk-forward, for two different questions:

- ``walk_forward_validate``: per-fold classification metrics for a catalogue of
  models. Rows without a label are dropped, so it says how well the model sorts
  the extreme quintiles, not how a portfolio would have done.
- ``walk_forward_predict``: the same folds, but it also scores EVERY row of every
  validation date, including the unlabelled middle 60% of a cross-sectional
  label. Only that panel can be traded. (Scoring only the labelled rows would
  select the top and bottom quintile of REALISED returns: look-ahead.)

Typical run: tune inside train, validate on val, test untouched
───────────────────────────────────────────────────────────────
::

    X, y  = build_ml_dataset(prices, returns, volume, keep_unlabelled=True)
    fwd   = forward_returns(returns, DEFAULT_LABEL_HORIZON)
    tune  = WalkForwardCV(min_train_size=756, step=126, end=TRAIN_END)
    val   = WalkForwardCV(min_train_size=756, step=126, start="2022-01-01", end=VAL_END)

    grid  = grid_search_wf(lambda **p: LogisticRegression(max_iter=500, **p),
                           {"C": [0.01, 0.1, 1.0]}, X, y, tune, forward=fwd)
    model = LogisticRegression(max_iter=500, C=float(grid.loc[0, "C"]))
    res   = walk_forward_predict(X, y, model, val, forward=fwd, importance=True)

    panel = scores_to_panel(res["scores"], returns)
    signal_eval.compare_signals(
        {"ML": panel, "RANDOM": signal_eval.random_scores(panel)}, returns,
        horizon=21, rebalance=21, splits={"val": (panel.first_valid_index(), VAL_END)})

``step=126`` = ``val_size`` makes the validation blocks disjoint: every date is scored by
one model and the fold metrics are independent. With ``step < val_size`` (the default 63)
the blocks overlap, a date takes the score of the most recently refitted model, and the
spread of the fold metrics understates their uncertainty.

Report ``grid.attrs["n_configs"]`` next to the result: every extra configuration tried
is selection bias the validation numbers do not show.

Leakage discipline (same rules as factors.py)
─────────────────────────────────────────────
- Every rolling/expanding computation uses only past data (`.shift(1)` before
  feeding into a scaler, or `min_periods` guards).
- Features are z-scored against the PRECEDING `scale_window` observations only
  (statistics shifted by one row, so a value never inflates its own
  denominator) — no full-sample normalisation. The default scale is
  median/MAD (EDA section 8, Insights #1–#3); see ``FeatureBuilder``.
- Walk-forward folds drop ``purge`` dates, equal to the label horizon, between
  the last training date and the first validation date. What leaks is a TRAINING
  label whose forward window reaches into the validation period; a validation
  FEATURE built from the 252 days before t uses only what a live model would
  have, so overlapping feature windows are not a leak and the old embargo of one
  year of data (the longest feature window) bought nothing. ``embargo`` adds
  extra dates on top as a robustness knob: measured by teammate A on this
  universe, the validation AUC with an extra embargo of 0 / 21 / 63 days was
  0.529 / 0.527 / 0.530. ``walk_forward_*`` refuse a purge shorter than the
  horizon recorded in ``labels.attrs["horizon"]``.
- Hyperparameter search (``grid_search_wf``) refuses folds that reach the test
  period unless told otherwise; the test set is opened once, after every choice.

Feature naming convention
─────────────────────────
Every feature column is named ``{ticker}__{feature_name}`` in the stacked
(long) format, or just ``{feature_name}`` in the wide (tickers-as-rows) format.
The stacked format is what models receive; the wide format is used for plotting.
"""

from __future__ import annotations

import copy
import warnings
from itertools import product
from typing import Iterator, Sequence

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.base import BaseEstimator, clone
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, roc_auc_score,
    average_precision_score, balanced_accuracy_score, log_loss,
)
from sklearn.preprocessing import label_binarize

try:
    from xgboost import XGBClassifier
    _HAS_XGB = True
except ImportError:
    _HAS_XGB = False

from src.config.config import RANDOM_STATE, VAL_END
from src.factors.factors import (
    momentum, short_term_reversal, low_volatility,
    value_proxy, volume_trend, cross_sectional_zscore,
    forward_returns, low_beta, sector_neutralize, size_liquidity,
)

# Label horizon, in trading days, shared by ``LabelBuilder``, ``WalkForwardCV.purge``
# and ``build_ml_dataset``. 21 (one month), not 5. Teammate A measured the mean AUC of a
# cross-sectional label over the 5 tuning folds on this universe (logistic regression /
# XGBoost): 0.4988 / 0.4968 at 5 days (no signal; AUC above 0.5 in 3 / 2 folds), 0.5345 /
# 0.5321 at 21 days (above 0.5 in 4 / 5 folds). A also reports that the factor ICs peak
# near 21 days. That was measured with A's 19 features, not with ``FeatureBuilder``'s:
# re-check it on your own feature panel with ``horizon_scan``.
DEFAULT_LABEL_HORIZON = 21


# ═══════════════════════════════════════════════════════════════
# Causal scaling
# ═══════════════════════════════════════════════════════════════

# Makes the MAD comparable to a standard deviation for Gaussian data. Same
# constant as ``preprocessing.RobustRollingScaler.SCALE``.
_MAD_TO_STD = 1.4826


def _rolling_median_mad(
    x     : np.ndarray,
    window: int,
    chunk : int = 400,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Rolling median and median absolute deviation over the `window` rows ending
    at each row (the current row included).

    Same values as ``Series.rolling(window).median()`` and
    ``Series.rolling(window).apply(lambda w: np.median(np.abs(w - np.median(w))), raw=True)``
    (a window that contains a NaN gives NaN), but about four times faster: the
    windows are a strided view and both medians are taken in C, a block of rows
    at a time.

    Args:
        x (np.ndarray): 1-D float array.
        window (int): Window length in rows.
        chunk (int, optional): Rows per block; bounds the temporary memory.
            Defaults to 400.

    Returns:
        tuple[np.ndarray, np.ndarray]: (median, mad), same length as ``x``,
            NaN for the first ``window - 1`` rows.
    """
    n   = len(x)
    med = np.full(n, np.nan)
    mad = np.full(n, np.nan)
    if n < window:
        return med, mad

    windows = sliding_window_view(x, window)            # (n - window + 1, window), no copy
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # older numpy warns on NaN windows
        for start in range(0, windows.shape[0], chunk):
            block = windows[start:start + chunk]
            m     = np.median(block, axis=1)
            d     = np.median(np.abs(block - m[:, None]), axis=1)
            rows  = slice(window - 1 + start, window - 1 + start + len(m))
            med[rows], mad[rows] = m, d
    return med, mad


def _scale_causal(
    frame : pd.DataFrame,
    window: int,
    robust: bool,
    clip  : float | None,
) -> pd.DataFrame:
    """
    z-scores every column against the `window` rows that PRECEDE each row, then clips.

    The centre and the scale are computed over rows t-window … t-1 (statistics
    shifted by one row), so the value at t never inflates its own denominator
    (EDA section 8, Insight #1) and nothing after t is used. The first `window`
    rows of a column are NaN, as is any row whose window contains a NaN.

    Args:
        frame (pd.DataFrame): One time series per column, one row per
            observation (no gaps: drop NaN rows first so a window is `window`
            real observations).
        window (int): Lookback in rows.
        robust (bool): True → median and 1.4826 × MAD (breakdown point 50%: one
            crash day does not squash the following year). False → mean and
            standard deviation.
        clip (float | None): Clamp the output to [-clip, +clip]. None → no clip.

    Returns:
        pd.DataFrame: Scaled frame, same index and columns. A window whose scale
            is zero (a constant feature) gives NaN, not ±inf.
    """
    out: dict[str, pd.Series] = {}
    for col in frame.columns:
        x = frame[col]
        if robust:
            med, mad = _rolling_median_mad(x.to_numpy(dtype=float), window)
            centre   = pd.Series(med, index=frame.index).shift(1)
            scale    = pd.Series(_MAD_TO_STD * mad, index=frame.index).shift(1)
        else:
            roll          = x.rolling(window, min_periods=window)
            centre, scale = roll.mean().shift(1), roll.std().shift(1)

        z = (x - centre) / scale.where(scale > 0)
        out[col] = z.clip(-clip, clip) if clip is not None else z

    return pd.DataFrame(out, index=frame.index)


# ═══════════════════════════════════════════════════════════════
# Feature engineering
# ═══════════════════════════════════════════════════════════════

class FeatureBuilder:
    """
    Builds a panel of ML features from price, return, and volume data.

    All features are computed per-ticker using only past information:
    - Technical indicators (RSI, MACD, Bollinger, ATR)
    - Rolling statistical moments
    - Cross-sectional ranks (using only the cross-section at each date)
    - Factor scores imported from factors.py
    - Market-regime indicators (average pairwise correlation)

    The output is a MultiIndex DataFrame indexed by (date, ticker), with one
    column per feature. This "stacked" format feeds directly into sklearn.

    Scaling (EDA section 8)
    -----------------------
    Each feature is z-scored through time against its own preceding
    `scale_window` rows, then clipped at ±`clip`:

    - Statistics are shifted by one row, so a value never inflates its own
      denominator (Insight #1). On daily returns the self-inclusive z-score
      showed excess kurtosis 14.2 against 23.6 once shifted: it understates
      the tails.
    - Median / MAD instead of mean / std (``robust=True``, Insight #2). The
      breakdown point is 50%, so one crash day does not inflate the scale of
      the following year. Excess kurtosis of the scaled returns: 25.7.
    - Clip wide (±5), not ±3 (Insight #3). A ±3 clip gives excess kurtosis 1.6
      only by deleting the days that carry volatility-regime information. The
      magnitude is not lost silently: ``was_clipped`` is 1 on rows where at
      least one per-ticker feature hit the bound. It looks at every scaled
      feature, including the slow 252-day statistics (annual vol / skew /
      kurtosis stay at the bound for months after one extreme day), so it is
      not a rare-event flag. Check its share of rows on real data; a graded
      version is ``(panel[scaled_cols].abs() >= clip).sum(axis=1)``.

    Parameters
    ----------
    windows : dict
        Named rolling windows. Defaults provide a range from micro (5d) to
        macro (252d) so the model can learn signals at multiple horizons.
    scale_window : int
        Lookback of the scaler, in rows. Same as ROLLING_WINDOW in config.
    clip : float | None
        Clip scaled features to ±clip. None disables clipping and the
        ``was_clipped`` column.
    robust : bool
        True (default): median / 1.4826·MAD scaling. False: mean / std.
    extra_factors : bool
        False (default): the five factor scores below only. True adds ``f_lowbeta``
        (12-month rolling beta on the equal-weight market, negated) and, when a
        volume panel is given, ``f_size_liq`` (negated log 63-day dollar volume).
        Teammate A's XGBoost leaned on beta / dollar volume / low-beta in
        out-of-sample permutation importance (AUC drops 0.007-0.008). Three cautions
        about ``f_size_liq``: it needs volume on the same split basis as the prices
        (see ``factors.dollar_volume``); it is a near-constant per ticker, so a flexible
        model can use it as a ticker ID and learn who won in the training years (the
        universe is today's large caps, see the survivorship note in ``config``); and
        it is not scaled through time (see ``_UNSCALED_FACTORS``).
    sector_map : dict[str, str] | None
        Ticker -> sector (``config.SECTOR_MAP``). When given, the factors named in
        ``sector_neutral`` also enter as ``f_*_sn``: the score minus the same-day
        sector average, so the model sees "cheap relative to its own sector" and
        cannot read a sector bet off the factor. Every ticker must have a sector.
    sector_neutral : Sequence[str]
        Factor columns that get a sector-neutral twin. Default: the three that
        carried information in A's factor research (reversal, low-vol, low-beta;
        ``f_lowbeta`` only exists with ``extra_factors=True``).
    """

    DEFAULT_WINDOWS = {
        "micro" : 5,
        "short" : 21,
        "medium": 63,
        "long"  : 126,
        "annual": 252,
    }

    # Average pairwise correlation over fewer rows than this is dominated by one
    # or two market-wide days, not by a regime (see _regime_features).
    MIN_CORR_WINDOW = 21

    # Columns that are identical for every ticker on a date (regime) or are
    # already a flag / cross-sectional score: ranking them across tickers
    # would only create constant or redundant columns.
    _NO_RANK_PREFIXES = ("f_", "avg_corr_", "corr_regime", "was_clipped")

    # Factor columns that are NOT z-scored through time. The robust scaler divides by the
    # MAD of a ticker's own past scores, and a ticker whose rank barely moves has a MAD of
    # exactly 0: the scaler returns NaN, and the ticker drops out of every complete-case
    # design matrix. Dollar-volume ranks are that persistent for the mega-caps: on the
    # synthetic 69-name universe the scaler kept 12% of AMZN's values, 24% of AVGO's. The
    # cross-sectional z-score is already comparable across dates (mean 0, std 1 on each).
    _UNSCALED_FACTORS = ("f_size_liq",)

    def __init__(
        self,
        windows       : dict[str, int] | None = None,
        scale_window  : int          = 252,
        clip          : float | None = 5.0,
        robust        : bool         = True,
        extra_factors : bool         = False,
        sector_map    : dict[str, str] | None = None,
        sector_neutral: Sequence[str] = ("f_str", "f_lowvol", "f_lowbeta"),
    ):
        self.windows        = windows or self.DEFAULT_WINDOWS
        self.scale_window   = scale_window
        self.clip           = clip
        self.robust         = robust
        self.extra_factors  = extra_factors
        self.sector_map     = sector_map
        self.sector_neutral = tuple(sector_neutral)

    # ── public ───────────────────────────────────────────────

    def build(
        self,
        prices : pd.DataFrame,
        returns: pd.DataFrame,
        volume : pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """
        Builds the full feature panel.

        Args:
            prices (pd.DataFrame): Adjusted close prices, dates × tickers.
            returns (pd.DataFrame): Log returns, dates × tickers.
            volume (pd.DataFrame | None): Volume panel. If None, volume
                features are skipped. Defaults to None.

        Returns:
            pd.DataFrame: MultiIndex (date, ticker) × features. Rows where
                every feature is NaN are dropped. A row inside the warm-up of
                some features keeps NaN there (the annual features and the
                scaler need about two years), so drop NaN rows, or let
                ``ModelTrainer`` do it, before fitting.
        """
        tickers = [t for t in prices.columns
                   if t in returns.columns and prices[t].notna().any()]

        frames: list[pd.DataFrame] = []

        # --- technical indicators (per-ticker, then stack) ---
        frames.append(self._technical(prices, returns, tickers))

        # --- rolling moments ---
        frames.append(self._rolling_moments(returns, tickers))

        # --- factor scores (cross-sectional, already panel-level) ---
        frames.append(self._factor_scores(prices, returns, tickers, volume))

        # --- volume features (optional) ---
        if volume is not None:
            frames.append(self._volume_features(volume, returns, tickers))

        # --- merge the per-ticker feature frames on (date, ticker) ---
        panel = frames[0]
        for f in frames[1:]:
            panel = panel.join(f, how="outer")

        # --- clip flag: any per-ticker feature at the bound (before regime / rank columns exist) ---
        if self.clip is not None:
            has_data = panel.notna().any(axis=1)
            hit      = (panel.abs() >= self.clip).any(axis=1)
            panel["was_clipped"] = hit.astype(float).where(has_data)

        # --- market regime features: one value per date, broadcast to every ticker ---
        regime = self._regime_features(returns, tickers)
        if not regime.empty:
            panel = panel.join(regime, how="left")

        # --- cross-sectional rank features (after stacking) ---
        panel = self._add_cs_ranks(panel)

        return panel.dropna(how="all")

    def _scale(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Causal z-score + clip of every column (see ``_scale_causal``)."""
        return _scale_causal(frame, self.scale_window, self.robust, self.clip)

    @staticmethod
    def _with_ticker(frame: pd.DataFrame, ticker: str) -> pd.DataFrame:
        """Re-indexes a date-indexed frame as (date, ticker)."""
        out = frame.copy()
        out.index = pd.MultiIndex.from_arrays(
            [frame.index, [ticker] * len(frame)], names=["date", "ticker"]
        )
        return out

    # ── technical ────────────────────────────────────────────

    def _technical(
        self,
        prices : pd.DataFrame,
        returns: pd.DataFrame,
        tickers: list[str],
    ) -> pd.DataFrame:
        """RSI, MACD, Bollinger %B, ATR, and multi-horizon momentum."""
        blocks: list[pd.DataFrame] = []

        for ticker in tickers:
            p = prices[ticker].dropna()
            r = returns[ticker].reindex(p.index).fillna(0)

            feats: dict[str, pd.Series] = {}

            # RSI (Wilder smoothing = EWM with alpha=1/window)
            for w_name, w in self.windows.items():
                feats[f"rsi_{w_name}"] = self._rsi(r, window=w)

            # MACD: difference of two EMAs, normalised by price
            for fast, slow in ((12, 26), (5, 21)):
                ema_fast = p.ewm(span=fast, adjust=False).mean()
                ema_slow = p.ewm(span=slow, adjust=False).mean()
                feats[f"macd_{fast}_{slow}"] = (ema_fast - ema_slow) / p

            # Bollinger %B  (position within the band)
            for w_name, w in self.windows.items():
                if w < 5:
                    continue
                roll  = p.rolling(w, min_periods=w)
                upper = roll.mean() + 2 * roll.std()
                lower = roll.mean() - 2 * roll.std()
                band  = (upper - lower).replace(0, np.nan)
                feats[f"bb_pct_{w_name}"] = (p - lower) / band

            # ATR: average true range / close (normalised volatility proxy)
            # We approximate high/low as close ± half the rolling std since
            # we only have close prices in the return panel.
            for w_name, w in self.windows.items():
                atr_proxy = r.abs().rolling(w, min_periods=w).mean()
                feats[f"atr_{w_name}"] = atr_proxy

            # Multi-horizon momentum (return over [t-w, t-1])
            for w_name, w in self.windows.items():
                feats[f"mom_{w_name}"] = (
                    np.log(p).shift(1) - np.log(p).shift(w)
                )

            # Scale each feature
            df_ticker = pd.DataFrame(feats, index=p.index)
            blocks.append(self._with_ticker(self._scale(df_ticker), ticker))

        return pd.concat(blocks, axis=0).sort_index()

    def _rolling_moments(
        self,
        returns: pd.DataFrame,
        tickers: list[str],
    ) -> pd.DataFrame:
        """Volatility, skewness, and kurtosis at multiple horizons."""
        blocks: list[pd.DataFrame] = []

        for ticker in tickers:
            r = returns[ticker].dropna()
            feats: dict[str, pd.Series] = {}

            for w_name, w in self.windows.items():
                roll = r.rolling(w, min_periods=w)
                feats[f"vol_{w_name}"]  = roll.std()
                feats[f"skew_{w_name}"] = roll.skew()
                feats[f"kurt_{w_name}"] = roll.kurt()

            # Volatility ratio: short / long (regime indicator)
            for (sn, sw), (ln, lw) in [
                (("micro", 5), ("short", 21)),
                (("short", 21), ("medium", 63)),
                (("medium", 63), ("annual", 252)),
            ]:
                s_vol = r.rolling(sw, min_periods=sw).std()
                l_vol = r.rolling(lw, min_periods=lw).std()
                feats[f"vol_ratio_{sn}_{ln}"] = (s_vol / l_vol.replace(0, np.nan)).apply(np.log)

            df_ticker = pd.DataFrame(feats, index=r.index)
            blocks.append(self._with_ticker(self._scale(df_ticker), ticker))

        return pd.concat(blocks, axis=0).sort_index()

    def _factor_scores(
        self,
        prices : pd.DataFrame,
        returns: pd.DataFrame,
        tickers: list[str],
        volume : pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """
        Factor library scores (momentum, reversal, low-vol, value).

        With ``extra_factors`` also low-beta (and size-liquidity when ``volume`` is
        given); with ``sector_map`` also the sector-neutral twins ``f_*_sn``.
        """
        raw_factors = {
            "f_mom_12_1" : momentum(prices, lookback=252, skip=21),
            "f_mom_6_1"  : momentum(prices, lookback=126, skip=21),
            "f_str"      : short_term_reversal(prices, lookback=5),
            "f_lowvol"   : low_volatility(returns, window=63),
            "f_value"    : value_proxy(prices, window=252),
        }
        if self.extra_factors:
            raw_factors["f_lowbeta"] = low_beta(returns, window=252)
            if volume is not None:
                raw_factors["f_size_liq"] = size_liquidity(prices, volume, window=63)

        if self.sector_map is not None:
            # Demean within the sector first, then rank across the whole universe (the
            # z-score below), as A does: the twin is the distance from the sector
            # average, in cross-sectional rank units.
            for name in self.sector_neutral:
                if name in raw_factors:
                    raw_factors[f"{name}_sn"] = sector_neutralize(
                        raw_factors[name][tickers], self.sector_map)

        # Cross-sectional z-score each factor before scaling — this is the
        # ranking step that removes the level and unit of each factor.
        cs_factors = {name: cross_sectional_zscore(f) for name, f in raw_factors.items()}

        # Stack to (date, ticker) index
        long_frames = []
        for name, f in cs_factors.items():
            f_long = f[tickers].stack()
            f_long.name = name
            f_long.index.names = ["date", "ticker"]
            long_frames.append(f_long)

        panel = pd.concat(long_frames, axis=1)

        # Scale the already-cs-normalised factors through time. Rows where a
        # ticker has no factor value at all are dropped first (pandas >= 3 keeps
        # them as NaN after stack()), so a window is `scale_window` real
        # observations and one missing day does not blank out the next year.
        # ``_UNSCALED_FACTORS`` keep their cross-sectional z-score as it is (see there).
        keep_raw = [c for c in panel.columns if c in self._UNSCALED_FACTORS]
        out_blocks = []
        for ticker in tickers:
            if ticker not in panel.index.get_level_values("ticker"):
                continue
            sub    = panel.xs(ticker, level="ticker").dropna(how="all")
            scaled = self._scale(sub.drop(columns=keep_raw)) if keep_raw else self._scale(sub)
            if keep_raw:
                scaled = scaled.join(sub[keep_raw])
            out_blocks.append(self._with_ticker(scaled, ticker))

        return pd.concat(out_blocks, axis=0).sort_index()

    def _volume_features(
        self,
        volume : pd.DataFrame,
        returns: pd.DataFrame,
        tickers: list[str],
    ) -> pd.DataFrame:
        """Volume trend, turnover, and price-volume divergence."""
        blocks: list[pd.DataFrame] = []

        for ticker in tickers:
            if ticker not in volume.columns:
                continue
            v = volume[ticker].dropna()
            r = returns[ticker].reindex(v.index).fillna(0)
            feats: dict[str, pd.Series] = {}

            # Log volume z-score (volume surprises)
            log_v = np.log(v.replace(0, np.nan))
            for w_name, w in self.windows.items():
                roll  = log_v.rolling(w, min_periods=w)
                feats[f"vol_trend_{w_name}"] = (log_v - roll.mean()) / roll.std()

            # Volume ratio: 5d / 63d
            feats["vol_ratio_5_63"] = (
                v.rolling(5, min_periods=5).mean() /
                v.rolling(63, min_periods=63).mean().replace(0, np.nan)
            ).apply(np.log)

            # Price-volume divergence: momentum with shrinking volume is weaker
            mom_5  = r.rolling(5, min_periods=5).sum()
            v_ma5  = v.rolling(5, min_periods=5).mean()
            v_ma63 = v.rolling(63, min_periods=63).mean().replace(0, np.nan)
            feats["pv_divergence"] = mom_5 * np.log(v_ma5 / v_ma63)

            df_ticker = pd.DataFrame(feats, index=v.index)
            blocks.append(self._with_ticker(self._scale(df_ticker), ticker))

        return pd.concat(blocks, axis=0).sort_index() if blocks else pd.DataFrame()

    def _regime_features(
        self,
        returns: pd.DataFrame,
        tickers: list[str],
    ) -> pd.DataFrame:
        """
        Market-regime indicators: one value per date, broadcast to every ticker.

        ``avg_corr_{name}`` is the average pairwise correlation of the universe's
        daily returns over the window ending at each date, the same quantity as
        ``avg_pairwise_corr`` in ``diagnostics.rolling_cross_section_stats``. It
        says whether the market is moving as one block or is dispersed. In the
        EDA on this 69-ticker universe (252-day window) it peaked at 0.597 on
        2020-04-07 (COVID) and bottomed at 0.105 on 2026-08-27; the pairwise
        average over the whole sample is 0.335, and by split 0.399 (train),
        0.350 (val), 0.186 (test).

        Hypothesis, not tested here: when correlation is high, stock-level signals
        are diluted by the common factor; when it is low they are more reliable.
        A tree model can use this by splitting on these columns.

        Columns:
          - ``avg_corr_{name}``: one per window of at least ``MIN_CORR_WINDOW``
            rows. Over 5 rows the average is set by one or two market-wide days,
            not by a regime, so the "micro" window is skipped.
          - ``corr_regime``: the shortest of those averages minus the longest
            (positive = correlations are rising relative to the past year).
            A difference, not a ratio: a ratio blows up when an average is near
            zero.

        The columns are left in correlation units on purpose: they are bounded,
        use only past data, and the level is the information, so a rolling
        z-score would hide "the market has been synchronised for a year".
        They are identical for every ticker on a date, so they carry no
        cross-sectional information and are not ranked. Being market-level, they
        also let a flexible model recognise the period; expect them to overfit
        unless the model is regularised (``min_samples_leaf`` in
        ``default_models``).

        Args:
            returns (pd.DataFrame): Log returns, dates × tickers.
            tickers (list[str]): Tickers to include.

        Returns:
            pd.DataFrame: MultiIndex (date, ticker) × regime columns. Empty if
                no window is at least ``MIN_CORR_WINDOW`` rows.
        """
        eligible = sorted(
            ((name, w) for name, w in self.windows.items() if w >= self.MIN_CORR_WINDOW),
            key=lambda item: item[1],
        )
        if not eligible:
            return pd.DataFrame()

        values = returns[tickers].to_numpy(dtype=float)
        regime = pd.DataFrame(
            {f"avg_corr_{name}": self._rolling_avg_corr(values, w) for name, w in eligible},
            index=returns.index,
        )
        if len(eligible) >= 2:
            fast, slow = f"avg_corr_{eligible[0][0]}", f"avg_corr_{eligible[-1][0]}"
            regime["corr_regime"] = regime[fast] - regime[slow]

        regime = regime.dropna(how="all")

        # Broadcast to (date, ticker): the same value for every ticker.
        index = pd.MultiIndex.from_product([regime.index, tickers], names=["date", "ticker"])
        out   = regime.reindex(index.get_level_values("date"))
        out.index = index
        return out

    @staticmethod
    def _rolling_avg_corr(values: np.ndarray, window: int) -> np.ndarray:
        """
        Average pairwise correlation over the `window` rows ending at each row.

        Only tickers with a complete window enter (one ticker's gap does not
        blank the date). A constant column has no defined correlation and counts
        as 0, as in ``diagnostics.rolling_cross_section_stats``.

        Args:
            values (np.ndarray): Returns, rows × tickers.
            window (int): Window length in rows.

        Returns:
            np.ndarray: One value per row, NaN until the first full window.
        """
        n_rows = len(values)
        out    = np.full(n_rows, np.nan)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)      # zero-variance columns: 0 / 0
            for end in range(window, n_rows + 1):
                chunk = values[end - window:end]
                keep  = ~np.isnan(chunk).any(axis=0)
                k     = int(keep.sum())
                if k < 2:
                    continue
                corr = np.nan_to_num(np.corrcoef(chunk[:, keep], rowvar=False), nan=0.0)
                out[end - 1] = (corr.sum() - np.trace(corr)) / (k * (k - 1))
        return out

    @staticmethod
    def _rsi(returns: pd.Series, window: int) -> pd.Series:
        """
        Relative Strength Index using Wilder's exponential smoothing.

        RSI = 100 - 100 / (1 + avg_gain / avg_loss)

        The EWM formulation (alpha = 1/window) matches the original Wilder
        definition and avoids the SMA warm-up distortion.
        """
        gain = returns.clip(lower=0)
        loss = (-returns).clip(lower=0)
        alpha = 1 / window

        avg_gain = gain.ewm(alpha=alpha, min_periods=window, adjust=False).mean()
        avg_loss = loss.ewm(alpha=alpha, min_periods=window, adjust=False).mean()

        rs  = avg_gain / avg_loss.replace(0, np.nan)
        rsi = 100 - 100 / (1 + rs)
        return rsi / 100 - 0.5   # centre at 0: above 0 = overbought, below = oversold

    @staticmethod
    def _add_cs_ranks(panel: pd.DataFrame) -> pd.DataFrame:
        """
        Adds daily cross-sectional rank for every feature.

        Rank features capture "this ticker is in the top decile of RSI today"
        rather than "this ticker's RSI is 0.7". The rank version is more stable
        across regimes and interacts naturally with tree-based models.

        Not applied to the factor scores (already cross-sectionally z-scored),
        to the regime columns (identical for every ticker on a date, so their
        rank is constant) or to ``was_clipped`` (a flag).
        """
        rank_cols = [c for c in panel.columns
                     if not c.startswith(FeatureBuilder._NO_RANK_PREFIXES)]
        if not rank_cols:
            return panel

        new_cols: dict[str, pd.Series] = {}
        for col in rank_cols:
            unstacked = panel[col].unstack(level="ticker")   # dates × tickers
            ranked    = unstacked.rank(axis=1, pct=True, na_option="keep") - 0.5
            restacked = ranked.stack()
            restacked.index.names = ["date", "ticker"]
            new_cols[f"{col}_cs_rank"] = restacked

        rank_df = pd.DataFrame(new_cols)
        return panel.join(rank_df, how="left")


# ═══════════════════════════════════════════════════════════════
# Label construction
# ═══════════════════════════════════════════════════════════════

class LabelBuilder:
    """
    Constructs classification or regression labels from forward returns.

    Three label types:
    - ``sign``          : 1 if forward return > 0, else 0.
    - ``cross_sectional``: 1 for top quintile, 0 for bottom quintile,
                           NaN in between (cleaner signal, market-neutral).
    - ``tertile``       : 0/1/2 for bottom/mid/top third (3-class problem).

    All labels are shifted so that the label at time t is the return from
    t+1 to t+horizon — the feature at t is used to predict this future return.
    """

    def __init__(
        self,
        horizon : int   = DEFAULT_LABEL_HORIZON,
        mode    : str   = "cross_sectional",
        quantile: float = 0.2,
    ):
        # The default horizon (``DEFAULT_LABEL_HORIZON`` = 21, was 5) comes from the
        # AUC measured by teammate A, see the constant. The EDA (section 11) gives no
        # horizon: for SIGN labels on this universe
        #
        #   horizon   up-share   year-to-year spread of the up-share
        #     1d       52.18%      5.85 pp
        #     5d       55.18%     10.79 pp
        #    20d       58.14%     19.01 pp
        #
        # the label drifts away from 50/50, and gets less stable across years, as the
        # horizon grows. That argues for the "cross_sectional" mode (balanced at
        # 50.00% by construction), not for any particular horizon. Confirm the choice
        # with ``horizon_scan`` and the IC-decay table in notebooks/factors.ipynb
        # (section C).
        if mode not in ("sign", "cross_sectional", "tertile"):
            raise ValueError("mode must be 'sign', 'cross_sectional', or 'tertile'")
        self.horizon  = horizon
        self.mode     = mode
        self.quantile = quantile

    def build(self, returns: pd.DataFrame) -> pd.Series:
        """
        Args:
            returns (pd.DataFrame): Log returns, dates × tickers.

        Returns:
            pd.Series: MultiIndex (date, ticker) labels. NaN = no position.
        """
        fwd = returns.rolling(self.horizon).sum().shift(-self.horizon)

        if self.mode == "sign":
            labels = (fwd > 0).astype(float).where(fwd.notna())

        elif self.mode == "cross_sectional":
            ranks  = fwd.rank(axis=1, ascending=True, method="first")
            n_valid = fwd.notna().sum(axis=1)
            k       = (n_valid * self.quantile).round().astype(int).clip(lower=1)
            labels  = pd.DataFrame(np.nan, index=fwd.index, columns=fwd.columns)
            labels  = labels.mask(ranks.le(k, axis=0), 0.0)
            labels  = labels.mask(ranks.gt(n_valid.sub(k, axis=0), axis=0), 1.0)

        elif self.mode == "tertile":
            def _tertile(row):
                valid = row.dropna()
                if len(valid) < 6:
                    return pd.Series(np.nan, index=row.index)
                lo, hi = valid.quantile(1/3), valid.quantile(2/3)
                out    = pd.Series(np.nan, index=row.index)
                out[row <= lo]  = 0.0
                out[row >= hi]  = 2.0
                out[(row > lo) & (row < hi)] = 1.0
                return out

            labels = fwd.apply(_tertile, axis=1)

        stacked = labels.stack()
        stacked.index.names = ["date", "ticker"]
        stacked = stacked.rename("label")
        # Remembered so ``walk_forward_*`` can refuse a purge shorter than the horizon.
        stacked.attrs["horizon"] = self.horizon
        return stacked


# ═══════════════════════════════════════════════════════════════
# Walk-forward cross-validation
# ═══════════════════════════════════════════════════════════════

class WalkForwardCV:
    """
    Walk-forward cross-validation on DATES, with a purge against label overlap.

    Every fold:
        TRAIN: dates[train_start : val_start - gap]
        GAP  : the ``gap = purge + embargo`` dates before ``val_start`` (dropped, never seen)
        VAL  : dates[val_start : val_start + val_size]

    Cut on dates, never on rows: all tickers of a day fall in the same fold, otherwise
    the model would be trained on AAPL's day-t label and tested on MSFT's, which share
    the market move.

    ``purge`` removes what really leaks. A label at date t is the return over
    t+1 .. t+h, so the last h training labels reach into the validation period. Dropping
    h dates (``purge`` = the label horizon) removes exactly that overlap. A validation
    FEATURE built from the 252 days before t is not a leak (a live model has the same
    history), so the old rule "embargo = longest feature window" cost a year of data per
    fold for nothing. ``embargo`` is an extra gap on top of ``purge``, a robustness knob
    (A measured the same AUC with 0, 21 and 63 extra days).

    By default the window is expanding: early data is never discarded. Set
    ``max_train_size`` for a rolling window. ``start`` / ``end`` bound the VALIDATION
    dates: ``end=VAL_END`` keeps the test period out of every fold, and a tuning phase
    uses ``end=TRAIN_END`` so that the validation years stay unseen.

    Parameters
    ----------
    min_train_size : int
        Minimum number of dates in the first training window.
    val_size : int
        Number of dates in each validation fold.
    step : int
        Number of dates to advance between folds.
    embargo : int
        EXTRA dates dropped between train and val, on top of ``purge`` (default 0). In
        earlier versions this was the whole gap (default 252): ``WalkForwardCV(purge=0,
        embargo=252, min_val_size=val_size)`` reproduces those folds exactly.
    purge : int
        Dates dropped between train and val; set it to the label horizon (default
        ``DEFAULT_LABEL_HORIZON`` = 21). ``walk_forward_*`` raise if the labels record a
        longer horizon in ``labels.attrs["horizon"]``.
    start : optional
        No validation block starts before this date (e.g. "2022-01-01" for a
        validation-only run).
    end : optional
        No validation date after this date (e.g. ``config.VAL_END``).
    max_train_size : int | None
        None (default): expanding window. Otherwise train on the last ``max_train_size``
        dates only.
    min_val_size : int
        A last block shorter than this is dropped (default 21, as in A's splitter). Shorter
        tails are used instead of wasted: the newest dates are the ones a score is wanted
        for. ``min_val_size=val_size`` keeps only full blocks, as earlier versions did.
    """

    def __init__(
        self,
        min_train_size: int = 504,   # 2 years
        val_size      : int = 126,   # 6 months
        step          : int = 63,    # advance quarterly
        embargo       : int = 0,
        purge         : int = DEFAULT_LABEL_HORIZON,
        start         = None,
        end           = None,
        max_train_size: int | None = None,
        min_val_size  : int = 21,
    ):
        if min(embargo, purge) < 0:
            raise ValueError("purge and embargo must be >= 0")
        if step < 1 or val_size < 1 or min_train_size < 1:
            raise ValueError("step, val_size and min_train_size must be >= 1")
        self.min_train_size = min_train_size
        self.val_size       = val_size
        self.step           = step
        self.embargo        = embargo
        self.purge          = purge
        self.start          = start
        self.end            = end
        self.max_train_size = max_train_size
        self.min_val_size   = min_val_size

    @property
    def gap(self) -> int:
        """Dates dropped between the last training date and the first validation date."""
        return self.purge + self.embargo

    def split(
        self,
        index: pd.Index,
    ) -> Iterator[tuple[pd.Index, pd.Index]]:
        """
        Generates (train_index, val_index) pairs.

        Args:
            index (pd.Index): Sorted DatetimeIndex of all available dates. Only dates
                that a model can use should be in it (complete features), so that
                ``min_train_size`` and the gap are not spent on warm-up rows.

        Yields:
            tuple[pd.Index, pd.Index]: (train dates, val dates) for each fold.
        """
        dates = pd.Index(index).unique().sort_values()
        if self.end is not None:
            dates = dates[dates <= pd.Timestamp(self.end)]
        n   = len(dates)
        gap = self.gap

        first = self.min_train_size + gap
        if self.start is not None:
            first = max(first, int(dates.searchsorted(pd.Timestamp(self.start))))
        min_val = min(self.min_val_size, self.val_size)

        for val_start in range(first, n, self.step):
            val_end = min(val_start + self.val_size, n)
            if val_end - val_start < min_val:
                break
            train_end   = val_start - gap
            train_start = 0 if self.max_train_size is None else max(0, train_end - self.max_train_size)
            yield dates[train_start:train_end], dates[val_start:val_end]

    def n_splits(self, index: pd.Index) -> int:
        """Number of folds for a given index."""
        return sum(1 for _ in self.split(index))

    def summary(self, index: pd.Index) -> pd.DataFrame:
        """One row per fold with its train and validation spans (dates and counts)."""
        rows = [
            {"fold": i, "train_start": tr[0], "train_end": tr[-1], "n_train_dates": len(tr),
             "val_start": va[0], "val_end": va[-1], "n_val_dates": len(va)}
            for i, (tr, va) in enumerate(self.split(index))
        ]
        return pd.DataFrame(rows).set_index("fold") if rows else pd.DataFrame()


# ═══════════════════════════════════════════════════════════════
# Model catalogue
# ═══════════════════════════════════════════════════════════════

def default_models(random_state: int = 42) -> dict[str, BaseEstimator]:
    """
    Returns the catalogue of models used in the comparison.

    Each model is constructed with sensible defaults for daily equity data:
    - LR: L2 regularisation, C=0.1 (conservative — high regularisation).
      Daily return signals are weak; over-fitting is the main failure mode.
    - RF: 200 trees, max_depth=4. Shallow trees reduce variance. More trees
      than 100 rarely help IC but do increase wall-clock time.
    - GB: 100 estimators, low learning rate. The combination of low lr +
      subsample is the canonical anti-overfit setting for gradient boosting.
    - XGB: if available. n_jobs=-1 for speed.

    Args:
        random_state (int): Seed for reproducibility. Defaults to 42.

    Returns:
        dict[str, BaseEstimator]: Model name → unfitted estimator.
    """
    models: dict[str, BaseEstimator] = {
        "logistic_regression": LogisticRegression(
            C=0.1, max_iter=500, solver="lbfgs",
            class_weight="balanced", random_state=random_state,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200, max_depth=4, min_samples_leaf=50,
            n_jobs=-1, class_weight="balanced", random_state=random_state,
        ),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=100, max_depth=3, learning_rate=0.05,
            subsample=0.8, min_samples_leaf=50, random_state=random_state,
        ),
    }

    if _HAS_XGB:
        models["xgboost"] = XGBClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            min_child_weight=50,
            eval_metric="logloss", n_jobs=-1, random_state=random_state,
        )

    return models


# ═══════════════════════════════════════════════════════════════
# Metrics
# ═══════════════════════════════════════════════════════════════

def fold_metrics(
    y_true    : np.ndarray,
    y_pred    : np.ndarray,
    y_prob    : np.ndarray,
    classes   : np.ndarray,
) -> dict:
    """
    Computes the standard model-evaluation metrics for one fold.

    Accuracy and AUC alone are insufficient for financial ML: a model that
    predicts "up" every day gets 52% accuracy. The IC (rank correlation
    between predicted probability and realised return) is the metric that
    actually measures cross-sectional predictive power.

    Args:
        y_true (np.ndarray): True labels.
        y_pred (np.ndarray): Predicted labels (hard).
        y_prob (np.ndarray): Predicted probabilities. Shape (n, n_classes).
        classes (np.ndarray): Unique class labels.

    Returns:
        dict: accuracy, roc_auc, avg_precision, log_loss_val, ic_prob.
    """
    metrics: dict[str, float] = {}

    metrics["accuracy"]     = float(accuracy_score(y_true, y_pred))

    if len(classes) == 2:
        pos_col = 1 if 1 in classes else classes[-1]
        col_idx = list(classes).index(pos_col)
        prob_pos = y_prob[:, col_idx]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            metrics["roc_auc"]       = float(roc_auc_score(y_true, prob_pos))
            metrics["avg_precision"] = float(average_precision_score(y_true, prob_pos))
        # IC: spearman between P(up) and binary label (equivalent to rank IC)
        from scipy.stats import spearmanr
        ic, _ = spearmanr(prob_pos, y_true)
        metrics["ic_prob"] = float(ic)
    else:
        # Multi-class: macro OvR AUC
        y_bin = label_binarize(y_true, classes=classes)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            metrics["roc_auc"] = float(
                roc_auc_score(y_bin, y_prob, multi_class="ovr", average="macro")
            )
        metrics["avg_precision"] = float(np.nan)
        metrics["ic_prob"]       = float(np.nan)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        metrics["log_loss_val"] = float(log_loss(y_true, y_prob, labels=classes))

    return metrics


def feature_importance_df(
    model     : BaseEstimator,
    feature_names: list[str],
    model_name: str,
) -> pd.DataFrame:
    """
    Extracts feature importance from a fitted model.

    Uses ``feature_importances_`` for tree-based models and the absolute value
    of ``coef_`` for linear models. Returns a DataFrame sorted descending.

    Args:
        model (BaseEstimator): Fitted sklearn-compatible model.
        feature_names (list[str]): Feature column names.
        model_name (str): Label added to the DataFrame.

    Returns:
        pd.DataFrame: Columns ``feature``, ``importance``, ``model``.
    """
    if hasattr(model, "feature_importances_"):
        imp = model.feature_importances_
    elif hasattr(model, "coef_"):
        imp = np.abs(model.coef_).mean(axis=0)
    else:
        return pd.DataFrame()

    df = pd.DataFrame({
        "feature"   : feature_names,
        "importance": imp,
        "model"     : model_name,
    }).sort_values("importance", ascending=False).reset_index(drop=True)
    return df


# ═══════════════════════════════════════════════════════════════
# Model trainer
# ═══════════════════════════════════════════════════════════════

class ModelTrainer:
    """
    Fits a model on a training slice and evaluates it on a validation slice.

    Handles NaN removal, class verification (at least 2 classes must appear
    in each training fold), and prediction in a single place so the walk-
    forward loop stays clean.

    Parameters
    ----------
    model : BaseEstimator
        An unfitted sklearn-compatible classifier.
    name : str
        Human-readable label used in result DataFrames.
    """

    def __init__(self, model: BaseEstimator, name: str):
        self.model = model
        self.name  = name

    def fit_predict(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val  : pd.DataFrame,
        y_val  : pd.Series,
    ) -> dict:
        """
        Trains on (X_train, y_train), evaluates on (X_val, y_val).

        Args:
            X_train, X_val (pd.DataFrame): Feature matrices.
            y_train, y_val (pd.Series): Labels.

        Returns:
            dict: Contains ``metrics`` (from ``fold_metrics``),
                ``feature_importance`` (DataFrame), ``n_train``, ``n_val``,
                ``classes``, and the fitted ``model``.
                Returns ``{"error": message}`` if the fold cannot be fitted.
        """
        # Align and drop NaNs
        train_valid = X_train.join(y_train.rename("__label__"), how="inner").dropna()
        val_valid   = X_val.join(y_val.rename("__label__"), how="inner").dropna()

        if len(train_valid) < 100 or len(val_valid) < 20:
            return {"error": "insufficient data after NaN removal"}

        Xtr = train_valid.drop(columns="__label__").to_numpy()
        ytr = train_valid["__label__"].to_numpy()
        Xvl = val_valid.drop(columns="__label__").to_numpy()
        yvl = val_valid["__label__"].to_numpy()

        classes = np.unique(ytr)
        if len(classes) < 2:
            return {"error": f"only one class in training fold: {classes}"}

        fitted = clone(self.model)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fitted.fit(Xtr, ytr)

        y_pred = fitted.predict(Xvl)
        y_prob = fitted.predict_proba(Xvl)

        # Ensure columns match classes even if val set is missing one class
        val_classes = np.unique(yvl)
        if not np.array_equal(val_classes, classes):
            # Pad y_prob with zeros for missing classes
            full_prob = np.zeros((len(yvl), len(classes)))
            for ci, c in enumerate(fitted.classes_):
                ci_full = np.where(classes == c)[0][0]
                full_prob[:, ci_full] = y_prob[:, ci]
            y_prob = full_prob

        metrics = fold_metrics(yvl, y_pred, y_prob, classes)
        fi_df   = feature_importance_df(
            fitted, list(val_valid.drop(columns="__label__").columns), self.name
        )

        return {
            "metrics"            : metrics,
            "feature_importance" : fi_df,
            "n_train"            : len(train_valid),
            "n_val"              : len(val_valid),
            "classes"            : classes,
            "model"              : fitted,
        }


# ═══════════════════════════════════════════════════════════════
# Walk-forward validation runner
# ═══════════════════════════════════════════════════════════════

def walk_forward_validate(
    features     : pd.DataFrame,
    labels       : pd.Series,
    models       : dict[str, BaseEstimator],
    cv           : WalkForwardCV | None = None,
    feature_cols : list[str] | None = None,
    allow_overlap: bool = False,
) -> dict[str, pd.DataFrame]:
    """
    Full walk-forward validation across all models and all folds.

    For each fold and each model:
        1. Slice features and labels to the fold's train/val windows.
        2. Fit the model on the train slice.
        3. Evaluate on the val slice.
        4. Record metrics and feature importances.

    The result is a dict of DataFrames — one per model — indexed by fold
    number, so plotting performance over time is straightforward.

    Rows without a label are dropped here, so the metrics describe how well the
    model sorts the labelled extremes. To get a tradable out-of-sample score for
    every ticker, use ``walk_forward_predict``.

    Args:
        features (pd.DataFrame): MultiIndex (date, ticker) × feature columns.
        labels (pd.Series): MultiIndex (date, ticker) labels.
        models (dict[str, BaseEstimator]): Name → unfitted estimator.
        cv (WalkForwardCV | None): CV splitter. Defaults to WalkForwardCV().
        feature_cols (list[str] | None): Subset of feature columns to use.
            Defaults to None (all columns).
        allow_overlap (bool): Allow a purge shorter than the label horizon
            recorded in ``labels.attrs["horizon"]`` (it leaks). Defaults to False.

    Returns:
        dict[str, pd.DataFrame]: Model name → DataFrame of per-fold metrics.
            Also contains key ``"feature_importance"`` → pooled importance
            DataFrame across all models and folds.
    """
    if cv is None:
        cv = WalkForwardCV()
    _check_purge(cv, labels, allow_overlap)

    if feature_cols is not None:
        features = features[feature_cols]

    # Date-level index for splitting. Only dates with at least one fully
    # observed, labelled row count: the first two years of a feature panel are
    # warm-up NaN, and counting them would spend `min_train_size` and the
    # embargo on rows no model can use (fold 0 would train on a few dozen rows).
    usable    = features.dropna().index.intersection(labels.dropna().index)
    all_dates = usable.get_level_values("date").unique().sort_values()
    n_folds   = cv.n_splits(all_dates)

    results: dict[str, list[dict]] = {name: [] for name in models}
    fi_records: list[pd.DataFrame] = []

    trainers = {name: ModelTrainer(mdl, name) for name, mdl in models.items()}

    for fold_idx, (train_dates, val_dates) in enumerate(cv.split(all_dates)):
        X_train = features[features.index.get_level_values("date").isin(train_dates)]
        y_train = labels[labels.index.get_level_values("date").isin(train_dates)]
        X_val   = features[features.index.get_level_values("date").isin(val_dates)]
        y_val   = labels[labels.index.get_level_values("date").isin(val_dates)]

        fold_start = str(val_dates.min().date())
        fold_end   = str(val_dates.max().date())

        for name, trainer in trainers.items():
            result = trainer.fit_predict(X_train, y_train, X_val, y_val)

            if "error" in result:
                results[name].append({
                    "fold"  : fold_idx,
                    "start" : fold_start,
                    "end"   : fold_end,
                    "error" : result["error"],
                })
                continue

            row = {
                "fold"   : fold_idx,
                "start"  : fold_start,
                "end"    : fold_end,
                "n_train": result["n_train"],
                "n_val"  : result["n_val"],
                **result["metrics"],
            }
            results[name].append(row)

            if not result["feature_importance"].empty:
                fi_df = result["feature_importance"].copy()
                fi_df["fold"]  = fold_idx
                fi_df["model"] = name
                fi_records.append(fi_df)

    out: dict[str, pd.DataFrame] = {}
    for name, rows in results.items():
        out[name] = pd.DataFrame(rows).set_index("fold")

    if fi_records:
        out["feature_importance"] = (
            pd.concat(fi_records, ignore_index=True)
            .groupby(["model", "feature"])["importance"]
            .mean()
            .reset_index()
            .sort_values(["model", "importance"], ascending=[True, False])
        )

    return out


# ═══════════════════════════════════════════════════════════════
# Hyperparameter tuning
# ═══════════════════════════════════════════════════════════════

_PARAM_GRIDS: dict[str, list[dict]] = {
    "logistic_regression": [
        {"C": c, "class_weight": cw}
        for c in (0.01, 0.05, 0.1, 0.5, 1.0)
        for cw in ("balanced", None)
    ],
    "random_forest": [
        {"n_estimators": n, "max_depth": d, "min_samples_leaf": ml}
        for n in (100, 200)
        for d in (3, 4, 6)
        for ml in (20, 50)
    ],
    "gradient_boosting": [
        {"n_estimators": n, "learning_rate": lr, "max_depth": d}
        for n in (50, 100, 200)
        for lr in (0.01, 0.05, 0.1)
        for d in (2, 3)
    ],
    "xgboost": [
        {"n_estimators": n, "learning_rate": lr, "max_depth": d, "min_child_weight": mcw}
        for n in (100, 200)
        for lr in (0.01, 0.05)
        for d in (2, 3)
        for mcw in (20, 50)
    ],
}


def tune_hyperparameters(
    model_name  : str,
    base_model  : BaseEstimator,
    X_train     : pd.DataFrame,
    y_train     : pd.Series,
    X_val       : pd.DataFrame,
    y_val       : pd.Series,
    metric      : str = "roc_auc",
    param_grid  : list[dict] | None = None,
) -> dict:
    """
    Grid search over ``param_grid`` using the validation fold as the criterion.

    Prefer ``grid_search_wf``: it scores every configuration on several walk-forward folds
    and ranks by ``mean - penalty * std``, instead of the arg-max of one fold, which rewards
    luck. This function is kept for single-split use.

    This is **NOT** a nested CV — it is a direct train-on-train, score-on-val
    search. This is intentional: nested CV is the gold standard for unbiased
    generalisation estimates, but at daily equity frequency with 69 tickers the
    data budget is too tight to afford it. The consequence is that the chosen
    hyperparameters are slightly optimistic, which is why the held-out TEST set
    must remain untouched until after tuning is complete.

    The search exhausts the full grid but does so in a single pass (no
    re-fitting after selection), keeping wall-clock time manageable.

    Args:
        model_name (str): Key into ``_PARAM_GRIDS`` if ``param_grid`` is None.
        base_model (BaseEstimator): Unfitted estimator (used as template).
        X_train, y_train: Training features and labels.
        X_val, y_val: Validation features and labels (scoring criterion).
        metric (str): Metric to maximise. One of "roc_auc", "accuracy",
            "avg_precision", "ic_prob". Defaults to "roc_auc".
        param_grid (list[dict] | None): Custom grid. If None, uses the built-in
            grid for ``model_name``. Defaults to None.

    Returns:
        dict: ``best_params``, ``best_score``, ``all_results`` (list of
            (params, score) tuples, sorted best-first), ``best_model``
            (the fitted model with best params).

    Raises:
        ValueError: If ``model_name`` has no built-in grid and ``param_grid``
            is None, or if ``metric`` is not recognised.
    """
    if param_grid is None:
        if model_name not in _PARAM_GRIDS:
            raise ValueError(
                f"No built-in grid for '{model_name}'. "
                f"Pass param_grid explicitly or add a grid to _PARAM_GRIDS."
            )
        param_grid = _PARAM_GRIDS[model_name]

    trainer = ModelTrainer(base_model, model_name)
    scored: list[tuple[dict, float, BaseEstimator]] = []

    for params in param_grid:
        candidate = clone(base_model).set_params(**params)
        trainer_c = ModelTrainer(candidate, model_name)

        result = trainer_c.fit_predict(X_train, y_train, X_val, y_val)

        if "error" in result:
            continue

        score = result["metrics"].get(metric, np.nan)
        if np.isnan(score):
            continue

        scored.append((params, score, result["model"]))

    if not scored:
        return {"error": "all parameter combinations failed"}

    scored.sort(key=lambda x: x[1], reverse=True)
    best_params, best_score, best_model = scored[0]

    return {
        "best_params" : best_params,
        "best_score"  : best_score,
        "best_model"  : best_model,
        "all_results" : [(p, s) for p, s, _ in scored],
    }


# ═══════════════════════════════════════════════════════════════
# Out-of-sample prediction: the score panel
# ═══════════════════════════════════════════════════════════════
#
# Ported from teammate A's ``validation.py`` / ``models.py`` (walk_forward_predict,
# grid_search_wf, oos_permutation_importance) and adapted to this module's
# conventions: (date, ticker) frames, ``WalkForwardCV``, sklearn ``clone``.

# A fold needs at least this many labelled training rows (same floor as ``ModelTrainer``).
_MIN_TRAIN_ROWS = 100

_METRIC_COLS = ["accuracy", "balanced_acc", "roc_auc", "avg_precision", "log_loss_val", "ic_prob"]


def _check_purge(cv: WalkForwardCV, labels: pd.Series, allow_overlap: bool = False) -> None:
    """
    Raises if the fold gap is shorter than the label horizon recorded on ``labels``.

    ``LabelBuilder.build`` and ``build_ml_dataset`` store the horizon in
    ``labels.attrs["horizon"]``. Labels from elsewhere carry no horizon and are not checked.
    """
    horizon = getattr(labels, "attrs", {}).get("horizon")
    if horizon is None or allow_overlap or cv.gap >= horizon:
        return
    raise ValueError(
        f"purge + embargo = {cv.gap} dates is shorter than the label horizon ({horizon}): the "
        f"labels of the last {horizon - cv.gap} training dates reach into the validation period, "
        f"which inflates every out-of-sample metric. Use WalkForwardCV(purge>={horizon}), or pass "
        f"allow_overlap=True to override."
    )


def _stack(panel: pd.DataFrame) -> pd.Series:
    """(dates x tickers) panel -> (date, ticker) Series."""
    out = panel.stack()
    out.index.names = ["date", "ticker"]
    return out


def _new_model(model):
    """A fresh unfitted estimator from an estimator (cloned) or from a zero-argument factory."""
    return clone(model) if hasattr(model, "get_params") else model()


def _proba_pos(model, X: pd.DataFrame) -> np.ndarray:
    """P(label = 1) from a fitted binary classifier, whatever the column order of its classes."""
    classes = list(model.classes_)
    if 1 not in classes:
        raise ValueError(f"fitted classes {classes} do not include the positive label 1")
    return model.predict_proba(X)[:, classes.index(1)]


def _oos_metrics(y_true: np.ndarray, proba: np.ndarray) -> dict:
    """Metrics of one validation block on its labelled rows; NaN when only one class is present."""
    out = {k: np.nan for k in _METRIC_COLS}
    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        return out

    from scipy.stats import spearmanr

    hard = (proba >= 0.5).astype(int)
    out["accuracy"]      = float(accuracy_score(y_true, hard))
    out["balanced_acc"]  = float(balanced_accuracy_score(y_true, hard))
    out["roc_auc"]       = float(roc_auc_score(y_true, proba))
    out["avg_precision"] = float(average_precision_score(y_true, proba))
    out["log_loss_val"]  = float(log_loss(y_true, np.clip(proba, 1e-6, 1 - 1e-6)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out["ic_prob"]   = float(spearmanr(proba, y_true)[0])
    return out


def oos_permutation_importance(
    model,
    X_test      : pd.DataFrame,
    y_test      : pd.Series,
    n_repeats   : int = 5,
    max_rows    : int = 20000,
    random_state: int = RANDOM_STATE,
    n_jobs      : int | None = None,
) -> pd.Series:
    """
    Drop in out-of-sample AUC when each feature is shuffled.

    Measured on held-out rows, so it shows what the model uses to generalise, not what it
    memorised. ``feature_importance_df`` (impurity of the trees, |coef| of linear models)
    is computed from the fit itself: it favours high-cardinality features and says nothing
    about whether the feature helps out of sample. A feature that is correlated with another
    one shares its drop with it, so read a group of correlated features together.

    Args:
        model: A fitted classifier with ``predict_proba``.
        X_test (pd.DataFrame): Held-out features (labelled rows only).
        y_test (pd.Series): Held-out labels in {0, 1}.
        n_repeats (int, optional): Shuffles per feature. Defaults to 5.
        max_rows (int, optional): Random subsample for speed. Defaults to 20000.
        random_state (int, optional): Seed of the subsample and of the shuffles.
        n_jobs (int | None, optional): Passed to ``sklearn.inspection.permutation_importance``.

    Returns:
        pd.Series: Mean AUC drop per feature, sorted descending (all NaN if ``y_test`` has a
            single class).
    """
    y = pd.Series(np.asarray(y_test), index=X_test.index).astype(int)
    if y.nunique() < 2:
        return pd.Series(np.nan, index=X_test.columns)
    if len(X_test) > max_rows:
        idx = np.random.default_rng(random_state).choice(len(X_test), max_rows, replace=False)
        X_test, y = X_test.iloc[idx], y.iloc[idx]
    r = permutation_importance(model, X_test, y, scoring="roc_auc", n_repeats=n_repeats,
                               random_state=random_state, n_jobs=n_jobs)

    return pd.Series(r.importances_mean, index=X_test.columns).sort_values(ascending=False)


def _prepare(
    features    : pd.DataFrame,
    labels      : pd.Series,
    feature_cols: Sequence[str] | None,
    forward     : pd.Series | pd.DataFrame | None,
) -> tuple[pd.DataFrame, pd.Series, pd.Series | None, pd.Series]:
    """
    Complete-feature design matrix with its labels, forward returns and row counts.

    Returns ``(X, y, fwd, rows_per_date)``: ``X`` keeps only rows with every feature present
    (the rows a model can score); ``y`` is aligned to it and is NaN where a row has no label
    (the middle of a cross-sectional label, the last ``horizon`` dates); ``rows_per_date`` counts
    the rows of ``features`` before that filter, to report what could not be scored.
    """
    cols = features if feature_cols is None else features[list(feature_cols)]
    rows_per_date = cols.groupby(level=0).size()
    X = cols.dropna()
    y = labels.reindex(X.index)

    seen = set(pd.unique(y.dropna()))
    if not seen <= {0, 1, 0.0, 1.0}:
        raise ValueError(f"binary labels in {{0, 1}} are needed (mode 'cross_sectional' or 'sign'), got {sorted(seen)}")

    if y.notna().all():
        warnings.warn(
            "every row of the design matrix has a label, so the out-of-sample scores will cover "
            "only labelled rows. For a cross-sectional label that is the realised top and bottom "
            "quintile: look-ahead. Build the dataset with build_ml_dataset(..., keep_unlabelled=True).",
            stacklevel=3,
        )

    fwd = None
    if forward is not None:
        fwd = _stack(forward) if isinstance(forward, pd.DataFrame) else forward
        fwd = fwd.reindex(X.index)

    return X, y, fwd, rows_per_date


def _walk_forward(
    X         : pd.DataFrame,
    y         : pd.Series,
    fwd       : pd.Series | None,
    rows_per_date: pd.Series,
    model,
    cv        : WalkForwardCV,
    importance: bool,
    n_repeats : int,
    max_rows  : int,
) -> dict:
    """Fits a fresh model per fold and scores every row of the validation dates (see ``walk_forward_predict``)."""
    dates       = X.index.get_level_values(0)
    fold_dates  = dates.unique().sort_values()
    labelled    = y.notna().to_numpy()
    rows, parts, imps, splits = [], [], {}, []

    for i, (tr_dates, va_dates) in enumerate(cv.split(fold_dates)):
        splits.append((tr_dates, va_dates))
        tr = dates.isin(tr_dates) & labelled
        va = dates.isin(va_dates)

        row = {"fold": i, "start": str(va_dates[0].date()), "end": str(va_dates[-1].date()),
               "train_end": str(tr_dates[-1].date()), "n_train": int(tr.sum()), "n_val": int(va.sum()),
               "n_unscored": int(rows_per_date.reindex(va_dates).fillna(0).sum()) - int(va.sum())}

        y_tr = y[tr].astype(int)
        if len(y_tr) < _MIN_TRAIN_ROWS or y_tr.nunique() < 2:
            rows.append({**row, "error": f"unusable training fold: {len(y_tr)} labelled rows, "
                                         f"{y_tr.nunique()} class(es)"})
            continue

        fitted = _new_model(model)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fitted.fit(X[tr], y_tr)

        proba = pd.Series(_proba_pos(fitted, X[va]), index=X.index[va], name="score")
        parts.append(proba)

        lab_va = labelled & va
        m = _oos_metrics(y[lab_va].astype(int).to_numpy(), proba.reindex(X.index[lab_va]).to_numpy())
        if fwd is not None:
            # Mean over dates of the cross-sectional rank IC of the score against the forward
            # return, on every scored row (labelled or not).
            panel = pd.DataFrame({"p": proba, "f": fwd.reindex(proba.index)})
            m["rank_ic"] = panel.groupby(level=0).apply(
                lambda d: d["p"].corr(d["f"], method="spearman")
            ).mean()
        rows.append({**row, **m})

        if importance:
            imps[i] = oos_permutation_importance(fitted, X[lab_va], y[lab_va], n_repeats, max_rows)

    if not splits:
        raise ValueError(
            f"no walk-forward fold fits: {len(fold_dates)} usable dates, but the first fold needs "
            f"min_train_size + gap + 1 = {cv.min_train_size + cv.gap + 1} (and start / end / "
            f"min_val_size may cut more)."
        )

    scores = pd.concat(parts) if parts else pd.Series(dtype=float, name="score")
    # Validation blocks overlap when step < val_size: a date then has several scores, and the
    # latest fold's model (the one refitted most recently) is kept.
    scores = scores[~scores.index.duplicated(keep="last")].sort_index().rename("score")

    out_imp = None
    if importance:
        out_imp = pd.DataFrame(imps).T
        out_imp.index.name = "fold"

    folds_df = pd.DataFrame(rows).set_index("fold")
    for col in _METRIC_COLS + (["rank_ic"] if fwd is not None else []):
        if col not in folds_df.columns:
            folds_df[col] = np.nan

    return {"folds": folds_df, "scores": scores, "importance": out_imp, "splits": splits}


def walk_forward_predict(
    features     : pd.DataFrame,
    labels       : pd.Series,
    model,
    cv           : WalkForwardCV | None = None,
    feature_cols : Sequence[str] | None = None,
    forward      : pd.Series | pd.DataFrame | None = None,
    importance   : bool = False,
    n_repeats    : int  = 5,
    max_rows     : int  = 20000,
    allow_overlap: bool = False,
) -> dict:
    """
    Fits a fresh model on every fold and scores EVERY row of the validation dates.

    Training uses only labelled rows (the middle of a cross-sectional label is NaN). Scoring
    covers every row with complete features, labelled or not, so the out-of-sample scores form
    a full (dates x tickers) signal that ``signal_eval`` evaluates like any factor
    (``scores_to_panel`` then ``signal_eval.evaluate_signal``). Scoring only the labelled rows
    would pick the top and bottom quintile of the REALISED return: look-ahead.

    Build the inputs with ``build_ml_dataset(..., keep_unlabelled=True)``.

    Fold dates are the dates with complete features, so ``min_train_size`` and the gap are not
    spent on the warm-up rows of the features. When validation blocks overlap (``step <
    val_size``, the ``WalkForwardCV`` default) a date is scored by the most recently refitted
    model; the per-fold metrics still use the whole block.

    Args:
        features (pd.DataFrame): MultiIndex (date, ticker) × features; NaN rows are not scored.
        labels (pd.Series): Labels in {0, 1, NaN} on the same index (rows missing from it count
            as unlabelled).
        model: An unfitted sklearn-style classifier with ``predict_proba`` (cloned for every
            fold), or a zero-argument function that returns one.
        cv (WalkForwardCV | None, optional): Folds. Defaults to ``WalkForwardCV()``. Use
            ``end=TRAIN_END`` to tune and ``end=VAL_END`` to validate, so the test stays unseen.
        feature_cols (Sequence[str] | None, optional): Subset of feature columns. Defaults to all.
        forward (pd.Series | pd.DataFrame | None, optional): Forward returns over the label
            horizon (a (date, ticker) Series or a dates × tickers panel, e.g.
            ``factors.forward_returns(returns, h)``). Adds ``rank_ic`` to the fold table.
        importance (bool, optional): Also compute the out-of-sample permutation importance of
            each fold. Defaults to False.
        n_repeats, max_rows: As in ``oos_permutation_importance``.
        allow_overlap (bool, optional): Allow a purge shorter than ``labels.attrs["horizon"]``.

    Returns:
        dict: ``folds`` (per fold: dates, ``n_train``, ``n_val``, ``n_unscored``, then
            ``accuracy``, ``balanced_acc``, ``roc_auc``, ``avg_precision``, ``log_loss_val``,
            ``ic_prob`` and, with ``forward``, ``rank_ic``; an ``error`` column if a fold could
            not be fitted), ``scores`` (out-of-sample P(label = 1), one per scored row),
            ``importance`` (fold × feature AUC drop, or None) and ``splits`` (the train / val
            dates of every fold).

    Raises:
        ValueError: If the purge is shorter than the label horizon, the labels are not binary,
            or no fold fits.
    """
    cv = WalkForwardCV() if cv is None else cv
    _check_purge(cv, labels, allow_overlap)
    X, y, fwd, rows_per_date = _prepare(features, labels, feature_cols, forward)

    return _walk_forward(X, y, fwd, rows_per_date, model, cv, importance, n_repeats, max_rows)


def scores_to_panel(scores: pd.Series, like: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    (date, ticker) scores -> (dates x tickers) panel.

    Args:
        scores (pd.Series): ``walk_forward_predict(...)["scores"]``.
        like (pd.DataFrame | None, optional): Reindex to its index and columns (e.g. the
            return panel), so the signal lines up with ``signal_eval``. Defaults to None.

    Returns:
        pd.DataFrame: Scores; NaN where a ticker was not scored that day. Dates before the
            first validation fold are NaN: evaluate with ``signal_eval.default_splits(
            start=panel.first_valid_index())``.
    """
    panel = scores.unstack(level=-1)
    panel.columns.name = None

    return panel if like is None else panel.reindex(index=like.index, columns=like.columns)


def grid_search_wf(
    model,
    param_grid   : dict[str, list] | list[dict],
    features     : pd.DataFrame,
    labels       : pd.Series,
    cv           : WalkForwardCV | None = None,
    metric       : str   = "roc_auc",
    penalty      : float = 0.5,
    feature_cols : Sequence[str] | None = None,
    forward      : pd.Series | pd.DataFrame | None = None,
    allow_test   : bool = False,
    allow_overlap: bool = False,
) -> pd.DataFrame:
    """
    Evaluates every parameter combination on the same walk-forward folds.

    Ranked by ``mean - penalty * std`` of the metric across folds, which prefers a setting
    that works in every period over one that is brilliant in one fold and poor in the others.
    ``tune_hyperparameters`` picks the arg-max of a single validation fold instead, which
    rewards luck.

    Args:
        model: ``model(**params)`` returning an unfitted classifier, or an estimator to clone
            and ``set_params(**params)``.
        param_grid (dict[str, list] | list[dict]): ``{"C": [0.1, 1]}`` (every combination) or an
            explicit list of parameter dicts (like ``_PARAM_GRIDS``).
        features, labels: As in ``walk_forward_predict``.
        cv (WalkForwardCV | None, optional): Folds. Use ``end=TRAIN_END`` (or ``VAL_END``): the
            search must not look at the test period.
        metric (str, optional): Fold metric to rank on, e.g. "roc_auc" or "rank_ic" (needs
            ``forward``). Defaults to "roc_auc".
        penalty (float, optional): Weight of the across-fold standard deviation. Defaults to 0.5.
        feature_cols, forward, allow_overlap: As in ``walk_forward_predict``.
        allow_test (bool, optional): Allow folds that end after ``config.VAL_END``. Defaults to False.

    Returns:
        pd.DataFrame: One row per combination, best first: the parameters, ``{metric}_mean``,
            ``{metric}_std``, ``objective`` and ``n_folds`` (folds with a defined metric).
            ``attrs["n_configs"]`` records how many were tried: report it, more tries mean
            more selection bias.

    Raises:
        ValueError: If a fold reaches past ``VAL_END`` (unless ``allow_test``), the purge is too
            short, or ``metric`` is not in the fold table.
    """
    cv = WalkForwardCV() if cv is None else cv
    _check_purge(cv, labels, allow_overlap)
    X, y, fwd, rows_per_date = _prepare(features, labels, feature_cols, forward)

    if not allow_test:
        last_val = max((va[-1] for _, va in cv.split(X.index.get_level_values(0).unique())), default=None)
        if last_val is not None and last_val > pd.Timestamp(VAL_END):
            raise ValueError(
                f"the folds reach {last_val.date()}, past VAL_END={VAL_END}: a search that scores "
                f"the test period selects on it. Use WalkForwardCV(end=TRAIN_END) or end=VAL_END, "
                f"or pass allow_test=True."
            )

    if isinstance(param_grid, dict):
        keys   = list(param_grid)
        combos = [dict(zip(keys, v)) for v in product(*param_grid.values())]
    else:
        combos = [dict(p) for p in param_grid]
    if not combos:
        raise ValueError("param_grid is empty")

    def build(params: dict):
        if hasattr(model, "get_params"):
            return clone(model).set_params(**params)
        return model(**params)

    rows = []
    for params in combos:
        folds = _walk_forward(X, y, fwd, rows_per_date, lambda p=params: build(p), cv, False, 0, 0)["folds"]
        if metric not in folds.columns:
            raise ValueError(f"metric '{metric}' is not in the fold table {list(folds.columns)}"
                             + (" (pass forward=... for rank_ic)" if metric == "rank_ic" else ""))
        vals = folds[metric].dropna()
        std  = float(vals.std()) if len(vals) > 1 else 0.0
        rows.append({**params, f"{metric}_mean": float(vals.mean()) if len(vals) else np.nan,
                     f"{metric}_std": std, "n_folds": len(vals),
                     "objective": float(vals.mean()) - penalty * std if len(vals) else np.nan})

    out = (pd.DataFrame(rows).sort_values("objective", ascending=False, na_position="last")
           .reset_index(drop=True))
    out.attrs["n_configs"] = len(rows)

    return out


def horizon_scan(
    features     : pd.DataFrame,
    returns      : pd.DataFrame,
    models       : dict[str, BaseEstimator],
    horizons     : Sequence[int] = (5, DEFAULT_LABEL_HORIZON),
    label_mode   : str   = "cross_sectional",
    label_quantile: float = 0.2,
    cv           : WalkForwardCV | None = None,
    feature_cols : Sequence[str] | None = None,
) -> pd.DataFrame:
    """
    Out-of-sample AUC and rank IC of every model at every label horizon.

    The horizon is a modelling choice made before any model is trusted: at 5 days the daily
    noise can swamp the signal entirely (A: AUC 0.50), at 21 it may not. Run this with the
    folds of the tuning phase (``cv=WalkForwardCV(end=TRAIN_END)``) so the validation years
    stay unseen. Every horizon is purged by its own length; the folds of different horizons
    therefore start a few days apart.

    Args:
        features (pd.DataFrame): Feature panel, rows with no label kept
            (``build_ml_dataset(..., keep_unlabelled=True)`` or ``FeatureBuilder().build``).
        returns (pd.DataFrame): Log returns, dates × tickers (labels and forward returns).
        models (dict[str, BaseEstimator]): Name -> unfitted classifier.
        horizons (Sequence[int], optional): Horizons to compare. Defaults to (5, 21).
        label_mode (str, optional): "cross_sectional" or "sign". Defaults to "cross_sectional".
        label_quantile (float, optional): Tail size of the cross-sectional label. Defaults to 0.2.
        cv (WalkForwardCV | None, optional): Template folds; ``purge`` is set to the horizon.
        feature_cols (Sequence[str] | None, optional): Subset of feature columns.

    Returns:
        pd.DataFrame: Indexed by (horizon, model): ``n_folds``, ``auc_mean``, ``auc_min``,
            ``rank_ic_mean``, ``folds_auc_gt_0.5``.
    """
    template = WalkForwardCV() if cv is None else cv
    rows = []
    for h in horizons:
        labels = LabelBuilder(horizon=h, mode=label_mode, quantile=label_quantile).build(returns)
        labels = labels.reindex(features.index)
        labels.attrs["horizon"] = h
        cv_h = copy.copy(template)
        cv_h.purge = h
        fwd = forward_returns(returns, h)

        for name, model in models.items():
            folds = walk_forward_predict(features, labels, model, cv_h, feature_cols, forward=fwd)["folds"]
            auc = folds["roc_auc"].dropna()
            rows.append({"horizon": h, "model": name, "n_folds": len(auc),
                         "auc_mean": auc.mean(), "auc_min": auc.min(),
                         "rank_ic_mean": folds["rank_ic"].mean(),
                         "folds_auc_gt_0.5": int((auc > 0.5).sum())})

    return pd.DataFrame(rows).set_index(["horizon", "model"])


# ═══════════════════════════════════════════════════════════════
# Convenience: build everything from raw data
# ═══════════════════════════════════════════════════════════════

def build_ml_dataset(
    prices   : pd.DataFrame,
    returns  : pd.DataFrame,
    volume   : pd.DataFrame | None = None,
    label_mode    : str   = "cross_sectional",
    label_horizon : int   = DEFAULT_LABEL_HORIZON,
    label_quantile: float = 0.2,
    scale_window  : int   = 252,
    clip          : float | None = 5.0,
    robust        : bool  = True,
    keep_unlabelled: bool = False,
    extra_factors : bool  = False,
    sector_map    : dict[str, str] | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    End-to-end convenience function: prices/returns → (features, labels).

    Args:
        prices (pd.DataFrame): Adjusted close prices.
        returns (pd.DataFrame): Log returns.
        volume (pd.DataFrame | None): Volume panel. Defaults to None.
        label_mode (str): Label type. Defaults to "cross_sectional".
        label_horizon (int): Forward horizon in days. Defaults to
            ``DEFAULT_LABEL_HORIZON`` (21; it was 5, see the constant).
        label_quantile (float): Tail quantile for cross-sectional labels.
            Defaults to 0.2.
        scale_window (int): Lookback of the causal scaler. Defaults to 252.
        clip (float | None): Feature clip threshold; None disables clipping and
            the ``was_clipped`` column. Defaults to 5.0 (EDA section 8).
        robust (bool): Median/MAD scaling (True) or mean/std (False). Defaults
            to True.
        keep_unlabelled (bool): False (default): keep only rows that have a label,
            as before. True: keep every row, with a NaN label where there is none
            (the middle 60% of a cross-sectional label, and the last
            ``label_horizon`` dates). ``walk_forward_predict`` needs True: it must
            SCORE those rows too, or the out-of-sample signal would contain only
            the realised top and bottom quintile.
        extra_factors (bool): Add ``f_lowbeta`` and ``f_size_liq`` (see ``FeatureBuilder``).
        sector_map (dict[str, str] | None): Ticker -> sector; adds the sector-neutral
            factor twins (see ``FeatureBuilder``).

    Returns:
        tuple[pd.DataFrame, pd.Series]: (features, labels), both MultiIndex
            (date, ticker); ``labels.attrs["horizon"]`` records the horizon so the
            walk-forward functions can check the purge. With ``keep_unlabelled=False``
            rows with NaN labels are dropped; feature NaN from the warm-up period
            are kept (``walk_forward_validate`` and ``ModelTrainer`` ignore those rows).
    """
    fb = FeatureBuilder(scale_window=scale_window, clip=clip, robust=robust,
                        extra_factors=extra_factors, sector_map=sector_map)
    lb = LabelBuilder(horizon=label_horizon, mode=label_mode, quantile=label_quantile)

    features = fb.build(prices, returns, volume)
    labels   = lb.build(returns)

    if keep_unlabelled:
        labels = labels.reindex(features.index)
    else:
        # Align: keep only rows where both feature and label exist
        common_idx = features.index.intersection(labels.dropna().index)
        features   = features.loc[common_idx]
        labels     = labels.loc[common_idx]

    labels.attrs["horizon"] = label_horizon

    return features, labels