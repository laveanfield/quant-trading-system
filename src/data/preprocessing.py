"""Reusable time-series preprocessing and causal scaling utilities.

This module provides chronological dataset splitting and causal rolling scalers designed to prevent
look-ahead bias in financial and time-series modeling:

  * `time_based_split`: Chronological train/validation/test split with an
    optional embargo.
  * `RollingScaler`: Causal z-score from the rolling mean and standard
    deviation.
  * `RobustRollingScaler`: Causal z-score from the rolling median and MAD
    (50% breakdown point).
  * `rolling_median_mad`: Fast strided rolling median and MAD computation.
  * `naive_full_sample_scale`: Full-sample z-score kept only to demonstrate
    look-ahead bias.

Both scalers use past rows only, so a scaled value never changes when later
data are appended. With `shift=True`, they exclude the current row from its own
statistics (EDA section 8, Insight #1). They accept a `pd.Series` or a
`pd.DataFrame` whose columns are scaled independently, matching the feature
builder in `strategies/alpha.py`.
"""

import os
import warnings
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view


def time_based_split(
    df: pd.DataFrame,
    train_end: str,
    val_end: str,
    embargo: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Splits a time-indexed DataFrame chronologically into train, val, and test.

    Data is partitioned as follows:
      * Train: `index <= train_end`
      * Validation: `train_end < index <= val_end`
      * Test: `index > val_end` (strictly untouched until final evaluation)

    Non-overlapping indices are necessary but not sufficient. Any feature built
    from a lookback window of length `W` makes the first `W` rows of a split a
    function of the tail of the previous split, allowing information to cross a
    boundary that an index check declares clean. The `embargo` argument drops
    the first `embargo` rows of the validation and test sets to sever that link;
    set it to the longest feature window in use (e.g., `ROLLING_WINDOW`).

    Args:
        df (pd.DataFrame): Input DataFrame to be split (must have a time-based index).
        train_end (str): Inclusive end date string for the training set.
        val_end (str): Inclusive end date string for the validation set.
        embargo (int, optional): Number of rows to drop from the start of the validation and
            test sets. Defaults to 0.

    Returns:
        A tuple `(train, val, test)` of chronologically split DataFrames.

    Raises:
        ValueError: If `embargo` is not a non-negative integer or `train_end`
            is not strictly before `val_end`.
    """
    embargo = embargo or 0
    if int(embargo) != embargo or embargo < 0:
        raise ValueError(f"embargo must be a non-negative integer, got {embargo!r}")
    embargo = int(embargo)
    if pd.Timestamp(train_end) >= pd.Timestamp(val_end):
        raise ValueError(f"train_end ({train_end}) must be before val_end ({val_end})")

    train = df[df.index <= train_end]
    val = df[(df.index > train_end) & (df.index <= val_end)]
    test = df[df.index > val_end]

    if embargo:
        val = val.iloc[embargo:]
        test = test.iloc[embargo:]

    return train, val, test


# ///////////////////////////////////////////
# Rolling median / MAD
# ///////////////////////////////////////////


@contextmanager
def _quiet():
    """Silences RuntimeWarnings raised by NumPy median over NaN windows."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        yield


def _median_mad(
    x: np.ndarray,
    window: int,
    chunk: int = 400,
) -> tuple[np.ndarray, np.ndarray]:
    """Computes rolling median and MAD without input validation or warning locks.

    Internal helper designed to run safely inside worker threads.

    Args:
        x (np.ndarray): 1-D float NumPy array.
        window (int): Rolling window length in rows.
        chunk (int, optional): Number of windows processed per block. Defaults to 400.

    Returns:
        A tuple `(med, mad)` of 1-D NumPy arrays of the same length as `x`.
    """
    n = len(x)
    med = np.full(n, np.nan)
    mad = np.full(n, np.nan)
    if n < window:
        return med, mad

    windows = sliding_window_view(x, window)  # (n - window + 1, window), no copy
    for start in range(0, windows.shape[0], chunk):
        block = windows[start : start + chunk]
        m = np.median(block, axis=1)
        d = np.median(np.abs(block - m[:, None]), axis=1)
        rows = slice(window - 1 + start, window - 1 + start + len(m))
        med[rows], mad[rows] = m, d

    return med, mad


def rolling_median_mad(
    x: np.ndarray | pd.Series,
    window: int,
    chunk: int = 400,
) -> tuple[np.ndarray, np.ndarray]:
    """Computes the rolling median and median absolute deviation (MAD).

    Calculates statistics over the `window` rows ending at each row (including
    the current row). Produces the same values as `Series.rolling(window).median()`
    and `Series.rolling(window).apply(lambda w: np.median(np.abs(w - np.median(w))), raw=True)`
    (any window containing a NaN yields NaN), but runs roughly 3x faster by
    operating on a strided window view in C across row chunks.

    Args:
        x (np.ndarray | pd.Series): 1-D float array or Series.
        window (int): Window length in rows.
        chunk (int, optional): Number of rows per processing block, bounding temporary memory
            to `chunk * window` floats. Defaults to 400.

    Returns:
        A tuple `(median, mad)` of 1-D NumPy arrays with the same length as `x`,
        containing NaN for the first `window - 1` rows. The MAD is unscaled
        (not multiplied by 1.4826).

    Raises:
        ValueError: If `x` is not 1-D, `window` is not a positive integer, or
            `chunk` is less than 1.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != 1:
        raise ValueError(f"x must be 1-D, got shape {x.shape}")
    if int(window) != window or window < 1:
        raise ValueError(f"window must be a positive integer, got {window!r}")
    if int(chunk) != chunk or chunk < 1:
        raise ValueError(f"chunk must be a positive integer, got {chunk!r}")
    with _quiet():
        return _median_mad(x, int(window), int(chunk))


# ///////////////////////////////////////////
# Scalers
# ///////////////////////////////////////////


class _CausalScaler:
    """Base class for causal rolling window scalers.

    Encapsulates argument validation, `Series`/`DataFrame` dispatch, multithreaded
    column execution, and the final `(x - centre) / scale` transformation with
    optional shifting and clipping. Subclasses only need to implement
    `_centre_scale`.

    Args:
        window (int, optional): Lookback window size in periods (e.g., 252 trading days
            in a year). Defaults to 252.
        clip (float | None, optional): If set, clamps the output to `[-clip, +clip]`.
            This bounds how much a single extreme day can dominate a gradient step without
            deleting the event from the return series itself. Defaults to None (no clipping).
        shift (bool, optional): If True, standardizes using statistics from `t - window`
            to `t - 1` only, excluding the current observation. When False, the current
            value contributes to its own statistics, so an extreme value inflates its own
            denominator and caps its z-score by construction. Defaults to False.
        n_jobs (int | None, optional): Number of worker threads used when scaling a
            DataFrame (one column per task, as NumPy and pandas kernels release the GIL).
            `1` or `None` runs serially; `-1` uses all available CPU cores. Defaults to 1.

    Raises:
        ValueError: If `window` is not an integer >= 2, `clip` is not
            positive, or `n_jobs` is not a positive integer, -1, or None.
    """

    def __init__(
        self,
        window: int = 252,
        clip: float | None = None,
        shift: bool = False,
        n_jobs: int | None = 1,
    ) -> None:
        if int(window) != window or window < 2:
            raise ValueError(f"window must be an integer >= 2, got {window!r}")
        if clip is not None and not clip > 0:
            raise ValueError(f"clip must be positive or None, got {clip!r}")
        if n_jobs is not None and (int(n_jobs) != n_jobs or n_jobs == 0 or n_jobs < -1):
            raise ValueError(f"n_jobs must be a positive integer, -1 or None, got {n_jobs!r}")
        self.window = int(window)
        self.clip = clip
        self.shift = bool(shift)
        self.n_jobs = n_jobs

    def __repr__(self) -> str:
        return f"{type(self).__name__}(window={self.window}, clip={self.clip}, shift={self.shift})"

    def _centre_scale(self, x: pd.Series) -> tuple[pd.Series, pd.Series]:
        """Computes rolling centre and scale over `window` rows ending at `t`.

        Args:
            x (pd.Series): Input 1-D time series.

        Returns:
            A tuple `(centre, scale)` of Series containing NaN until a full
            window is available.

        Raises:
            NotImplementedError: Always, unless overridden by a subclass.
        """
        raise NotImplementedError

    def _scale_series(self, x: pd.Series) -> pd.Series:
        """Standardizes a single Series using rolling centre and scale."""
        centre, scale = self._centre_scale(x)
        if self.shift:
            centre, scale = centre.shift(1), scale.shift(1)
        # A flat window has scale 0 -> produce NaN rather than +-inf.
        z = (x - centre) / scale.where(scale > 0)
        return z.clip(-self.clip, self.clip) if self.clip is not None else z

    def _workers(self, n_tasks: int) -> int:
        """Resolves the effective number of worker threads for `n_tasks`."""
        k = (os.cpu_count() or 1) if self.n_jobs == -1 else (self.n_jobs or 1)
        return max(1, min(k, n_tasks))

    def transform(self, x: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
        """Applies causal rolling standardization to a Series or DataFrame.

        Every column of a DataFrame is scaled independently against its own past.
        Rows must represent consecutive observations: a NaN inside a window
        causes the output to remain NaN for as long as that NaN stays inside the
        window (drop empty rows beforehand, as `FeatureBuilder` does).

        Args:
            x (pd.Series | pd.DataFrame): Time series data to be scaled, ordered from
                oldest to newest row.

        Returns:
            Standardized data with the same type, index, and columns as `x`.
            Contains NaN for the first `window - 1` rows (`window` rows if
            `shift=True`) and wherever the rolling scale is zero.

        Raises:
            TypeError: If `x` is neither a `pd.Series` nor a `pd.DataFrame`.
        """
        if isinstance(x, pd.Series):
            with _quiet():
                return self._scale_series(x)
        if not isinstance(x, pd.DataFrame):
            raise TypeError(f"x must be a pandas Series or DataFrame, got {type(x).__name__}")

        columns = [x.iloc[:, j] for j in range(x.shape[1])]
        workers = self._workers(len(columns))
        # Single warning filter across threads since catch_warnings is global.
        with _quiet():
            if workers > 1:
                with ThreadPoolExecutor(workers) as pool:
                    parts = list(pool.map(self._scale_series, columns))
            else:
                parts = [self._scale_series(c) for c in columns]
        out = pd.concat(parts, axis=1) if parts else pd.DataFrame(index=x.index)
        out.columns = x.columns

        return out


class RollingScaler(_CausalScaler):
    """Standardizes data using causal rolling mean and standard deviation.

    Avoids full-sample statistics so that the standardized value at time `t` is
    never influenced by future observations (`t' > t`), preventing look-ahead
    bias. The first `window - 1` outputs are NaN (`window` when `shift=True`).
    """

    def _centre_scale(self, x: pd.Series) -> tuple[pd.Series, pd.Series]:
        """Computes the rolling mean and sample standard deviation."""
        roll = x.rolling(self.window, min_periods=self.window)
        return roll.mean(), roll.std()


class RobustRollingScaler(_CausalScaler):
    """Standardizes data using causal rolling median and consistent MAD.

    The mean and standard deviation of a rolling window are heavily distorted by
    outliers: a single market crash day inflates the denominator and shifts the
    centre for the entire subsequent window, compressing normal observations.
    The median and median absolute deviation (MAD) have a 50% breakdown point
    and remain stable in the presence of outliers.

    The raw MAD is multiplied by `SCALE` (1.4826) for consistency with the
    normal distribution, ensuring outputs are directly comparable to standard
    z-scores from `RollingScaler`. With `shift=False`, the current observation
    still contributes to its own median/MAD—a much weaker self-referential
    effect than in `RollingScaler`, but eliminated completely with `shift=True`.

    Attributes:
        SCALE (float): Normal-consistency factor (1.4826) applied to the raw MAD.
    """

    SCALE: float = 1.4826

    def _centre_scale(self, x: pd.Series) -> tuple[pd.Series, pd.Series]:
        """Computes the rolling median and normal-consistent MAD."""
        med, mad = _median_mad(x.to_numpy(dtype=float), self.window)
        return (
            pd.Series(med, index=x.index),
            pd.Series(self.SCALE * mad, index=x.index),
        )


def naive_full_sample_scale(x: pd.Series) -> pd.Series:
    """Standardizes a Series using full-sample statistics (has look-ahead bias).

    WARNING: This function is intentionally incorrect for causal time-series
    modeling and is retained strictly for educational/notebook comparisons.
    Scaling with the entire sample's mean and standard deviation leaks future
    information (`t' > t`) into every historical timestamp `t`.

    Args:
        x (pd.Series): Input time series data.

    Returns:
        The time series standardized using full-sample mean and standard
        deviation.
    """
    return (x - x.mean()) / x.std()
