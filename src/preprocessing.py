"""
Reusable preprocessing utilities.

"""

import numpy as np
import pandas as pd


def time_based_split(
    df: pd.DataFrame,
    train_end: str,
    val_end: str,
    embargo: int = 0
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Splits the dataset chronologically (not randomly).

    Data is split as follows:
    - Train: index <= train_end
    - Validation: train_end < index <= val_end
    - Test: index > val_end (strictly untouched until final evaluation)

    Args:
        df (pd.DataFrame): The input DataFrame to be split (must have a time-based index).
        train_end (str): The end date string for the training set (inclusive).
        val_end (str): The end date string for the validation set (inclusive).
        embargo (int, optional): Number of rows to drop from the start of the
            validation and test sets. Defaults to 0 (no embargo).

    Returns:
        tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]: A tuple containing the
            train, validation, and test DataFrames.
    """
    train = df[df.index <= train_end]
    val = df[(df.index > train_end) & (df.index <= val_end)]
    test = df[df.index > val_end]

    if embargo:
        val = val.iloc[embargo:]
        test = test.iloc[embargo:]

    return train, val, test


class RollingScaler:
    """
    Standardizes data using PAST statistics (rolling window) to prevent data leakage.
    """

    def __init__(
        self,
        window: int = 252,
        clip: float | None = None, 
        shift: bool = False
    ):
        """
        Initializes the RollingScaler.

        Args:
            window (int, optional): The lookback window size in periods (e.g., 252 for trading 
                days in a year). Defaults to 252.
            clip (float | None, optional): If set, clamp the output to [-clip, +clip]. This 
                bounds how much a single extreme day can dominate a gradient step WITHOUT 
                deleting the event from the return series itself. Defaults to None (no clipping).
            shift (bool, optional): If True, standardize using statistics from `t-window` to `t-1` 
                only, excluding the current observation. With the default False, an extreme value 
                inflates its own denominator and its z-score is capped by construction. 
                Defaults to False.
        """
        self.window = window
        self.clip = clip
        self.shift = shift

    def transform(self, x: pd.Series) -> pd.Series:
        """Applies the rolling standardization to a pandas Series.

        Args:
            x (pd.Series): The input time series data to be scaled.

        Returns:
            pd.Series: The standardized time series data. Returns NaN for the
                initial `window - 1` periods (`window` periods if `shift=True`).
        """
        rolling = x.rolling(self.window, min_periods=self.window)
        roll_mean, roll_std = rolling.mean(), rolling.std()

        if self.shift:
            roll_mean, roll_std = roll_mean.shift(1), roll_std.shift(1)

        z = (x - roll_mean) / roll_std

        return z.clip(-self.clip, self.clip) if self.clip is not None else z


class RobustRollingScaler:
    """
    Rolling standardization using the median and MAD instead of mean and std.
    """

    SCALE = 1.4826

    def __init__(
        self,
        window: int = 252,
        clip: float | None = None,
        shift: bool = False
    ):
        """
        Initializes the RobustRollingScaler.

        Args:
            window (int, optional): Lookback window size in periods. Defaults to 252.
            clip (float | None, optional): If set, clamp the output to [-clip, +clip]. 
                Defaults to None.
            shift (bool, optional): If True, standardize using median/MAD from `t-window` to `t-1` 
                only, excluding the current observation. With the default False, the current value 
                contributes to its own median/MAD — a much weaker effect than for RollingScaler 
                thanks to the 50% breakdown point, but still self-referential. Defaults to False.
        """
        self.window = window
        self.clip = clip
        self.shift = shift

    def transform(self, x: pd.Series) -> pd.Series:
        """
        Applies the robust rolling standardization to a pandas Series.

        Args:
            x (pd.Series): The input time series data to be scaled.

        Returns:
            pd.Series: The standardized time series data. Returns NaN for the initial `window - 1` periods
                (`window` periods if `shift=True`).
        """
        rolling = x.rolling(self.window, min_periods=self.window)
        roll_median = rolling.median()
        roll_mad = rolling.apply(lambda w: np.median(np.abs(w - np.median(w))), raw=True)

        if self.shift:
            roll_median, roll_mad = roll_median.shift(1), roll_mad.shift(1)

        z = (x - roll_median) / (self.SCALE * roll_mad)

        return z.clip(-self.clip, self.clip) if self.clip is not None else z


def naive_full_sample_scale(x: pd.Series) -> pd.Series:
    """
    INCORRECT method for time series scaling (for notebook comparison only).

    This function scales using the mean and standard deviation of the entire series, which 
    introduces look-ahead bias in time series analysis.

    Args:
        x (pd.Series): The input time series data.

    Returns:
        pd.Series: The time series standardized using full-sample statistics.
    """
    return (x - x.mean()) / x.std()