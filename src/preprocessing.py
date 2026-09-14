"""
Reusable preprocessing utilities.

"""

import numpy as np
import pandas as pd


def time_based_split(df: pd.DataFrame, train_end: str, val_end: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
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

    Returns:
        tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]: A tuple containing the
            train, validation, and test DataFrames.
    """
    train = df[df.index <= train_end]
    val = df[(df.index > train_end) & (df.index <= val_end)]
    test = df[df.index > val_end]
    
    return train, val, test


class RollingScaler:
    """
    Standardizes data using PAST statistics (rolling window) to prevent data leakage.

    Does not use full-sample mean or standard deviation. If full-sample is used,
    the standardized value at time `t` would be influenced by FUTURE data (`t' > t`)
    that was included in the overall mean/std calculation, causing look-ahead bias.
    """

    def __init__(self, window: int = 252):
        """
        Initializes the RollingScaler.

        Args:
            window (int, optional): The lookback window size in periods (e.g., 252
                for trading days in a year). Defaults to 252.
        """
        self.window = window

    def transform(self, x: pd.Series) -> pd.Series:
        """Applies the rolling standardization to a pandas Series.

        Args:
            x (pd.Series): The input time series data to be scaled.

        Returns:
            pd.Series: The standardized time series data. Returns NaN for the
                initial `window - 1` periods.
        """
        roll_mean = x.rolling(self.window, min_periods=self.window).mean()
        roll_std = x.rolling(self.window, min_periods=self.window).std()
        
        return (x - roll_mean) / roll_std


def naive_full_sample_scale(x: pd.Series) -> pd.Series:
    """
    INCORRECT method for time series scaling (for notebook comparison only).

    This function scales using the mean and standard deviation of the ENTIRE
    series, which introduces look-ahead bias in time series analysis.

    Args:
        x (pd.Series): The input time series data.

    Returns:
        pd.Series: The time series standardized using full-sample statistics.
    """
    return (x - x.mean()) / x.std()