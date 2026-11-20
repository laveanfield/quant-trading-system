"""
tests/test_preprocessing.py
Chay: pytest tests/  (tu project root)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import pandas as pd

from src.data.preprocessing import RollingScaler, naive_full_sample_scale, time_based_split


def _sample_series(n=1000, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2015-01-01", periods=n)
    prices = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, n)))
    return pd.Series(np.log(prices[1:] / prices[:-1]), index=dates[1:])


def test_rolling_scaler_no_lookahead():
    series = _sample_series()
    roller = RollingScaler(window=252)
    full = roller.transform(series)
    cut = len(series) * 3 // 4
    trunc = roller.transform(series.iloc[:cut])
    diff = (full.iloc[:cut] - trunc).abs().max()
    assert diff < 1e-10, f"RollingScaler dang leak thong tin tuong lai, diff={diff}"


def test_naive_scaler_does_leak():
    """Test nay PHAI fail neu sau nay ai do vo tinh dung naive scaler thay RollingScaler
    o pipeline chinh -- giu lai test nay nhu mot 'canary' canh bao regression."""
    series = _sample_series()
    cut = len(series) * 3 // 4
    full = naive_full_sample_scale(series)
    trunc = naive_full_sample_scale(series.iloc[:cut])
    diff = (full.iloc[:cut] - trunc).abs().max()
    assert diff > 1e-6, "Naive scaler dang KHONG leak nhu ky vong -- kiem tra lai logic test"


def test_time_based_split_no_overlap():
    dates = pd.bdate_range("2015-01-01", periods=2500)
    df = pd.DataFrame({"x": range(len(dates))}, index=dates)
    train, val, test = time_based_split(df, train_end="2021-12-31", val_end="2023-12-31")
    assert train.index.max() < val.index.min()
    assert val.index.max() < test.index.min()
    assert len(train) + len(val) + len(test) == len(df)
