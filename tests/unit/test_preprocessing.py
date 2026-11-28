"""Unit tests for src/data/preprocessing.py (splits, causal scalers, rolling median/MAD)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.preprocessing import (
    RobustRollingScaler,
    RollingScaler,
    _CausalScaler,
    naive_full_sample_scale,
    rolling_median_mad,
    time_based_split,
)


def _sample_series(n: int = 400, seed: int = 0) -> pd.Series:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2015-01-01", periods=n)
    prices = 100.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, n)))
    return pd.Series(np.log(prices[1:] / prices[:-1]), index=dates[1:])


class TestTimeBasedSplit:
    """Chronological train / validation / test split with optional embargo."""

    def test_no_overlap_and_partition_completeness(self):
        dates = pd.bdate_range("2015-01-01", periods=2500)
        df = pd.DataFrame({"x": range(len(dates))}, index=dates)
        train, val, test = time_based_split(df, train_end="2021-12-31", val_end="2023-12-31")
        assert train.index.max() < val.index.min()
        assert val.index.max() < test.index.min()
        assert len(train) + len(val) + len(test) == len(df)

    def test_embargo_drops_leading_rows_from_val_and_test(self):
        dates = pd.bdate_range("2018-01-01", periods=1000)
        df = pd.DataFrame({"x": range(len(dates))}, index=dates)
        tr0, va0, te0 = time_based_split(
            df, train_end="2019-12-31", val_end="2020-12-31", embargo=0
        )
        tr, va, te = time_based_split(df, train_end="2019-12-31", val_end="2020-12-31", embargo=15)
        assert len(tr) == len(tr0)
        assert len(va) == len(va0) - 15
        assert len(te) == len(te0) - 15
        assert va.index[0] == va0.index[15]
        assert te.index[0] == te0.index[15]

    @pytest.mark.parametrize(
        "kwargs, match",
        [
            ({"embargo": -1}, "embargo"),
            ({"embargo": 1.5}, "embargo"),
            ({"train_end": "2021-12-31", "val_end": "2021-12-31"}, "before val_end"),
            ({"train_end": "2022-01-01", "val_end": "2021-12-31"}, "before val_end"),
        ],
    )
    def test_invalid_arguments_raise(self, kwargs, match):
        dates = pd.bdate_range("2019-01-01", periods=20)
        df = pd.DataFrame({"x": range(20)}, index=dates)
        params = {"train_end": "2019-01-10", "val_end": "2019-01-20", **kwargs}
        with pytest.raises(ValueError, match=match):
            time_based_split(df, **params)


class TestRollingMedianMad:
    """Fast strided rolling median and MAD."""

    def test_matches_pandas_across_chunks_and_short_input(self):
        x = pd.Series(np.random.default_rng(7).normal(size=120))
        med, mad = rolling_median_mad(x, window=15, chunk=11)
        np.testing.assert_allclose(med, x.rolling(15).median(), equal_nan=True)
        expected_mad = x.rolling(15).apply(lambda w: np.median(np.abs(w - np.median(w))), raw=True)
        np.testing.assert_allclose(mad, expected_mad, equal_nan=True)

        short_med, short_mad = rolling_median_mad(np.arange(4.0), window=10)
        assert np.isnan(short_med).all() and np.isnan(short_mad).all()

    @pytest.mark.parametrize(
        "arr, window, chunk, match",
        [
            (np.ones((4, 2)), 3, 10, "1-D"),
            (np.ones(10), 0, 10, "window"),
            (np.ones(10), 2.5, 10, "window"),
            (np.ones(10), 3, 0, "chunk"),
            (np.ones(10), 3, 1.5, "chunk"),
        ],
    )
    def test_validation_guards(self, arr, window, chunk, match):
        with pytest.raises(ValueError, match=match):
            rolling_median_mad(arr, window=window, chunk=chunk)


class TestCausalScalers:
    """RollingScaler, RobustRollingScaler, and naive_full_sample_scale canary."""

    @pytest.mark.parametrize("scaler_cls", [RollingScaler, RobustRollingScaler])
    @pytest.mark.parametrize("shift", [False, True])
    def test_no_lookahead_for_series(self, scaler_cls, shift):
        series = _sample_series(n=400)
        scaler = scaler_cls(window=60, shift=shift, clip=5.0)
        full = scaler.transform(series)
        cut = len(series) * 3 // 4
        trunc = scaler.transform(series.iloc[:cut])
        diff = (full.iloc[:cut] - trunc).abs().max()
        assert diff < 1e-10
        assert full.dropna().abs().max() <= 5.0
        assert scaler_cls.__name__ in repr(scaler)

    def test_naive_scaler_does_leak_canary(self):
        series = _sample_series(n=400)
        cut = len(series) * 3 // 4
        full = naive_full_sample_scale(series)
        trunc = naive_full_sample_scale(series.iloc[:cut])
        diff = (full.iloc[:cut] - trunc).abs().max()
        assert diff > 1e-6

    def test_dataframe_serial_and_multithreaded_match(self, synthetic_market):
        _, returns, _ = synthetic_market
        sub = returns.iloc[:150, :4]
        serial = RobustRollingScaler(window=30, shift=True, clip=5.0, n_jobs=1).transform(sub)
        threaded = RobustRollingScaler(window=30, shift=True, clip=5.0, n_jobs=2).transform(sub)
        all_cores = RollingScaler(window=30, shift=True, n_jobs=-1).transform(sub)

        pd.testing.assert_frame_equal(serial, threaded)
        assert all_cores.shape == sub.shape
        assert all_cores.iloc[:30].isna().all().all()

        empty = pd.DataFrame(index=sub.index)
        out_empty = RollingScaler(window=10).transform(empty)
        assert out_empty.empty and out_empty.index.equals(sub.index)

    def test_validation_and_base_class_guards(self):
        with pytest.raises(ValueError, match="window"):
            RollingScaler(window=1)
        with pytest.raises(ValueError, match="clip"):
            RollingScaler(window=10, clip=0.0)
        with pytest.raises(ValueError, match="n_jobs"):
            RollingScaler(window=10, n_jobs=0)
        with pytest.raises(ValueError, match="n_jobs"):
            RollingScaler(window=10, n_jobs=-2)
        with pytest.raises(TypeError, match="Series or DataFrame"):
            RollingScaler(window=10).transform([1.0, 2.0, 3.0])  # type: ignore[arg-type]
        with pytest.raises(NotImplementedError):
            _CausalScaler(window=10).transform(pd.Series(np.arange(20.0)))
