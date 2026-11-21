"""Tests for cross-strategy signal evaluation and persistence."""

import numpy as np
import pandas as pd
import pytest

from src.evaluation import signal_eval as se
from src.evaluation import signal_store as store
from src.factors import factors as fx


def _toy_returns(n_days: int = 120, n_tickers: int = 10, seed: int = 7) -> pd.DataFrame:
    """Generates a deterministic log-return panel."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=n_days)
    cols = [f"T{i:02d}" for i in range(n_tickers)]
    return pd.DataFrame(rng.normal(0.0002, 0.015, (n_days, n_tickers)), index=idx, columns=cols)


class TestWeightConstruction:
    """Tests for rebalance anchoring and long-short weight construction."""

    def test_hold_between_rebalances_anchors_to_first_active_row(self):
        idx = pd.bdate_range("2020-01-01", periods=10)
        # 3 warm-up zero rows, first active weight on row index 3 (not divisible by 5).
        scores = pd.DataFrame(np.nan, index=idx, columns=list("ABCDE"))
        scores.iloc[3:] = np.arange(5, dtype=float)
        w = se.long_short_weights(scores, q=0.2, rebalance=5)

        assert (w.iloc[:3] == 0.0).all().all()
        assert w.iloc[3].ne(0.0).any(), "signal must enter immediately on its first active date"
        pd.testing.assert_series_equal(w.iloc[3], w.iloc[7], check_names=False)

    def test_long_short_weights_validates_q_and_requires_two_legs(self):
        idx = pd.bdate_range("2020-01-01", periods=4)
        scores = pd.DataFrame(
            [[1.0, 2.0, np.nan, np.nan, np.nan], [1.0, 2.0, 3.0, 4.0, 5.0]],
            index=idx[:2],
            columns=list("ABCDE"),
        )
        with pytest.raises(ValueError, match="q must be"):
            se.long_short_weights(scores, q=0.0)
        with pytest.raises(ValueError, match="q must be"):
            se.long_short_weights(scores, q=0.6)

        w = se.long_short_weights(scores, q=0.2, rebalance=1)
        # With only 2 valid names and q=0.2, bottom leg (<=0.2) is empty -> stay flat.
        assert (w.iloc[0] == 0.0).all()
        assert w.iloc[1].sum() == pytest.approx(0.0)
        assert w.iloc[1].abs().sum() == pytest.approx(2.0)


class TestBoundaryAndPurge:
    """Tests for split-boundary cost accounting and non-double-purged IC windows."""

    def test_evaluate_weights_preserves_entry_and_boundary_turnover(self):
        ret = _toy_returns(n_days=80, n_tickers=10)
        scores = pd.DataFrame(
            np.tile(np.arange(10.0), (80, 1)), index=ret.index, columns=ret.columns
        )
        # Flip rankings sharply right on the last day of train so val day 1 incurs a full swap.
        train_end = str(ret.index[49].date())
        scores.iloc[:10] = np.nan
        scores.iloc[49] = -np.arange(10.0)

        w = se.long_short_weights(scores, q=0.2, rebalance=1)
        splits = {"train": (ret.index[11], train_end), "val": (ret.index[50], ret.index[-1])}
        ev = se.evaluate_weights(w, ret, splits=splits, cost_bps=10.0)

        # Accounting identity must hold exactly within each split:
        # mean_net * 252 == mean_gross * 252 - turnover_ann * (cost_bps / 1e4).
        for sp in ("train", "val"):
            gross = se.portfolio_returns(w, ret).loc[splits[sp][0] : splits[sp][1]]
            to_full = se.turnover(w).reindex(ret.index).fillna(0.0)
            net_full = se.net_returns(se.portfolio_returns(w, ret), to_full, cost_bps=10.0)
            net_slice = net_full.loc[splits[sp][0] : splits[sp][1]]

            assert ev.loc[sp, "sharpe_net"] == pytest.approx(
                se.sharpe_ci(net_slice)["sharpe"], rel=1e-10
            )
            lhs = float(net_slice.mean() * 252)
            rhs = float(ev.loc[sp, "ret_ann"] - ev.loc[sp, "turnover_ann"] * 10.0 / 1e4)
            assert lhs == pytest.approx(rhs, abs=1e-12)
            # Val day 1 must pay the full rebalance turnover from train_end (4.0 on L/S book).
            if sp == "val":
                assert to_full.shift(1).loc[ret.index[50]] == pytest.approx(4.0)
                assert gross.index[0] == ret.index[50]

    def test_evaluate_signal_does_not_double_purge(self):
        ret = _toy_returns(n_days=120, n_tickers=10)
        rng = np.random.default_rng(11)
        scores = pd.DataFrame(rng.normal(size=ret.shape), index=ret.index, columns=ret.columns)
        horizon = 10
        train_end = str(ret.index[59].date())
        val_end = str(ret.index[-1].date())
        splits = {
            "train": (ret.index[0], train_end),
            "val": (ret.index[60], val_end),
        }

        ev = se.evaluate_signal(scores, ret, horizon=horizon, q=0.2, rebalance=5, splits=splits)
        ic = fx.information_coefficient(scores, fx.forward_returns(ret, horizon))
        expected_splits = fx.split_dates(ret.index, train_end, val_end, horizon=horizon)

        for sp in ("train", "val"):
            expected = fx.ic_summary(ic.reindex(expected_splits[sp]).dropna(), horizon=horizon)
            assert ev.loc[sp, "mean_ic"] == pytest.approx(expected["mean_ic"])
            assert ev.loc[sp, "ic_t_stat"] == pytest.approx(expected["ic_t_stat"])


class TestRiskAndPersistenceEdgeCases:
    """Tests for sparse bootstrap Sharpe CI, constant market CAPM, and signal_store guards."""

    def test_sharpe_ci_sparse_bootstrap_and_constant_market_capm(self):
        # Mostly zero returns so some bootstrap blocks are identically zero.
        r = pd.Series([0.0] * 55 + [0.02, -0.01, 0.015, -0.005, 0.01])
        ci = se.sharpe_ci(r, n_boot=200, block=10, seed=42)
        assert np.isfinite(ci["boot_lo"])
        assert np.isfinite(ci["boot_hi"])
        assert ci["boot_lo"] <= ci["boot_hi"]

        idx = pd.bdate_range("2020-01-01", periods=40)
        flat_mkt = pd.Series(0.0, index=idx)
        strat = pd.Series(np.linspace(-0.01, 0.01, 40), index=idx)
        capm = se.capm_alpha(strat, flat_mkt)
        assert all(np.isnan(v) for v in capm.values())

    def test_signal_store_roundtrip_and_reserved_name(self, tmp_path):
        ret = _toy_returns(n_days=20, n_tickers=4)
        store.save_signal(
            "demo signal",
            ret,
            kind="score",
            use_test=False,
            family="factors",
            source="test",
            directory=tmp_path,
        )
        loaded, meta = store.load_signal("demo signal", directory=tmp_path)
        pd.testing.assert_frame_equal(loaded, ret, check_freq=False)
        assert meta["use_test"] is False

        with pytest.raises(ValueError, match="reserved"):
            store.save_signal(
                "selected",
                ret,
                kind="score",
                use_test=False,
                family="factors",
                source="test",
                directory=tmp_path,
            )

        store.save_selection(["demo signal"], use_test=False, directory=tmp_path)
        sel = store.load_selection(directory=tmp_path)
        assert sel["selected"] == ["demo signal"]
