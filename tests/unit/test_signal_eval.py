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


class TestQuantilesComparisonAndStoreGuards:
    """Covers quantile portfolios, compare_signals, random_scores, and signal_store guards."""

    def test_quantile_weights_returns_compare_and_random_scores(self):
        ret = _toy_returns(n_days=100, n_tickers=10, seed=19)
        rng = np.random.default_rng(21)
        score = pd.DataFrame(rng.normal(size=ret.shape), index=ret.index, columns=ret.columns)

        # All-zero weights short-circuit in _hold_between_rebalances and evaluate_weights.
        zeros = pd.DataFrame(0.0, index=ret.index, columns=ret.columns)
        pd.testing.assert_frame_equal(se._hold_between_rebalances(zeros, rebalance=5), zeros)
        ev_zero = se.evaluate_weights(zeros, ret, splits={"all": (None, None)})
        assert np.isnan(ev_zero.loc["all", "sharpe"])

        # Quantile portfolios.
        qw = se.quantile_weights(score, n_q=5, rebalance=5)
        assert set(qw) == {1, 2, 3, 4, 5}
        qret = se.quantile_portfolio_returns(score, ret, n_q=5, rebalance=5)
        assert list(qret.columns) == ["Q1", "Q2", "Q3", "Q4", "Q5"]

        # default_splits with and without test.
        sp_no_test = se.default_splits(include_test=False, start="2016-01-01")
        sp_with_test = se.default_splits(include_test=True)
        assert set(sp_no_test) == {"train", "val"} and sp_no_test["train"][0] == "2016-01-01"
        assert set(sp_with_test) == {"train", "val", "test"}

        # sharpe_ci short/flat series and all-flat bootstrap branch.
        assert np.isnan(se.sharpe_ci(pd.Series([0.01, 0.02]))["sharpe"])
        assert np.isnan(se.sharpe_ci(pd.Series([0.0] * 10))["sharpe"])
        mostly_zero = pd.Series([0.0] * 40 + [0.01])
        ci_b = se.sharpe_ci(mostly_zero, n_boot=5, block=1, seed=0)
        assert "boot_lo" in ci_b and "boot_hi" in ci_b

        # evaluate_signal with open-ended split and purge=False.
        ev_open = se.evaluate_signal(
            score, ret, horizon=5, splits={"all": (None, None)}, purge=False
        )
        assert "mean_ic" in ev_open.columns

        # compare_signals combining scores and weight panels + random_scores NaN mask.
        score_with_nan = score.copy()
        score_with_nan.iloc[:5, 0] = np.nan
        rand_s = se.random_scores(score_with_nan, seed=99)
        assert rand_s.iloc[:5, 0].isna().all()
        assert rand_s.iloc[5:, 0].notna().all()

        w_book = se.long_short_weights(score, q=0.2, rebalance=5)
        comp = se.compare_signals(
            scores={"sig": score, "rand": rand_s},
            ret=ret,
            weights={"book": w_book},
            splits={"all": (str(ret.index[0].date()), str(ret.index[-1].date()))},
        )
        assert set(comp.index.get_level_values("signal")) == {"sig", "rand", "book"}

    def test_signal_store_validation_listing_and_errors(self, tmp_path):
        ret = _toy_returns(n_days=20, n_tickers=4)
        # Empty / missing directory listing and missing selection.
        assert store.list_signals(tmp_path / "missing").empty
        with pytest.raises(FileNotFoundError, match="not found"):
            store.load_selection(tmp_path)

        with pytest.raises(ValueError, match="letters or digits"):
            store.slugify("!!!")
        with pytest.raises(ValueError, match="kind must be"):
            store.save_signal(
                "s", ret, kind="bad", use_test=False, family="f", source="t", directory=tmp_path
            )
        with pytest.raises(ValueError, match="non-empty DataFrame"):
            store.save_signal(
                "s",
                ret.iloc[:0],
                kind="score",
                use_test=False,
                family="f",
                source="t",
                directory=tmp_path,
            )
        with pytest.raises(TypeError, match="DatetimeIndex"):
            store.save_signal(
                "s",
                ret.reset_index(drop=True),
                kind="score",
                use_test=False,
                family="f",
                source="t",
                directory=tmp_path,
            )
        with pytest.raises(ValueError, match="sorted"):
            store.save_signal(
                "s",
                ret.iloc[::-1],
                kind="score",
                use_test=False,
                family="f",
                source="t",
                directory=tmp_path,
            )
        dup_cols = ret.copy()
        dup_cols.columns = ["A", "A", "B", "C"]
        with pytest.raises(ValueError, match="duplicate ticker"):
            store.save_signal(
                "s",
                dup_cols,
                kind="score",
                use_test=False,
                family="f",
                source="t",
                directory=tmp_path,
            )
        inf_df = ret.copy()
        inf_df.iloc[0, 0] = np.inf
        with pytest.raises(ValueError, match="infinite"):
            store.save_signal(
                "s",
                inf_df,
                kind="score",
                use_test=False,
                family="f",
                source="t",
                directory=tmp_path,
            )
        with pytest.raises(ValueError, match="no active rows"):
            store.save_signal(
                "s",
                ret * 0.0,
                kind="weights",
                use_test=False,
                family="f",
                source="t",
                directory=tmp_path,
            )

        # Save weights signal with numpy/Timestamp metadata + list_signals / load_signals.
        store.save_signal(
            "Pair Book",
            ret,
            kind="weights",
            use_test=False,
            family="pairs",
            source="test",
            headline=True,
            directory=tmp_path,
            n_cfg=np.int64(3),
            stamp=pd.Timestamp("2020-01-02"),
        )
        # Re-saving same exact name overwrites cleanly; colliding distinct name raises.
        store.save_signal(
            "Pair Book",
            ret,
            kind="weights",
            use_test=False,
            family="pairs",
            source="test",
            directory=tmp_path,
        )
        with pytest.raises(ValueError, match="would overwrite"):
            store.save_signal(
                "pair-book",
                ret,
                kind="weights",
                use_test=False,
                family="pairs",
                source="test",
                directory=tmp_path,
            )

        # Listing skips selected.json; load_signals loads everything.
        store.save_selection(["Pair Book"], use_test=False, directory=tmp_path)
        listed = store.list_signals(tmp_path)
        assert list(listed.index) == ["Pair Book"]
        loaded_all = store.load_signals(directory=tmp_path)
        assert "Pair Book" in loaded_all

        # Missing signal & name mismatch on load.
        with pytest.raises(FileNotFoundError, match="no signal named"):
            store.load_signal("does_not_exist", directory=tmp_path)
        with pytest.raises(ValueError, match="holds the signal"):
            store.load_signal("pair-book", directory=tmp_path)
