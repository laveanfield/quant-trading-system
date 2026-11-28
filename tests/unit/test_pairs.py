"""Unit tests for src/strategies/pairs.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.strategies import pairs as pr


class TestSpreadAndHalfLife:
    """OLS spread estimation and Ornstein-Uhlenbeck half-life."""

    def test_estimate_spread_recovers_true_hedge_ratio(self, cointegrated_market):
        prices, _, _ = cointegrated_market
        train_end = str(prices.index[450].date())
        train_start = str(prices.index[20].date())
        hedge, spread = pr.estimate_spread(
            prices, "COINT_A", "COINT_B", start=train_start, end=train_end
        )
        assert hedge == pytest.approx(1.2, abs=0.1)
        assert len(spread) == len(prices)

    def test_half_life_mean_reverting_vs_non_reverting(self):
        rng = np.random.default_rng(10)
        n = 600
        # OU series with phi = 0.90 -> HL = -ln(2) / ln(0.90) ~= 6.58 days.
        ou = np.zeros(n)
        for t in range(1, n):
            ou[t] = 0.90 * ou[t - 1] + rng.normal(0.0, 0.05)
        hl = pr.half_life(pd.Series(ou))
        assert 3.0 < hl < 12.0

        # Explosive series (kappa > 0) -> NaN.
        explosive = pd.Series(1.02 ** np.arange(80))
        assert np.isnan(pr.half_life(explosive))

        # Alternating sign (kappa <= -1) -> NaN.
        oscillating = pd.Series([(-1.0) ** i for i in range(50)])
        assert np.isnan(pr.half_life(oscillating))


class TestScreeningAndSelection:
    """cointegration_table, select_pairs, specs_from_table, and screen_pairs."""

    def test_screening_recovers_cointegrated_pairs_and_honors_filters(self, cointegrated_market):
        prices, returns, sector_map = cointegrated_market
        train_end = str(prices.index[499].date())
        cluster_map = {
            "COINT_A": 1,
            "COINT_B": 1,
            "COINT_C": 2,
            "COINT_D": 2,
            "NOISE_1": 3,
        }  # NOISE_2 intentionally unmapped

        with pytest.raises(ValueError, match="cluster_map"):
            pr.cointegration_table(prices, returns, train_end, same_cluster_only=True)
        with pytest.raises(ValueError, match="sector_map"):
            pr.cointegration_table(prices, returns, train_end, same_sector_only=True)

        tbl = pr.cointegration_table(
            prices,
            returns,
            train_end=train_end,
            train_start=str(prices.index[10].date()),
            min_corr=0.3,
            sector_map=sector_map,
            same_sector_only=True,
            cluster_map=cluster_map,
            same_cluster_only=True,
            min_obs=200,
        )
        pair_set = set(zip(tbl["ticker_a"], tbl["ticker_b"]))
        assert ("COINT_A", "COINT_B") in pair_set
        assert ("COINT_C", "COINT_D") in pair_set
        assert ("NOISE_1", "NOISE_2") not in pair_set

        chosen = pr.select_pairs(tbl, fdr=0.05)
        assert chosen["selected"].any()
        specs_all = pr.specs_from_table(chosen[chosen["selected"]])
        specs_top1 = pr.specs_from_table(chosen[chosen["selected"]], max_pairs=1)
        assert len(specs_top1) == 1 and len(specs_all) >= 1

        # Empty table and disabled FDR / hedge filters.
        empty_sel = pr.select_pairs(tbl.iloc[:0])
        assert empty_sel.empty and "p_adj" in empty_sel.columns and "selected" in empty_sel.columns

        raw_sel = pr.select_pairs(tbl, fdr=None, min_hedge_ratio=None)
        assert raw_sel["pass_fdr"].all() and raw_sel["pass_hedge"].all()

        # High min_obs skips all pairs cleanly.
        empty_tbl = pr.cointegration_table(prices, returns, train_end=train_end, min_obs=10_000)
        assert empty_tbl.empty

        # screen_pairs end-to-end wrapper.
        screened = pr.screen_pairs(
            prices,
            returns,
            train_end=train_end,
            min_corr=0.3,
            sector_map=sector_map,
            same_sector_only=True,
            fdr=0.05,
        )
        assert any(s.ticker_a == "COINT_A" and s.ticker_b == "COINT_B" for s in screened)


class TestPairsStrategyAndBacktest:
    """PairsStrategy state machine, backtest_pair, pairs_summary, and stability_check."""

    @pytest.fixture
    def sample_spec(self) -> pr.PairSpec:
        return pr.PairSpec(
            ticker_a="COINT_A",
            ticker_b="COINT_B",
            hedge_ratio=1.2,
            spread_mean=0.2,
            spread_std=0.03,
            half_life_days=10.0,
            adf_pvalue=0.001,
            coint_pvalue=0.002,
            train_corr=0.95,
        )

    def test_strategy_validation_guards(self, sample_spec):
        with pytest.raises(ValueError, match="exit_z"):
            pr.PairsStrategy(sample_spec, entry_z=1.5, exit_z=2.0, stop_z=3.0)
        with pytest.raises(ValueError, match="lag"):
            pr.PairsStrategy(sample_spec, lag=0)
        with pytest.raises(ValueError, match="z_window"):
            pr.PairsStrategy(sample_spec, z_window=3)

    def test_state_machine_entries_exits_stop_cooldown_timeout_and_nan(self, sample_spec):
        strat = pr.PairsStrategy(sample_spec, entry_z=2.0, exit_z=0.5, stop_z=3.5, max_holding=3)
        idx = pd.bdate_range("2020-01-01", periods=15)
        # 0: NaN -> 0
        # 1: -2.5 -> enter long (+1)
        # 2: -1.5 -> hold (+1)
        # 3: -0.2 -> mean-reversion exit (0)
        # 4: +2.5 -> enter short (-1)
        # 5: +4.0 -> stop-loss exit (0) + cooling=True
        # 6: +2.5 -> still cooling (|z| >= entry_z), stay flat (0)
        # 7: +1.0 -> |z| < entry_z clears cooling (0)
        # 8: +2.2 -> re-enter short (-1)
        # 9..11: +1.8, +1.8, +1.8 -> hold 1, 2, 3 -> timeout exit on bar 11 (0) + cooling
        # 12: +0.0 -> clears cooling
        # 13: -4.0 -> beyond stop_z while flat -> must NOT enter (0)
        # 14: -2.2 -> enter long (+1)
        z = pd.Series(
            [np.nan, -2.5, -1.5, -0.2, 2.5, 4.0, 2.5, 1.0, 2.2, 1.8, 1.8, 1.8, 0.0, -4.0, -2.2],
            index=idx,
        )
        pos = strat.positions_from_z(z)
        expected = [0, 1, 1, 0, -1, 0, 0, 0, -1, -1, -1, 0, 0, 0, 1]
        np.testing.assert_array_equal(pos.to_numpy(), expected)

        # Rolling z_score excludes current bar from its own baseline.
        strat_roll = pr.PairsStrategy(sample_spec, z_window=10, lag=2)
        spread = pd.Series(
            np.linspace(0.0, 1.0, 25), index=pd.bdate_range("2020-01-01", periods=25)
        )
        z_roll = strat_roll.z_score(spread)
        assert z_roll.iloc[:10].isna().all()
        assert z_roll.iloc[10:].notna().all()
        sig = strat_roll.signals(spread)
        raw = strat_roll.raw_positions(spread)
        pd.testing.assert_series_equal(sig, raw.shift(2).fillna(0.0))

    def test_extract_trades_handles_flip_and_open_last_bar(self):
        idx = pd.bdate_range("2020-01-01", periods=6)
        pos = pd.Series([0.0, 1.0, 1.0, -1.0, 0.0, 1.0], index=idx)
        pnl = pd.Series([0.0, 0.01, 0.02, -0.01, -0.001, 0.005], index=idx)
        trades = pr._extract_trades(pos, pnl)
        assert len(trades) == 3
        assert trades[0]["dir"] == 1.0 and trades[0]["days"] == 2
        assert trades[1]["dir"] == -1.0 and trades[1]["pnl"] == pytest.approx(-0.011)
        assert trades[2]["dir"] == 1.0 and trades[2]["days"] == 1

    def test_backtest_pair_pairs_summary_and_stability_check(self, cointegrated_market):
        prices, returns, sector_map = cointegrated_market
        train_end = str(prices.index[449].date())
        val_start = str(prices.index[450].date())
        val_end = str(prices.index[-1].date())
        specs = pr.screen_pairs(
            prices,
            returns,
            train_end=train_end,
            min_corr=0.3,
            sector_map=sector_map,
            same_sector_only=True,
        )
        assert len(specs) >= 1

        # Frozen and rolling backtest_pair.
        res_frozen = pr.backtest_pair(
            prices, specs[0], pr.PairsStrategy(specs[0], entry_z=1.5), val_start, val_end
        )
        res_roll = pr.backtest_pair(
            prices,
            specs[0],
            pr.PairsStrategy(specs[0], entry_z=1.5, z_window=30),
            val_start,
            val_end,
        )
        assert res_frozen["max_drawdown"] <= 0.0
        assert len(res_roll["pnl"]) == len(res_frozen["pnl"])

        # pairs_summary with valid specs, missing ticker error, and empty list.
        summary = pr.pairs_summary(prices, specs, val_start, val_end, entry_z=1.5)
        assert len(summary) == len(specs)
        assert pr.pairs_summary(prices, [], val_start, val_end).empty

        bad_spec = pr.PairSpec("MISSING", "COINT_B", 1.0, 0.0, 1.0, 10.0, 0.01, 0.01, 0.9)
        err_df = pr.pairs_summary(prices, [bad_spec], val_start, val_end)
        assert "error" in err_df.columns

        # stability_check on full validation window and too-short window (< 60 obs).
        stab = pr.stability_check(prices, specs, start=val_start, end=val_end)
        assert np.isfinite(stab["adf_p_frozen"].iloc[0])
        assert np.isfinite(stab["drift_z"].iloc[0])

        short_stab = pr.stability_check(
            prices, specs, start=str(prices.index[-20].date()), end=None
        )
        assert short_stab["adf_p_frozen"].isna().all()


class TestPairsPortfolioAndWalkForward:
    """pair_weights, pairs_portfolio, and rolling_pairs."""

    def test_pairs_portfolio_frozen_rolling_and_empty(self, cointegrated_market):
        prices, returns, sector_map = cointegrated_market
        train_end = str(prices.index[449].date())
        val_start = str(prices.index[450].date())
        specs = pr.screen_pairs(
            prices,
            returns,
            train_end=train_end,
            min_corr=0.3,
            sector_map=sector_map,
            same_sector_only=True,
        )

        # Single pair weight normalization.
        pos = pd.Series([0.0, 1.0, -1.0], index=prices.index[:3])
        pw = pr.pair_weights(pos, specs[0], prices.columns)
        assert pw.iloc[1].abs().sum() == pytest.approx(1.0)
        assert pw.iloc[2].abs().sum() == pytest.approx(1.0)

        # Frozen and rolling window_mult / hold_mult portfolios.
        res = pr.pairs_portfolio(
            prices, specs, start=val_start, entry_z=1.5, window_mult=3.0, hold_mult=3.0, lag=2
        )
        assert res["weights"].shape == prices.shape
        assert (res["weights"].loc[:train_end] == 0.0).all().all()
        assert res["weights"].abs().sum(axis=1).max() <= 1.0 + 1e-12

        # Empty pair list returns an all-zero panel.
        empty_res = pr.pairs_portfolio(prices, [])
        assert (empty_res["weights"] == 0.0).all().all()

    def test_rolling_pairs_active_and_empty_windows(self, cointegrated_market):
        prices, returns, sector_map = cointegrated_market
        res = pr.rolling_pairs(
            prices,
            returns,
            formation=300,
            trading=100,
            max_pairs=5,
            first_trade=str(prices.index[350].date()),
            screen_kwargs={"min_corr": 0.3, "sector_map": sector_map, "same_sector_only": True},
            select_kwargs={"fdr": 0.05},
            entry_z=1.5,
        )
        assert res["weights"].shape == prices.shape
        assert not res["windows"].empty
        assert res["windows"]["n_selected"].sum() >= 1
        assert res["weights"].ne(0.0).any().any()

        # Impossible correlation filter -> no pair selected -> all-zero book.
        empty_wf = pr.rolling_pairs(
            prices,
            returns,
            formation=300,
            trading=200,
            screen_kwargs={"min_corr": 0.99999},
        )
        assert (empty_wf["weights"] == 0.0).all().all()
