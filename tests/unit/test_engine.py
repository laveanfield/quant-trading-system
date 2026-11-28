"""Tests for the backtest engine, tear sheet, sensitivity tables, and sleeve allocation."""

import numpy as np
import pandas as pd
import pytest

from src.backtest import engine as eng


def _toy_panel(
    n_days: int = 30,
    n_tickers: int = 4,
    start: str = "2020-01-01",
    seed: int = 7,
) -> pd.DataFrame:
    """Builds a deterministic log-return panel."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, periods=n_days)
    cols = [f"A{i}" for i in range(n_tickers)]
    data = rng.normal(0.0005, 0.012, size=(n_days, n_tickers))
    return pd.DataFrame(data, index=idx, columns=cols)


class TestConfigAndInputs:
    """Validation guards for BacktestConfig, prepare_targets, and run_backtest inputs."""

    def test_config_rejects_invalid_bool_nan_inf_and_bounds(self):
        with pytest.raises(ValueError, match="delay"):
            eng.BacktestConfig(delay=-1)
        with pytest.raises(ValueError, match="delay"):
            eng.BacktestConfig(delay=True)
        with pytest.raises(ValueError, match="rebalance_every"):
            eng.BacktestConfig(rebalance_every=0)
        with pytest.raises(ValueError, match="rebalance_every"):
            eng.BacktestConfig(rebalance_every=False)
        with pytest.raises(ValueError, match="cash_bps"):
            eng.BacktestConfig(cash_bps=np.nan)
        with pytest.raises(ValueError, match="fee_bps"):
            eng.BacktestConfig(fee_bps=np.inf)
        with pytest.raises(ValueError, match="leverage"):
            eng.BacktestConfig(leverage=0.0)
        with pytest.raises(ValueError, match="capital"):
            eng.BacktestConfig(capital=np.inf)
        with pytest.raises(ValueError, match="max_participation"):
            eng.BacktestConfig(capital=1e6, max_participation=1.5)
        with pytest.raises(ValueError, match="vol_window"):
            eng.BacktestConfig(vol_window=63.5)
        with pytest.raises(ValueError, match="vol_min"):
            eng.BacktestConfig(vol_min=25, vol_window=20)
        with pytest.raises(ValueError, match="capital"):
            eng.BacktestConfig(impact_coef=0.5)

    def test_prepare_targets_guards_inf_and_missing_tickers(self):
        ret = _toy_panel(10, 3)
        w_inf = pd.DataFrame(0.0, index=ret.index, columns=ret.columns)
        w_inf.iloc[2, 0] = np.inf
        with pytest.raises(ValueError, match="non-finite"):
            eng.prepare_targets(w_inf, ret)

        w_missing = pd.DataFrame({"UNKNOWN": 0.5}, index=ret.index)
        with pytest.raises(ValueError, match="no returns"):
            eng.prepare_targets(w_missing, ret)

        with pytest.raises(ValueError, match="leverage"):
            eng.prepare_targets(
                pd.DataFrame(0.2, index=ret.index, columns=ret.columns), ret, leverage=np.nan
            )

    def test_run_backtest_rejects_empty_unsorted_and_wipeout(self):
        ret = _toy_panel(10, 3)
        w = pd.DataFrame(0.25, index=ret.index, columns=ret.columns)
        with pytest.raises(ValueError, match="at least one"):
            eng.run_backtest(w, ret.iloc[:0])
        with pytest.raises(ValueError, match="sorted"):
            eng.run_backtest(w, ret.iloc[::-1])
        with pytest.raises(ValueError, match="empty"):
            eng.run_backtest({}, ret)

        ret_crash = ret.copy()
        ret_crash.iloc[3, :] = -10.0  # simple return ~ -1.0 -> full wipeout at leverage=2
        w_lev = pd.DataFrame(0.5, index=ret.index, columns=ret.columns)
        with pytest.raises(ValueError, match="wiped out"):
            eng.run_backtest(w_lev, ret_crash, eng.BacktestConfig(delay=0, leverage=2.0))


class TestReconciliationAndMetrics:
    """Tests for signal_eval parity, accounting identities, and initial drawdown anchor."""

    def test_research_check_matches_delayed_and_row0_entry(self):
        ret = _toy_panel(40, 4)
        splits = {
            "s1": (str(ret.index[0].date()), str(ret.index[19].date())),
            "s2": (str(ret.index[20].date()), str(ret.index[-1].date())),
        }

        # Case 1: weights start flat on row 0 (warm-up) -> exact parity without adjustment.
        w_flat = pd.DataFrame(0.0, index=ret.index, columns=ret.columns)
        w_flat.iloc[5:25] = [0.4, 0.2, -0.2, -0.4]
        w_flat.iloc[25:] = [0.2, 0.4, -0.4, -0.2]
        chk_flat = eng.research_check(w_flat, ret, splits=splits, cost_bps=5.0)
        assert chk_flat["max_abs_diff"].max() < 1e-14
        assert chk_flat.loc["s1", "sharpe_net_engine"] == pytest.approx(
            chk_flat.loc["s1", "sharpe_net_signal_eval"]
        )
        assert chk_flat.loc["s2", "sharpe_net_engine"] == pytest.approx(
            chk_flat.loc["s2", "sharpe_net_signal_eval"]
        )

        # Case 2: row 0 already carries non-zero weights -> signal_eval skips day-0 entry fee,
        # while sharpe_net_engine_adj adds only row-1 fee back on s1 and leaves s2 untouched.
        w_row0 = pd.DataFrame(0.25, index=ret.index, columns=ret.columns)
        chk_row0 = eng.research_check(w_row0, ret, splits=splits, cost_bps=10.0)
        assert (
            chk_row0.loc["s1", "sharpe_net_engine"] < chk_row0.loc["s1", "sharpe_net_signal_eval"]
        )
        assert chk_row0.loc["s1", "sharpe_net_engine_adj"] == pytest.approx(
            chk_row0.loc["s1", "sharpe_net_signal_eval"]
        )
        assert chk_row0.loc["s2", "sharpe_net_engine_adj"] == pytest.approx(
            chk_row0.loc["s2", "sharpe_net_signal_eval"]
        )

    def test_tear_sheet_aligns_turnover_participation_and_unfilled_with_costs(self):
        ret = _toy_panel(25, 2)
        w = pd.DataFrame(0.0, index=ret.index, columns=ret.columns)
        w.iloc[2:] = 0.5  # first trade executes at close of index[2] under delay=0
        adv = pd.DataFrame(1e6, index=ret.index, columns=ret.columns)
        # Capital=$10M, max_participation=0.1 -> max $100k/day = 1% NAV/day per asset.
        cfg = eng.BacktestConfig(
            capital=1e7,
            delay=0,
            drift=True,
            fee_bps=8.0,
            max_participation=0.1,
        )
        res = eng.run_backtest(w, ret, cfg, adv=adv)
        splits = {
            "first": (str(ret.index[0].date()), str(ret.index[12].date())),
            "second": (str(ret.index[13].date()), str(ret.index[-1].date())),
        }
        ts = eng.tear_sheet(res, ret, splits=splits)

        for name in ("first", "second"):
            assert ts.loc[name, "fee_bps_yr"] == pytest.approx(
                ts.loc[name, "turnover_ann"] * cfg.fee_bps, abs=1e-10
            )
        # Entry close (index[2]) had 98% of NAV still queued; must show up in live split "first".
        assert ts.loc["first", "part_max"] == pytest.approx(0.1)
        assert ts.loc["first", "unfilled_max"] > 0.9

    def test_max_drawdown_includes_day0_loss_across_tables(self):
        idx = pd.bdate_range("2020-01-01", periods=10)
        ret = pd.DataFrame(0.0, index=idx, columns=["A"])
        # Warm-up position at index[1] (delay=0); first live return at index[2] is -5%.
        ret.iloc[2, 0] = np.log(0.95)
        w = pd.DataFrame(0.0, index=idx, columns=["A"])
        w.iloc[1:] = 1.0

        res = eng.run_backtest(w, ret, eng.BacktestConfig.research(fee_bps=0.0))
        live_net = res.net[res.live]
        ts = eng.tear_sheet(res, ret, splits={"all": (str(idx[0].date()), str(idx[-1].date()))})
        yt = eng.yearly_table(live_net)
        st = eng.stress_table(
            live_net,
            ret,
            windows={"shock": (str(idx[2].date()), str(idx[5].date()))},
        )
        assert ts.loc["all", "max_dd"] == pytest.approx(-0.05)
        assert yt.loc[2020, "max_dd"] == pytest.approx(-0.05)
        assert st.loc["shock", "max_dd"] == pytest.approx(-0.05)
        assert abs(st.loc["shock", "max_dd"]) >= abs(st.loc["shock", "ret"])


class TestSimulationMechanicsAndSleeves:
    """Tests for rebalance_every, capacity gating, costs, sensitivities, and multi-sleeve books."""

    def test_rebalance_every_counts_all_grid_rebalances(self):
        ret = _toy_panel(20, 4)
        w = pd.DataFrame(0.0, index=ret.index, columns=ret.columns)
        w.iloc[2:] = 0.25  # constant target weights after row 2
        cfg = eng.BacktestConfig(delay=1, drift=True, rebalance_every=4, fee_bps=5.0)
        res = eng.run_backtest(w, ret, cfg)
        # Active rows start at index 3 (2 + delay=1); step 4 over 17 rows -> indices 3,7,11,15,19.
        assert res.diagnostics["n_rebalances"] == 5
        assert int((res.turnover > 1e-12).sum()) == 5

    def test_blocked_no_adv_and_borrow_financing_charges(self):
        idx = pd.bdate_range("2020-01-01", periods=6)
        ret = pd.DataFrame(0.0, index=idx, columns=["L", "S"])
        w = pd.DataFrame(
            {"L": [0.0, 1.5, 1.5, 1.5, 1.5, 1.5], "S": [0.0, -0.5, -0.5, -0.5, -0.5, -0.5]},
            index=idx,
        )
        adv = pd.DataFrame({"L": 1e9, "S": [np.nan, np.nan, np.nan, 1e9, 1e9, 1e9]}, index=idx)
        cfg = eng.BacktestConfig(
            capital=1e6,
            delay=0,
            drift=True,
            fee_bps=0.0,
            borrow_bps=252.0,
            cash_bps=0.0,
            financing_spread_bps=252.0,
        )
        res = eng.run_backtest(w, ret, cfg, adv=adv)
        assert res.diagnostics["blocked_no_adv"] > 0
        # Before S's ADV is available (shift(1) puts index[3] ADV on index[4]), L=1.5 owes cash.
        assert res.costs.loc[idx[2], "financing"] > 0.0
        # After S trades on index[4], short exposure of 0.5 pays borrow on index[5].
        assert res.costs.loc[idx[5], "borrow"] > 0.0

    def test_scale_sleeves_vs_combine_sleeves_and_crossing(self):
        ret = _toy_panel(20, 3)
        # 1) Internal crossing: opposing orders in A0 cancel before hitting the market.
        w_long = pd.DataFrame({"A0": 0.5, "A1": 0.5, "A2": 0.0}, index=ret.index)
        w_short = pd.DataFrame({"A0": -0.5, "A1": 0.0, "A2": 0.5}, index=ret.index)
        w_long.iloc[0] = 0.0
        w_short.iloc[0] = 0.0
        cfg = eng.BacktestConfig(delay=0, drift=True, fee_bps=10.0)
        res_cross = eng.run_backtest(
            eng.scale_sleeves({"s1": w_long, "s2": w_short}, {"s1": 0.5, "s2": 0.5}),
            ret,
            cfg,
        )
        assert res_cross.turnover.iloc[1] == pytest.approx(0.50)

        # 2) Separate rebalance calendars: when s2 moves A2 at row 10, scale_sleeves leaves
        # drifted s1 (A0, A1) untouched, whereas combine_sleeves forces s1 back to target too.
        w_core = pd.DataFrame({"A0": 0.5, "A1": 0.5, "A2": 0.0}, index=ret.index)
        w_sat = pd.DataFrame({"A0": 0.0, "A1": 0.0, "A2": 0.5}, index=ret.index)
        w_core.iloc[0] = 0.0
        w_sat.iloc[0] = 0.0
        w_sat.iloc[10:, 2] = 0.25

        scaled = eng.scale_sleeves({"core": w_core, "sat": w_sat}, {"core": 0.5, "sat": 0.5})
        combined = eng.combine_sleeves({"core": w_core, "sat": w_sat}, {"core": 0.5, "sat": 0.5})
        res_s = eng.run_backtest(scaled, ret, cfg)
        res_c = eng.run_backtest(combined, ret, cfg)

        assert res_s.trades.iloc[10][["A0", "A1"]].abs().sum() == 0.0
        assert res_c.trades.iloc[10][["A0", "A1"]].abs().sum() > 0.0
        assert res_s.turnover.sum() < res_c.turnover.sum()

        with pytest.raises(ValueError, match="empty"):
            eng.scale_sleeves({}, {})
        with pytest.raises(ValueError, match="empty"):
            eng.combine_sleeves({}, {})
        with pytest.raises(ValueError, match="finite"):
            eng.scale_sleeves({"s1": w_long}, {"s1": np.nan})
        bad_frac = pd.DataFrame({"s1": [True] * len(ret)}, index=ret.index)
        with pytest.raises(ValueError, match="booleans"):
            eng.scale_sleeves({"s1": w_long}, bad_frac)

    def test_sensitivity_helpers_and_regime_tables(self):
        ret = _toy_panel(160, 3, start="2019-01-01")
        w = pd.DataFrame(0.0, index=ret.index, columns=ret.columns)
        for i in range(1, len(ret), 5):
            w.iloc[i : i + 5] = [0.4, 0.3, 0.3] if (i // 5) % 2 == 0 else [0.2, 0.4, 0.4]
        # Add float dust smaller than TOL on a non-rebalance row; thin_rebalances must ignore it.
        w.iloc[3, 0] += 1e-15

        thinned_k1 = eng.thin_rebalances(w, 1)
        thinned_k2 = eng.thin_rebalances(w, 2)
        assert (thinned_k1.diff().abs().gt(eng.TOL).any(axis=1)).sum() < len(ret) // 2
        assert (thinned_k2.diff().abs().gt(eng.TOL).any(axis=1)).sum() <= (
            thinned_k1.diff().abs().gt(eng.TOL).any(axis=1).sum() // 2 + 1
        )
        with pytest.raises(ValueError, match="integer"):
            eng.thin_rebalances(w, True)

        adv = pd.DataFrame(1e8, index=ret.index, columns=ret.columns)
        splits = {"all": (str(ret.index[0].date()), str(ret.index[-1].date()))}
        cfg = eng.BacktestConfig(capital=1e7, delay=1, drift=True, fee_bps=5.0, impact_coef=0.5)

        with pytest.raises(ValueError, match="adv"):
            eng.cost_waterfall(w, ret, cfg)
        wf = eng.cost_waterfall(w, ret, cfg, adv=adv, splits=splits)
        final_ts = eng.tear_sheet(eng.run_backtest(w, ret, cfg, adv=adv), ret, splits=splits)
        assert wf.loc[("+ impact and capacity", "all"), "sharpe"] == pytest.approx(
            final_ts.loc["all", "sharpe"]
        )

        rb = eng.rebalance_sweep(w, ret, cfg, ks=(1, 2), adv=adv, splits=splits)
        cap = eng.capacity_table(w, ret, adv, cfg, capitals=(1e7, 1e8), splits=splits)
        assert (1, "all") in rb.index and (2, "all") in rb.index
        assert cap.loc[(1e8, "all"), "impact_bps_yr"] > cap.loc[(1e7, "all"), "impact_bps_yr"]

        res = eng.run_backtest(w, ret, cfg, adv=adv)
        mst = eng.market_state_table(
            res.net[res.live],
            ret,
            fit_end=str(ret.index[100].date()),
            vol_window=20,
            trend_window=30,
        )
        assert list(mst.index) == ["low vol", "high vol", "uptrend", "downtrend"]

        empty_yt = eng.yearly_table(res.net.iloc[:0], market=pd.Series(dtype=float))
        assert empty_yt.empty and empty_yt.index.name == "year" and "mkt_ret" in empty_yt.columns


class TestExtendedEngineCoverage:
    """Covers presets, nav_usd, max_gross, liquidity loading, sweep, and sleeve fraction panels."""

    def test_presets_nav_usd_max_gross_and_liquidity_io(self, tmp_parquet_dir):
        adv_all = eng.load_liquidity(raw_dir=tmp_parquet_dir, window=5)
        adv_cut = eng.load_liquidity(
            raw_dir=tmp_parquet_dir,
            tickers=list(adv_all.columns[:3]),
            window=5,
            end=str(adv_all.index[40].date()),
        )
        assert adv_cut.shape[1] == 3 and len(adv_cut) == 41

        ret = _toy_panel(30, 3)
        w_big = pd.DataFrame(0.8, index=ret.index, columns=ret.columns)  # gross = 2.4
        capped = eng.prepare_targets(w_big, ret, max_gross=1.2)
        np.testing.assert_allclose(capped.abs().sum(axis=1), 1.2)

        cfg_real = eng.BacktestConfig.realistic(capital=5e7, max_gross=1.5)
        assert cfg_real.capital == 5e7 and cfg_real.max_gross == 1.5
        with pytest.raises(ValueError, match="adv"):
            eng.run_backtest(w_big, ret, cfg_real)

        adv = eng.dollar_adv(
            pd.DataFrame(100.0, index=ret.index, columns=ret.columns),
            pd.DataFrame(1e7, index=ret.index, columns=ret.columns),
            window=5,
        )
        res_cap = eng.run_backtest(w_big, ret, cfg_real, adv=adv)
        assert res_cap.nav_usd is not None
        assert res_cap.nav_usd.iloc[0] == pytest.approx(5e7 * res_cap.nav.iloc[0])

        res_nocap = eng.run_backtest(w_big, ret, eng.BacktestConfig.research())
        assert res_nocap.nav_usd is None

        # tear_sheet with n_boot > 0 and short split (< 3 live days).
        ts = eng.tear_sheet(
            res_cap,
            ret,
            splits={
                "tiny": (str(ret.index[0].date()), str(ret.index[1].date())),
                "all": (str(ret.index[0].date()), str(ret.index[-1].date())),
            },
            n_boot=25,
        )
        assert ts.loc["tiny", "n_days"] < 3
        assert "sharpe_boot_lo" in ts.columns

        # yearly_table with market, stress_table filtering, and market_state_table guard.
        yt = eng.yearly_table(res_cap.net[res_cap.live], market=pd.Series(0.001, index=ret.index))
        assert "mkt_ret" in yt.columns
        st = eng.stress_table(
            res_cap.net[res_cap.live],
            ret,
            windows={
                "missing": ("2010-01-01", "2010-06-01"),
                "present": (str(ret.index[5].date()), str(ret.index[20].date())),
            },
        )
        assert list(st.index) == ["present"]
        with pytest.raises(ValueError, match="no history"):
            eng.market_state_table(res_cap.net[res_cap.live], ret, fit_end="2019-01-01")

    def test_sweep_thin_rebalances_and_sleeve_fraction_dataframe_guards(self):
        ret = _toy_panel(20, 3)
        w1 = pd.DataFrame(0.3, index=ret.index, columns=ret.columns)
        w2 = pd.DataFrame(0.2, index=ret.index, columns=ret.columns)

        with pytest.raises(ValueError, match="finite number"):
            eng.BacktestConfig(fee_bps="5")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="BacktestConfig field"):
            eng.sweep(w1, ret, eng.BacktestConfig.research(), "nonexistent", [1, 2])
        with pytest.raises(TypeError, match="one panel"):
            eng.thin_rebalances({"s1": w1}, 2)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="offset"):
            eng.thin_rebalances(w1, k=2, offset=2)

        # Valid time-varying fraction DataFrame with forward-fill + error guards.
        frac_df = pd.DataFrame(
            {"s1": [0.6, 0.4], "s2": [0.4, 0.6]}, index=[ret.index[0], ret.index[10]]
        )
        scaled = eng.scale_sleeves({"s1": w1, "s2": w2}, frac_df)
        assert scaled["s1"].iloc[5, 0] == pytest.approx(0.3 * 0.6)
        assert scaled["s1"].iloc[15, 0] == pytest.approx(0.3 * 0.4)

        with pytest.raises(ValueError, match="no fraction"):
            eng.scale_sleeves({"s1": w1, "s2": w2}, {"s1": 0.5})
        late_frac = pd.DataFrame({"s1": [1.0]}, index=[ret.index[5]])
        with pytest.raises(ValueError, match="missing from"):
            eng.scale_sleeves({"s1": w1}, late_frac)
        inf_frac = pd.DataFrame({"s1": [np.inf]}, index=[ret.index[0]])
        with pytest.raises(ValueError, match="finite"):
            eng.scale_sleeves({"s1": w1}, inf_frac)
