"""End-to-end pipeline test: raw parquet -> EDA -> factors -> ML/pairs -> portfolio -> backtest."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.analysis import diagnostics as diag
from src.backtest import engine as eng
from src.data.preprocessing import RobustRollingScaler, time_based_split
from src.evaluation import signal_eval as se
from src.evaluation import signal_store as store
from src.factors import factors as fx
from src.portfolio import portfolio as pf
from src.strategies import alpha as al
from src.strategies import pairs as pr


def _build_e2e_parquet_universe(raw_dir, n_days: int = 650, seed: int = 123) -> dict[str, str]:
    """Writes 12 synthetic OHLCV parquet files (including 2 cointegrated pairs) for E2E testing."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2019-01-02", periods=n_days)

    def _ou(phi: float, sigma: float) -> np.ndarray:
        x = np.zeros(n_days)
        for t in range(1, n_days):
            x[t] = phi * x[t - 1] + rng.normal(0.0, sigma)
        return x

    mkt = np.cumsum(rng.normal(0.0003, 0.010, n_days))
    log_b = 4.6 + mkt + np.cumsum(rng.normal(0.0, 0.005, n_days))
    log_a = 0.1 + 1.1 * log_b + _ou(0.88, 0.012)

    log_d = 4.4 + 0.8 * mkt + np.cumsum(rng.normal(0.0, 0.006, n_days))
    log_c = -0.1 + 0.95 * log_d + _ou(0.88, 0.011)

    log_prices = {
        "T00": log_a,
        "T01": log_b,
        "T02": log_c,
        "T03": log_d,
    }
    for i in range(4, 12):
        beta = 0.6 + 0.1 * (i - 4)
        log_prices[f"T{i:02d}"] = 4.5 + beta * mkt + np.cumsum(rng.normal(0.0, 0.012, n_days))
    sector_map = {t: ("Tech" if idx % 2 == 0 else "Finance") for idx, t in enumerate(log_prices)}
    sector_map["T00"] = sector_map["T01"] = "Tech"
    sector_map["T02"] = sector_map["T03"] = "Finance"

    raw_dir.mkdir(parents=True, exist_ok=True)
    for ticker, lp in log_prices.items():
        close = pd.Series(np.exp(lp), index=dates)
        vol = pd.Series(rng.lognormal(14.0, 0.25, n_days).astype("int64"), index=dates)
        df = pd.DataFrame(
            {
                "Open": close * 0.999,
                "High": close * 1.01,
                "Low": close * 0.99,
                "Close": close,
                "Volume": vol,
                "ticker": ticker,
            },
            index=dates,
        )
        df.index.name = "date"
        df.to_parquet(raw_dir / f"{ticker}.parquet")
    return sector_map


class TestFullQuantPipelineE2E:
    """Exercises the complete research-to-backtest pipeline with leakage guards intact."""

    def test_end_to_end_research_signal_handoff_portfolio_and_backtest(self, tmp_path):
        raw_dir = tmp_path / "raw"
        sig_dir = tmp_path / "signals"
        sector_map = _build_e2e_parquet_universe(raw_dir)

        # ── Stage 1: Data loading, integrity & EDA diagnostics ────────────
        paths = sorted(raw_dir.glob("*.parquet"))
        raw_ret = diag.load_returns_panel(paths, log=True)
        impact = diag.dropna_impact(raw_ret)
        assert impact["rows_lost_interior"] == 0
        returns = raw_ret.dropna()
        prices = pd.DataFrame({p.stem: pd.read_parquet(p)["Close"] for p in paths}).reindex(
            returns.index
        )
        volume = pd.DataFrame({p.stem: pd.read_parquet(p)["Volume"] for p in paths}).reindex(
            returns.index
        )

        train_end = str(returns.index[440].date())
        val_start = str(returns.index[441].date())
        val_end = str(returns.index[-1].date())
        splits = {"train": (str(returns.index[0].date()), train_end), "val": (val_start, val_end)}

        pca = diag.pca_returns(returns.loc[:train_end])
        assert pca["explained_variance_ratio"].iloc[0] > 0.2

        # ── Stage 2: Causal preprocessing & factor composite ──────────────
        scaled_ret = RobustRollingScaler(window=40, shift=True, clip=5.0).transform(returns)
        tr_s, va_s, _ = time_based_split(
            scaled_ret, train_end=train_end, val_end=val_end, embargo=20
        )
        assert tr_s.index.max() < va_s.index.min()

        fac_builders = {
            "mom": lambda p, r, v: fx.momentum(p, lookback=60, skip=5),
            "rev": lambda p, r, v: fx.short_term_reversal(p, lookback=5),
            "low_vol": lambda p, r, v: fx.low_volatility(r, window=30),
        }
        leak_report = fx.lookahead_check(fac_builders, prices, returns, volume)
        assert leak_report["causal"].all()

        fac_panels = {k: fn(prices, returns, volume) for k, fn in fac_builders.items()}
        factor_composite = fx.combine_factors(fac_panels)
        store.save_signal(
            "Factor composite",
            factor_composite,
            kind="score",
            use_test=False,
            family="factors",
            source="e2e",
            headline=True,
            directory=sig_dir,
        )

        # ── Stage 3: Walk-forward ML alpha & walk-forward Pairs ───────────
        X = al.FeatureBuilder(
            windows={"micro": 5, "short": 21, "medium": 30},
            scale_window=40,
            robust=False,
            sector_map=sector_map,
        ).build(prices, returns, volume)
        y = al.LabelBuilder(horizon=5).build(returns).reindex(X.index)
        y.attrs["horizon"] = 5
        cv = al.WalkForwardCV(min_train_size=80, val_size=60, step=60, purge=5, end=val_end)
        ml_out = al.walk_forward_predict(
            X, y, LogisticRegression(max_iter=500), cv, forward=fx.forward_returns(returns, 5)
        )
        ml_panel = al.scores_to_panel(ml_out["scores"], returns)
        store.save_signal(
            "ML logistic_regression",
            ml_panel,
            kind="score",
            use_test=False,
            family="ml alpha",
            source="e2e",
            headline=True,
            directory=sig_dir,
        )

        wf_pairs = pr.rolling_pairs(
            prices,
            returns,
            formation=300,
            trading=100,
            max_pairs=4,
            screen_kwargs={"min_corr": 0.6, "sector_map": sector_map, "same_sector_only": True},
            select_kwargs={"fdr": 0.05},
            entry_z=1.5,
        )
        assert wf_pairs["weights"].ne(0.0).any().any()
        store.save_signal(
            "pairs walk-forward",
            wf_pairs["weights"],
            kind="weights",
            use_test=False,
            family="pairs",
            source="e2e",
            headline=True,
            directory=sig_dir,
        )

        # ── Stage 4: Unified evaluation & selection hand-off ──────────────
        listed = store.list_signals(sig_dir)
        assert set(listed.index) == {
            "Factor composite",
            "ML logistic_regression",
            "pairs walk-forward",
        }

        comp = se.compare_signals(
            scores={"Factor composite": factor_composite, "ML logistic_regression": ml_panel},
            ret=returns,
            weights={"pairs walk-forward": wf_pairs["weights"]},
            horizon=5,
            rebalance=5,
            splits=splits,
        )
        assert set(comp.index.get_level_values("signal")) == set(listed.index)

        store.save_selection(
            ["ML logistic_regression", "pairs walk-forward"],
            use_test=False,
            meta={"gate": "e2e"},
            directory=sig_dir,
        )

        # ── Stage 5: Portfolio construction & ex-ante risk verification ───
        sel_scores, sel_weights = pf.selected_signals(directory=sig_dir, use_test=False)
        assert "ML logistic_regression" in sel_scores and "pairs walk-forward" in sel_weights

        alpha_panel = pf.signal_alpha_panel(
            sel_scores["ML logistic_regression"], returns, ic=0.03, horizon=5, vol_window=20
        )
        w_rp = pf.rolling_weights(returns, method="risk_parity", window=60, rebalance=21)
        w_ls = pf.rolling_weights(
            returns,
            method="long_short_neutral",
            window=60,
            rebalance=10,
            alpha=alpha_panel,
            w_max=0.35,
            target_vol=0.01,
        )
        assert w_ls.ne(0.0).any().any()
        rf_check = pf.risk_forecast(w_rp, returns)
        assert not rf_check.empty and np.isfinite(rf_check["ratio"]).any()

        # ── Stage 6: Realistic multi-sleeve backtest & accounting parity ──
        adv = eng.load_liquidity(raw_dir=raw_dir, window=21)
        chk = eng.research_check(w_rp, returns, splits=splits, cost_bps=5.0)
        assert chk["max_abs_diff"].max() < 1e-13

        sleeves = eng.scale_sleeves(
            {"core_rp": w_rp, "alpha_ls": w_ls, "pairs": sel_weights["pairs walk-forward"]},
            {"core_rp": 0.6, "alpha_ls": 0.2, "pairs": 0.2},
        )
        cfg = eng.BacktestConfig.realistic(capital=5e7)
        bt = eng.run_backtest(sleeves, returns, cfg, adv=adv)

        # Exact daily net == gross - sum(costs) identity.
        np.testing.assert_allclose(bt.net, bt.gross - bt.costs.sum(axis=1), atol=1e-14)
        assert bt.nav_usd is not None and (bt.nav_usd > 0).all()

        ts = eng.tear_sheet(bt, returns, splits=splits)
        for sp in ("train", "val"):
            assert ts.loc[sp, "fee_bps_yr"] == pytest.approx(
                ts.loc[sp, "turnover_ann"] * cfg.fee_bps, abs=1e-10
            )

        wf = eng.cost_waterfall(sleeves, returns, cfg, adv=adv, splits=splits)
        assert wf.loc[("+ impact and capacity", "val"), "sharpe"] == pytest.approx(
            ts.loc["val", "sharpe"]
        )
        cap = eng.capacity_table(sleeves, returns, adv, cfg, capitals=(1e7, 5e8), splits=splits)
        assert cap.loc[(5e8, "val"), "impact_bps_yr"] > cap.loc[(1e7, "val"), "impact_bps_yr"]

        mst = eng.market_state_table(
            bt.net[bt.live], returns, fit_end=train_end, vol_window=20, trend_window=40
        )
        assert list(mst.index) == ["low vol", "high vol", "uptrend", "downtrend"]

    def test_e2e_test_split_leakage_is_blocked_at_handoff(self, tmp_path):
        sig_dir = tmp_path / "signals"
        idx = pd.bdate_range("2023-11-01", periods=60)  # spans past VAL_END (2023-12-31)
        panel = pd.DataFrame(
            np.random.default_rng(1).normal(size=(60, 4)), index=idx, columns=list("ABCD")
        )
        store.save_signal(
            "leaked_signal",
            panel,
            kind="score",
            use_test=False,
            family="ml alpha",
            source="e2e",
            directory=sig_dir,
        )
        store.save_selection(["leaked_signal"], use_test=False, directory=sig_dir)
        with pytest.raises(ValueError, match="after"):
            pf.selected_signals(directory=sig_dir, use_test=False)
