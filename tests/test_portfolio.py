"""Tests for portfolio construction, covariance estimation, and risk diagnostics."""

import warnings

import numpy as np
import pandas as pd
import pytest

from src.evaluation import signal_store as store
from src.portfolio import portfolio as pf


def _toy_returns(n_days: int = 120, n_tickers: int = 8, seed: int = 13) -> pd.DataFrame:
    """Generates a deterministic log-return panel with mild cross-sectional dispersion."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=n_days)
    cols = [f"T{i:02d}" for i in range(n_tickers)]
    vols = np.linspace(0.01, 0.03, n_tickers)
    data = rng.normal(0.0002, vols, (n_days, n_tickers))
    return pd.DataFrame(data, index=idx, columns=cols)


class TestCovarianceEstimators:
    """Tests for sample, Ledoit-Wolf shrinkage, and EWMA covariance estimation."""

    def test_estimators_return_symmetric_psd_matrices(self):
        ret = _toy_returns(n_days=90, n_tickers=6)
        for method in pf.COV_ESTIMATORS:
            cov = pf.estimate_cov(ret, method=method)
            assert cov.shape == (6, 6)
            assert np.allclose(cov.to_numpy(), cov.to_numpy().T, atol=1e-12)
            eigvals = np.linalg.eigvalsh(cov.to_numpy())
            assert (eigvals >= -1e-12).all()

    def test_ewma_cov_validates_halflife_and_rows(self):
        ret = _toy_returns(n_days=20, n_tickers=4)
        with pytest.raises(ValueError, match="halflife"):
            pf.ewma_cov(ret, halflife=0.0)
        with pytest.raises(ValueError, match="halflife"):
            pf.ewma_cov(ret, halflife=-5.0)
        with pytest.raises(ValueError, match="at least 2"):
            pf.ewma_cov(ret.iloc[:1])


class TestSignalAlphaAndIC:
    """Tests for Grinold-Kahn alpha mapping and training IC estimation."""

    def test_constant_cross_section_returns_nan_without_float_cancellation(self):
        # 0.3 repeated across 69 tickers suffers non-zero IEEE-754 sample std without a guard.
        tickers = [f"T{i:02d}" for i in range(69)]
        score_s = pd.Series(0.3, index=tickers)
        vol_s = pd.Series(0.02, index=tickers)
        alpha_s = pf.signal_alpha(score_s, vol_s, ic=0.03, horizon=21)
        assert alpha_s.isna().all()

        ret = _toy_returns(n_days=80, n_tickers=69)
        score_df = pd.DataFrame(0.3, index=ret.index, columns=ret.columns)
        alpha_df = pf.signal_alpha_panel(score_df, ret, ic=0.03, horizon=21, vol_window=20)
        assert alpha_df.isna().all().all()

    def test_validates_horizon_and_vol_window(self):
        ret = _toy_returns(n_days=60, n_tickers=4)
        with pytest.raises(ValueError, match="horizon"):
            pf.signal_alpha(ret.iloc[-1], ret.std(), horizon=0)
        with pytest.raises(ValueError, match="horizon"):
            pf.signal_alpha_panel(ret, ret, horizon=0)
        with pytest.raises(ValueError, match="vol_window"):
            pf.signal_alpha_panel(ret, ret, horizon=5, vol_window=1)
        with pytest.raises(ValueError, match="horizon"):
            pf.estimate_ic(ret, ret, horizon=0)

    def test_estimate_ic_supports_unbounded_end_and_purged_end(self):
        ret = _toy_returns(n_days=80, n_tickers=12)
        score = ret.shift(1)
        ic_all = pf.estimate_ic(score, ret, horizon=5, end=None)
        ic_cut = pf.estimate_ic(score, ret, horizon=5, end=str(ret.index[59].date()))
        assert np.isfinite(ic_all)
        assert np.isfinite(ic_cut)


class TestOptimizers:
    """Tests for risk-only and alpha-driven constrained portfolio optimizers."""

    def test_max_sharpe_falls_back_to_min_variance_when_feasible_excess_is_nonpositive(self):
        # Asset A0 barely positive (+0.0001), all others -0.01: under w_max=0.2 every
        # feasible long-only portfolio has m @ w < 0, so it must fall back to min_variance.
        idx = [f"A{i}" for i in range(10)]
        vols = np.linspace(0.01, 0.05, 10)
        cov = pd.DataFrame(np.diag(vols**2), index=idx, columns=idx)
        mu = pd.Series([0.0001] + [-0.01] * 9, index=idx)

        w_ms = pf.max_sharpe(mu, cov, w_max=0.2)
        w_mv = pf.min_variance(cov, w_max=0.2)
        pd.testing.assert_series_equal(w_ms, w_mv, atol=1e-7)

    def test_max_sharpe_finds_positive_sharpe_when_min_var_is_negative(self):
        # Lowest-vol half loses money while higher-vol half earns positive excess return.
        idx = [f"A{i}" for i in range(10)]
        vols = np.linspace(0.01, 0.05, 10)
        cov = pd.DataFrame(np.diag(vols**2), index=idx, columns=idx)
        mu = pd.Series([-0.005] * 5 + [0.005] * 5, index=idx)

        w_ms = pf.max_sharpe(mu, cov, w_max=0.2)
        assert w_ms.sum() == pytest.approx(1.0, abs=1e-6)
        assert float(mu @ w_ms) > 0.0
        assert (w_ms.iloc[5:] > 0.1).all()

    def test_long_short_neutral_handles_constant_beta_and_validates_knobs(self):
        idx = [f"A{i}" for i in range(10)]
        vols = np.linspace(0.01, 0.03, 10)
        cov = pd.DataFrame(np.diag(vols**2), index=idx, columns=idx)
        mu = pd.Series(np.linspace(-0.01, 0.01, 10), index=idx)
        const_beta = pd.Series(1.0, index=idx)

        w = pf.long_short_neutral(mu, cov, const_beta, target_vol=0.01, w_max=0.2, gross=2.0)
        assert w.abs().sum() > 0.5
        assert w.sum() == pytest.approx(0.0, abs=1e-6)
        assert float(const_beta @ w) == pytest.approx(0.0, abs=1e-6)

        with pytest.raises(ValueError, match="target_vol"):
            pf.long_short_neutral(mu, cov, const_beta, target_vol=-0.01)
        with pytest.raises(ValueError, match="w_max"):
            pf.long_short_neutral(mu, cov, const_beta, w_max=0.0)
        with pytest.raises(ValueError, match="gross"):
            pf.long_short_neutral(mu, cov, const_beta, gross=0.0)

    def test_risk_parity_and_min_variance_properties(self):
        ret = _toy_returns(n_days=120, n_tickers=6)
        cov = pf.estimate_cov(ret, "ledoit_wolf")
        w_ew = pf.equal_weight(cov)
        w_mv = pf.min_variance(cov, w_max=0.4)
        w_rp = pf.risk_parity(cov)

        rc = pf.risk_contributions(w_rp, cov)
        assert np.allclose(rc.to_numpy(), 1.0 / 6, atol=1e-6)
        assert float(w_mv @ cov @ w_mv) <= float(w_ew @ cov @ w_ew) + 1e-12


class TestDiagnosticsAndEdge:
    """Tests for frontier guards, paired edge, rolling alignment, and selection guards."""

    def test_efficient_frontier_handles_zero_variance_asset(self):
        idx = [f"A{i}" for i in range(5)]
        cov = pd.DataFrame(
            np.diag([0.0, 0.01**2, 0.02**2, 0.03**2, 0.04**2]), index=idx, columns=idx
        )
        mu = pd.Series([0.0, 0.001, 0.002, 0.003, 0.004], index=idx)
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter("always")
            ef = pf.efficient_frontier(mu, cov, n_points=5, w_max=1.0)
            assert not ws
        assert len(ef) == 5
        assert ef.iloc[0]["vol_ann"] == pytest.approx(0.0, abs=1e-8)
        assert (ef["vol_ann"] >= 0.0).all()
        assert np.isfinite(ef["vol_ann"]).all()
        assert np.isfinite(ef.iloc[1:]["sharpe"]).all()

    def test_paired_edge_handles_identical_and_unsorted_series(self):
        idx = pd.bdate_range("2020-01-01", periods=60)
        s = pd.Series(np.random.default_rng(3).normal(0.0005, 0.01, 60), index=idx)
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter("always")
            res = pf.paired_edge(s, s)
            assert not ws
        assert res["edge_ann"] == pytest.approx(0.0)
        assert np.isnan(res["t_nw"])

        res_unsorted = pf.paired_edge(s.iloc[::-1] + 0.0002, s, on=(idx[30], idx[-1]))
        assert res_unsorted["n_days"] == 30
        assert res_unsorted["edge_ann"] > 0.0

    def test_selected_signals_blocks_test_leak_mismatch(self, tmp_path):
        ret = _toy_returns(n_days=20, n_tickers=4)
        store.save_signal(
            "test_aware",
            ret,
            kind="score",
            use_test=True,
            family="factors",
            source="test",
            directory=tmp_path,
        )
        store.save_selection(["test_aware"], use_test=False, directory=tmp_path)
        with pytest.raises(ValueError, match="use_test"):
            pf.selected_signals(directory=tmp_path, use_test=False)
