"""Unit tests for src/analysis/stats.py."""

from __future__ import annotations

import numpy as np
import pytest

from src.analysis import stats


class TestReturnsAndRiskMetrics:
    """Return transforms, volatility, Sharpe, Sortino, and max drawdown."""

    def test_simple_and_log_returns(self):
        prices = np.array([100.0, 110.0, 99.0])
        np.testing.assert_allclose(stats.simple_return(prices), [0.10, -0.10])
        np.testing.assert_allclose(stats.log_return(prices), np.log([1.10, 0.90]))

    def test_volatility_daily_and_annualized(self):
        rets = np.array([0.01, -0.02, 0.015, -0.005, 0.02])
        vol = stats.volatility(rets, annualize=False)
        vol_ann = stats.volatility(rets, annualize=True, periods_per_year=252)
        assert vol == pytest.approx(rets.std(ddof=1))
        assert vol_ann == pytest.approx(vol * np.sqrt(252))

    def test_sharpe_and_sortino_ratios(self):
        rets = np.array([0.01, -0.005, 0.02, -0.01, 0.015, 0.005])
        sr_raw = stats.sharpe_ratio(rets, rf=0.001, annualize=False)
        sr_ann = stats.sharpe_ratio(rets, rf=0.001, annualize=True, periods_per_year=252)
        expected_sr = (rets - 0.001).mean() / (rets - 0.001).std(ddof=1)
        assert sr_raw == pytest.approx(expected_sr)
        assert sr_ann == pytest.approx(expected_sr * np.sqrt(252))

        so_raw = stats.sortino_ratio(rets, target=0.0, annualize=False)
        so_ann = stats.sortino_ratio(rets, target=0.0, annualize=True, periods_per_year=252)
        dd = np.sqrt((np.minimum(rets, 0.0) ** 2).mean())
        assert so_raw == pytest.approx(rets.mean() / dd)
        assert so_ann == pytest.approx(so_raw * np.sqrt(252))

    def test_max_drawdown(self):
        prices = np.array([100.0, 120.0, 90.0, 110.0, 84.0, 130.0])
        # Peak 120 -> trough 84 => -36 / 120 = -0.30
        assert stats.max_drawdown(prices) == pytest.approx(-0.30)


class TestTimeSeriesTests:
    """Autocorrelation, ADF, ARCH-LM, Ljung-Box, and Jarque-Bera."""

    def test_autocorr_valid_and_bounds(self):
        rng = np.random.default_rng(1)
        x = np.cumsum(rng.normal(size=100))
        assert stats.autocorr(x, lag=0) == pytest.approx(1.0)
        assert -1.0 <= stats.autocorr(x, lag=1) <= 1.0
        with pytest.raises(ValueError, match="lag must be"):
            stats.autocorr(x, lag=-1)
        with pytest.raises(ValueError, match="lag must be"):
            stats.autocorr(x, lag=len(x))

    def test_adf_regression_stat_and_validation(self):
        rng = np.random.default_rng(2)
        stationary = rng.normal(0.0, 1.0, 300)
        res_aic = stats.adf_regression_stat(stationary, maxlag=5, autolag="AIC")
        assert res_aic["p_value"] < 0.05
        assert res_aic["ic_best"] is not None
        assert "5%" in res_aic["critical_values"]

        res_fixed = stats.adf_regression_stat(stationary, maxlag=2, autolag=None)
        assert res_fixed["used_lag"] == 2
        assert res_fixed["ic_best"] is None

        with pytest.raises(ValueError, match="one-dimensional"):
            stats.adf_regression_stat(np.ones((10, 2)))
        with pytest.raises(ValueError, match="finite"):
            stats.adf_regression_stat(np.array([1.0, np.nan, 2.0]))

    def test_arch_ljung_box_and_jarque_bera(self):
        rng = np.random.default_rng(3)
        # Synthetic ARCH(1)-like series with strong volatility clustering and fat tails.
        n = 600
        eps = rng.normal(size=n)
        r = np.zeros(n)
        vol = np.full(n, 0.01)
        for t in range(1, n):
            vol[t] = np.sqrt(1e-5 + 0.75 * r[t - 1] ** 2)
            r[t] = vol[t] * eps[t]

        arch = stats.arch_lm_test(r, lags=5)
        assert arch["lags"] == 5
        assert arch["lm_pvalue"] < 0.01
        assert arch["f_pvalue"] < 0.01

        lb_r2 = stats.ljung_box_test(r**2, lags=5)
        assert lb_r2["lags"] == 5
        assert lb_r2["p_value"] < 0.01

        jb = stats.jarque_bera_test(r)
        assert jb["p_value"] < 0.01
        assert jb["kurtosis"] > 3.0
