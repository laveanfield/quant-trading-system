"""
tests/test_factor.py
Chay: pytest tests/test_factor.py -v  (tu project root)

Coverage HTML (line + branch):
    pytest tests/test_factor.py --cov=src.factors.factors --cov-branch \
        --cov-report=term-missing --cov-report=html:reports/coverage_factor

Cac test duoc chia thanh 10 nhom (moi nhom la mot class), di theo dung thu tu
pipeline nghien cuu factor trong src/factors/factors.py:

  BUILDERS -- tao factor tu panel gia / return / volume
    1. TestPriceFactors            momentum, short_term_reversal, value_proxy, size_proxy
    2. TestRiskFactors             low_volatility, rolling_beta, low_beta, idiosyncratic_momentum
    3. TestVolumeFactors           dollar_volume, size_liquidity, volume_trend
    4. TestCrossSectionalTransform cross_sectional_zscore, sector_neutralize

  VALIDATORS -- do kha nang du bao cua factor
    5. TestForwardReturnsAndIC     forward_returns, _rowwise_corr, information_coefficient
    6. TestICStatistics            _newey_west_se, ic_summary, ic_decay
    7. TestPortfolioDiagnostics    quantile_returns, factor_turnover, quantile_spread_summary,
                                   validate_factor
    8. TestSplitsAndStability      split_dates, ic_by_split
    9. TestLookahead               lookahead_check (factor co nhin truoc tuong lai khong?)

  COMBINERS -- gop nhieu factor thanh alpha tong hop
   10. TestCombiners               _winsorized_zscore, combine_factors, ic_weights,
                                   factor_correlation_matrix

Moi nhanh if/else trong module deu co it nhat mot test di qua.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import pytest
from scipy import stats as scipy_stats

from src.factors import factors as F

# ///////////////////////////////////////////
# Du lieu mau
# ///////////////////////////////////////////


def _sample_panel(n=400, k=12, seed=0):
    """Gia, log return va volume gia lap cho k ma, n phien (mo hinh 1 nhan to, beta 0.5 -> 1.5)."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2015-01-01", periods=n)
    tickers = [f"T{i:02d}" for i in range(k)]
    mkt = rng.normal(0.0003, 0.01, n)
    betas = np.linspace(0.5, 1.5, k)
    rets = mkt[:, None] * betas + rng.normal(0, 0.01, (n, k))
    returns = pd.DataFrame(rets, index=dates, columns=tickers)
    prices = 100 * np.exp(returns.cumsum())
    volume = pd.DataFrame(rng.lognormal(13, 0.3, (n, k)), index=dates, columns=tickers)
    return prices, returns, volume


def _frame(values, n_cols=None, start="2020-01-01"):
    """Panel nho dates x tickers (T0, T1, ...) de tinh tay ket qua."""
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    cols = [f"T{i}" for i in range(values.shape[1] if n_cols is None else n_cols)]
    return pd.DataFrame(values, index=pd.bdate_range(start, periods=len(values)), columns=cols)


@pytest.fixture(scope="module")
def panel():
    return _sample_panel()


# ═══════════════════════════════════════════════════════════════
# 1. Price factors
# ═══════════════════════════════════════════════════════════════


class TestPriceFactors:
    """Factor xay tu muc gia: momentum, reversal, value proxy, size proxy."""

    def test_momentum_equals_log_return_between_lookback_and_skip(self):
        # gia tang deu 1%/phien -> log return moi phien = log(1.01)
        prices = _frame(100 * 1.01 ** np.arange(30), n_cols=1)
        mom = F.momentum(prices, lookback=10, skip=3)
        assert mom.iloc[:10].isna().all().all(), "10 dong dau phai NaN (chua du lookback)"
        np.testing.assert_allclose(mom.iloc[10:].to_numpy(), 7 * np.log(1.01))

    def test_momentum_without_skip_is_plain_lookback_return(self, panel):
        prices, _, _ = panel
        expected = np.log(prices / prices.shift(20))
        pd.testing.assert_frame_equal(F.momentum(prices, lookback=20, skip=0), expected)

    def test_short_term_reversal_is_negated_return(self, panel):
        prices, _, _ = panel
        rev = F.short_term_reversal(prices, lookback=5)
        pd.testing.assert_frame_equal(rev, -np.log(prices / prices.shift(5)))
        assert rev.iloc[:5].isna().all().all()

    def test_value_proxy_is_negated_zscore_of_log_price(self, panel):
        prices, _, _ = panel
        vp = F.value_proxy(prices, window=50)
        log_p = np.log(prices)
        tail = log_p.iloc[-50:]
        np.testing.assert_allclose(vp.iloc[-1], -(log_p.iloc[-1] - tail.mean()) / tail.std())
        assert vp.iloc[:49].isna().all().all()

    def test_value_proxy_marks_rally_as_expensive(self):
        # gia vua tang manh len tren lich su -> "dat" -> diem am
        rising = _frame(np.exp(np.linspace(0, 1, 60)), n_cols=1)
        assert F.value_proxy(rising, window=20).iloc[-1, 0] < 0

    def test_size_proxy_price_fallback(self):
        prices = _frame([[10.0, 100.0], [20.0, 50.0]])
        pd.testing.assert_frame_equal(F.size_proxy(prices), -np.log(prices))

    def test_size_proxy_with_shares_uses_market_cap(self):
        prices = _frame([[10.0, 100.0], [20.0, 50.0]])
        shares = _frame([[1e6, 1e3], [1e6, 1e3]])
        sp = F.size_proxy(prices, shares)
        pd.testing.assert_frame_equal(sp, -np.log(prices * shares))
        assert (sp["T1"] > sp["T0"]).all(), "von hoa nho hon -> diem cao hon (small-minus-big)"


# ═══════════════════════════════════════════════════════════════
# 2. Risk factors
# ═══════════════════════════════════════════════════════════════


class TestRiskFactors:
    """Factor rui ro: volatility, beta, momentum sau khi loai thanh phan thi truong."""

    def test_low_volatility_ranks_calm_stock_higher(self):
        rng = np.random.default_rng(1)
        rets = _frame(np.column_stack([rng.normal(0, 0.005, 100), rng.normal(0, 0.03, 100)]))
        lv = F.low_volatility(rets, window=20)
        assert lv.iloc[:19].isna().all().all()
        assert (lv.iloc[19:]["T0"] > lv.iloc[19:]["T1"]).all(), (
            "co phieu it bien dong phai co diem cao hon"
        )
        np.testing.assert_allclose(lv.iloc[-1], -rets.iloc[-20:].std())

    def test_rolling_beta_recovers_known_beta_with_explicit_market(self):
        rng = np.random.default_rng(2)
        mkt = pd.Series(rng.normal(0, 0.01, 300), index=pd.bdate_range("2020-01-01", periods=300))
        rets = pd.DataFrame({"half": 0.5 * mkt, "double": 2.0 * mkt, "neg": -1.0 * mkt})
        beta = F.rolling_beta(rets, mkt, window=60)
        assert beta.iloc[:59].isna().all().all()
        np.testing.assert_allclose(beta.iloc[59:]["half"], 0.5, atol=1e-8)
        np.testing.assert_allclose(beta.iloc[59:]["double"], 2.0, atol=1e-8)
        np.testing.assert_allclose(beta.iloc[59:]["neg"], -1.0, atol=1e-8)

    def test_rolling_beta_default_market_matches_ols(self, panel):
        _, returns, _ = panel
        beta = F.rolling_beta(returns, window=100)
        mkt = np.log1p(np.expm1(returns).mean(axis=1))
        # beta OLS cua cua so cuoi cung, tinh doc lap bang np.polyfit
        slope = np.polyfit(mkt.iloc[-100:], returns.iloc[-100:]["T05"], 1)[0]
        assert beta.iloc[-1]["T05"] == pytest.approx(slope, rel=1e-8)
        # beta trung binh tren thi truong equal-weight xap xi 1
        assert beta.iloc[-1].mean() == pytest.approx(1.0, abs=0.05)

    def test_low_beta_is_negated_rolling_beta(self, panel):
        _, returns, _ = panel
        pd.testing.assert_frame_equal(
            F.low_beta(returns, window=60), -F.rolling_beta(returns, window=60)
        )

    def test_idiosyncratic_momentum_zero_for_pure_beta_stock(self):
        rng = np.random.default_rng(3)
        idx = pd.bdate_range("2020-01-01", periods=300)
        mkt = pd.Series(rng.normal(0, 0.01, 300), index=idx)
        rets = pd.DataFrame({"beta_only": 1.5 * mkt, "alpha": 1.5 * mkt + 0.001}, index=idx)
        im = F.idiosyncratic_momentum(rets, mkt, lookback=100, skip=10)
        # warm-up = 60 phien cho beta (min_periods=60) + 100 phien cong don residual
        first = 59 + 99
        assert im.iloc[:first].isna().all().all()
        # chi co thanh phan thi truong -> residual = 0 -> factor = 0
        np.testing.assert_allclose(im.iloc[first:]["beta_only"], 0.0, atol=1e-10)
        # co alpha duong -> residual momentum duong
        assert (im.iloc[first:]["alpha"] > 0).all()

    def test_idiosyncratic_momentum_default_market(self, panel):
        _, returns, _ = panel
        im = F.idiosyncratic_momentum(returns, lookback=100, skip=10)
        first = 59 + 99
        assert im.shape == returns.shape
        assert im.iloc[:first].isna().all().all()
        assert im.iloc[first:].notna().all().all()

    def test_idiosyncratic_momentum_skip_zero_and_validation(self, panel):
        prices, returns, _ = panel
        im0 = F.idiosyncratic_momentum(returns, lookback=100, skip=0)
        first = 59 + 99
        assert im0.iloc[first:].notna().all().all()
        with pytest.raises(ValueError, match="min_periods"):
            F.idiosyncratic_momentum(returns, lookback=100, min_periods=1)
        with pytest.raises(ValueError, match="min_periods"):
            F.idiosyncratic_momentum(returns, lookback=100, min_periods=101)
        with pytest.raises(ValueError, match="skip"):
            F.idiosyncratic_momentum(returns, lookback=100, skip=-1)
        with pytest.raises(ValueError, match="skip"):
            F.idiosyncratic_momentum(returns, lookback=100, skip=100)
        with pytest.raises(ValueError, match="skip"):
            F.momentum(prices, lookback=100, skip=-1)
        with pytest.raises(ValueError, match="skip"):
            F.momentum(prices, lookback=100, skip=100)


# ═══════════════════════════════════════════════════════════════
# 3. Volume factors
# ═══════════════════════════════════════════════════════════════


class TestVolumeFactors:
    """Factor thanh khoan / volume."""

    def test_dollar_volume_is_rolling_mean_of_traded_value(self):
        prices = _frame(np.full((10, 2), 10.0))
        volume = _frame(np.column_stack([np.full(10, 100.0), np.full(10, 1000.0)]))
        dv = F.dollar_volume(prices, volume, window=3)
        assert dv.iloc[:2].isna().all().all()
        np.testing.assert_allclose(dv.iloc[2:]["T0"], 1_000.0)
        np.testing.assert_allclose(dv.iloc[2:]["T1"], 10_000.0)

    def test_size_liquidity_favours_less_liquid_names(self):
        prices = _frame(np.full((10, 2), 10.0))
        volume = _frame(np.column_stack([np.full(10, 100.0), np.full(10, 1000.0)]))
        sl = F.size_liquidity(prices, volume, window=3)
        pd.testing.assert_frame_equal(sl, -np.log(F.dollar_volume(prices, volume, window=3)))
        assert (sl.iloc[2:]["T0"] > sl.iloc[2:]["T1"]).all(), "thanh khoan thap hon -> diem cao hon"

    def test_volume_trend_sign_and_value(self):
        vol = _frame(np.r_[np.full(20, 100.0), np.full(5, 400.0)], n_cols=1)
        vt = F.volume_trend(vol, short_window=5, long_window=20)
        assert vt.iloc[:19].isna().all().all()
        assert vt.iloc[19, 0] == pytest.approx(0.0), "volume khong doi -> log(1) = 0"
        # cuoi chuoi: short = 400, long = (15*100 + 5*400)/20 = 175
        assert vt.iloc[-1, 0] == pytest.approx(np.log(400 / 175))


# ═══════════════════════════════════════════════════════════════
# 4. Cross-sectional transforms
# ═══════════════════════════════════════════════════════════════


class TestCrossSectionalTransform:
    """Chuan hoa theo mat cat ngang: rank z-score va trung hoa nganh."""

    @pytest.fixture
    def raw(self):
        return pd.DataFrame(
            [[1.0, 2.0, 3.0, 1000.0], [4.0, np.nan, 2.0, 3.0]],
            index=pd.bdate_range("2020-01-01", periods=2),
            columns=list("ABCD"),
        )

    def test_zscore_preserves_nan_order_and_unit_std(self, raw):
        z = F.cross_sectional_zscore(raw)
        assert np.isnan(z.loc[z.index[1], "B"]), "vi tri NaN phai duoc giu nguyen"
        assert list(z.iloc[0].rank()) == list(raw.iloc[0].rank())
        np.testing.assert_allclose(z.std(axis=1), 1.0)

    def test_zscore_is_immune_to_outliers(self, raw):
        # chi phu thuoc thu tu: thay 1000 bang 4 khong lam doi ket qua
        pd.testing.assert_frame_equal(
            F.cross_sectional_zscore(raw), F.cross_sectional_zscore(raw.replace(1000.0, 4.0))
        )

    def test_zscore_constant_row_returns_nan(self):
        df = pd.DataFrame([[5.0, 5.0, 5.0], [1.0, 2.0, 3.0]], columns=list("ABC"))
        z = F.cross_sectional_zscore(df)
        assert z.iloc[0].isna().all()
        assert z.iloc[1].notna().all()

    @pytest.fixture
    def sector_panel(self):
        panel = pd.DataFrame(
            {"A": [1.0, 1.0], "B": [3.0, np.nan], "C": [10.0, 5.0], "D": [20.0, 7.0]},
            index=pd.bdate_range("2020-01-01", periods=2),
        )
        return panel, {"A": "Tech", "B": "Tech", "C": "Util", "D": "Util"}

    def test_sector_neutralize_demeans_within_sector(self, sector_panel):
        panel, sectors = sector_panel
        out = F.sector_neutralize(panel, sectors)
        np.testing.assert_allclose(out.iloc[0], [-1.0, 1.0, -5.0, 5.0])
        # ngay 2: Tech chi con 1 ma (< min_names=2) -> NaN ca nganh
        assert out.iloc[1][["A", "B"]].isna().all()
        np.testing.assert_allclose(out.iloc[1][["C", "D"]], [-1.0, 1.0])

    def test_sector_neutralize_min_names_one(self, sector_panel):
        panel, sectors = sector_panel
        # mot ma duy nhat bi demean ve dung 0
        assert F.sector_neutralize(panel, sectors, min_names=1).iloc[1]["A"] == 0.0

    def test_sector_neutralize_raises_on_unmapped_ticker(self):
        with pytest.raises(ValueError, match=r"no sector for tickers: \['T2'\]$"):
            F.sector_neutralize(_frame(np.ones((2, 3))), {"T0": "X", "T1": "X"})

    def test_sector_neutralize_truncates_long_error_message(self):
        # hon 10 ma thieu -> thong bao bi cat va them " ..."
        with pytest.raises(ValueError, match=r"\.\.\.$"):
            F.sector_neutralize(_frame(np.ones((2, 12))), {})


# ═══════════════════════════════════════════════════════════════
# 5. Forward returns & IC
# ═══════════════════════════════════════════════════════════════


class TestForwardReturnsAndIC:
    """Return tuong lai va tuong quan mat cat ngang (Information Coefficient)."""

    def test_forward_returns_alignment(self):
        rets = _frame(np.arange(1.0, 8.0), n_cols=1)  # 1..7
        np.testing.assert_allclose(F.forward_returns(rets, 1).iloc[:-1, 0], [2, 3, 4, 5, 6, 7])
        fwd3 = F.forward_returns(rets, 3)
        # dong t = r[t+1] + r[t+2] + r[t+3]
        np.testing.assert_allclose(fwd3.iloc[:4, 0], [9, 12, 15, 18])
        assert fwd3.iloc[-3:].isna().all().all(), "horizon dong cuoi phai NaN"

    def test_rowwise_corr_spearman_matches_scipy_and_masks_jointly(self):
        rng = np.random.default_rng(4)
        a = _frame(rng.normal(size=(30, 15)))
        b = _frame(rng.normal(size=(30, 15)))
        a.iloc[0, :3] = np.nan  # ma thieu o a phai bi loai ca o b truoc khi rank
        b.iloc[1, 5] = np.nan
        corr = F._rowwise_corr(a, b, method="spearman")
        for d in [0, 1, 7]:
            m = a.iloc[d].notna() & b.iloc[d].notna()
            assert corr.iloc[d] == pytest.approx(
                scipy_stats.spearmanr(a.iloc[d][m], b.iloc[d][m])[0]
            )

    def test_rowwise_corr_pearson_drops_constant_and_sparse_rows(self):
        rng = np.random.default_rng(5)
        a = _frame(rng.normal(size=(4, 12)))
        b = _frame(rng.normal(size=(4, 12)))
        a.iloc[1] = 1.0  # hang hang so -> den = 0 -> bi loai
        a.iloc[2, 3:] = np.nan  # chi 3 ten chung < min_obs=10 -> bi loai
        corr = F._rowwise_corr(a, b, method="pearson")
        assert list(corr.index) == [a.index[0], a.index[3]]
        assert corr.iloc[0] == pytest.approx(np.corrcoef(a.iloc[0], b.iloc[0])[0, 1])

    def test_ic_perfect_and_inverse_factor(self, panel):
        _, returns, _ = panel
        fwd = returns.shift(-1)
        ic_pos = F.information_coefficient(fwd, fwd)
        ic_neg = F.information_coefficient(-fwd, fwd, method="pearson")
        assert ic_pos.name == "IC"
        np.testing.assert_allclose(ic_pos, 1.0)
        np.testing.assert_allclose(ic_neg, -1.0)
        assert len(ic_pos) == len(returns) - 1, "dong cuoi khong co forward return"

    def test_ic_rejects_unknown_method(self):
        f = _frame(np.ones((3, 3)))
        with pytest.raises(ValueError, match="spearman"):
            F.information_coefficient(f, f, method="kendall")


# ═══════════════════════════════════════════════════════════════
# 6. IC statistics
# ═══════════════════════════════════════════════════════════════


class TestICStatistics:
    """Thong ke cua chuoi IC: sai so chuan Newey-West, t-stat, IC decay."""

    def test_newey_west_lag_zero_is_plain_standard_error(self):
        x = np.random.default_rng(6).normal(size=200)
        assert F._newey_west_se(x, lags=0) == pytest.approx(x.std(ddof=1) / np.sqrt(len(x)))

    def test_newey_west_too_few_observations(self):
        # NaN/inf bi bo qua -> con 2 quan sat < 3 -> NaN
        assert np.isnan(F._newey_west_se(np.array([1.0, np.nan, 2.0, np.inf]), lags=0))

    def test_newey_west_inflates_se_for_autocorrelated_series(self):
        ar = np.convolve(np.random.default_rng(6).normal(size=300), np.ones(5), mode="valid")
        assert F._newey_west_se(ar, lags=4) > F._newey_west_se(ar, lags=0)

    def test_newey_west_caps_lags_at_sample_size(self):
        assert np.isfinite(F._newey_west_se(np.array([1.0, 2.0, 4.0, 3.0]), lags=50))

    def test_ic_summary_horizon_one_equals_plain_t_test(self):
        ic = pd.Series(np.random.default_rng(7).normal(0.03, 0.1, 500))
        s = F.ic_summary(ic)
        t_ref = scipy_stats.ttest_1samp(ic, 0.0)
        assert s["n_days"] == 500 and s["n_eff"] == 500
        assert s["ic_t_stat"] == pytest.approx(t_ref.statistic)
        assert s["ic_p_value"] == pytest.approx(t_ref.pvalue)
        assert s["ir"] == pytest.approx(ic.mean() / ic.std())
        assert s["pct_positive"] == pytest.approx((ic > 0).mean())

    def test_ic_summary_horizon_adjusts_for_overlap(self):
        rng = np.random.default_rng(8)
        ic = pd.Series(np.convolve(rng.normal(0.02, 0.1, 1004), np.ones(5) / 5, mode="valid"))
        s1, s5 = F.ic_summary(ic, horizon=1), F.ic_summary(ic, horizon=5)
        assert s5["n_eff"] == pytest.approx(len(ic) / 5)
        assert s5["ic_se"] > s1["ic_se"], "overlap -> sai so chuan phai lon hon"
        assert abs(s5["ic_t_stat"]) < abs(s1["ic_t_stat"])
        # horizon <= 0 bi chan ve 1
        assert F.ic_summary(ic, horizon=0)["n_eff"] == len(ic)

    def test_ic_summary_constant_series(self):
        # 0.5 bieu dien chinh xac -> std = se = 0 -> ir, t, p deu NaN
        flat = F.ic_summary(pd.Series([0.5] * 10))
        assert np.isnan(flat["ir"]) and np.isnan(flat["ic_t_stat"]) and np.isnan(flat["ic_p_value"])

    def test_ic_summary_too_short_series(self):
        short = F.ic_summary(pd.Series([0.1, np.nan, 0.2]))
        assert short["n_days"] == 2 and np.isnan(short["ic_se"]) and np.isnan(short["ic_p_value"])

    def test_ic_decay_peaks_at_the_true_horizon(self, panel):
        _, returns, _ = panel
        factor = F.forward_returns(returns, 5)  # factor du bao chinh xac return 5 ngay
        decay = F.ic_decay(factor, returns, horizons=(1, 5, 21))
        assert list(decay.index) == [1, 5, 21]
        assert decay.loc[5, "mean_ic"] == pytest.approx(1.0)
        assert decay.loc[5, "mean_ic"] > decay.loc[1, "mean_ic"]
        assert decay.loc[5, "mean_ic"] > decay.loc[21, "mean_ic"]
        assert decay.loc[21, "n_eff"] == pytest.approx(decay.loc[21, "n_days"] / 21)


# ═══════════════════════════════════════════════════════════════
# 7. Portfolio diagnostics
# ═══════════════════════════════════════════════════════════════


class TestPortfolioDiagnostics:
    """Quantile returns, turnover, long-short spread va bao cao tong hop."""

    @pytest.fixture(scope="class")
    @classmethod
    def wide(cls):
        return _sample_panel(k=20)

    def test_quantile_returns_monotonic_for_perfect_factor(self, wide):
        _, returns, _ = wide
        qr = F.quantile_returns(F.forward_returns(returns, 1), returns, n_quantiles=5, horizon=1)
        assert list(qr.columns) == ["Q1", "Q2", "Q3", "Q4", "Q5"]
        assert qr.mean().is_monotonic_increasing
        assert (qr["Q5"] > qr["Q1"]).all(), "factor = return tuong lai -> Q5 luon thang Q1"

    def test_quantile_returns_annualisation(self, wide):
        _, returns, _ = wide
        qr = F.quantile_returns(F.forward_returns(returns, 5), returns, n_quantiles=5, horizon=5)
        # 20 ma / 5 nhom = 4 ma moi nhom; Q5 = 4 ma co forward return cao nhat, nhan 252/5
        top4 = F.forward_returns(returns, 5).iloc[0].sort_values().iloc[-4:].mean()
        assert qr["Q5"].iloc[0] == pytest.approx(top4 * 252 / 5)

    def test_quantile_returns_drops_days_with_too_few_names(self, wide):
        _, returns, _ = wide
        sparse = F.forward_returns(returns, 1).copy()
        sparse.iloc[10, 11:] = np.nan  # con 11 ten >= 2*5 -> giu
        sparse.iloc[20, 9:] = np.nan  # con 9 ten < 2*5 -> loai
        qr = F.quantile_returns(sparse, returns, n_quantiles=5)
        assert sparse.index[10] in qr.index and sparse.index[20] not in qr.index

    def test_turnover_static_factor_is_zero(self):
        to = F.factor_turnover(_frame(np.tile(np.arange(10.0), (5, 1))), n_quantiles=5)
        assert to.name == "top_q_turnover"
        assert np.isnan(to.iloc[0]), "ngay dau khong co gi de so sanh"
        np.testing.assert_allclose(to.iloc[1:], 0.0)

    def test_turnover_full_swap_is_two(self):
        # dao nguoc thu tu moi ngay -> top quintile thay moi hoan toan -> 2.0
        base = np.arange(10.0)
        flip = _frame(np.array([base if i % 2 == 0 else -base for i in range(5)]))
        np.testing.assert_allclose(F.factor_turnover(flip).iloc[1:], 2.0)

    def test_turnover_resets_after_empty_day(self):
        vals = np.tile(np.arange(10.0), (5, 1))
        vals[2] = np.nan
        to = F.factor_turnover(_frame(vals))
        assert np.isnan(to.iloc[2]), "ngay khong co factor -> NaN"
        assert np.isnan(to.iloc[3]), "ngay sau ngay rong -> NaN, khong phai 1.0"
        assert to.iloc[4] == 0.0

    def test_spread_summary_default_columns(self):
        rng = np.random.default_rng(11)
        qr = pd.DataFrame({f"Q{i}": rng.normal(0.02 * i, 0.1, 250) for i in range(1, 6)})
        s = F.quantile_spread_summary(qr)
        assert s["spread"] == pytest.approx((qr["Q5"] - qr["Q1"]).mean())
        assert s["monotonicity"] == pytest.approx(1.0)
        assert s["t_stat"] > 0 and s["n_days"] == 250

    def test_spread_summary_explicit_columns_and_horizon(self):
        rng = np.random.default_rng(11)
        qr = pd.DataFrame({f"Q{i}": rng.normal(0.02 * i, 0.1, 250) for i in range(1, 6)})
        s = F.quantile_spread_summary(qr, horizon=5, top="Q1", bottom="Q5")
        spread = (qr["Q1"] - qr["Q5"]).to_numpy()
        assert s["spread"] == pytest.approx(spread.mean())
        assert s["t_stat"] == pytest.approx(spread.mean() / F._newey_west_se(spread, lags=4))
        assert s["monotonicity"] == pytest.approx(1.0), "monotonicity khong phu thuoc top/bottom"

    def test_spread_summary_empty_spread(self):
        qr = pd.DataFrame({"Q1": [np.nan, 1.0], "Q2": [2.0, np.nan], "Q3": [3.0, 3.0]})
        s = F.quantile_spread_summary(qr, top="Q2", bottom="Q1")
        assert s["n_days"] == 0 and np.isnan(s["spread"]) and np.isnan(s["t_stat"])

    def test_validate_factor_returns_full_scorecard(self, panel):
        prices, returns, _ = panel
        rep = F.validate_factor(F.momentum(prices, lookback=60, skip=5), returns, horizons=(1, 5))
        assert set(rep) == {
            "ic_series",
            "ic_summary",
            "ic_decay",
            "quantile_returns_mean",
            "turnover_mean",
        }
        assert rep["ic_summary"]["n_days"] == len(rep["ic_series"])
        assert list(rep["ic_decay"].index) == [1, 5]
        assert list(rep["quantile_returns_mean"].index) == ["Q1", "Q2", "Q3", "Q4", "Q5"]
        assert 0.0 <= rep["turnover_mean"] <= 2.0


# ═══════════════════════════════════════════════════════════════
# 8. Splits & stability
# ═══════════════════════════════════════════════════════════════


class TestSplitsAndStability:
    """Chia train/val/test co purge va kiem tra do on dinh IC qua tung split."""

    IDX = pd.bdate_range("2019-01-01", "2021-12-31")

    def test_split_dates_no_overlap_even_if_unsorted(self):
        shuffled = self.IDX[np.random.default_rng(9).permutation(len(self.IDX))]
        s = F.split_dates(shuffled, "2019-12-31", "2020-12-31")
        assert s["train"].max() < s["val"].min() and s["val"].max() < s["test"].min()
        assert sum(len(v) for v in s.values()) == len(self.IDX)

    def test_split_dates_purges_last_horizon_days(self):
        s0 = F.split_dates(self.IDX, "2019-12-31", "2020-12-31")
        s5 = F.split_dates(self.IDX, "2019-12-31", "2020-12-31", horizon=5)
        for k in s0:
            assert s5[k].equals(s0[k][:-5]), "phai cat 5 ngay CUOI moi split"

    def test_split_dates_horizon_longer_than_split(self):
        tiny = F.split_dates(self.IDX[:10], "2019-01-03", "2019-01-08", horizon=100)
        assert all(len(v) == 0 for v in tiny.values())

    @pytest.fixture
    def ic_panel(self):
        idx = pd.bdate_range("2020-01-01", periods=300)
        ic = pd.DataFrame(
            {"good": np.random.default_rng(10).normal(0.05, 0.1, 300), "sparse": np.nan}, index=idx
        )
        ic.iloc[:50, 1] = 0.01  # "sparse" chi co 50 ngay o dau
        return ic, {"train": idx[:200], "val": idx[200:]}

    def test_ic_by_split_skips_cells_below_min_obs(self, ic_panel):
        ic, splits = ic_panel
        out = F.ic_by_split(ic, splits, horizon=1, min_obs=60)
        assert set(out.index) == {("good", "train"), ("good", "val")}
        assert out.loc[("good", "val"), "n_days"] == 100

    def test_ic_by_split_empty_when_nothing_qualifies(self, ic_panel):
        ic, splits = ic_panel
        assert F.ic_by_split(ic, splits, min_obs=10_000).empty


# ═══════════════════════════════════════════════════════════════
# 9. Look-ahead
# ═══════════════════════════════════════════════════════════════


class TestLookahead:
    """Moi factor tai ngay t chi duoc dung du lieu den t."""

    def test_all_builders_are_causal(self):
        prices, returns, volume = _sample_panel(n=500)
        builders = {
            "momentum": lambda p, r, v: F.momentum(p, 120, 10),
            "reversal": lambda p, r, v: F.short_term_reversal(p, 5),
            "low_vol": lambda p, r, v: F.low_volatility(r, 40),
            "size": lambda p, r, v: F.size_proxy(p),
            "size_liq": lambda p, r, v: F.size_liquidity(p, v, 40),
            "low_beta": lambda p, r, v: F.low_beta(r, window=100),
            "value": lambda p, r, v: F.value_proxy(p, 100),
            "vol_trend": lambda p, r, v: F.volume_trend(v, 5, 40),
            "idio_mom": lambda p, r, v: F.idiosyncratic_momentum(r, lookback=120, skip=10),
            "zscore_mom": lambda p, r, v: F.cross_sectional_zscore(F.momentum(p, 120, 10)),
        }
        res = F.lookahead_check(builders, prices, returns, volume)
        assert res["causal"].all(), f"factor bi leak:\n{res[~res['causal']]}"
        assert (res["compared_cells"] > 0).all()

    def test_leaking_builders_are_flagged(self):
        prices, returns, _ = _sample_panel(n=300)
        builders = {
            "peek_tomorrow": lambda p, r, v: r.shift(-1),  # shift am
            "full_sample": lambda p, r, v: (p - p.mean()) / p.std(),  # scaler fit toan mau
            "all_nan": lambda p, r, v: p * np.nan,  # khong co o nao de so
        }
        res = F.lookahead_check(builders, prices, returns, volume=None, cut=prices.index[150])
        assert not res.loc["peek_tomorrow", "causal"]
        # o dong cut: ban full co gia tri, ban cat thi NaN -> lech NaN o moi ma
        assert res.loc["peek_tomorrow", "nan_mismatch"] == len(returns.columns)
        assert res.loc["full_sample", "max_abs_diff"] > 1e-6
        assert (
            np.isnan(res.loc["all_nan", "max_abs_diff"])
            and res.loc["all_nan", "compared_cells"] == 0
        )
        assert not res.loc["all_nan", "causal"]


# ═══════════════════════════════════════════════════════════════
# 10. Combiners
# ═══════════════════════════════════════════════════════════════


class TestCombiners:
    """Gop factor thanh alpha tong hop va chon trong so."""

    def test_winsorized_zscore_clips_tails(self):
        row = np.r_[np.arange(99.0), 1e6]
        z = F._winsorized_zscore(_frame(row[None, :]), q=0.05)
        np.testing.assert_allclose(z.mean(axis=1), 0.0, atol=1e-12)
        np.testing.assert_allclose(z.std(axis=1), 1.0)
        # outlier 1e6 bi clip ve phan vi 95% -> z-score nho, khong con ~9.9
        clipped = np.clip(row, np.quantile(row, 0.05), np.quantile(row, 0.95))
        assert z.iloc[0, -1] == pytest.approx((clipped[-1] - clipped.mean()) / clipped.std(ddof=1))
        assert z.iloc[0, -1] < 2.0

    def test_combine_equal_weights_rank(self, panel):
        prices, returns, _ = panel
        facs = {"mom": F.momentum(prices, 60, 5), "lv": F.low_volatility(returns, 40)}
        expected = 0.5 * F.cross_sectional_zscore(facs["mom"]) + 0.5 * F.cross_sectional_zscore(
            facs["lv"]
        )
        pd.testing.assert_frame_equal(F.combine_factors(facs), expected)

    @pytest.fixture
    def signed_setup(self, panel):
        prices, returns, _ = panel
        facs = {
            "mom": F.momentum(prices, 60, 5),
            "lv": F.low_volatility(returns, 40),
            "zero": prices * np.nan,
        }
        return facs, {"mom": 3.0, "lv": -1.0, "zero": 0.0}

    def test_combine_signed_weights_winsor(self, signed_setup):
        facs, w = signed_setup
        comp = F.combine_factors(facs, w, method="winsor", winsor_q=0.05)
        # |w| chuan hoa ve tong 1: 3/4 va -1/4; factor trong so 0 bi bo qua
        expected = 0.75 * F._winsorized_zscore(facs["mom"], 0.05) - 0.25 * F._winsorized_zscore(
            facs["lv"], 0.05
        )
        pd.testing.assert_frame_equal(comp, expected)
        assert comp.iloc[-1].notna().all(), "NaN cua factor trong so 0 khong lam rong composite"

    def test_combine_without_zscore(self, signed_setup):
        facs, w = signed_setup
        raw = F.combine_factors(facs, w, zscore_first=False)
        pd.testing.assert_frame_equal(raw, 0.75 * facs["mom"] - 0.25 * facs["lv"])

    def test_combine_skipna_renormalises_weights(self):
        idx = pd.bdate_range("2020-01-01", periods=2)
        a = pd.DataFrame({"X": [1.0, 2.0], "Y": [3.0, np.nan]}, index=idx)
        b = pd.DataFrame({"X": [5.0, np.nan], "Y": [np.nan, np.nan]}, index=idx)
        w = {"a": 0.25, "b": 0.75}

        strict = F.combine_factors({"a": a, "b": b}, w, zscore_first=False)
        assert strict.isna().sum().sum() == 3, "skipna=False: bat ky factor NaN nao -> NaN"

        loose = F.combine_factors({"a": a, "b": b}, w, zscore_first=False, skipna=True)
        assert loose.loc[idx[0], "X"] == pytest.approx(0.25 * 1 + 0.75 * 5)
        assert loose.loc[idx[0], "Y"] == pytest.approx(3.0), (
            "chi con a -> trong so a chuan hoa ve 1"
        )
        assert loose.loc[idx[1], "X"] == pytest.approx(2.0)
        assert np.isnan(loose.loc[idx[1], "Y"]), "khong factor nao co gia tri -> NaN (den = 0)"

    @pytest.mark.parametrize(
        "kwargs, msg",
        [
            ({"method": "zscore"}, "method must be"),
            ({"weights": {"a": 1.0}}, "same keys"),
            ({"weights": {"a": 0.0, "b": 0.0}}, "all weights are zero"),
        ],
    )
    def test_combine_invalid_inputs(self, kwargs, msg):
        f = _frame(np.ones((3, 3)))
        with pytest.raises(ValueError, match=msg):
            F.combine_factors({"a": f, "b": f}, **kwargs)

    ICS = {"mom": 0.03, "lv": 0.01, "bad": -0.02}

    def test_ic_weights_unsigned_drops_negative_ic(self):
        assert F.ic_weights(self.ICS) == pytest.approx({"mom": 0.75, "lv": 0.25, "bad": 0.0})

    def test_ic_weights_floor(self):
        assert F.ic_weights(self.ICS, floor=0.02) == pytest.approx(
            {"mom": 1.0, "lv": 0.0, "bad": 0.0}
        )

    def test_ic_weights_signed_flips_negative_ic(self):
        w = F.ic_weights(self.ICS, signed=True)
        assert w == pytest.approx({"mom": 0.5, "lv": 1 / 6, "bad": -1 / 3})
        assert sum(abs(v) for v in w.values()) == pytest.approx(1.0)

    def test_ic_weights_all_zero(self):
        assert F.ic_weights({"a": -0.1, "b": 0.0}) == {"a": 0.0, "b": 0.0}

    def test_factor_correlation_matrix(self, panel):
        prices, _, _ = panel
        mom = F.momentum(prices, 60, 5)
        facs = {"mom": mom, "neg_mom": -mom, "mom_x2": 2 * mom, "empty": mom * np.nan}
        mat = F.factor_correlation_matrix(facs)
        assert list(mat.index) == list(facs)
        np.testing.assert_allclose(np.diag(mat), 1.0)
        assert mat.loc["mom", "neg_mom"] == pytest.approx(-1.0)
        assert mat.loc["mom", "mom_x2"] == pytest.approx(1.0)
        assert np.isnan(mat.loc["mom", "empty"]), "khong co ngay nao du ten -> NaN"
        pd.testing.assert_frame_equal(mat, mat.T)
