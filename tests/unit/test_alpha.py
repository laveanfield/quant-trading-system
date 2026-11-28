"""
tests/test_alpha.py
Chay: pytest tests/test_alpha.py -v  (tu project root)

Coverage HTML:
    pytest tests/test_alpha.py --cov=src.strategies.alpha --cov-branch \
        --cov-report=term-missing --cov-report=html:reports/coverage_alpha

Kiem thu src/strategies/alpha.py theo thu tu pipeline ML:
  1. TestCausalScaling     _rolling_median_mad, _scale_causal
  2. TestFeatureBuilder    cot dau ra, khong nhin truoc tuong lai, cac tuy chon
  3. TestLabelBuilder      nhan cross_sectional / sign / tertile
  4. TestWalkForwardCV     chia fold theo ngay, purge, embargo
  5. TestModelsAndMetrics  default_models, fold_metrics, feature_importance_df
  6. TestTraining          ModelTrainer, walk_forward_validate, tune_hyperparameters
  7. TestOutOfSample       walk_forward_predict, grid_search_wf, horizon_scan, ...

Mo hinh duoc test tren du lieu gia lap co cai san tin hieu: feature "signal" = rank cua
return 5 ngay toi + nhieu, nen mo hinh tot phai tim ra no.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

from src.config.config import VAL_END
from src.data.preprocessing import rolling_median_mad
from src.factors.factors import forward_returns
from src.strategies import alpha as A

H = 5  # horizon nhan trong du lieu gia lap


# ///////////////////////////////////////////
# Du lieu mau
# ///////////////////////////////////////////


def _market(n=500, k=6, seed=0, start="2020-01-01"):
    """Gia, log return, volume (dates x tickers)."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, periods=n)
    cols = [f"T{i}" for i in range(k)]
    rets = pd.DataFrame(rng.normal(0.0003, 0.015, (n, k)), index=idx, columns=cols)
    prices = 100 * np.exp(rets.cumsum())
    volume = pd.DataFrame(rng.lognormal(13, 0.3, (n, k)), index=idx, columns=cols)
    return prices, rets, volume


def _stack(df):
    s = df.stack()
    s.index.names = ["date", "ticker"]
    return s


def _planted(seed=1, k=20):
    """Feature panel (date, ticker) co 1 feature du bao duoc that, nhan horizon H."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2021-01-01", "2024-06-28")
    rets = pd.DataFrame(
        rng.normal(0, 0.01, (len(idx), k)), index=idx, columns=[f"T{i:02d}" for i in range(k)]
    )
    fwd = forward_returns(rets, H)
    signal = fwd.rank(axis=1, pct=True) - 0.5 + rng.normal(0, 0.3, fwd.shape)
    noise = pd.DataFrame(rng.normal(size=fwd.shape), index=idx, columns=rets.columns)
    X = pd.DataFrame({"signal": _stack(signal), "noise": _stack(noise)})
    y = A.LabelBuilder(horizon=H).build(rets).reindex(X.index)
    y.attrs["horizon"] = H
    return X, y, rets


def _cv(**kw):
    base = dict(min_train_size=150, val_size=60, step=60, purge=H, end=VAL_END)
    return A.WalkForwardCV(**{**base, **kw})


@pytest.fixture(scope="module")
def planted():
    return _planted()


@pytest.fixture(scope="module")
def market():
    return _market()


SMALL_WINDOWS = {"micro": 5, "short": 21, "medium": 30}


# ═══════════════════════════════════════════════════════════════
# 1. Causal scaling
# ═══════════════════════════════════════════════════════════════


class TestCausalScaling:
    """Scaler chi dung cac dong TRUOC t (EDA section 8)."""

    def test_rolling_median_mad_matches_pandas(self):
        x = pd.Series(np.random.default_rng(2).normal(size=120))
        med, mad = rolling_median_mad(x.to_numpy(), 20, chunk=7)  # chunk nho -> nhieu block
        np.testing.assert_allclose(med, x.rolling(20).median(), equal_nan=True)
        ref = x.rolling(20).apply(lambda w: np.median(np.abs(w - np.median(w))), raw=True)
        np.testing.assert_allclose(mad, ref, equal_nan=True)

    def test_rolling_median_mad_short_series_is_nan(self):
        med, mad = rolling_median_mad(np.arange(5.0), 10)
        assert np.isnan(med).all() and np.isnan(mad).all()

    @pytest.mark.parametrize("robust", [True, False])
    def test_scale_uses_only_preceding_rows(self, robust):
        x = pd.DataFrame({"a": np.random.default_rng(3).normal(size=100)})
        fb = A.FeatureBuilder(scale_window=20, robust=robust, clip=None)
        z = fb._scale(x)
        assert z["a"].iloc[:20].isna().all()
        # thay doi gia tri tai t KHONG doi thong ke dung de scale tai t
        bumped = x.copy()
        bumped.iloc[50, 0] += 100
        zb = fb._scale(bumped)
        hist = x["a"].iloc[30:50]
        centre, scale = (
            (hist.median(), 1.4826 * (hist - hist.median()).abs().median())
            if robust
            else (hist.mean(), hist.std())
        )
        assert zb["a"].iloc[50] == pytest.approx((bumped["a"].iloc[50] - centre) / scale)

    def test_scale_clips_and_constant_column_is_nan(self):
        x = pd.DataFrame(
            {"jump": np.r_[np.random.default_rng(4).normal(size=40), 1e3], "flat": np.ones(41)}
        )
        z = A.FeatureBuilder(scale_window=20, robust=True, clip=5.0)._scale(x)
        assert z["jump"].iloc[-1] == 5.0
        assert z["flat"].isna().all(), "scale = 0 -> NaN, khong phai inf"


# ═══════════════════════════════════════════════════════════════
# 2. Feature builder
# ═══════════════════════════════════════════════════════════════


class TestFeatureBuilder:
    """Panel feature (date, ticker), nhan qua."""

    @pytest.fixture(scope="class")
    @classmethod
    def panel(cls, market):
        prices, rets, volume = market
        return A.FeatureBuilder(windows=SMALL_WINDOWS, scale_window=40).build(prices, rets, volume)

    def test_output_index_and_feature_groups(self, panel, market):
        assert panel.index.names == ["date", "ticker"]
        assert set(panel.index.get_level_values("ticker")) == set(market[0].columns)
        cols = set(panel.columns)
        assert {
            "f_mom_12_1",
            "f_str",
            "f_lowvol",
            "f_value",
            "was_clipped",
            "avg_corr_short",
            "avg_corr_medium",
            "corr_regime",
        } <= cols
        assert "rsi_micro_cs_rank" in cols and "vol_ratio_5_63" in cols
        # factor / regime / flag khong bi rank them lan nua
        assert not any(
            c.startswith(("f_", "avg_corr", "corr_regime", "was_clipped"))
            for c in cols
            if c.endswith("_cs_rank")
        )

    def test_scaled_features_respect_clip(self, panel):
        scaled = [
            c
            for c in panel.columns
            if c.startswith(("rsi_", "mom_", "vol_")) and "_cs_rank" not in c
        ]
        assert panel[scaled].abs().max().max() <= 5.0
        assert set(panel["was_clipped"].dropna().unique()) <= {0.0, 1.0}

    def test_regime_is_identical_across_tickers(self, panel):
        assert (panel["avg_corr_short"].dropna().groupby(level="date").nunique() == 1).all()

    @staticmethod
    def _truncated_diff(panel, market, complete_only):
        prices, rets, volume = market
        cut = rets.index[450]  # vai feature co cua so 252 ngay co dinh + scaler 40
        part = A.FeatureBuilder(windows=SMALL_WINDOWS, scale_window=40).build(
            prices.loc[:cut], rets.loc[:cut], volume.loc[:cut]
        )
        if complete_only:
            part = part.dropna()
        full = panel.loc[part.index, part.columns]
        both = full.notna() & part.notna()
        assert both.to_numpy().sum() > 0
        return np.nanmax((full - part).where(both).abs().to_numpy())

    def test_no_lookahead_on_complete_rows(self, panel, market):
        # dong du feature = dong mo hinh thuc su dung
        assert self._truncated_diff(panel, market, complete_only=True) < 1e-9

    def test_no_lookahead_every_cell(self, panel, market):
        assert self._truncated_diff(panel, market, complete_only=False) < 1e-9

    def test_extra_factors_and_sector_neutral(self, market):
        prices, rets, volume = market
        sectors = {t: "A" if i < 3 else "B" for i, t in enumerate(prices.columns)}
        fb = A.FeatureBuilder(
            windows=SMALL_WINDOWS, scale_window=40, extra_factors=True, sector_map=sectors
        )
        panel = fb.build(prices, rets, volume)
        assert {"f_lowbeta", "f_size_liq", "f_str_sn", "f_lowvol_sn", "f_lowbeta_sn"} <= set(
            panel.columns
        )

    def test_short_windows_skip_regime_and_volume_optional(self, market):
        prices, rets, _ = market
        panel = A.FeatureBuilder(windows={"a": 5, "b": 10}, scale_window=40, clip=None).build(
            prices, rets
        )
        assert not any(
            c.startswith(("avg_corr", "corr_regime", "vol_trend", "was_clipped"))
            for c in panel.columns
        )


# ═══════════════════════════════════════════════════════════════
# 3. Label builder
# ═══════════════════════════════════════════════════════════════


class TestLabelBuilder:
    """Nhan tai t dung return t+1 .. t+h."""

    # 10 ma, return moi ma khong doi -> thu hang co dinh: T0 thap nhat, T9 cao nhat
    RETS = pd.DataFrame(
        np.tile((np.arange(10) - 4.5) * 0.001, (30, 1)),
        index=pd.bdate_range("2021-01-01", periods=30),
        columns=[f"T{i}" for i in range(10)],
    )

    def test_cross_sectional_top_bottom_quintile(self):
        y = A.LabelBuilder(horizon=3, mode="cross_sectional", quantile=0.2).build(self.RETS)
        day = y.xs(self.RETS.index[0], level="date")
        assert list(day.dropna().index) == ["T0", "T1", "T8", "T9"], "2 ma moi dau (10 x 0.2)"
        assert (day[["T0", "T1"]] == 0).all() and (day[["T8", "T9"]] == 1).all()
        assert y.name == "label" and y.attrs["horizon"] == 3
        last = y.index.get_level_values("date") > self.RETS.index[-4]
        assert y[last].isna().all(), "3 ngay cuoi khong co return tuong lai"

    def test_sign_and_tertile(self):
        sign = (
            A.LabelBuilder(horizon=2, mode="sign")
            .build(self.RETS)
            .xs(self.RETS.index[0], level="date")
        )
        assert list(sign) == [0.0] * 5 + [1.0] * 5
        ter = (
            A.LabelBuilder(horizon=2, mode="tertile")
            .build(self.RETS)
            .xs(self.RETS.index[0], level="date")
        )
        assert set(ter) == {0.0, 1.0, 2.0} and ter.is_monotonic_increasing

    def test_tertile_needs_six_names(self):
        ter = A.LabelBuilder(horizon=2, mode="tertile").build(self.RETS.iloc[:, :5])
        assert ter.isna().all()

    def test_label_at_t_ignores_return_at_t(self):
        bumped = self.RETS.copy()
        bumped.iloc[10, 0] = 1.0  # T0 tang vot dung ngay thu 10
        a = A.LabelBuilder(horizon=3).build(self.RETS)
        b = A.LabelBuilder(horizon=3).build(bumped)
        d = self.RETS.index
        assert a[(d[10], "T0")] == b[(d[10], "T0")], "return ngay t khong thuoc nhan ngay t"
        assert a[(d[9], "T0")] == 0 and b[(d[9], "T0")] == 1, "nhung thuoc nhan ngay t-1"

    def test_invalid_mode(self):
        with pytest.raises(ValueError, match="mode must be"):
            A.LabelBuilder(mode="up")


# ═══════════════════════════════════════════════════════════════
# 4. Walk-forward CV
# ═══════════════════════════════════════════════════════════════


class TestWalkForwardCV:
    """Fold cat theo ngay, khoang trong = purge + embargo."""

    DATES = pd.bdate_range("2020-01-01", periods=300)

    def test_gap_between_train_and_val(self):
        cv = A.WalkForwardCV(min_train_size=100, val_size=50, step=50, purge=5, embargo=3)
        assert cv.gap == 8
        folds = list(cv.split(self.DATES))
        assert len(folds) == cv.n_splits(self.DATES) == 4
        for tr, va in folds:
            assert self.DATES.get_loc(va[0]) - self.DATES.get_loc(tr[-1]) - 1 == 8
            assert tr[0] == self.DATES[0], "mac dinh: cua so mo rong"

    def test_start_end_rolling_and_short_tail(self):
        cv = A.WalkForwardCV(
            min_train_size=100,
            val_size=50,
            step=50,
            purge=0,
            start=self.DATES[150],
            end=self.DATES[269],
            max_train_size=60,
        )
        folds = list(cv.split(self.DATES))
        assert folds[0][1][0] == self.DATES[150]
        assert all(len(tr) == 60 for tr, _ in folds), "max_train_size -> cua so truot"
        # end cat con 270 ngay: khoi cuoi 250..269 chi co 20 ngay < min_val_size=21 -> bo
        assert folds[-1][1][-1] == self.DATES[249]
        longer = A.WalkForwardCV(
            min_train_size=100, val_size=50, step=50, purge=0, end=self.DATES[279]
        )
        assert len(list(longer.split(self.DATES))[-1][1]) == 30, "khoi cuoi 30 ngay >= 21 -> giu"

    def test_summary_and_validation(self):
        cv = A.WalkForwardCV(min_train_size=100, val_size=50, step=50, purge=0)
        s = cv.summary(self.DATES)
        assert list(s.columns) == [
            "train_start",
            "train_end",
            "n_train_dates",
            "val_start",
            "val_end",
            "n_val_dates",
        ]
        assert A.WalkForwardCV(min_train_size=1000).summary(self.DATES).empty
        for bad in ({"purge": -1}, {"step": 0}):
            with pytest.raises(ValueError):
                A.WalkForwardCV(**bad)


# ═══════════════════════════════════════════════════════════════
# 5. Models & metrics
# ═══════════════════════════════════════════════════════════════


class TestModelsAndMetrics:
    """Danh muc mo hinh, chi so tung fold, feature importance."""

    def test_default_models(self):
        models = A.default_models(random_state=0)
        assert {"logistic_regression", "random_forest", "gradient_boosting"} <= set(models)
        assert ("xgboost" in models) == A._HAS_XGB
        assert models["random_forest"].min_samples_leaf == 50

    def test_default_models_without_xgboost(self, monkeypatch):
        # nap mot ban rieng cua alpha.py trong luc "import xgboost" bi chan -> nhanh ImportError
        import importlib.util

        monkeypatch.setitem(sys.modules, "xgboost", None)
        spec = importlib.util.spec_from_file_location("alpha_no_xgb", A.__file__)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        assert not mod._HAS_XGB and "xgboost" not in mod.default_models()

    def test_fold_metrics_binary(self):
        y = np.array([0, 0, 1, 1])
        prob = np.array([[0.9, 0.1], [0.6, 0.4], [0.3, 0.7], [0.2, 0.8]])
        m = A.fold_metrics(y, (prob[:, 1] > 0.5).astype(int), prob, np.array([0, 1]))
        assert m["accuracy"] == 1.0 and m["roc_auc"] == 1.0 and m["ic_prob"] > 0.8
        assert m["log_loss_val"] == pytest.approx(-np.mean(np.log([0.9, 0.6, 0.7, 0.8])))

    def test_fold_metrics_multiclass(self):
        y = np.array([0, 1, 2, 0, 1, 2])
        prob = np.eye(3)[y] * 0.7 + 0.1
        m = A.fold_metrics(y, y, prob, np.array([0, 1, 2]))
        assert m["roc_auc"] == 1.0 and np.isnan(m["avg_precision"]) and np.isnan(m["ic_prob"])

    def test_feature_importance_df(self):
        rng = np.random.default_rng(5)
        X = rng.normal(size=(200, 2))
        y = (X[:, 0] > 0).astype(int)
        for model in (
            LogisticRegression(),
            RandomForestClassifier(n_estimators=10, random_state=0),
        ):
            fi = A.feature_importance_df(model.fit(X, y), ["sig", "noise"], "m")
            assert list(fi["feature"]) == ["sig", "noise"] and (fi["model"] == "m").all()
        assert A.feature_importance_df(KNeighborsClassifier().fit(X, y), ["a", "b"], "knn").empty


# ═══════════════════════════════════════════════════════════════
# 6. Training
# ═══════════════════════════════════════════════════════════════


class TestTraining:
    """Fit / danh gia mot fold, chay walk-forward cho nhieu mo hinh, tune tren 1 fold."""

    @pytest.fixture(scope="class")
    @classmethod
    def split(cls, planted):
        X, y, _ = planted
        d = X.index.get_level_values("date")
        tr, va = (
            d < pd.Timestamp("2022-06-01"),
            (d >= pd.Timestamp("2022-07-01")) & (d < pd.Timestamp("2022-10-01")),
        )
        return X[tr], y[tr], X[va], y[va]

    def test_model_trainer_finds_signal(self, split):
        res = A.ModelTrainer(LogisticRegression(), "lr").fit_predict(*split)
        assert res["metrics"]["roc_auc"] > 0.8
        assert res["feature_importance"]["feature"].iloc[0] == "signal"
        assert res["n_train"] > 100 and list(res["classes"]) == [0.0, 1.0]

    @pytest.mark.skipif(not A._HAS_XGB, reason="xgboost chua cai")
    def test_xgboost_trains_like_other_models(self, split):
        res = A.ModelTrainer(A.default_models()["xgboost"], "xgb").fit_predict(*split)
        assert res["metrics"]["roc_auc"] > 0.8
        assert res["feature_importance"]["feature"].iloc[0] == "signal"

    def test_model_trainer_errors(self, split):
        Xtr, ytr, Xva, yva = split
        trainer = A.ModelTrainer(LogisticRegression(), "lr")
        assert (
            "insufficient" in trainer.fit_predict(Xtr.iloc[:50], ytr.iloc[:50], Xva, yva)["error"]
        )
        ones = ytr[ytr == 1]
        assert "one class" in trainer.fit_predict(Xtr.loc[ones.index], ones, Xva, yva)["error"]

    def test_model_trainer_single_class_validation(self, split):
        Xtr, ytr, Xva, yva = split
        only_up = yva[yva == 1]
        res = A.ModelTrainer(LogisticRegression(), "lr").fit_predict(
            Xtr, ytr, Xva.loc[only_up.index], only_up
        )
        assert np.isnan(res["metrics"]["roc_auc"]), "AUC khong xac dinh khi val chi co 1 lop"

    def test_walk_forward_validate(self, planted):
        X, y, _ = planted
        models = {
            "lr": LogisticRegression(),
            "rf": RandomForestClassifier(n_estimators=20, min_samples_leaf=20, random_state=0),
        }
        out = A.walk_forward_validate(
            X, y, models, _cv(min_train_size=3), feature_cols=["signal", "noise"]
        )
        assert "insufficient" in out["lr"].loc[0, "error"], (
            "fold 0 qua it du lieu -> ghi loi, khong dung"
        )
        assert (out["lr"]["roc_auc"].dropna() > 0.7).all() and (
            out["rf"]["roc_auc"].dropna() > 0.7
        ).all()
        top = out["feature_importance"].groupby("model").first()["feature"]
        assert (top == "signal").all()

    def test_tune_hyperparameters(self, split):
        res = A.tune_hyperparameters("logistic_regression", LogisticRegression(), *split)
        assert res["best_params"] in A._PARAM_GRIDS["logistic_regression"]
        scores = [s for _, s in res["all_results"]]
        assert scores == sorted(scores, reverse=True) and res["best_score"] == scores[0]
        with pytest.raises(ValueError, match="No built-in grid"):
            A.tune_hyperparameters("svm", LogisticRegression(), *split)
        Xtr, ytr, Xva, yva = split
        failed = A.tune_hyperparameters(
            "lr",
            LogisticRegression(),
            Xtr.iloc[:10],
            ytr.iloc[:10],
            Xva,
            yva,
            param_grid=[{"C": 1.0}],
        )
        assert "error" in failed


# ═══════════════════════════════════════════════════════════════
# 7. Out-of-sample
# ═══════════════════════════════════════════════════════════════


class TestOutOfSample:
    """Diem out-of-sample cho MOI dong cua ngay val, tune theo nhieu fold."""

    @pytest.fixture(scope="class")
    @classmethod
    def predicted(cls, planted):
        X, y, rets = planted
        return A.walk_forward_predict(
            X,
            y,
            LogisticRegression(),
            _cv(min_train_size=3),
            forward=forward_returns(rets, H),
            importance=True,
            max_rows=500,
        )

    def test_scores_every_row_including_unlabelled(self, predicted, planted):
        X, y, _ = planted
        scores = predicted["scores"]
        per_day = scores.groupby(level="date").size()
        assert (per_day == 20).all(), "ca 20 ma deu duoc cham, khong chi 8 ma co nhan"
        assert y.reindex(scores.index).isna().mean() > 0.5
        assert scores.index.is_unique and scores.between(0, 1).all()

    def test_fold_table_and_importance(self, predicted):
        folds = predicted["folds"]
        assert "unusable" in folds.loc[0, "error"]
        good = folds.drop(index=0)
        assert (good["rank_ic"] > 0.3).all() and (good["roc_auc"] > 0.7).all()
        assert predicted["importance"].mean().idxmax() == "signal"
        assert len(predicted["splits"]) == len(folds)

    def test_scores_to_panel(self, predicted, planted):
        _, _, rets = planted
        panel = A.scores_to_panel(predicted["scores"], rets)
        assert panel.index.equals(rets.index) and panel.columns.equals(rets.columns)
        assert A.scores_to_panel(predicted["scores"]).shape[1] == 20

    def test_purge_guard_and_label_checks(self, planted):
        X, y, _ = planted
        with pytest.raises(ValueError, match="shorter than the label horizon"):
            A.walk_forward_predict(X, y, LogisticRegression(), _cv(purge=2))
        A._check_purge(_cv(purge=2), y, allow_overlap=True)
        with pytest.raises(ValueError, match="binary labels"):
            A.walk_forward_predict(X, (y * 2).rename("label"), LogisticRegression(), _cv())
        with pytest.warns(UserWarning, match="every row of the design matrix has a label"):
            A._prepare(X, y.fillna(0), None, None)
        with pytest.raises(ValueError, match="no walk-forward fold fits"):
            A.walk_forward_predict(X, y, LogisticRegression(), _cv(min_train_size=10_000))

    def test_grid_search_wf(self, planted):
        X, y, rets = planted
        fwd = forward_returns(rets, H)
        grid = A.grid_search_wf(
            lambda **p: LogisticRegression(**p),
            {"C": [1e-4, 1.0]},
            X,
            y,
            _cv(),
            metric="rank_ic",
            forward=fwd,
        )
        assert grid.attrs["n_configs"] == 2 and grid["objective"].is_monotonic_decreasing
        listed = A.grid_search_wf(LogisticRegression(), [{"C": 1.0}], X, y, _cv())
        assert listed.loc[0, "C"] == 1.0 and listed.loc[0, "n_folds"] > 0

    def test_grid_search_guards(self, planted):
        X, y, _ = planted
        with pytest.raises(ValueError, match="past VAL_END"):
            A.grid_search_wf(LogisticRegression(), {"C": [1.0]}, X, y, _cv(end=None))
        with pytest.raises(ValueError, match="empty"):
            A.grid_search_wf(LogisticRegression(), [], X, y, _cv())
        with pytest.raises(ValueError, match="pass forward"):
            A.grid_search_wf(LogisticRegression(), {"C": [1.0]}, X, y, _cv(), metric="rank_ic")

    def test_permutation_importance_edge_cases(self, planted):
        X, y, _ = planted
        lab = y.dropna().index[:3000]
        model = LogisticRegression().fit(X.loc[lab], y[lab].astype(int))
        imp = A.oos_permutation_importance(model, X.loc[lab], y[lab], n_repeats=2, max_rows=1000)
        assert imp.index[0] == "signal"
        ones = y[lab][y[lab] == 1].index
        assert A.oos_permutation_importance(model, X.loc[ones], y[ones]).isna().all()

    def test_horizon_scan(self, planted):
        X, _, rets = planted
        out = A.horizon_scan(X, rets, {"lr": LogisticRegression()}, horizons=(5, 10), cv=_cv())
        assert list(out.index) == [(5, "lr"), (10, "lr")]
        assert out.loc[(5, "lr"), "auc_mean"] > 0.7, "feature duoc cai cho horizon 5"

    def test_build_ml_dataset(self):
        prices, rets, volume = _market(n=620, k=5, seed=6)
        X, y = A.build_ml_dataset(prices, rets, volume, label_horizon=10)
        assert X.index.equals(y.index) and y.notna().all() and y.attrs["horizon"] == 10
        X2, y2 = A.build_ml_dataset(prices, rets, label_horizon=10, keep_unlabelled=True, clip=None)
        assert len(X2) > len(X) and y2.isna().any() and y2.index.equals(X2.index)
