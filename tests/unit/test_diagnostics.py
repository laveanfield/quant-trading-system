"""Unit tests for src/analysis/diagnostics.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.analysis import diagnostics as diag


class TestLoadingAndDataIntegrity:
    """load_returns_panel, missing_report, and dropna_impact."""

    def test_load_returns_panel_log_and_simple(self, tmp_parquet_dir):
        paths = sorted(tmp_parquet_dir.glob("*.parquet"))
        log_ret = diag.load_returns_panel(paths, log=True)
        sim_ret = diag.load_returns_panel(paths, log=False)

        assert log_ret.shape == sim_ret.shape
        assert log_ret.iloc[0].isna().all()
        np.testing.assert_allclose(np.expm1(log_ret.iloc[1:]), sim_ret.iloc[1:], rtol=1e-10)

    def test_missing_report_and_dropna_impact_cases(self):
        dates = pd.bdate_range("2020-01-01", periods=10)
        panel = pd.DataFrame(
            {
                "CLEAN": [np.nan] + [0.01] * 9,
                "GAP": [np.nan, 0.01, 0.01, np.nan, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01],
                "LATE": [np.nan, np.nan, np.nan, 0.01, 0.01, 0.01, 0.01, 0.01, np.nan, np.nan],
                "EMPTY": [np.nan] * 10,
            },
            index=dates,
        )
        rep = diag.missing_report(panel)
        assert rep.loc["CLEAN", "missing_in_range"] == 0
        assert rep.loc["GAP", "missing_in_range"] == 1
        assert rep.loc["LATE", "days_before_listing"] == 3
        assert rep.loc["LATE", "days_after_delisting"] == 2
        assert rep.loc["EMPTY", "n_obs"] == 0

        # Without the EMPTY column, first complete date is index[4] (index[3] has GAP NaN).
        sub = panel[["CLEAN", "GAP", "LATE"]].copy()
        sub.iloc[5, 1] = np.nan  # genuine interior gap after first_complete_date
        imp = diag.dropna_impact(sub)
        assert imp["rows_before"] == 10
        assert imp["first_complete_date"] == dates[4]
        assert imp["rows_lost_interior"] == 3  # index[5] (GAP) + index[8], index[9] (LATE)
        assert "GAP" in imp["culprits"].index

        # Clean panel with zero interior missing days.
        imp_clean = diag.dropna_impact(panel[["CLEAN"]])
        assert imp_clean["rows_lost_interior"] == 0
        assert imp_clean["culprits"].empty

        # All-NaN panel -> first_complete_date is None.
        imp_empty = diag.dropna_impact(panel[["EMPTY"]])
        assert imp_empty["first_complete_date"] is None
        assert imp_empty["rows_after"] == 0


class TestUniverseDiagnostics:
    """summary_table, stationarity_table, heteroskedasticity_table, PCA, clustering, regimes."""

    def test_summary_stationarity_and_heteroskedasticity_tables(self, synthetic_market):
        _, returns, _ = synthetic_market
        sub = returns.iloc[:250, :4].copy()
        sub["FLAT"] = 0.0

        summary = diag.summary_table(sub)
        assert len(summary) == 5
        assert np.isnan(summary.loc["FLAT", "sharpe_ann"])
        assert (summary.drop("FLAT")["vol_ann"] > 0).all()

        stat_tbl = diag.stationarity_table(returns.iloc[:250, :3], maxlag=5)
        assert set(stat_tbl.index) == set(returns.columns[:3])
        assert stat_tbl["return_stationary_5pct"].all()

        het_tbl = diag.heteroskedasticity_table(returns.iloc[:250, :3], lags=5)
        assert {
            "arch_lm_pvalue",
            "ljungbox_return_pvalue",
            "ljungbox_return2_pvalue",
            "jarque_bera_pvalue",
        } <= set(het_tbl.columns)

    def test_pca_clustering_and_rolling_cross_section(self, synthetic_market, synthetic_sector_map):
        _, returns, _ = synthetic_market
        sub = returns.iloc[:200, :6]

        pca_std = diag.pca_returns(sub, standardize=True, n_components=3)
        assert list(pca_std["explained_variance_ratio"].index) == ["PC1", "PC2", "PC3"]
        assert pca_std["loadings"].shape == (6, 3)
        assert pca_std["scores"].shape == (200, 3)
        assert (pca_std["loadings"].sum(axis=0) >= -1e-12).all()

        pca_cov = diag.pca_returns(sub, standardize=False)
        assert pca_cov["cumulative"].iloc[-1] == pytest.approx(1.0)

        z, dist = diag.correlation_linkage(sub)
        assert dist.shape == (6, 6)
        np.testing.assert_allclose(np.diag(dist), 0.0)

        cl_no_sec = diag.cluster_vs_sector(z, sub.columns, n_clusters=2)
        assert "sector" not in cl_no_sec.columns and cl_no_sec["cluster"].nunique() == 2

        cl_sec = diag.cluster_vs_sector(
            z, sub.columns, n_clusters=2, sector_map=synthetic_sector_map
        )
        assert "sector" in cl_sec.columns

        cs = diag.rolling_cross_section_stats(sub, window=60, step=20)
        assert list(cs.columns) == ["pc1_share", "avg_pairwise_corr"]
        assert len(cs) > 0
        assert cs["pc1_share"].between(0.0, 1.0).all()

    def test_equal_weight_split_regimes_and_labels(self, synthetic_market):
        _, returns, _ = synthetic_market
        ew = diag.equal_weight_portfolio(returns)
        assert ew.name == "equal_weight" and len(ew) == len(returns)

        train_end = str(returns.index[199].date())
        val_end = str(returns.index[299].date())
        regimes = diag.split_regime_table(returns, train_end=train_end, val_end=val_end)
        assert list(regimes.index) == ["train", "val", "test"]
        assert regimes["n_days"].sum() == len(returns)

        # When val_end is past the last date, the empty test split is skipped cleanly.
        regimes_no_test = diag.split_regime_table(
            returns, train_end=train_end, val_end=str(returns.index[-1].date())
        )
        assert list(regimes_no_test.index) == ["train", "val"]

        lbl_sign = diag.make_forward_labels(returns, horizon=5, mode="sign")
        assert lbl_sign.iloc[-5:].isna().all().all()
        assert set(lbl_sign.stack().dropna().unique()) <= {0.0, 1.0}

        lbl_cs = diag.make_forward_labels(returns, horizon=5, mode="cross_sectional", quantile=0.25)
        bal = diag.label_balance_by_year(lbl_cs)
        assert list(bal.columns) == ["n_labels", "pct_class1"]
        assert bal["pct_class1"].between(45.0, 55.0).all()

        with pytest.raises(ValueError, match="mode must be"):
            diag.make_forward_labels(returns, mode="invalid")
