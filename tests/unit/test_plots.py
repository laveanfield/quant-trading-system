"""Headless unit tests for src/plots/style.py, src/plots/eda.py, and src/plots/factors.py."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.analysis import diagnostics as diag
from src.data.preprocessing import RobustRollingScaler, RollingScaler
from src.factors import factors as F
from src.plots import eda as p_eda
from src.plots import factors as p_fac
from src.plots import style as p_style


class TestPlotStyleHelpers:
    """Tests for shared typography, colour, contrast, and grid helpers."""

    def test_signed_ink_for_cmap_and_layout_helpers(self, colors):
        assert p_style.signed(-0.0001, digits=1) == "+0.0"
        assert p_style.signed(-1.25, digits=2) == "−1.25"
        assert p_style.signed(2.5, digits=1) == "+2.5"

        cmap = p_style.diverging_cmap(colors)
        assert cmap(0.5)[:3] is not None
        assert p_style.ink_for((0.0, 0.0, 0.0, 1.0)) == "white"
        assert p_style.ink_for((1.0, 1.0, 1.0, 1.0)) == p_style.INK

        fig, axes = p_style.grid_axes(n=3, ncols=2, panel_w=3.0, panel_h=2.0)
        assert isinstance(fig, plt.Figure)
        assert len(axes) == 3
        p_style.style_axes(axes[0], grid_axis="y")
        p_style.panel_title(axes[0], "left title", "right stat")
        p_style.figure_header(fig, "Main title", "Subtitle")
        assert axes[0].get_title(loc="left") == "left title"
        assert axes[0].get_title(loc="right") == "right stat"


class TestEdaPlots:
    """Renders every chart in src/plots/eda.py under Agg and validates returned figures."""

    def test_single_series_and_universe_eda_charts(
        self, synthetic_market, synthetic_sector_map, colors
    ):
        prices, returns, _ = synthetic_market
        sub_ret = returns.iloc[:220, :6]
        s = sub_ret.iloc[:, 0]

        figs = [
            p_eda.plot_return_distribution(s, colors),
            p_eda.plot_correlation_heatmap(sub_ret, cluster=True, annotate=True),
            p_eda.plot_correlation_heatmap(sub_ret, cluster=False, annotate=False),
            p_eda.plot_outlier_zscore(s, colors, z_thresh=2.0),
            p_eda.plot_rolling_volatility(s, colors, window=21),
            p_eda.plot_acf_comparison(s, colors, lags=15),
            p_eda.plot_universe_acf_comparison(sub_ret, colors, lags=15),
            p_eda.plot_qq(s, colors),
            p_eda.plot_stat_histogram(
                sub_ret.std(), colors, title="Vol", xlabel="std", threshold=0.02
            ),
            p_eda.plot_stat_histogram(
                sub_ret.std(), colors, title="Vol", xlabel="std", threshold=None
            ),
        ]
        assert all(isinstance(fig, plt.Figure) for fig in figs)
        plt.close("all")

        # Time split plot.
        p_df = prices.iloc[:120, :1]
        fig_split = p_eda.plot_time_split(
            p_df.iloc[:60], p_df.iloc[60:90], p_df.iloc[90:], p_df.columns[0], colors
        )
        assert isinstance(fig_split, plt.Figure)

        # Missing matrix.
        with_nan = sub_ret.copy()
        with_nan.iloc[:3, 0] = np.nan
        assert isinstance(p_eda.plot_missing_matrix(with_nan, colors), plt.Figure)

        # PCA scree + loadings (with and without sector map).
        pca = diag.pca_returns(sub_ret)
        assert isinstance(p_eda.plot_pca_scree(pca, colors, n_show=5), plt.Figure)
        assert isinstance(
            p_eda.plot_pc_loadings(
                pca["loadings"], colors, component="PC2", sector_map=synthetic_sector_map
            ),
            plt.Figure,
        )
        assert isinstance(
            p_eda.plot_pc_loadings(pca["loadings"], colors, component="PC1", sector_map=None),
            plt.Figure,
        )

        # Correlation dendrogram (with and without sector map).
        z, _ = diag.correlation_linkage(sub_ret)
        assert isinstance(
            p_eda.plot_correlation_dendrogram(
                z, sub_ret.columns, colors, sector_map=synthetic_sector_map
            ),
            plt.Figure,
        )
        assert isinstance(
            p_eda.plot_correlation_dendrogram(z, sub_ret.columns, colors, sector_map=None),
            plt.Figure,
        )

        # Scaler comparison.
        variants = {
            "rolling": RollingScaler(window=30, shift=True).transform(s),
            "robust_clip": RobustRollingScaler(window=30, shift=True, clip=5.0).transform(s),
        }
        assert isinstance(p_eda.plot_scaler_comparison(variants, colors), plt.Figure)

        # Rolling cross-section & split regimes (including empty test split branch).
        cs = diag.rolling_cross_section_stats(sub_ret, window=40, step=20)
        assert isinstance(p_eda.plot_rolling_cross_section(cs, colors), plt.Figure)

        ew = diag.equal_weight_portfolio(sub_ret)
        fig_reg = p_eda.plot_split_regimes(
            ew,
            train_end=str(ew.index[120].date()),
            val_end=str(ew.index[-1].date()),
            colors=colors,
        )
        assert isinstance(fig_reg, plt.Figure)

        # Label balance (with and without train_end).
        lbl = diag.make_forward_labels(returns, horizon=5, mode="sign")
        bal = diag.label_balance_by_year(lbl)
        assert isinstance(
            p_eda.plot_label_balance(bal, colors, train_end=str(returns.index[200].date())),
            plt.Figure,
        )
        assert isinstance(p_eda.plot_label_balance(bal, colors, train_end=None), plt.Figure)


class TestFactorPlots:
    """Renders every chart in src/plots/factors.py under Agg and validates returned figures."""

    def test_all_factor_research_charts(self, synthetic_market, colors):
        prices, returns, _ = synthetic_market
        facs = {
            "momentum": F.momentum(prices, lookback=60, skip=5),
            "reversal": F.short_term_reversal(prices, lookback=5),
            "low_vol": F.low_volatility(returns, window=30),
        }
        fwd5 = F.forward_returns(returns, 5)
        ic_df = pd.DataFrame({k: F.information_coefficient(v, fwd5) for k, v in facs.items()})

        fig_roll = p_fac.plot_rolling_ic(
            ic_df,
            colors,
            window=30,
            horizon=5,
            split_ends={"train end": str(returns.index[250].date())},
            ncols=2,
        )
        assert isinstance(fig_roll, plt.Figure)

        mean_ic = pd.DataFrame(
            {
                h: {
                    k: F.ic_decay(v, returns, horizons=(h,)).loc[h, "mean_ic"]
                    for k, v in facs.items()
                }
                for h in (1, 5)
            }
        )
        t_stat = pd.DataFrame(
            {
                h: {
                    k: F.ic_decay(v, returns, horizons=(h,)).loc[h, "ic_t_stat"]
                    for k, v in facs.items()
                }
                for h in (1, 5)
            }
        )
        assert isinstance(p_fac.plot_ic_decay(mean_ic, t_stat, colors, t_threshold=1.5), plt.Figure)

        qr_means, spread_rows = {}, {}
        for name, fac in facs.items():
            qr = F.quantile_returns(fac, returns, n_quantiles=5, horizon=5)
            excess = qr.sub(qr.mean(axis=1), axis=0)
            qr_means[name] = excess.mean()
            spread_rows[name] = F.quantile_spread_summary(qr, horizon=5)
        fig_qr = p_fac.plot_quantile_returns(
            pd.DataFrame(qr_means).T, pd.DataFrame(spread_rows).T, colors, horizon=5, ncols=2
        )
        assert isinstance(fig_qr, plt.Figure)

        to_s = pd.Series(
            {k: F.factor_turnover(v, n_quantiles=5).mean() for k, v in facs.items()}
            | {"static_factor": 0.0}
        )
        assert isinstance(p_fac.plot_factor_turnover(to_s, colors, n_quantiles=5), plt.Figure)

        corr = F.factor_correlation_matrix(facs)
        assert isinstance(p_fac.plot_factor_correlation(corr, colors), plt.Figure)

        splits = F.split_dates(
            returns.index,
            train_end=str(returns.index[240].date()),
            val_end=str(returns.index[350].date()),
            horizon=5,
        )
        by_split = F.ic_by_split(ic_df, splits, horizon=5, min_obs=20)
        assert isinstance(
            p_fac.plot_ic_by_split(by_split, colors, splits=("train", "val"), order=list(facs)),
            plt.Figure,
        )
        assert isinstance(p_fac.plot_ic_by_split(by_split, colors), plt.Figure)
