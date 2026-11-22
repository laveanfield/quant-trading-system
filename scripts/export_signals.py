"""Export ML alpha and pairs-trading signals to ``data/processed/signals/``.

Runs the headline and reference signal configurations from ``notebooks/alpha.ipynb``
and ``notebooks/pairs.ipynb`` cleanly from the command line so ``notebooks/comparison.ipynb``
can reload up-to-date signal panels without re-executing full research notebooks.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config.config import RANDOM_STATE, RAW_DIR, SECTOR_MAP, TRAIN_END, VAL_END  # noqa: E402
from src.evaluation import signal_store as store  # noqa: E402
from src.factors import factors as fx  # noqa: E402
from src.strategies import alpha  # noqa: E402
from src.strategies import pairs as pr  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger(__name__)

# Matches notebooks/pairs.ipynb Section 8 (walk-forward GGR pairs).
PAIRS_SCREEN = {"min_corr": 0.5, "sector_map": SECTOR_MAP, "same_sector_only": True}
PAIRS_SELECTIONS: dict[str, float | None] = {"FDR 5%": 0.05, "raw p<0.05": None}

# Matches notebooks/alpha.ipynb Sections 1-7 and notebooks/comparison.ipynb Section 2
# (logistic_regression headline + xgboost reference by default; pass --models for all 4).
LABEL_HORIZON = alpha.DEFAULT_LABEL_HORIZON
LABEL_QUANTILE = 0.2
Q = 0.2
REBALANCE = 21
DEFAULT_MODELS = ["logistic_regression", "xgboost"]
PARAM_GRIDS: dict[str, dict[str, list]] = {
    "logistic_regression": {"C": [0.01, 0.1, 1.0]},
    "random_forest": {"max_depth": [3, 5]},
    "gradient_boosting": {"max_depth": [2, 3]},
    "xgboost": {"max_depth": [2, 3, 4]},
}


def load_market_data(*, use_test: bool) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Loads adjusted close prices, share volumes, and daily log-returns.

    Args:
        use_test (bool): If False, truncates all panels at ``config.VAL_END`` so the
            held-out test period remains unseen.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]: ``(prices, volume, returns)`` aligned
            by ascending date index and ticker columns.
    """
    paths = sorted(RAW_DIR.glob("*.parquet"))
    frames = {p.stem: pd.read_parquet(p, columns=["Close", "Volume"]) for p in paths}
    prices = pd.DataFrame({t: f["Close"] for t, f in frames.items()}).sort_index()
    volume = pd.DataFrame({t: f["Volume"] for t, f in frames.items()}).sort_index()
    returns = pd.DataFrame(
        {t: np.log(f["Close"] / f["Close"].shift(1)) for t, f in frames.items()}
    ).sort_index()

    if not use_test:
        prices = prices.loc[:VAL_END]
        volume = volume.loc[:VAL_END]
        returns = returns.loc[:VAL_END]

    return prices, volume, returns


def export_pairs_signals(
    prices: pd.DataFrame,
    returns: pd.DataFrame,
    *,
    use_test: bool,
) -> list[str]:
    """Runs walk-forward pairs selection and exports active weight panels.

    Args:
        prices (pd.DataFrame): Adjusted close price panel.
        returns (pd.DataFrame): Daily log-return panel.
        use_test (bool): Recorded on each saved signal to guard against split leaks.

    Returns:
        list[str]: Names of the exported pairs signals.
    """
    saved: list[str] = []
    for label, fdr in PAIRS_SELECTIONS.items():
        res = pr.rolling_pairs(
            prices,
            returns,
            formation=504,
            trading=126,
            max_pairs=10,
            screen_kwargs=PAIRS_SCREEN,
            select_kwargs={"fdr": fdr},
            entry_z=2.0,
            exit_z=0.5,
            stop_z=3.5,
            window_mult=None,
        )
        weights = res["weights"]
        has_pos = bool(weights.fillna(0.0).ne(0.0).any().any())
        if not has_pos:
            log.warning("Skipped pairs | walk-forward | %s (no active positions)", label)
            continue

        signal_name = f"pairs | walk-forward | {label}"
        is_headline = label == "FDR 5%"
        store.save_signal(
            signal_name,
            weights,
            kind="weights",
            use_test=use_test,
            family="pairs",
            source="pairs.ipynb",
            headline=is_headline,
            selection="walk-forward",
            fdr=fdr,
        )
        saved.append(signal_name)
        log.info("Saved %s (headline=%s)", signal_name, is_headline)

    return saved


def export_ml_signals(
    prices: pd.DataFrame,
    returns: pd.DataFrame,
    volume: pd.DataFrame,
    *,
    use_test: bool,
    models: list[str] | None = None,
) -> list[str]:
    """Tunes walk-forward ML alpha models and exports out-of-sample score panels.

    Args:
        prices (pd.DataFrame): Adjusted close price panel.
        returns (pd.DataFrame): Daily log-return panel.
        volume (pd.DataFrame): Share volume panel.
        use_test (bool): If True, also scores the out-of-sample test phase and tags all
            exported signals with ``use_test=True``.
        models (list[str] | None, optional): Subset of model names from
            ``alpha.default_models``. Defaults to ``DEFAULT_MODELS``
            (``logistic_regression`` and ``xgboost``).

    Returns:
        list[str]: Names of the exported ML signals.
    """
    all_models = alpha.default_models(RANDOM_STATE)
    requested = models if models is not None else DEFAULT_MODELS
    active_models = [m for m in requested if m in all_models] or ["logistic_regression"]

    features, labels = alpha.build_ml_dataset(
        prices,
        returns,
        volume,
        label_horizon=LABEL_HORIZON,
        label_quantile=LABEL_QUANTILE,
        keep_unlabelled=True,
        extra_factors=True,
        sector_map=SECTOR_MAP,
        n_jobs=-1,
    )
    fwd = fx.forward_returns(returns, LABEL_HORIZON)

    val_start = (pd.Timestamp(TRAIN_END) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    cv_kw = {"min_train_size": 504, "val_size": 126, "step": 126, "purge": LABEL_HORIZON}
    phases = {
        "tune": alpha.WalkForwardCV(**cv_kw, end=TRAIN_END),
        "val": alpha.WalkForwardCV(**cv_kw, start=val_start, end=VAL_END),
    }
    if use_test:
        test_start = (pd.Timestamp(VAL_END) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        phases["test"] = alpha.WalkForwardCV(**cv_kw, start=test_start)

    grids: dict[str, pd.DataFrame] = {}
    tuned: dict[str, object] = {}
    for name in active_models:
        grid = alpha.grid_search_wf(
            all_models[name], PARAM_GRIDS[name], features, labels, phases["tune"], forward=fwd
        )
        best = {k: grid.loc[grid.index[0], k].item() for k in PARAM_GRIDS[name]}
        grids[name] = grid
        tuned[name] = clone(all_models[name]).set_params(**best)
        log.info("Tuned %s (%d configs, best=%s)", name, grid.attrs["n_configs"], best)

    n_configs = sum(g.attrs["n_configs"] for g in grids.values())
    headline = max(active_models, key=lambda n: grids[n].loc[grids[n].index[0], "objective"])

    saved: list[str] = []
    for name in active_models:
        scores = pd.concat(
            [
                alpha.walk_forward_predict(features, labels, tuned[name], cv, forward=fwd)["scores"]
                for cv in phases.values()
            ]
        )
        panel = alpha.scores_to_panel(scores, returns)
        signal_name = f"ML {name}"
        store.save_signal(
            signal_name,
            panel,
            kind="score",
            use_test=use_test,
            family="ml alpha",
            source="alpha.ipynb",
            headline=(name == headline),
            label_horizon=LABEL_HORIZON,
            q=Q,
            rebalance=REBALANCE,
            n_configs_tried=n_configs,
        )
        saved.append(signal_name)
        log.info("Saved %s (headline=%s, n_configs=%d)", signal_name, name == headline, n_configs)

    return saved


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parses command-line arguments for signal export.

    Args:
        argv (Sequence[str] | None, optional): Argument list; defaults to ``sys.argv[1:]``.

    Returns:
        argparse.Namespace: Parsed options (``use_test``, ``only``, and ``models``).
    """
    parser = argparse.ArgumentParser(
        description="Export walk-forward pairs and ML alpha signals to data/processed/signals/."
    )
    parser.add_argument(
        "--use-test",
        action="store_true",
        help="Include data after VAL_END (only use for the final frozen evaluation).",
    )
    parser.add_argument(
        "--only",
        choices=("all", "pairs", "ml"),
        default="all",
        help="Choose which signal family to export (default: all).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=tuple(PARAM_GRIDS),
        default=None,
        help="ML models to export (default: logistic_regression xgboost).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Entry point for regenerating signal artifacts in ``data/processed/signals/``.

    Args:
        argv (Sequence[str] | None, optional): Optional CLI arguments for programmatic calls.
    """
    args = parse_args(argv)
    log.info("Loading market data (use_test=%s)...", args.use_test)
    prices, volume, returns = load_market_data(use_test=args.use_test)

    exported: list[str] = []
    if args.only in ("all", "pairs"):
        log.info("Exporting walk-forward pairs signals...")
        exported.extend(export_pairs_signals(prices, returns, use_test=args.use_test))
    if args.only in ("all", "ml"):
        log.info("Exporting walk-forward ML alpha signals...")
        exported.extend(
            export_ml_signals(
                prices,
                returns,
                volume,
                use_test=args.use_test,
                models=args.models,
            )
        )

    log.info("Completed export of %d signals: %s", len(exported), exported)


if __name__ == "__main__":
    main()
