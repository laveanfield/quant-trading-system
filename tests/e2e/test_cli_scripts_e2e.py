"""End-to-end tests for CLI scripts (scripts/data_ingestion.py and scripts/export_signals.py)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts import data_ingestion as ingest
from scripts import export_signals as exporter
from src.evaluation import signal_store as store


class TestDataIngestionScriptE2E:
    """End-to-end workflow for fetch_ohlcv retries, fetch_universe caching, and validate."""

    def test_fetch_universe_caches_reloads_and_validates(self, tmp_path, monkeypatch):
        dates = pd.bdate_range("2022-01-03", "2022-02-28")
        # Include an abnormal >50% jump day and a missing business day to exercise validate().
        kept_dates = dates.drop(dates[10])
        close = np.full(len(kept_dates), 100.0)
        close[20] = 165.0  # +65% single-day jump
        multi_cols = pd.MultiIndex.from_tuples(
            [
                ("Open", "DEMO"),
                ("High", "DEMO"),
                ("Low", "DEMO"),
                ("Close", "DEMO"),
                ("Volume", "DEMO"),
            ]
        )
        downloaded = pd.DataFrame(
            {
                ("Open", "DEMO"): close,
                ("High", "DEMO"): close * 1.01,
                ("Low", "DEMO"): close * 0.99,
                ("Close", "DEMO"): close,
                ("Volume", "DEMO"): np.full(len(kept_dates), 1_000_000, dtype="int64"),
            },
            index=kept_dates,
        )
        downloaded.columns = multi_cols

        calls = {"count": 0}

        def _fake_download(ticker, start, end, auto_adjust=True, progress=False):
            calls["count"] += 1
            return downloaded.copy()

        monkeypatch.setattr(ingest, "CACHE_DIR", tmp_path)
        monkeypatch.setattr(ingest.yf, "download", _fake_download)

        # First run fetches and caches parquet.
        out1 = ingest.fetch_universe(["DEMO"], start="2022-01-03", end="2022-02-28")
        assert calls["count"] == 1
        assert (tmp_path / "DEMO.parquet").exists()
        assert list(out1["DEMO"].columns) == ["Open", "High", "Low", "Close", "Volume", "ticker"]

        # Second run hits local cache without calling yfinance again.
        out2 = ingest.fetch_universe(["DEMO"], start="2022-01-05", end="2022-02-25")
        assert calls["count"] == 1
        pd.testing.assert_frame_equal(out1["DEMO"], out2["DEMO"], check_freq=False)

        report = ingest.validate(out2["DEMO"], "DEMO")
        assert report["missing_days"] == 1
        assert report["extreme_jump_days"] >= 1

    def test_fetch_ohlcv_retries_and_raises_after_exhaustion(self, monkeypatch):
        monkeypatch.setattr(ingest.time, "sleep", lambda _: None)
        monkeypatch.setattr(ingest.yf, "download", lambda *a, **kw: pd.DataFrame())
        with pytest.raises(RuntimeError, match="Failed to fetch BAD"):
            ingest.fetch_ohlcv("BAD", "2022-01-01", "2022-01-31", max_retries=2, backoff=1.0)


class TestExportSignalsScriptE2E:
    """End-to-end CLI test for scripts/export_signals.py using isolated temp directories."""

    def test_cli_exports_pairs_and_ml_signals_to_signal_store(self, tmp_path, monkeypatch):
        raw_dir = tmp_path / "raw"
        sig_dir = tmp_path / "signals"
        raw_dir.mkdir(parents=True, exist_ok=True)

        # Build a 1,600-day synthetic universe (12 tickers) so default 504-day warm-up +
        # 504-day formation/min_train_size + 126-day validation folds all fit cleanly.
        n_days = 1600
        rng = np.random.default_rng(77)
        dates = pd.bdate_range("2016-01-04", periods=n_days)

        ou = np.zeros(n_days)
        for t in range(1, n_days):
            ou[t] = 0.88 * ou[t - 1] + rng.normal(0.0, 0.012)

        mkt = np.cumsum(rng.normal(0.0003, 0.01, n_days))
        log_b = 4.6 + mkt + np.cumsum(rng.normal(0.0, 0.004, n_days))
        log_a = 0.1 + 1.1 * log_b + ou
        log_map = {"S00": log_a, "S01": log_b}
        for i in range(2, 12):
            beta = 0.65 + 0.07 * i
            log_map[f"S{i:02d}"] = 4.5 + beta * mkt + np.cumsum(rng.normal(0.0, 0.011, n_days))
        sector_map = {t: ("Tech" if idx < 6 else "Finance") for idx, t in enumerate(log_map)}
        for ticker, lp in log_map.items():
            close = pd.Series(np.exp(lp), index=dates)
            df = pd.DataFrame(
                {
                    "Open": close,
                    "High": close * 1.01,
                    "Low": close * 0.99,
                    "Close": close,
                    "Volume": rng.lognormal(14.0, 0.2, n_days).astype("int64"),
                    "ticker": ticker,
                },
                index=dates,
            )
            df.index.name = "date"
            df.to_parquet(raw_dir / f"{ticker}.parquet")

        train_end = str(dates[1300].date())
        val_end = str(dates[1500].date())

        monkeypatch.setattr(exporter, "RAW_DIR", raw_dir)
        monkeypatch.setattr(exporter, "TRAIN_END", train_end)
        monkeypatch.setattr(exporter, "VAL_END", val_end)
        monkeypatch.setattr(exporter, "SECTOR_MAP", sector_map)
        monkeypatch.setattr(
            exporter,
            "PAIRS_SCREEN",
            {"min_corr": 0.6, "sector_map": sector_map, "same_sector_only": True},
        )
        monkeypatch.setattr(store, "SIGNAL_DIR", sig_dir)
        monkeypatch.setattr(exporter, "PARAM_GRIDS", {"logistic_regression": {"C": [0.1, 1.0]}})

        # Verify parse_args defaults and flags.
        parsed = exporter.parse_args(["--only", "all", "--models", "logistic_regression"])
        assert parsed.only == "all" and parsed.use_test is False
        assert parsed.models == ["logistic_regression"]

        # Verify load_market_data respects use_test=False truncation at VAL_END.
        p_closed, _, _ = exporter.load_market_data(use_test=False)
        p_open, _, _ = exporter.load_market_data(use_test=True)
        assert p_closed.index.max() <= pd.Timestamp(val_end)
        assert p_open.index.max() == dates[-1]

        # Run full CLI main() without opening test split.
        exporter.main(["--only", "all", "--models", "logistic_regression"])
        listed = store.list_signals(sig_dir)
        assert "ML logistic_regression" in listed.index
        assert any(name.startswith("pairs | walk-forward") for name in listed.index)
        assert (listed["use_test"] == False).all()  # noqa: E712

        # Reload exported signals back through signal_store.
        loaded = store.load_signals(directory=sig_dir)
        assert len(loaded) >= 2
