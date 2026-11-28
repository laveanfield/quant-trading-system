"""Shared pytest configuration, auto-markers, and deterministic synthetic fixtures."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from src.config.config import COLORS


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Automatically tag tests under tests/unit and tests/e2e with their marker."""
    for item in items:
        parts = Path(str(item.fspath)).parts
        if "unit" in parts:
            item.add_marker(pytest.mark.unit)
        elif "e2e" in parts:
            item.add_marker(pytest.mark.e2e)


@pytest.fixture(autouse=True)
def _close_matplotlib_figures():
    """Ensure every test leaves zero open matplotlib figures behind."""
    yield
    plt.close("all")


@pytest.fixture(scope="session")
def colors() -> dict[str, str]:
    """Project color palette shared across plotting tests."""
    return dict(COLORS)


@pytest.fixture(scope="session")
def synthetic_market() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Deterministic multi-ticker (prices, log_returns, volume) panel (400 days x 12 tickers).

    Generated from a 1-factor market model with betas spanning 0.5 -> 1.5 so cross-sectional
    dispersion, correlations, PCA, and factor builders behave realistically.
    """
    n, k = 400, 12
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2015-01-01", periods=n)
    tickers = [f"T{i:02d}" for i in range(k)]
    mkt = rng.normal(0.0003, 0.01, n)
    betas = np.linspace(0.5, 1.5, k)
    rets = mkt[:, None] * betas + rng.normal(0.0, 0.01, (n, k))
    returns = pd.DataFrame(rets, index=dates, columns=tickers)
    prices = 100.0 * np.exp(returns.cumsum())
    volume = pd.DataFrame(rng.lognormal(13.0, 0.3, (n, k)), index=dates, columns=tickers)
    return prices, returns, volume


@pytest.fixture(scope="session")
def synthetic_sector_map(synthetic_market) -> dict[str, str]:
    """Balanced 3-sector mapping for the 12 synthetic tickers."""
    tickers = list(synthetic_market[0].columns)
    sectors = ["Tech", "Finance", "Utilities"]
    return {t: sectors[i % len(sectors)] for i, t in enumerate(tickers)}


@pytest.fixture(scope="session")
def cointegrated_market() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str]]:
    """Synthetic price & return panels containing known cointegrated and non-cointegrated pairs.

    - ``COINT_A`` / ``COINT_B`` share a common random walk with an OU mean-reverting spread
      (half-life ~10 trading days, hedge ratio ~1.2).
    - ``COINT_C`` / ``COINT_D`` share another common trend with a slower OU spread (~15 days).
    - ``NOISE_1`` / ``NOISE_2`` are independent random walks (not cointegrated).
    """
    n = 700
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2018-01-02", periods=n)

    def _ou_series(phi: float, sigma: float) -> np.ndarray:
        s = np.zeros(n)
        for t in range(1, n):
            s[t] = phi * s[t - 1] + rng.normal(0.0, sigma)
        return s

    trend1 = np.cumsum(rng.normal(0.0002, 0.012, n))
    spread1 = _ou_series(phi=0.93, sigma=0.012)  # HL ~= -ln(2)/ln(0.93) ~= 9.5 days
    log_b = 4.6 + trend1
    log_a = 0.2 + 1.2 * log_b + spread1

    trend2 = np.cumsum(rng.normal(0.0001, 0.011, n))
    spread2 = _ou_series(phi=0.955, sigma=0.010)  # HL ~= 15 days
    log_d = 4.4 + trend2
    log_c = -0.1 + 0.9 * log_d + spread2

    log_n1 = 4.5 + np.cumsum(rng.normal(0.0, 0.015, n))
    log_n2 = 4.5 + np.cumsum(rng.normal(0.0, 0.015, n))

    prices = pd.DataFrame(
        {
            "COINT_A": np.exp(log_a),
            "COINT_B": np.exp(log_b),
            "COINT_C": np.exp(log_c),
            "COINT_D": np.exp(log_d),
            "NOISE_1": np.exp(log_n1),
            "NOISE_2": np.exp(log_n2),
        },
        index=dates,
    )
    returns = np.log(prices / prices.shift(1)).dropna()
    sector_map = {
        "COINT_A": "Tech",
        "COINT_B": "Tech",
        "COINT_C": "Finance",
        "COINT_D": "Finance",
        "NOISE_1": "Tech",
        "NOISE_2": "Finance",
    }
    return prices, returns, sector_map


@pytest.fixture
def tmp_parquet_dir(tmp_path: Path, synthetic_market) -> Path:
    """Writes a small synthetic raw OHLCV parquet directory for I/O and e2e tests."""
    prices, _, volume = synthetic_market
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    for col in prices.columns[:6]:
        close = prices[col]
        df = pd.DataFrame(
            {
                "Open": close * 0.999,
                "High": close * 1.01,
                "Low": close * 0.99,
                "Close": close,
                "Volume": volume[col].astype("int64"),
                "ticker": col,
            },
            index=prices.index,
        )
        df.index.name = "date"
        df.to_parquet(raw_dir / f"{col}.parquet")
    return raw_dir
