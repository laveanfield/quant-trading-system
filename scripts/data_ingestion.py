"""
Data Infrastructure & Environment Setup 

Fetches, validates, and caches OHLCV data for the entire stock universe.

"""

from __future__ import annotations
import sys
import time
import logging
from pathlib import Path

import pandas as pd
import yfinance as yf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from src.config.config import RAW_DIR, UNIVERSE, START_DATE, END_DATE

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger(__name__)

CACHE_DIR = RAW_DIR


def fetch_ohlcv(
    ticker: str,
    start: str, 
    end: str, 
    max_retries: int = 3, 
    backoff: float = 2.0
) -> pd.DataFrame:
    """
    Fetches adjusted OHLCV data for a single ticker with retry and backoff mechanisms.

    Args:
        ticker (str): The stock ticker symbol.
        start (str): The start date for fetching data (e.g., 'YYYY-MM-DD').
        end (str): The end date for fetching data (e.g., 'YYYY-MM-DD').
        max_retries (int): Maximum number of retry attempts. Defaults to 3.
        backoff (float): The base factor for exponential backoff delay. Defaults to 2.0.

    Returns:
        pd.DataFrame: A pandas DataFrame containing the adjusted OHLCV data.

    Raises:
        ValueError: If no data is returned for the given ticker.
        RuntimeError: If data cannot be fetched after the maximum number of retries.
    """
    for attempt in range(1, max_retries + 1):
        try:
            df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
            if df.empty:
                raise ValueError(f"No data returned for {ticker}")
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df.index.name = "date"
            df["ticker"] = ticker
            return df
        except Exception as e:
            wait = backoff ** attempt
            log.warning(f"[{ticker}] attempt {attempt}/{max_retries} failed ({e}); retry in {wait:.1f}s")
            time.sleep(wait)
    raise RuntimeError(f"Failed to fetch {ticker} after {max_retries} attempts")


def fetch_universe(
    tickers: list[str], 
    start: str, 
    end: str
) -> dict[str, pd.DataFrame]:
    """
    Fetches and caches OHLCV data for a list of tickers.

    Skips fetching if the data for a ticker is already cached locally.

    Args:
        tickers (list[str]): A list of stock ticker symbols to fetch.
        start (str): The start date for fetching data.
        end (str): The end date for fetching data.

    Returns:
        dict[str, pd.DataFrame]: A dictionary mapping each ticker symbol to its corresponding pandas DataFrame.
    """
    out = {}
    for t in tickers:
        cache_path = CACHE_DIR / f"{t}.parquet"
        if cache_path.exists():
            df = pd.read_parquet(cache_path)

            cache_start = df.index.min()
            cache_end = df.index.max()

            requested_start = pd.Timestamp(start)
            requested_end = pd.Timestamp(end)

            if cache_start <= requested_start and cache_end >= requested_end:
                log.info(f"[{t}] loaded from cache")
                out[t] = df
                continue
        
        log.info(f"[{t}] fetching from Yahoo Finance...")

        df = fetch_ohlcv(t, start, end)
        df.to_parquet(cache_path)
        out[t] = df
    
    return out


def validate(df: pd.DataFrame, ticker: str) -> dict:
    """
    Validates the data quality for missing trading days and outlier price jumps.

    Args:
        df (pd.DataFrame): The pandas DataFrame containing the OHLCV data.
        ticker (str): The stock ticker symbol being validated.

    Returns:
        dict: A dictionary containing validation metrics (missing_days, missing_pct, extreme_jump_days).
    """
    issues = {}
    full_range = pd.bdate_range(df.index.min(), df.index.max())
    missing = full_range.difference(df.index)
    issues["missing_days"] = len(missing)
    issues["missing_pct"] = round(len(missing) / len(full_range) * 100, 2)

    # Abnormal price jumps (>50%/day)
    daily_ret = df["Close"].pct_change()
    extreme = daily_ret[daily_ret.abs() > 0.5]
    issues["extreme_jump_days"] = len(extreme)

    return issues


if __name__ == "__main__":
    data = fetch_universe(UNIVERSE, start=START_DATE, end=END_DATE)
    for t, df in data.items():
        report = validate(df, t)
        log.info(f"[{t}] validation: {report}")
