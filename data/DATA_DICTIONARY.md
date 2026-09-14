# Data Dictionary

Each `data/raw/<TICKER>.parquet` file is the output of `scripts/data_ingestion.py`.

| Column | Type | Description |
| --- | --- | --- |
| Open | float | Opening price, adjusted for splits/dividends (`auto_adjust=True`) |
| High | float | Highest price of the day, adjusted |
| Low | float | Lowest price of the day, adjusted |
| Close | float | Closing price, adjusted — use this column to calculate returns |
| Volume | int | Trading volume |
| ticker | str | Stock ticker symbol (added for easy `pd.concat` across multiple files) |

**Index:** `date` (DatetimeIndex, trading day -- business day, not calendar day).

**Source:** Yahoo Finance via the `yfinance` library.

**Update Date:** manually recorded each time `data_ingestion.py` is rerun:

| Ticker | Time Period | Date Downloaded |
| --- | --- | --- |
| *(filled during actual run)* |  |  |