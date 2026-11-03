from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# ///////////////////////////////////////////
# Universe & date range
# ///////////////////////////////////////////

SECTORS = {
    "Technology": [
        "AAPL", "MSFT", "NVDA", "AVGO", "ORCL", "ADBE", "CRM", "CSCO", "INTC", "AMD"],
    "Communication Services": ["GOOGL", "META", "NFLX", "DIS", "CMCSA"],
    "Financials": ["JPM", "BAC", "WFC", "C", "GS", "MS", "BLK", "AXP"],
    "Healthcare": ["JNJ", "UNH", "PFE", "MRK", "ABBV", "LLY", "TMO", "ABT"],
    "Consumer Defensive": ["WMT", "COST", "PG", "KO", "PEP", "MCD"],
    "Consumer Cyclical": ["AMZN", "HD", "LOW", "NKE", "TGT", "SBUX"],
    "Industrials": ["CAT", "GE", "HON", "UPS", "BA", "RTX", "MMM"],
    "Energy": ["XOM", "CVX", "COP", "SLB", "EOG"],
    "Utilities": ["NEE", "DUK", "SO", "AEP"],
    "Materials": ["LIN", "SHW", "APD", "NEM"],
    "Real Estate": ["AMT", "PLD", "O"],
    "Automotive": ["F", "GM", "TSLA"]
}

UNIVERSE = [ticker for tickers in SECTORS.values() for ticker in tickers]

SECTOR_MAP = {ticker: sector for sector, tickers in SECTORS.items() for ticker in tickers}


START_DATE = "2015-09-01"
END_DATE = "2026-09-01"

# ///////////////////////////////////////////
# Params
# ///////////////////////////////////////////

RANDOM_STATE = 42
TRADING_DAYS_PER_YEAR = 252
ROLLING_WINDOW = 252
TRAIN_END = "2021-12-31"
VAL_END = "2023-12-31"

# ///////////////////////////////////////////
# Colors
# ///////////////////////////////////////////

COLORS = {
    "primary": "#3d9dfc",
    "secondary": "#d852fa",
    "positive": "#2ecc71",
    "negative": "#e74c3c",
    "gray": "#727372",
}


# Ensure required directories exist
for _dir in (RAW_DIR, PROCESSED_DIR, FIGURES_DIR):
    _dir.mkdir(parents=True, exist_ok=True)