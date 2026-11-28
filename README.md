# Quant Trading System

An end-to-end quantitative equity research, signal evaluation, portfolio construction, and realistic backtesting framework built on a universe of **69 US large-cap equities** across 12 sectors (`2015-09-01` to `2026-08-31`, 2,765 trading days).

The project is engineered around strict **quantitative research discipline**: causal preprocessing (zero look-ahead), purged & embargoed chronological splits, multiple-testing control (Benjamini-Hochberg FDR), unified cross-family signal evaluation, complexity-beats-simplicity gating, and a realistic day-by-day execution backtest engine with drift, delay, market impact, borrow, financing, and ADV participation limits.

---

## 1. Repository Structure

```text
quant-trading-system/
├── src/                                 # Reusable Python library (installable via `pip install -e .`)
│   ├── config/config.py                 # Universe (69 tickers, 12 sectors), dates, splits, color tokens
│   ├── data/preprocessing.py            # Chronological embargoed splits, RollingScaler, RobustRollingScaler
│   ├── analysis/
│   │   ├── stats.py                     # Returns, volatility, Sharpe, Sortino, MDD, ADF, ARCH-LM, LB, JB
│   │   └── diagnostics.py               # Panel integrity audit, PCA, Mantegna clustering, regime & label tools
│   ├── factors/factors.py               # 8+ causal cross-sectional factors, Newey-West IC, lookahead checker
│   ├── strategies/
│   │   ├── alpha.py                     # Causal ML feature/label builders, purged WalkForwardCV, OOS scoring
│   │   └── pairs.py                     # Cointegration screening, FDR, OU half-life, state machine, GGR WF
│   ├── evaluation/
│   │   ├── signal_eval.py               # Unified portfolio & IC evaluator (Lo Sharpe CI, bootstrap, CAPM)
│   │   └── signal_store.py              # Parquet + JSON sidecar hand-off with use_test leak protection
│   ├── portfolio/portfolio.py           # Covariance estimators (sample, LW, EWMA), 7 optimizers, paired_edge
│   ├── backtest/engine.py               # Realistic multi-sleeve execution simulator, cost waterfall, capacity
│   └── plots/{style,eda,factors}.py     # Publication-grade chart helpers
├── scripts/
│   ├── data_ingestion.py                # Fetch, cache, and validate Yahoo Finance OHLCV parquets
│   └── export_signals.py                # CLI exporter for walk-forward pairs & ML alpha signals
├── notebooks/                           # Ordered 8-stage research pipeline (01 -> 08)
│   ├── returns_statistics.ipynb         # 1. Single-asset & universe return distributions and stylized facts
│   ├── eda_preprocessing.ipynb          # 2. Data integrity, stationarity, heteroskedasticity, PCA, scalers
│   ├── factors_research.ipynb           # 3. Cross-sectional factor library, IC decay, turnover, causality
│   ├── alpha.ipynb                      # 4. Walk-forward ML alpha (LR, RF, GBDT, XGBoost)
│   ├── pairs.ipynb                      # 5. Engle-Granger cointegration screening & walk-forward GGR pairs
│   ├── comparison.ipynb                 # 6. Apples-to-apples comparison, Monte Carlo null, selection gate
│   ├── portfolio.ipynb                  # 7. Covariance selection, optimizers, risk forecast, portfolio export
│   └── backtest.ipynb                   # 8. Realistic backtest, cost waterfall, capacity, stress & regimes
├── tests/                               # Unit + E2E test suite & testing guide (see tests/README.md)
├── data/                                # Raw & processed parquet storage (git-ignored; see DATA_DICTIONARY.md)
├── reports/                             # Module audit reports & saved figures
├── Makefile                             # Standard automation targets
├── pyproject.toml                       # Packaging, ruff, pydoclint, pytest, and coverage configuration
└── .github/workflows/ci.yml             # Automated CI (Python 3.10 & 3.12)
```

---

## 2. Prerequisites & Installation

- **Python:** `>= 3.10` (CI verified on Python `3.10` and `3.12`)
- **Virtual environment** (recommended):

```bash
# 1. Clone the repository
git clone <your-repo-url>
cd quant-trading-system

# 2. Create and activate a virtual environment
python -m venv venv
# Windows (PowerShell)
.\venv\Scripts\Activate.ps1
# Linux / macOS
source venv/bin/activate

# 3. Install runtime + development dependencies and editable package
pip install --upgrade pip
pip install -r requirements.txt
pip install -e ".[dev]"
```

If you have GNU `make` installed:

```bash
make install-dev
```

---

## 3. Running the Project

### Step 1: Ingest Market Data

Download and cache adjusted daily OHLCV parquet files (`data/raw/<TICKER>.parquet`) for all 69 tickers defined in [`src/config/config.py`](src/config/config.py):

```bash
python scripts/data_ingestion.py
# or
make ingest
```

- Already cached tickers covering `[START_DATE, END_DATE]` are loaded locally without re-downloading.
- See [`data/DATA_DICTIONARY.md`](data/DATA_DICTIONARY.md) for schema details and `auto_adjust=True` look-ahead caveats.

### Step 2: Export Strategy Signals via CLI (Optional Shortcut)

Regenerate walk-forward ML alpha (`logistic_regression`, `xgboost`) and pairs-trading (`FDR 5%`, `raw p<0.05`) signals directly into `data/processed/signals/` without running the full research notebooks interactively:

```bash
# Default: research mode (test split locked at VAL_END = 2023-12-31)
python scripts/export_signals.py
# or
make signals

# Export only one family or specify all 4 ML models
python scripts/export_signals.py --only pairs
python scripts/export_signals.py --only ml --models logistic_regression random_forest gradient_boosting xgboost

# Final frozen evaluation ONLY (opens the held-out test split after 2023-12-31)
python scripts/export_signals.py --use-test
```

### Step 3: Run the Research Notebooks in Order

Launch JupyterLab / Notebook from the project root:

```bash
jupyter lab
```

Execute the notebooks sequentially (keeping `USE_TEST = False` during model/signal/portfolio selection):

| Order | Notebook | Key Output / Artifact |
| --- | --- | --- |
| 1 | [`notebooks/returns_statistics.ipynb`](notebooks/returns_statistics.ipynb) | Return distributions, fat tails, Sharpe/Sortino, stylized facts |
| 2 | [`notebooks/eda_preprocessing.ipynb`](notebooks/eda_preprocessing.ipynb) | Data audit, ADF, heteroskedasticity & universe ACF, PCA, causal scaler design |
| 3 | [`notebooks/factors_research.ipynb`](notebooks/factors_research.ipynb) | 8 causal factors, Newey-West IC decay, quantile spreads, turnover |
| 4 | [`notebooks/alpha.ipynb`](notebooks/alpha.ipynb) | Walk-forward ML alpha scores exported to `data/processed/signals/` |
| 5 | [`notebooks/pairs.ipynb`](notebooks/pairs.ipynb) | Static & walk-forward GGR pairs weights exported to `data/processed/signals/` |
| 6 | [`notebooks/comparison.ipynb`](notebooks/comparison.ipynb) | Unified evaluation, Monte Carlo null test, selection gate (`signals/selected.json`) |
| 7 | [`notebooks/portfolio.ipynb`](notebooks/portfolio.ipynb) | Covariance comparison, 7 optimizers, `paired_edge` gating (`portfolios/selected.json`) |
| 8 | [`notebooks/backtest.ipynb`](notebooks/backtest.ipynb) | Realistic backtest (`delay=1`, drift, impact, ADV cap, borrow/financing), capacity & stress tables |

---

## 4. Testing & Code Coverage

The test suite is organized into isolated **unit tests** (`tests/unit/`) and multi-stage **end-to-end tests** (`tests/e2e/`) with shared synthetic fixtures in [`tests/conftest.py`](tests/conftest.py). Full documentation is in [`tests/README.md`](tests/README.md).

```bash
# Run full suite (unit + e2e)
pytest tests/ -v               # or: make test

# Run unit tests only
pytest tests/unit -m unit -v   # or: make test-unit

# Run end-to-end pipeline & CLI tests only
pytest tests/e2e -m e2e -v     # or: make test-e2e

# Run with line & branch coverage report (terminal + htmlcov/index.html)
make coverage
```

---

## 5. Code Quality & CI

Code formatting, linting, and Google-style docstrings are enforced via `ruff` and `pydoclint` (configured in [`pyproject.toml`](pyproject.toml)) and executed automatically on push/PR via [`.github/workflows/ci.yml`](.github/workflows/ci.yml):

```bash
make format     # Format code and auto-fix lint/import issues with ruff
make lint       # Run ruff check across the repository
make docstyle   # Validate Google-style docstrings with pydoclint
make check      # Run lint + docstyle + full pytest suite
```

### Quick `Makefile` Reference

| Command | Description |
| --- | --- |
| `make install-dev` | Install runtime + dev tools (`pytest`, `pytest-cov`, `ruff`, `pydoclint`) |
| `make ingest` | Download/cache market data via `scripts/data_ingestion.py` |
| `make signals` | Export walk-forward pairs & ML alpha signals via `scripts/export_signals.py` |
| `make test` | Run full test suite (unit + e2e) |
| `make test-unit` | Run unit tests only |
| `make test-e2e` | Run end-to-end pipeline & CLI tests only |
| `make coverage` | Generate terminal + HTML branch coverage report |
| `make check` | Run `lint`, `docstyle`, and `test` |
| `make clean` | Remove caches, coverage artifacts, and build outputs |

---

## 6. Research Discipline & Leakage Safeguards

- **Chronological Splits (`src/config/config.py`):** Train (`<= 2021-12-31`), Validation (`2022-01-01` to `2023-12-31`), and Test (`> 2023-12-31`, locked behind `USE_TEST = False` until final evaluation).
- **Zero Look-Ahead:** All rolling scalers (`shift=True`), factor builders, covariance windows, ADV/volatility inputs (`.shift(1)`), and regime thresholds (`fit_end=TRAIN_END`) are strictly causal and verified by truncation tests.
- **Purging & Embargoing:** Forward-return labels purge `horizon` rows at split boundaries; rolling windows apply embargo cuts across split transitions.
- **Signal Hand-Off Integrity:** `signal_store` tags every artifact with `use_test` and rejects mixed-split or post-`VAL_END` files during research runs.

---

## 7. Contributing & License

- Contribution guidelines, docstring conventions, and leakage rules are documented in [`CONTRIBUTING.md`](CONTRIBUTING.md).
- Licensed under the terms in [`LICENSE`](LICENSE).
