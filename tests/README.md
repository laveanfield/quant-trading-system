# Testing Guide (`tests/`)

This directory implements a structured, multi-layer testing pyramid for `quant-trading-system` built on `pytest` and `pytest-cov`, separating fast isolated **unit tests** from multi-stage **end-to-end (E2E) pipeline & CLI tests**.

---

## 1. Test Architecture & Directory Layout

```text
tests/
├── README.md                            # This guide
├── conftest.py                          # Auto-markers, Agg matplotlib cleanup, shared synthetic fixtures
├── unit/                                # Fast, isolated unit tests (@pytest.mark.unit)
│   ├── test_stats.py                    # src/analysis/stats.py (returns, Sharpe/Sortino, MDD, ADF, ARCH, LB, JB)
│   ├── test_diagnostics.py              # src/analysis/diagnostics.py (missing audit, PCA, clustering, regimes, labels)
│   ├── test_preprocessing.py            # src/data/preprocessing.py (splits, embargo, causal scalers, leakage canary)
│   ├── test_factors.py                  # src/factors/factors.py (factor builders, IC, Newey-West, causality, combiners)
│   ├── test_alpha.py                    # src/strategies/alpha.py (features, labels, walk-forward CV, tuning, OOS scores)
│   ├── test_pairs.py                    # src/strategies/pairs.py (cointegration, FDR, OU half-life, state machine, GGR WF)
│   ├── test_signal_eval.py              # src/evaluation/signal_eval.py & signal_store.py (weights, costs, bootstrap, I/O)
│   ├── test_portfolio.py                # src/portfolio/portfolio.py (cov estimators, optimizers, risk forecast, handoff)
│   ├── test_engine.py                   # src/backtest/engine.py (delay, drift, impact, capacity, sleeves, tear sheet)
│   └── test_plots.py                    # src/plots/{style,eda,factors}.py (headless Agg rendering & invariants)
└── e2e/                                 # Multi-stage workflow & CLI tests (@pytest.mark.e2e)
    ├── test_research_to_backtest_e2e.py # Full pipeline: parquet -> EDA -> factors -> ML/pairs -> portfolio -> backtest
    └── test_cli_scripts_e2e.py          # CLI scripts: scripts/data_ingestion.py & scripts/export_signals.py
```

### Auto-Applied Pytest Markers

[`tests/conftest.py`](conftest.py) automatically assigns markers in `pytest_collection_modifyitems` based on directory location (strictly validated via `--strict-markers` in [`pyproject.toml`](../pyproject.toml)):

| Marker | Scope | Purpose |
| --- | --- | --- |
| `unit` | `tests/unit/` | Fast, deterministic verification of individual functions, classes, mathematical identities, and validation guards. |
| `e2e` | `tests/e2e/` | Multi-module integration flows verifying hand-offs, accounting parity, leakage blockers, and CLI entry points in isolated `tmp_path` directories. |

---

## 2. Shared Fixtures (`conftest.py`)

All tests run offline and deterministically without touching `data/raw/` or `data/processed/`:

- `_close_matplotlib_figures` *(autouse)*: Forces the headless `Agg` backend and closes all figures after every test.
- `colors` *(session)*: Copy of `src.config.config.COLORS` for plotting tests.
- `synthetic_market` *(session)*: Deterministic 400-day × 12-ticker `(prices, returns, volume)` panel generated from a 1-factor model (`beta ∈ [0.5, 1.5]`).
- `synthetic_sector_map` *(session)*: Balanced 3-sector mapping (`Tech`, `Finance`, `Utilities`) for `synthetic_market`.
- `cointegrated_market` *(session)*: 700-day × 6-ticker panel containing two known Ornstein-Uhlenbeck cointegrated pairs (`COINT_A/COINT_B`, `COINT_C/COINT_D`) and two independent random walks (`NOISE_1/NOISE_2`).
- `tmp_parquet_dir` *(function)*: Writes synthetic OHLCV `.parquet` files into a temporary directory for I/O and liquidity tests.

---

## 3. Running Tests

Run all commands from the repository root with your virtual environment activated.

### Full Suite (Unit + E2E)

```bash
pytest tests/ -v
# or
make test
```

### Unit Tests Only

```bash
pytest tests/unit -m unit -v
# or
make test-unit
```

### End-to-End Tests Only

```bash
pytest tests/e2e -m e2e -v
# or
make test-e2e
```

### Single Module or Single Test

```bash
pytest tests/unit/test_engine.py -v
pytest tests/unit/test_pairs.py -k "state_machine" -v
```

### Fast Run (Skip Coverage Overhead)

```bash
pytest tests/ --no-cov -q
# or
make test-fast
```

---

## 4. Code Coverage

Branch and line coverage are configured in [`pyproject.toml`](../pyproject.toml) under `[tool.coverage.run]` and `[tool.coverage.report]` (`source = ["src"]`, `branch = true`).

```bash
# Terminal summary with missing lines/branches
pytest tests/ --cov=src --cov-branch --cov-report=term-missing

# Terminal + browsable HTML report (htmlcov/index.html)
make coverage
```

Coverage target: **≥ 90% combined line + branch coverage across `src/`**.

---

## 5. Quantitative Testing Standards (Leakage & Accounting Invariants)

Beyond standard functional and boundary testing, every PR modifying research or execution code must preserve these domain invariants:

1. **Truncation Causality (No Look-Ahead):** Any new scaler, factor, or feature builder must include a truncation test asserting `max |full[:cut] - truncated| < 1e-9` (see `test_preprocessing.py`, `test_factors.py::TestLookahead`, and `test_alpha.py::TestFeatureBuilder`).
2. **Leakage Canaries:** Retain intentionally leaking baselines (e.g., `test_naive_scaler_does_leak_canary`, `test_leaking_builders_are_flagged`) to guarantee our detection checks catch regressions.
3. **Split-Boundary & Test-Set Protection:** Verify that `horizon` purging prevents forward labels from crossing `TRAIN_END` / `VAL_END`, and that `use_test=True` signals or post-`VAL_END` positions are rejected when `use_test=False` (see `test_research_to_backtest_e2e.py`).
4. **Execution & Accounting Parity:** Any change to `signal_eval.py` or `backtest/engine.py` must keep `net == gross - costs.sum(axis=1)`, `fee_bps_yr == turnover_ann * fee_bps`, and machine-precision reconciliation via `research_check`.

---

## 6. Pre-Commit Quality Gate

Before committing or opening a pull request, run the full local CI mirror:

```bash
make check    # ruff check . + pydoclint src scripts tests + pytest tests/ -v
```
