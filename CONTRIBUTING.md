# Contributing Guide

Thank you for contributing to `quant-trading-system`. To keep the codebase consistent, reproducible, and free of look-ahead bias, please follow the guidelines below.

---

## 1. Environment Setup

```bash
python -m venv venv
# Windows (PowerShell)
.\venv\Scripts\Activate.ps1
# Linux / macOS
source venv/bin/activate

pip install -r requirements.txt
pip install -e ".[dev]"
```

Or using `make`:

```bash
make install-dev
```

---

## 2. Google Python Docstring Style Guide

All public modules, classes, functions, and methods in `src/` and `scripts/` **must** use [Google-style docstrings](https://google.github.io/styleguide/pyguide.html#38-comments-and-docstrings) with type annotations in the function signature.

### Rules

1. **First line**: A concise, imperative or descriptive summary ending with a period (e.g., `Computes...`, `Returns...`, `Screens...`). Keep it on one line if possible.
2. **Blank line** after the summary before any extended description or sections.
3. **Sections** (only include sections that apply, in this order):
   - `Args:` — Describe each parameter (excluding `self` / `cls`). Use `param_name (type, optional): Description. Defaults to <val>.`
   - `Returns:` — Describe the return value and its shape/index/units (especially for `pd.DataFrame` and `pd.Series`).
   - `Raises:` — Document every exception explicitly raised by the function.
   - `Note:` / `Warning:` — Highlight important financial or causality assumptions (e.g., `auto_adjust=True` caveats, lag conventions).
4. **Line length**: Wrap docstring prose at ~80–100 characters.

### Template

```python
def example_factor(
    prices: pd.DataFrame,
    lookback: int = 252,
    skip: int = 21,
) -> pd.DataFrame:
    """Computes cumulative log-return momentum over ``[t - lookback, t - skip]``.

    Extended explanation of the financial intuition or mathematical formula,
    plus any causality guarantees (value at ``t`` uses data up to ``t`` only).

    Args:
        prices (pd.DataFrame): Adjusted close prices, shape (dates, tickers).
        lookback (int, optional): Total lookback window in trading days.
            Defaults to 252.
        skip (int, optional): Recent days skipped to avoid short-term reversal.
            Defaults to 21.

    Returns:
        pd.DataFrame: Raw factor scores with the same shape and index as
            ``prices``. First ``lookback`` rows are NaN.

    Raises:
        ValueError: If ``lookback <= skip`` or either is negative.
    """
    if lookback <= skip or skip < 0:
        raise ValueError(f"Expected lookback > skip >= 0, got {lookback}, {skip}.")
    ...
```

### Class Template

```python
class ExampleStrategy:
    """Short summary of the strategy or component.

    Longer description of state machine, assumptions, and lag convention.

    Attributes:
        entry_z (float): Z-score threshold to open a position.
        lag (int): Execution delay in bars (>= 1).
    """
```

---

## 3. Quantitative Research & Leakage Discipline

Every PR touching `src/factors/`, `src/strategies/`, `src/data/`, or `src/portfolio/` must uphold these invariants:

1. **Causality (No Look-Ahead)**:
   - Any feature, factor, or signal at date `t` may depend **only** on data `<= t`.
   - Rolling scalers (`RollingScaler`, `RobustRollingScaler`) must use `shift=True` when excluding the current observation from its own baseline.
   - Any `pd.concat` or `join` on time-indexed data fed into a positional rolling window must call `.sort_index()` beforehand.
2. **Split & Purge Discipline**:
   - Never fit thresholds, factor weights, hedge ratios, or hyperparameters on `val` or `test`.
   - Always purge `horizon` rows at split boundaries (`split_dates(..., horizon=...)`) so forward-return labels do not leak across splits.
3. **Adjusted Price Caveat**:
   - `data/raw/*.parquet` uses `auto_adjust=True`. Ratios (returns, momentum, rolling z-scores) are valid, whereas raw adjusted **price levels** bake in future splits and dividends. Do not use adjusted price levels directly as size/value features.

---

## 4. Linting, Formatting & Testing

All checks are configured in [`pyproject.toml`](pyproject.toml) (`ruff` + `pydoclint` with Google docstring rules) and automated via [`.github/workflows/ci.yml`](.github/workflows/ci.yml).

Before opening a pull request:

```bash
make format   # Auto-fix imports/style and format with ruff
make check    # Run ruff lint + pydoclint + pytest
```

Individual targets:

```bash
make lint      # ruff check .
make docstyle  # pydoclint src scripts tests
make test      # pytest tests/ -v
make test-fast # pytest tests/ --no-cov
make coverage  # pytest with branch coverage report
```

* New features or bug fixes should include unit tests in `tests/` (including a truncation causality test when adding a factor or feature builder).
* Keep notebooks clean and reproducible (`USE_TEST = False` during research/selection).
