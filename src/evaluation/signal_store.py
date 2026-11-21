"""Hand-off of signal panels between notebooks.

``alpha.ipynb`` and ``pairs.ipynb`` end by saving their final signals here; ``comparison.ipynb``
reads them back and puts every signal through the same yardstick (``signal_eval``). Each signal is
one parquet file (dates x tickers) with a small JSON sidecar that says what it is and how it was
made. Nothing here computes anything: it only moves panels and keeps their labels attached.

Conventions
───────────
- ``kind="score"``: a score panel, higher = expected to outperform. Row ``t`` may use data up to the
  close of ``t``; ``signal_eval`` turns it into long-short weights.
- ``kind="weights"``: target weights decided at the close of each row, NOT shifted. ``signal_eval``
  applies the one-day delay. Pairs trading produces these directly.
- ``use_test`` is stored with every signal. A signal made with the test split open must never be
  mixed with one made without it, so ``comparison.ipynb`` checks the flag before comparing.
- Files live in ``data/processed/signals/``. Saving a name again overwrites it (re-running a
  notebook refreshes its signals); two different names mapping to the same file are refused.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.config.config import PROCESSED_DIR

SIGNAL_DIR = PROCESSED_DIR / "signals"
KINDS = ("score", "weights")
SELECTION_FILE = "selected.json"
LIST_COLUMNS = [
    "kind",
    "family",
    "source",
    "headline",
    "use_test",
    "first_date",
    "last_date",
    "n_dates",
    "n_tickers",
    "saved_at",
]


def _directory(directory: str | Path | None) -> Path:
    return Path(directory) if directory is not None else SIGNAL_DIR


def _json_default(obj):
    # numpy scalars and Timestamps show up in meta dicts; anything else is stored as text.
    if hasattr(obj, "item"):
        return obj.item()
    return str(obj)


def slugify(name: str) -> str:
    """File-system-safe stem of a signal name, e.g. ``"ML logistic"`` -> ``"ml_logistic"``."""
    slug = re.sub(r"[^0-9A-Za-z]+", "_", str(name)).strip("_").lower()
    if not slug:
        raise ValueError(f"signal name {name!r} has no letters or digits to build a file name from")
    return slug


def _active_dates(panel: pd.DataFrame, kind: str) -> pd.Series:
    """True on the dates where the signal says something (a score exists / a position is held)."""
    if kind == "score":
        return panel.notna().any(axis=1)
    return panel.fillna(0.0).ne(0.0).any(axis=1)


def save_signal(
    name: str,
    panel: pd.DataFrame,
    kind: str,
    *,
    use_test: bool,
    family: str,
    source: str,
    headline: bool = False,
    directory: str | Path | None = None,
    **extra,
) -> Path:
    """Saves one signal panel and its label.

    Args:
        name (str): Signal name as it should appear in comparison tables, e.g. ``"ML xgboost"``.
        panel (pd.DataFrame): Dates x tickers. Scores for ``kind="score"``, target weights for
            ``kind="weights"`` (decided at the close of each row, not shifted).
        kind (str): ``"score"`` or ``"weights"``.
        use_test (bool): Whether the test split was open when the signal was made.
        family (str): Group the signal belongs to, e.g. ``"ml alpha"`` or ``"pairs"``.
        source (str): Notebook that produced it.
        headline (bool, optional): Marks the signal ``comparison.ipynb`` takes by default for its
            family. Defaults to False.
        directory (str | Path | None, optional): Target folder. Defaults to
            ``data/processed/signals``.
        **extra: Anything JSON-friendly worth keeping (tuned parameters, number of
            configurations tried...).

    Returns:
        Path: The parquet file written.

    Raises:
        ValueError: If ``kind`` is unknown, ``panel`` is malformed, or ``name`` collides with
            another signal's file.
        TypeError: If ``panel.index`` is not a ``DatetimeIndex``.
    """
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
    if not isinstance(panel, pd.DataFrame) or panel.empty:
        raise ValueError("panel must be a non-empty DataFrame (dates x tickers)")
    if not isinstance(panel.index, pd.DatetimeIndex):
        raise TypeError("panel needs a DatetimeIndex")
    if panel.index.has_duplicates or not panel.index.is_monotonic_increasing:
        raise ValueError("panel index must be sorted and free of duplicate dates")
    if panel.columns.has_duplicates:
        raise ValueError("panel has duplicate ticker columns")
    values = panel.to_numpy(dtype=float)
    if np.isinf(values).any():
        raise ValueError("panel contains infinite values")

    live = _active_dates(panel, kind)
    if not live.any():
        raise ValueError("panel has no active rows (all NaN scores / all zero weights)")

    folder = _directory(directory)
    folder.mkdir(parents=True, exist_ok=True)
    slug = slugify(name)
    if slug == Path(SELECTION_FILE).stem:
        raise ValueError(f"signal name {name!r} is reserved for {SELECTION_FILE}")
    meta_path, data_path = folder / f"{slug}.json", folder / f"{slug}.parquet"
    if meta_path.exists():
        previous = json.loads(meta_path.read_text(encoding="utf-8")).get("name")
        if previous != name:
            raise ValueError(
                f"{name!r} would overwrite {previous!r} (same file name {slug!r}); rename one"
            )

    meta = {
        "name": name,
        "kind": kind,
        "family": family,
        "source": source,
        "headline": bool(headline),
        "use_test": bool(use_test),
        "first_date": str(live[live].index.min().date()),
        "last_date": str(live[live].index.max().date()),
        "n_dates": int(len(panel)),
        "n_tickers": int(panel.shape[1]),
        "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **extra,
    }
    # pandas writes DataFrame.attrs into the parquet metadata as plain JSON, and weights from
    # portfolio.rolling_weights carry a Series and lists of Timestamps there, which json cannot
    # encode. The label lives in the JSON sidecar, so attrs are left out of the file.
    clean = panel.copy(deep=False)
    clean.attrs = {}
    clean.to_parquet(data_path)
    meta_path.write_text(json.dumps(meta, indent=1, default=_json_default), encoding="utf-8")
    return data_path


def load_signal(name: str, directory: str | Path | None = None) -> tuple[pd.DataFrame, dict]:
    """Reads one signal back.

    Args:
        name (str): The name given to ``save_signal``.
        directory (str | Path | None, optional): Source folder. Defaults to
            ``data/processed/signals``.

    Returns:
        tuple[pd.DataFrame, dict]: The panel and its label.

    Raises:
        FileNotFoundError: No such signal; the message lists the ones that exist.
        ValueError: If the metadata file references a different signal name.
    """
    folder = _directory(directory)
    meta_path = folder / f"{slugify(name)}.json"
    if not meta_path.exists():
        have = ", ".join(repr(n) for n in list_signals(folder).index) or "none"
        raise FileNotFoundError(
            f"no signal named {name!r} in {folder} (available: {have}). "
            "Run the last cell of alpha.ipynb / pairs.ipynb to export them."
        )
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("name") != name:
        raise ValueError(f"{meta_path.name} holds the signal {meta.get('name')!r}, not {name!r}")
    panel = pd.read_parquet(folder / f"{slugify(name)}.parquet")
    panel.index = pd.DatetimeIndex(panel.index)
    return panel, meta


def list_signals(directory: str | Path | None = None) -> pd.DataFrame:
    """One row per saved signal (index = name), read from the JSON labels only (no panel is loaded).

    Args:
        directory (str | Path | None, optional): Folder to scan. Defaults to
            ``data/processed/signals``.

    Returns:
        pd.DataFrame: Columns ``LIST_COLUMNS``; empty if the folder is missing or has no signals.
    """
    folder = _directory(directory)
    rows = []
    if folder.exists():
        for p in sorted(folder.glob("*.json")):
            if p.name != SELECTION_FILE:
                rows.append(json.loads(p.read_text(encoding="utf-8")))
    if not rows:
        return pd.DataFrame(columns=LIST_COLUMNS, index=pd.Index([], name="name"))
    return pd.DataFrame(rows).set_index("name").reindex(columns=LIST_COLUMNS)


def load_signals(
    names: list[str] | None = None, directory: str | Path | None = None
) -> dict[str, tuple[pd.DataFrame, dict]]:
    """Reads several signals (all of them if ``names`` is None).

    Args:
        names (list[str] | None, optional): Signals to read. Defaults to every saved signal.
        directory (str | Path | None, optional): Source folder. Defaults to
            ``data/processed/signals``.

    Returns:
        dict[str, tuple[pd.DataFrame, dict]]: Name -> (panel, label).
    """
    names = list(list_signals(directory).index) if names is None else list(names)
    return {n: load_signal(n, directory) for n in names}


def save_selection(
    names: list[str],
    *,
    use_test: bool,
    meta: dict | None = None,
    directory: str | Path | None = None,
) -> Path:
    """Records which signals ``comparison.ipynb`` let through to portfolio construction.

    Args:
        names (list[str]): Selected signal names (each must exist as a saved signal or be a name the
            next notebook can rebuild, such as the factor composite).
        use_test (bool): Whether the test split was open when the selection was made.
        meta (dict | None, optional): Gate thresholds, window, anything that explains the choice.
        directory (str | Path | None, optional): Target folder. Defaults to
            ``data/processed/signals``.

    Returns:
        Path: The JSON file written.
    """
    folder = _directory(directory)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / SELECTION_FILE
    payload = {
        "selected": list(names),
        "use_test": bool(use_test),
        "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "meta": meta or {},
    }
    path.write_text(json.dumps(payload, indent=1, default=_json_default), encoding="utf-8")
    return path


def load_selection(directory: str | Path | None = None) -> dict:
    """Reads the selection written by ``comparison.ipynb``.

    Args:
        directory (str | Path | None, optional): Source folder. Defaults to
            ``data/processed/signals``.

    Returns:
        dict: ``selected`` (list of names), ``use_test``, ``saved_at`` and ``meta``.

    Raises:
        FileNotFoundError: Nothing selected yet; run ``comparison.ipynb`` first.
    """
    path = _directory(directory) / SELECTION_FILE
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found: run comparison.ipynb to select the signals first"
        )
    return json.loads(path.read_text(encoding="utf-8"))
