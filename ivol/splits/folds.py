"""Walk-forward fold definitions, frozen in one place.

This is a verbatim port of the fold logic in ``BasicTCN/basic_tcn_next_runs.ipynb`` (cell 10).
Every model must use these folds, so that all forecasts are scored on the same rows.

Each fold has three consecutive date ranges, separated by a 1-trading-day embargo:

    [train_start ... train_end] | gap | [es_start ... es_end] | gap | [val_start ... val_end]

- ``es`` is the early-stopping slice for neural models (``ES_DAYS`` trading days).
- ``val`` is the half-year block that gets scored.
- Boundaries are counted in *trading days*, backwards from the first trading day of the val block.
  So they don't depend on how many warm-up days a model drops at the start of the data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

VAL_BLOCKS = [
    ("F1", "2024-01-01", "2024-06-30"),
    ("F2", "2024-07-01", "2024-12-31"),
    ("F3", "2025-01-01", "2025-06-30"),
    ("F4", "2025-07-01", "2025-12-31"),
    ("F5", "2026-01-01", "2026-10-30"),
    # Locked forward test (decided Nov 24, 2026; PREREGISTRATION.md). Built only when make_folds gets
    # end_date >= 2026-11-02, so the default (data through Oct 30) never includes it.
    ("F6", "2026-11-02", "2026-11-25"),
]
ES_DAYS = 42
TUNE_FOLDS = ["F1", "F2"]
EVAL_FOLDS = ["F3", "F4", "F5"]


def make_fold(dates: np.ndarray, name: str, v0: str, v1: str, es_days: int = ES_DAYS) -> dict:
    """One fold. ``dates`` = sorted unique trading days (datetime64[ns], tz-naive midnight)."""
    i = np.searchsorted(dates, np.datetime64(pd.Timestamp(v0)))               # first val day
    j = np.searchsorted(dates, np.datetime64(pd.Timestamp(v1)), side="right") - 1  # last val day
    es_end = i - 2                      # i - 1 is the embargo day
    es_start = es_end - es_days + 1
    train_end = es_start - 2            # es_start - 1 is the embargo day
    assert train_end > 0, f"{name}: not enough history before the fold"
    return dict(name=name, train_start=dates[0], train_end=dates[train_end], es_start=dates[es_start],
                es_end=dates[es_end], val_start=dates[i], val_end=dates[j])


def make_folds(dates, end_date="2026-10-30", es_days: int = ES_DAYS) -> dict:
    """All folds whose val block starts on or before ``end_date``."""
    dates = np.sort(np.unique(np.asarray(dates, dtype="datetime64[ns]")))
    folds = {n: make_fold(dates, n, a, b, es_days) for n, a, b in VAL_BLOCKS if pd.Timestamp(a) <= pd.Timestamp(end_date)}
    ix = lambda d: np.searchsorted(dates, d)
    for f in folds.values():            # the two embargo gaps are exactly one trading day
        assert ix(f["train_end"]) + 2 == ix(f["es_start"]) and ix(f["es_end"]) + 2 == ix(f["val_start"])
    return folds
