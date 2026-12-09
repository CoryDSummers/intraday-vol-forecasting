"""Day-block bootstrap for mean loss differences.

Forecast errors are correlated across tickers on the same day (a market shock hits every stock) and across buckets
within a day, so rows are not independent. Resampling whole trading days keeps that dependence inside each draw.

Generalized from ``day_bootstrap`` in ``BasicTCN/diagnostics/feature_screen.py`` (itself copied from
``BasicTCN/basic_tcn_baseline.ipynb``). That copy stays as it is so the old screens reproduce. This module is the
shared version for new evaluation code.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def day_block_ci(diff, dates, n_boot: int = 2000, seed: int = 0, level: float = 0.95) -> tuple[float, float, float]:
    """(mean, lo, hi) of the row-mean of ``diff``, with a percentile CI from resampling whole days.

    - Each bootstrap draw picks len(days) days with replacement and computes sum(diff) / count over the picked
      days' rows (a ratio of sums), so days with more rows weigh more, exactly as in the plain row mean.
    - ``diff``: per-row loss difference (e.g. QLIKE(model) - QLIKE(baseline)); ``dates``: each row's trading day.
    - NaN diffs are dropped first.
    """
    d = pd.Series(np.asarray(diff, dtype=np.float64))
    day = pd.Series(np.asarray(dates))
    ok = d.notna().to_numpy()
    if not ok.any():
        return float("nan"), float("nan"), float("nan")
    g = d[ok].groupby(day[ok].to_numpy()).agg(["sum", "count"])
    s, c = g["sum"].to_numpy(), g["count"].to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(g), (n_boot, len(g)))
    boot = s[idx].sum(1) / c[idx].sum(1)
    a = (1 - level) / 2 * 100
    lo, hi = np.percentile(boot, [a, 100 - a])
    return float(s.sum() / c.sum()), float(lo), float(hi)
