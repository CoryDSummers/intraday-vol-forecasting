"""Write the targets file that ``ivol/eval/score.py`` reads, from the HAR feature cache. Added Dec 9, 2026.

    venv/bin/python ivol/eval/make_targets.py --folds F3 F4 F5 --out runs/confirmatory/har_h30/targets_dev.parquet

Input: ``har_features.parquet`` written by ``ivol/eval/run_har.py`` (default ``runs/confirmatory/har_h30/``).
Output columns: ``ticker, ts, date, bucket, group, fold, y`` (``ivol/eval/score.py`` ``TARGET_COLS``).

- The rows are the ones ``ivol/eval/run_har.py`` forecasts: the same row filter (minute row >= L_MAX - 1, finite
  ``base_vol``) and finite ``y`` (zero-RV targets are NaN when the cache dropped them).
- ``group``: ``stock``, ``heldout9`` or ``etf_other``, from ``ivol/eval/run_har.py``'s ticker lists. SPY is the market
  input and is never a target.
- ``fold``: the val block a row falls in (``splits/folds.py``), for the folds asked for; other rows are dropped.
  The folds come from ``make_folds`` with ``--end-date``, exactly as ``ivol/eval/run_har.py`` builds them.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the repo root (data and runs/ sit here, git-ignored)
sys.path.insert(0, ROOT)

from ivol.eval.run_har import ETFS, HELDOUT9, L_MAX  # noqa: E402
from ivol.splits.folds import make_folds             # noqa: E402

COLS = ["ticker", "ts", "date", "bucket", "group", "fold", "y"]


def group_of(ticker: str) -> str:
    if ticker in HELDOUT9:
        return "heldout9"
    return "etf_other" if ticker in ETFS else "stock"


def make_targets(F: pd.DataFrame, folds: list[str], end_date: str) -> pd.DataFrame:
    """``F``: the HAR feature cache (``ticker, row, ts, y, bucket, date, base_vol`` at least)."""
    F = F[(F["row"] >= L_MAX - 1) & np.isfinite(F["base_vol"]) & (F["ticker"] != "SPY")]
    fd = make_folds(F["date"].unique(), end_date)
    missing = sorted(set(folds) - set(fd))
    assert not missing, f"folds {missing} are not built with end date {end_date}"
    F = F[np.isfinite(F["y"])]
    parts = []
    for name in folds:
        f = fd[name]
        v = F[(F["date"] >= f["val_start"]) & (F["date"] <= f["val_end"])]
        parts.append(v.assign(fold=name))
    T = pd.concat(parts, ignore_index=True)
    T["group"] = T["ticker"].map(group_of)
    assert not T.duplicated(["ticker", "ts"]).any(), "a (ticker, ts) row in two folds"
    return T[COLS].reset_index(drop=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", default=os.path.join(ROOT, "runs", "confirmatory", "har_h30", "har_features.parquet"))
    ap.add_argument("--end-date", default="2026-10-30")
    ap.add_argument("--folds", nargs="+", default=["F3", "F4", "F5"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    F = pd.read_parquet(a.features, columns=["ticker", "row", "ts", "y", "bucket", "date", "base_vol"])
    T = make_targets(F, a.folds, a.end_date)
    T.to_parquet(a.out, index=False)
    print(f"{len(T):,} target rows -> {a.out}")
    print(T.groupby(["fold", "group"]).size().unstack().to_string())


if __name__ == "__main__":
    main()
