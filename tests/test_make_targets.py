"""ivol/eval/make_targets.py: groups, folds and the row filter on a synthetic HAR feature cache."""

import numpy as np
import pandas as pd

from ivol.eval.make_targets import COLS, make_targets
from ivol.eval.run_har import L_MAX
from ivol.splits.folds import make_folds


def _cache():
    days = pd.bdate_range("2023-06-01", "2025-08-29")
    tick = ["AAPL", "QQQ", "GLD", "SPY"]
    F = pd.DataFrame([(t, d, b) for t in tick for d in days for b in (0, 12)], columns=["ticker", "date", "bucket"])
    F["row"] = F.groupby("ticker").cumcount() * 195 + L_MAX       # past the warm-up filter
    F["ts"] = (F["date"] + pd.Timedelta(hours=10) + pd.to_timedelta(F["bucket"] * 30, unit="min")).dt.tz_localize("America/New_York")
    F["y"] = -10.0
    F["base_vol"] = 0.0
    return F


def test_groups_folds_and_filters():
    F = _cache()
    F.loc[0, "row"] = 0                                             # warm-up row
    F.loc[F.index[-5], "y"] = np.nan                                # dropped zero-RV target
    T = make_targets(F, ["F3", "F4"], "2025-08-29")
    assert list(T.columns) == COLS
    assert dict(T.drop_duplicates("ticker").set_index("ticker")["group"]) == {"AAPL": "stock", "QQQ": "heldout9",
                                                                              "GLD": "etf_other"}
    assert "SPY" not in set(T["ticker"]) and np.isfinite(T["y"]).all()
    fd = make_folds(F["date"].unique(), "2025-08-29")
    for name in ("F3", "F4"):
        d = T.loc[T["fold"] == name, "date"]
        assert d.min() >= fd[name]["val_start"] and d.max() <= fd[name]["val_end"]
    assert not T.duplicated(["ticker", "ts"]).any()
