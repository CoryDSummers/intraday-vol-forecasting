"""Volume-surprise lags at every forecast origin, for the extra baseline ``har_d_ce_v`` (``models/har.py``).

Why: the networks get a minute volume channel (``rel_log_volume``); no HAR spec had any volume information. Round 12
(``eval/run_round12.py``, Nov 16 2026) showed these three lags lower ``har_d_ce``'s stock QLIKE by 0.0030.

Columns (all use minutes <= the origin t only; h = the forecast horizon in minutes, n = 390 / h buckets per day):
- ``V_b``  = log1p(volume of the h minutes ending at t) - log1p(mean of that bucket's volume on its previous 21 days).
  The last bucket's volume relative to what is normal for that time of day (the diurnal term D, for volume).
- ``V_d``  = log1p(mean bucket volume, last n buckets) - log1p(mean bucket volume, last 21 n buckets).
  The last day's volume relative to the last month's.
- ``SV_b`` = SPY's ``V_b`` (market-wide activity), joined by minute row, like the SPY RV lags.

Each ticker's ratios are against its own history, so they are scale-free and pool across tickers.
NaN during the 21-day warm-up. A no-trade minute has volume 0 (Massive emits no bar), which is a real zero.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from ivol.features.har_features import D_DAYS, _window_sum
from ivol.features.target import BASE_H, SESSION_MINUTES

V_COLS = ["V_b", "V_d", "SV_b"]


def volume_features(vol: np.ndarray, origin_rows: np.ndarray, bucket: np.ndarray, h: int = BASE_H) -> pd.DataFrame:
    """``row``, ``V_b`` and ``V_d`` at every origin of one ticker (origins in time order).

    ``vol``: the ticker's minute volumes; ``origin_rows``: the minute-row index of each origin; ``bucket``: its bucket.
    """
    vb = pd.Series(_window_sum(np.nan_to_num(np.asarray(vol, np.float64)), np.asarray(origin_rows), h))  # bucket ending at t
    same = vb.groupby(np.asarray(bucket)).transform(lambda s: s.shift(1).rolling(D_DAYS).mean())       # earlier days only
    n = SESSION_MINUTES // h
    return pd.DataFrame({"row": np.asarray(origin_rows),
                         "V_b": np.log1p(vb) - np.log1p(same),
                         "V_d": np.log1p(vb.rolling(n).mean()) - np.log1p(vb.rolling(D_DAYS * n).mean())})


def ticker_volume_features(data_dir: str, ticker: str, h: int = BASE_H) -> pd.DataFrame:
    """``volume_features`` for one minute file. The origins are the minutes that end an h-minute bucket (ET)."""
    m = pd.read_parquet(os.path.join(data_dir, f"{ticker}.parquet"), columns=["timestamp", "volume"])
    mins = (m["timestamp"].dt.hour * 60 + m["timestamp"].dt.minute - 570).to_numpy()
    o = np.flatnonzero((mins + 1) % h == 0)
    return volume_features(m["volume"].to_numpy(), o, mins[o] // h, h)


def add_volume(F: pd.DataFrame, data_dir: str, h: int = BASE_H) -> None:
    """Join ``V_COLS`` onto the origin frame F by (ticker, minute row), in place. F needs ``ticker`` and ``row``."""
    spy = ticker_volume_features(data_dir, "SPY", h).set_index("row")["V_b"]
    V = pd.concat([ticker_volume_features(data_dir, t, h).assign(ticker=t) for t in sorted(F["ticker"].unique())],
                  ignore_index=True)
    m = F[["ticker", "row"]].merge(V, on=["ticker", "row"], how="left", validate="1:1")
    F["V_b"], F["V_d"] = m["V_b"].to_numpy(), m["V_d"].to_numpy()
    F["SV_b"] = F["row"].map(spy).to_numpy(np.float64)
