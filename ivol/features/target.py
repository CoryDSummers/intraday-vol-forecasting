"""Forecast target and origins for any horizon h (minutes), plus the bucket bookkeeping that depends on h.

The minute files in ``processed_5y/`` come with a 30-minute target only. It is built by
``~/PythonForMachineLearning/Project/DataProcessor.py::add_target`` (shared with the PML project, so it is not edited
here). :func:`add_target` is the same formula with h as a parameter:

- ``y`` at minute t = log(sum of r^2 over the next h one-minute returns + RV_EPS), stored as float32.
  - The window runs across the close, so the last origin of a day (15:59, or 12:59 on a half day) forecasts the
    next session's first h minutes. The overnight gap is not part of ``log_return``.
- ``forecast_origin`` = 1 on minutes where (minutes since 09:30 + 1) is a multiple of h, i.e. 09:30 + h - 1, ...

For h = 30 this reproduces the stored columns (``tests/test_target.py``): ``forecast_origin`` exactly, and ``y`` to
float32 rounding. Not bit for bit, because DataProcessor squared the float64 returns, and only their float32 copy
is stored.

Valid horizons: h must divide both the full session (390 min) and a half-day session (210 min), so that every
session ends on an origin. That leaves 1, 2, 3, 5, 6, 10, 15 and 30 (``VALID_H``).

**Full-day-only horizons** (``FULL_DAY_H``, added Nov 10 for the h = 65 seconds screen): h > 30 that divides 390 but
not 210, i.e. 39, 65, 78, 130, 195 and 390. A half day would end mid-bucket, so :func:`add_target` asserts that every
session in the frame has 390 minutes. ``processed_5y`` leaves out half days, so that holds there.
- h = 65 gives 6 origins a day: 10:34, 11:39, 12:44, 13:49, 14:54 and 15:59 (-> next morning's 09:30-10:34).
- A 65-minute window is not aligned with the 30-minute grid, so the event flags use :func:`base_windows`
  (every 30-minute window it overlaps) instead of :func:`to_base_buckets` (the one window it lies in).

**Zero-RV targets.** If all h returns are 0, RV = 0 and y = log(RV_EPS) ~ -18.4: a finite but absurd log RV.
- At h = 30 this happens once in the whole 5-year pull (NEM, 2023-06-08 15:00, a trading halt with zero volume).
- At h = 5 it is 0.3-0.5% of buckets on the noisy names (T, F, KMI) and 1.4% on HYG.
- :func:`is_zero_rv` finds them (exact float32 match, which is safe because any nonzero RV moves y away from
  log(RV_EPS) by far more than float32 resolution unless RV < ~1e-15).
- What to do with them is decided in ``features/har_features.py`` (``drop_zero_rv``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SESSION_OPEN_MINUTE = 9 * 60 + 30     # 09:30 in minutes after midnight
SESSION_MINUTES = 390                 # 09:30-16:00
HALF_DAY_MINUTES = 210                # 09:30-13:00
RV_EPS = 1e-8                         # same as DataProcessor.RV_EPS
Y_ZERO = np.float32(np.log(RV_EPS))   # y of a zero-RV window
BASE_H = 30                           # the horizon stored in processed_5y/
VALID_H = tuple(h for h in range(1, 31) if SESSION_MINUTES % h == 0 and HALF_DAY_MINUTES % h == 0)
FULL_DAY_H = tuple(h for h in range(BASE_H + 1, SESSION_MINUTES + 1) if SESSION_MINUTES % h == 0)
ALL_H = VALID_H + FULL_DAY_H


def check_horizon(h: int) -> int:
    assert h in ALL_H, (f"horizon {h} must divide 390 (and 210 if h <= 30); valid: {VALID_H}, "
                        f"full sessions only: {FULL_DAY_H}")
    return h


def n_buckets(h: int = BASE_H) -> int:
    """Origins per full session (13 at h = 30, 26 at 15, 78 at 5)."""
    return SESSION_MINUTES // check_horizon(h)


def open_bucket(h: int = BASE_H) -> int:
    """Index of the last origin of a full day (15:59), whose target is the next morning's first h minutes."""
    return n_buckets(h) - 1


def bucket_of(timestamps: pd.Series, h: int = BASE_H) -> np.ndarray:
    """Origin bucket index 0 .. n_buckets(h)-1 of origin timestamps (ET). 09:30+h-1 -> 0, 15:59 -> last."""
    mins = timestamps.dt.hour * 60 + timestamps.dt.minute - SESSION_OPEN_MINUTE
    return (mins.to_numpy() // check_horizon(h)).astype(int)


def add_target(df: pd.DataFrame, h: int) -> pd.DataFrame:
    """Copy of ``df`` (minute rows of one ticker in time order, with ``timestamp`` and ``log_return``) with
    ``y`` and ``forecast_origin`` recomputed for horizon h."""
    check_horizon(h)
    if h in FULL_DAY_H:
        n = df["timestamp"].dt.tz_localize(None).dt.normalize().value_counts()
        assert (n == SESSION_MINUTES).all(), f"h = {h} needs full 390-minute sessions; short sessions: {sorted(n[n != 390].index)[:5]}"
    out = df.copy()
    sq = out["log_return"].astype(np.float64) ** 2
    fwd = sq[::-1].rolling(h, min_periods=h).sum()[::-1].shift(-1)
    out["y"] = np.log(fwd + RV_EPS).astype(np.float32)
    mins = out["timestamp"].dt.hour * 60 + out["timestamp"].dt.minute - SESSION_OPEN_MINUTE
    out["forecast_origin"] = ((mins + 1) % h == 0).astype(np.int8)
    return out


def is_zero_rv(y) -> np.ndarray:
    """True where y is the log of a zero-RV window (see the module docstring)."""
    return np.asarray(y, dtype=np.float32) == Y_ZERO


def to_base_buckets(dates, buckets, h: int, trading_days) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """Map h-minute origins to the 30-minute origin whose target window contains theirs.

    Used to give finer horizons the same event flags as h = 30 (an h-bucket inherits the flag of the 30-minute
    target window it lies in), so the flag *definitions* do not change with h.
    - Last bucket of a day (target = next morning's first h minutes) -> (same date, 30-min bucket 12).
    - A bucket whose target lies in the same day's 09:30-09:59 (possible only for h < 30) -> (previous trading
      day, 12), because at h = 30 that window is forecast from the previous day's 15:59 origin.
      The first trading day has no previous day: its date becomes NaT, so no flag matches it.
    - Any other bucket -> (same date, (target start - 09:30) // 30 - 1).
    For h > 30 a target spans several 30-minute windows: use :func:`base_windows`.
    """
    check_horizon(h)
    assert h <= BASE_H, f"h = {h} > 30: a target spans several 30-minute windows, use base_windows()"
    d = pd.DatetimeIndex(pd.to_datetime(pd.Series(np.asarray(dates))).dt.normalize())
    b = np.asarray(buckets).astype(int)
    if h == BASE_H:
        return d, b
    td = pd.DatetimeIndex(sorted(pd.to_datetime(pd.Series(trading_days)).dt.normalize().unique()))
    last = b == open_bucket(h)
    start = h * (b + 1)                               # target start, minutes after 09:30 (same day unless `last`)
    b30 = np.where(last, open_bucket(BASE_H), start // BASE_H - 1)
    morning = (~last) & (b30 < 0)                     # target inside today's 09:30-09:59
    out_d = d.to_numpy().copy()
    if morning.any():
        i = td.searchsorted(d[morning], side="left") - 1          # index of the previous trading day
        out_d[morning] = np.where(i >= 0, td.to_numpy()[np.maximum(i, 0)], np.datetime64("NaT", "ns"))
        b30[morning] = open_bucket(BASE_H)
    return pd.DatetimeIndex(out_d), b30.astype(int)


def base_windows(dates, buckets, h: int, trading_days) -> list[tuple[pd.DatetimeIndex, np.ndarray]]:
    """For h > 30: the 30-minute target windows that each h-minute origin's target overlaps.

    Returns a list of (dates30, buckets30) pairs, one per overlap slot. Slot j holds, for every origin, the j-th
    30-minute window its target touches, named by the h = 30 origin that forecasts it, or (NaT, -1) when that
    origin's target touches fewer windows (or the window lies in a session outside ``trading_days``).
    - Window w of a session covers minutes 30w .. 30w+29 after 09:30. Its h = 30 origin is (that session, w - 1)
      for w >= 1, and (the previous session, 12), i.e. the 15:59 origin, for w = 0 (the opening half hour).
    - The last origin of a day (15:59) forecasts the next session's first h minutes.
    - Example, h = 65: 13:49 -> 13:50-14:54 overlaps 13:30-13:59, 14:00-14:29 and 14:30-14:59, i.e. the h = 30
      origins 13:29, 13:59 and 14:29; 15:59 -> tomorrow 09:30-10:34 overlaps (today, 12), (tomorrow, 0) and (tomorrow, 1).
    Scheduled event flags are ORed over the slots (``features/calendar_flags.py``, ``features/earnings_flags.py``).
    """
    check_horizon(h)
    assert h > BASE_H, "for h <= 30 a target lies inside one 30-minute window: use to_base_buckets()"
    td = pd.DatetimeIndex(sorted(pd.to_datetime(pd.Series(trading_days)).dt.normalize().unique()))
    d = pd.DatetimeIndex(pd.to_datetime(pd.Series(np.asarray(dates))).dt.normalize())
    b = np.asarray(buckets).astype(int)
    assert ((b >= 0) & (b < n_buckets(h))).all(), f"bucket out of range for h = {h}"
    i = td.searchsorted(d, side="left")
    assert ((i < len(td)) & (td[np.minimum(i, len(td) - 1)] == d)).all(), "an origin date is not in trading_days"
    last = b == open_bucket(h)
    sess = np.where(last, i + 1, i)                  # index of the session that holds the target
    start = np.where(last, 0, h * (b + 1))          # target's first minute after 09:30 in that session
    w0, w1 = start // BASE_H, (start + h - 1) // BASE_H
    out = []
    for j in range(int((w1 - w0).max()) + 1 if len(b) else 0):
        w = w0 + j
        base = np.where(w >= 1, sess, sess - 1)
        valid = (w <= w1) & (base >= 0) & (base < len(td))
        b30 = np.where(valid, np.where(w >= 1, w - 1, open_bucket(BASE_H)), -1)
        d30 = np.full(len(b), np.datetime64("NaT", "ns"))
        d30[valid] = td.to_numpy()[base[valid]]
        out.append((pd.DatetimeIndex(d30), b30.astype(int)))
    return out
