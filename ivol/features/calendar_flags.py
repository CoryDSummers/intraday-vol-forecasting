"""Scheduled-event calendar flags for each forecast origin (known in advance, so no look-ahead).

These are the six flags that passed the feature screen (`BasicTCN/diagnostics/feature_screen.py`, Nov 3, 2026).
That screen fit a linear correction of the tcn_L390 ensemble; the calendar group gave -0.0034 QLIKE on stocks
and -0.0085 on the held-out ETFs, all day. The definitions here match the screen's, which the tests in
`tests/test_calendar_flags.py` check.

Each flag is 1 only on the origin bucket whose TARGET half-hour holds the event, and 0 everywhere else:

| flag         | event day                                                    | origin bucket (target)  |
|--------------|--------------------------------------------------------------|-------------------------|
| C_opex       | 3rd Friday of the month (monthly options expiry)             | 15:29 (15:30-16:00)     |
| C_triple     | 3rd Friday of Mar/Jun/Sep/Dec (quarterly expiry + rebalance) | 15:29                   |
| C_monthend   | last trading day of the month                                | 15:29                   |
| C_russell    | 4th Friday of June (Russell reconstitution)                  | 15:29                   |
| C_fomc1359   | FOMC decision day (statement at 14:00 ET)                    | 13:59 (14:00-14:29)     |
| C_fomc1429   | FOMC decision day with a press conference at 14:30 ET        | 14:29 (14:30-14:59)     |

- A nominal event day that is a market holiday moves to the previous trading day. For example, Good Friday,
  Apr 18 2025, was the 3rd Friday, so options expired on Thursday, Apr 17.
- A triple-witching day is also an opex day, so both flags are 1 then.
- Why these are not leakage: FOMC dates are published about a year ahead, and the others follow fixed rules.
  The trading-day list is the exchange calendar, which is also known in advance.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ivol.features.target import BASE_H, base_windows, to_base_buckets

# Origin buckets: 09:59 -> 0, ..., 13:59 -> 8, 14:29 -> 9, 15:29 -> 11, 15:59 -> 12.
B1359, B1429, B1529 = 8, 9, 11

# FOMC decision days (the second day of each scheduled meeting), from federalreserve.gov/monetarypolicy/
# fomccalendars.htm, checked on 2026-11-03. The Aug 22 2025 notation vote is left out: it had no 14:00 statement.
# 2018-2021 (for the out-of-period test, PREREG_oop.md §2) from fomchistorical2018/2019/2020.htm and
# fomccalendars.htm (2021), checked on 2026-11-11. Scheduled meetings only: the unscheduled 2019-10-04, 2020-03-02
# and 2020-03-15 actions had no 14:00 statement, and the scheduled 2020-03-17/18 meeting was cancelled.
# 2018-11-08 and 2020-11-05 are Thursdays (each meeting followed an election).
FOMC = pd.to_datetime([
    "2018-01-31", "2018-03-21", "2018-05-02", "2018-06-13", "2018-08-01", "2018-09-26", "2018-11-08", "2018-12-19",
    "2019-01-30", "2019-03-20", "2019-05-01", "2019-06-19", "2019-07-31", "2019-09-18", "2019-10-30", "2019-12-11",
    "2020-01-29", "2020-04-29", "2020-06-10", "2020-07-29", "2020-09-16", "2020-11-05", "2020-12-16",
    "2021-01-27", "2021-03-17", "2021-04-28", "2021-06-16", "2021-07-28", "2021-09-22", "2021-11-03",
    "2021-12-15",
    "2022-01-26", "2022-03-16", "2022-05-04", "2022-06-15", "2022-07-27", "2022-09-21", "2022-11-02", "2022-12-14",
    "2023-02-01", "2023-03-22", "2023-05-03", "2023-06-14", "2023-07-26", "2023-09-20", "2023-11-01", "2023-12-13",
    "2024-01-31", "2024-03-20", "2024-05-01", "2024-06-12", "2024-07-31", "2024-09-18", "2024-11-07", "2024-12-18",
    "2025-01-29", "2025-03-19", "2025-05-07", "2025-06-18", "2025-07-30", "2025-09-17", "2025-10-29", "2025-12-10",
    "2026-01-28", "2026-03-18", "2026-04-29", "2026-06-17", "2026-07-29", "2026-09-16", "2026-10-28", "2026-12-09"])

# Decision days with no 14:30 press conference: before 2019 the Chair held one only after the quarterly (SEP)
# meetings. C_fomc1429 stays 0 on these days; C_fomc1359 (the 14:00 statement) is still 1.
FOMC_NO_PRESS = pd.to_datetime(["2018-01-31", "2018-05-02", "2018-08-01", "2018-11-08"])

CAL_COLS = ["C_opex", "C_triple", "C_monthend", "C_russell", "C_fomc1359", "C_fomc1429"]


def calendar_sets(trading_days) -> dict[str, set]:
    """Event days as sets of normalized Timestamps, moved to the previous trading day if the day is a holiday."""
    td = pd.DatetimeIndex(sorted(pd.to_datetime(pd.Series(trading_days)).dt.normalize().unique()))

    def on_or_before(d):
        i = td.searchsorted(d, side="right") - 1
        return td[i] if i >= 0 else None

    opex, triple, russell = set(), set(), set()
    for y in range(td[0].year, td[-1].year + 1):
        for mth in range(1, 13):
            days = pd.date_range(f"{y}-{mth:02d}-01", periods=31, freq="D")
            fridays = days[(days.month == mth) & (days.dayofweek == 4)]
            d = on_or_before(fridays[2])                      # 3rd Friday: monthly options expiry
            if d is not None and d.month == mth:
                opex.add(d)
                if mth in (3, 6, 9, 12):
                    triple.add(d)                             # quarterly expiry + S&P/NDX rebalance
            if mth == 6:
                d = on_or_before(fridays[3])                  # 4th Friday of June: Russell reconstitution
                if d is not None and d.month == mth:
                    russell.add(d)
    s = pd.Series(td, index=td)
    monthend = set(s.groupby([td.year, td.month]).max())
    # The last month in the list is month-end only if the list really reaches that month's last weekday.
    last_weekday = pd.date_range(td[-1], td[-1] + pd.offsets.MonthEnd(0), freq="B")[-1]
    if td[-1] < last_weekday:
        monthend.discard(td[-1])
    fomc = {d for d in FOMC if d in set(td)}
    return dict(opex=opex, triple=triple, russell=russell, monthend=monthend, fomc=fomc)


def calendar_flags(dates, buckets, trading_days, h: int = BASE_H) -> pd.DataFrame:
    """The CAL_COLS flags (float 0/1) for origins at (``dates``, ``buckets``).

    ``dates``: origin dates; ``buckets``: origin bucket 0..390/h-1; ``trading_days``: every trading day in the data.
    For h < 30, an origin gets the flags of the 30-minute target window its own target lies in
    (``features.target.to_base_buckets``). E.g. at h = 5, C_fomc1359 is 1 on the six origins 13:59 ... 14:24.
    For h > 30, a flag is 1 if the origin's target overlaps the flagged 30-minute window (an OR over
    ``features.target.base_windows``). E.g. at h = 65, both FOMC flags are on at 13:49 (target 13:50-14:54), and
    the four close flags at 14:54 (target 14:55-15:59). C_fomc1429 is also on at 14:54, because that target shares
    14:55-14:59 with the flagged 14:30-14:59 (the press conference runs past 15:00 anyway).
    All six are scheduled, so the OR looks ahead only at the calendar.
    """
    if h > BASE_H:
        out = np.zeros((len(np.asarray(buckets)), len(CAL_COLS)))
        for d30, b30 in base_windows(dates, buckets, h, trading_days):
            ok = b30 >= 0
            if ok.any():
                out[ok] = np.maximum(out[ok], calendar_flags(d30[ok], b30[ok], trading_days, BASE_H).to_numpy())
        return pd.DataFrame(out, columns=CAL_COLS)
    cal = calendar_sets(trading_days)
    d, b = to_base_buckets(dates, buckets, h, trading_days)
    d = pd.Series(d)
    on = {k: d.isin(v).to_numpy() for k, v in cal.items()}
    out = pd.DataFrame({
        "C_opex": on["opex"] & (b == B1529),
        "C_triple": on["triple"] & (b == B1529),
        "C_monthend": on["monthend"] & (b == B1529),
        "C_russell": on["russell"] & (b == B1529),
        "C_fomc1359": on["fomc"] & (b == B1359),
        "C_fomc1429": on["fomc"] & ~d.isin(set(FOMC_NO_PRESS)).to_numpy() & (b == B1429),
    }).astype(np.float64)
    return out[CAL_COLS]
