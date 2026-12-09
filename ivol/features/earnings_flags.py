"""Earnings-release flags for each forecast origin, from SEC EDGAR 8-K Item 2.02 filings.

The events come from ``ivol/data/fetch_earnings_edgar.py`` (``external_data/earnings_edgar.parquet``): one row per
8-K whose items include 2.02 ("Results of Operations and Financial Condition"), with its EDGAR acceptance time.

**Reaction day R** = the first session that can react to the release:

| acceptance time (ET)                      | timing   | R                        |
|-------------------------------------------|----------|--------------------------|
| trading day, before 09:30                 | BMO      | that day                 |
| trading day, 09:30-15:59                  | INTRADAY | that day                 |
| trading day at/after 16:00, or a non-trading day | AMC | the next trading day   |

**Flags** (float 0/1, on the origin buckets whose target the release moves):

| flag        | origin                                     | target                         | timings        |
|-------------|--------------------------------------------|--------------------------------|----------------|
| E_open      | 15:59 of the trading day before R          | R's 09:30-09:59 (the open)     | BMO, AMC       |
| E_1000      | 09:59 on R                                 | R's 10:00-10:29                | BMO, AMC       |
| E_rest      | 10:29 ... 15:29 on R                       | the rest of R's session        | BMO, AMC       |
| E_intraday  | the first origin at or after the release   | the half-hour after it         | INTRADAY       |

- **A late-filed 8-K doesn't move the flags.** A company might release after the close on day d but file the 8-K before the open on d+1. Then it's classed BMO with R = d+1, the same reaction day as AMC on d. So E_open still lands on d 15:59.
- **No look-ahead, by assumption.** Companies announce the earnings date and before-open/after-close timing weeks ahead, so E_open and E_1000 count as known in advance. This uses the *actual* date, which is standard, but it goes under Limitations. E_intraday is set only at or after the release minute, so it never looks ahead.
- **ETFs have no events**, so all their flags are 0.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ivol.features.target import BASE_H, base_windows, n_buckets, to_base_buckets

E_COLS = ["E_open", "E_1000", "E_rest", "E_intraday"]
E_SCHEDULED = ["E_open", "E_1000", "E_rest"]      # known in advance (date + BMO/AMC timing); E_intraday is not
OPEN_MIN, CLOSE_MIN = 9 * 60 + 30, 16 * 60


def reaction_dates(events: pd.DataFrame, trading_days) -> pd.DataFrame:
    """Add ``timing`` (BMO/INTRADAY/AMC) and ``reaction_date`` to ``events`` (needs ``acceptance_et``, tz-naive ET)."""
    td = pd.DatetimeIndex(sorted(pd.to_datetime(pd.Series(trading_days)).dt.normalize().unique()))
    ev = events.copy()
    acc = pd.to_datetime(ev["acceptance_et"])
    day = acc.dt.normalize()
    mins = acc.dt.hour * 60 + acc.dt.minute
    is_td = day.isin(td)
    ev["timing"] = np.where(is_td & (mins < OPEN_MIN), "BMO",
                            np.where(is_td & (mins < CLOSE_MIN), "INTRADAY", "AMC"))
    # R: the same day for BMO/INTRADAY, else the first trading day strictly after the acceptance day.
    same = ev["timing"].isin(["BMO", "INTRADAY"]).to_numpy()
    i_next = td.searchsorted(day, side="right")
    i_same = td.searchsorted(day, side="left")
    idx = np.where(same, i_same, i_next)
    ok = idx < len(td)
    ev["reaction_date"] = pd.NaT
    ev.loc[ok, "reaction_date"] = td[idx[ok]]
    ev["reaction_date"] = pd.to_datetime(ev["reaction_date"])
    ev["release_bucket"] = np.where(ev["timing"] == "INTRADAY", (mins - OPEN_MIN) // 30, -1)
    return ev


def flag_rows(events: pd.DataFrame, trading_days) -> pd.DataFrame:
    """Long table (ticker, date, bucket, flag) of the origins each event flags."""
    td = pd.DatetimeIndex(sorted(pd.to_datetime(pd.Series(trading_days)).dt.normalize().unique()))
    ev = reaction_dates(events, td).dropna(subset=["reaction_date"])
    rows = []
    sched = ev[ev["timing"] != "INTRADAY"]
    for t, R in zip(sched["ticker"], sched["reaction_date"]):
        i = td.get_loc(R)
        if i > 0:
            rows.append((t, td[i - 1], 12, "E_open"))
        rows.append((t, R, 0, "E_1000"))
        rows += [(t, R, b, "E_rest") for b in range(1, 12)]
    intra = ev[ev["timing"] == "INTRADAY"]
    for t, R, h in zip(intra["ticker"], intra["reaction_date"], intra["release_bucket"]):
        if 0 <= h <= 11:                                   # origin at the end of the release half-hour
            rows.append((t, R, int(h), "E_intraday"))
    out = pd.DataFrame(rows, columns=["ticker", "date", "bucket", "flag"]).drop_duplicates()
    return out


def earnings_flags(tickers, dates, buckets, trading_days, events: pd.DataFrame, h: int = BASE_H) -> pd.DataFrame:
    """The E_COLS flags (float 0/1) for origins (``tickers``, ``dates``, ``buckets``).

    For h < 30, an origin gets the flags of the 30-minute target window its own target lies in
    (``features.target.to_base_buckets``). E.g. at h = 5, E_open is 1 on the last origin of the day before R and
    on R's origins 09:34 ... 09:54 (all targets inside R's 09:30-09:59).
    - E_intraday keeps its 30-minute timing: after a release at 11:07, the flagged targets are 11:30-11:59.
      The targets between the release and 11:30 are not flagged. That is a limitation at h < 30.

    For h > 30 (e.g. 65), the target spans several 30-minute windows:
    - E_open, E_1000, E_rest (scheduled): 1 if the target overlaps a flagged 30-minute window (an OR over
      ``features.target.base_windows``). At h = 65 that puts all three on the 15:59 origin before R (its target,
      09:30-10:34, holds R's open, 10:00-10:29 and 10:30-10:34), so the three are collinear in the separate 15:59
      equation (lstsq's minimum-norm solution keeps the forecast defined, as in BasicHorizon60).
    - E_intraday (not known in advance) is never spread backwards. The release's half-hour b30 ends at minute
      30*b30 + 29 after 09:30, and the flag goes on the first h-origin at or after that minute. E.g. at h = 65 a
      release at 11:07 (b30 = 3, the half hour 11:00-11:29) flags the 11:39 origin. This is causal; the cost is that
      the flagged target can start up to ~h minutes after the release, so part of the reaction sits in lag_b instead.
    """
    if h > BASE_H:
        return _earnings_flags_long(tickers, dates, buckets, trading_days, events, h)
    d, b = to_base_buckets(dates, buckets, h, trading_days)
    key = pd.DataFrame({"ticker": np.asarray(tickers), "date": d, "bucket": b})
    rows = flag_rows(events, trading_days)
    out = pd.DataFrame(0.0, index=key.index, columns=E_COLS)
    if len(rows):
        wide = rows.assign(v=1.0).pivot_table(index=["ticker", "date", "bucket"], columns="flag", values="v", aggfunc="max")
        m = key.merge(wide, left_on=["ticker", "date", "bucket"], right_index=True, how="left")
        for c in E_COLS:
            if c in m:
                out[c] = m[c].fillna(0.0).to_numpy()
    return out


def _earnings_flags_long(tickers, dates, buckets, trading_days, events: pd.DataFrame, h: int) -> pd.DataFrame:
    """``earnings_flags`` for h > 30 (see its docstring)."""
    tickers = np.asarray(tickers)
    b = np.asarray(buckets).astype(int)
    out = pd.DataFrame(0.0, index=range(len(b)), columns=E_COLS)
    for d30, b30 in base_windows(dates, b, h, trading_days):
        ok = b30 >= 0
        if ok.any():
            f = earnings_flags(tickers[ok], d30[ok], b30[ok], trading_days, events, BASE_H)
            for c in E_SCHEDULED:
                out.loc[ok, c] = np.maximum(out.loc[ok, c].to_numpy(), f[c].to_numpy())
    rows = flag_rows(events, trading_days)
    intra = rows[rows["flag"] == "E_intraday"]
    if len(intra):
        hb = (BASE_H * intra["bucket"].to_numpy() + BASE_H + h - 1) // h - 1   # first h-origin >= 30*b30 + 29
        assert (hb >= 0).all() and (hb < n_buckets(h)).all()
        on = pd.DataFrame({"ticker": intra["ticker"].to_numpy(), "date": pd.to_datetime(intra["date"]).to_numpy(),
                           "bucket": hb, "v": 1.0}).drop_duplicates(["ticker", "date", "bucket"])
        key = pd.DataFrame({"ticker": tickers, "date": pd.DatetimeIndex(pd.to_datetime(pd.Series(np.asarray(dates))).dt.normalize()),
                            "bucket": b})
        m = key.merge(on, on=["ticker", "date", "bucket"], how="left")
        out["E_intraday"] = m["v"].fillna(0.0).to_numpy()
    return out
