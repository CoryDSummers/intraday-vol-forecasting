"""HAR features at every forecast origin (one row per ticker x origin).

Shared by every HAR-family baseline, and usable as the "context" features of the neural models.

Notation (for the default horizon h = 30; any valid h works, see ``features/target.py``):
- **Origin t:** a minute flagged ``forecast_origin == 1``: 09:59, 10:29, ..., 15:59 (13 per full day; 390/h in general).
- **bucket:** origin index 0..12. 0 = 09:59, 12 = 15:59.
- **y(t):** log realized variance of the h one-minute returns *after* t, i.e. the target.
  - At 15:59 it is the next morning's 09:30-09:59 bucket.
  - That RV does *not* include the overnight close-to-open gap (``gap`` is a separate column; checked on AAPL).

Every feature at origin t uses only y of *earlier* origins, i.e. only RV that has fully happened by t.
- y(t-1 origin) is the RV of the 30 minutes ending at t, which is known at t.
- y(t) itself is the future and is never used as a feature at t.

Columns (all in log variance; the level HAR uses exp() of them):
- ``lag_b``: last bucket's RV.
- ``lag_d``, ``lag_w``, ``lag_m``: log of the mean RV over the last 13 / 65 / 273 buckets (~1 day / 1 week / 1 month).
  - In general n / 5n / 21n buckets with n = 390/h, so the windows always span 1 / 5 / 21 trading days.
  - These are identical to ``origin_frame`` in ``BasicTCN/basic_tcn_next_runs.ipynb``.
  - Log *of the mean* (not the mean of logs), as in Zhang et al. (2024) and Engle & Sokalska (2012).
- ``D``: the diurnal term of Zhang et al. (2024) eq. 10. It is log of the mean RV at the *same origin bucket*
  over that bucket's previous 21 occurrences (= 21 trading days, except around half days). Per ticker, so each
  stock gets its own intraday shape and level.
- ``spy_b``, ``spy_d``, ``spy_w``, ``spy_m``: the same lags for SPY (the market-RV input, CLAUDE.md §4).
- ``base_vol``: log(h * vol_20d^2), only kept to reproduce the notebook's row filter.
- ``zero_rv``: 1 where the bucket after the origin had RV = 0 (all h returns zero; see ``features/target.py``).

Return-based columns, for ``harq_*`` and ``st_har_*`` (``models/har.py``). They are built only when the minute
frame has ``log_return`` (``build_origin_frame`` reads it when the files have it), and they use minutes <= t only:
- ``q_b``: the measurement-noise ratio sqrt(RQ_b) / RV_b of the bucket that just ended (the bucket ``lag_b`` measures).
  - RV_b = sum r^2 and RQ_b = (M/3) sum r^4 over the M = h one-minute returns ending at t (Bollerslev, Patton &
    Quaedvlieg 2016 use RQ for the daily lag; here the shortest lag is the last bucket).
  - In logs, the sampling error of log RV_b has SD ~ sqrt(RQ_b)/RV_b, so q_b is the scale-free noise measure, and it
    pools across tickers. By Cauchy-Schwarz it lies in [1/sqrt(3), sqrt(M/3)] = [0.58, 3.16] at h = 30.
  - NaN where RV_b = 0 (q undefined; ``lag_b`` is NaN there too with ``drop_zero_rv``).
- ``lagb_q`` = lag_b * q_b: the HARQ interaction regressor (the lag_b weight becomes beta_b + beta_q * q_b).
- ``ret_d``: log return over the last 390 minutes (``log_return`` + the overnight ``gap``) = log(close_t / close_{t-390}).
- ``st_ret`` = ret_d / sqrt(n * exp(lag_m)), n = 390/h: the trailing 1-day return in units of the ticker's own
  trailing daily intraday vol (lag_m is the log mean bucket RV over 21 days). It is the ST-HAR transition variable.
  Standardizing matters because the model is pooled: a -3% day is routine for TSLA and extreme for KO.

Overnight-gap columns (added Nov 5, for ``har_d_ce_gap*`` in ``models/har.py``; built when the minute frame has ``gap``):
- ``gap_d``: today's overnight gap log(open / previous close), read from the first minute of the origin's own session.
  Every origin of a day gets the same value. The 15:59 origin uses *today's* gap (known since 09:30); tomorrow's gap
  is unknown at 15:59 and is never used. NaN for the first session in the data (no previous close).
- ``gap_z`` = min(|gap_d| / sqrt(n * exp(lag_m)), ``GAP_Z_CLIP``): the size of the overnight move in units of the
  ticker's trailing daily intraday vol, scaled exactly like ``st_ret``. Scale-free, so it pools across tickers; the
  clip keeps rare huge gaps (often earnings, which have their own flags) from dominating OLS.
- ``spy_gap_z``: SPY's ``gap_z``, joined in ``build_origin_frame`` like the SPY lags.
- ``add_gap_slopes(F, h)`` adds ``G_k`` = gap_z * 1[bucket = k] and ``SG_k`` = spy_gap_z * 1[bucket = k], so a HAR spec
  gives every origin bucket its own gap coefficient (the gap's effect can fade during the day).
  Motivation: BasicAttnTCN's time attention put its weight on the session's first bar, the only bar with a gap.

**Zero-RV buckets** (``drop_zero_rv``; off by default so every existing h = 30 result reproduces exactly):
- With it on, a zero-RV bucket is treated as *missing*, not as a real log RV of -18.4:
  - its target ``y`` becomes NaN, so it is neither fit on nor scored;
  - the next origin's ``lag_b`` becomes NaN, so that row drops out too (``lag_b`` would otherwise be -18.4).
  - The multi-bucket lags and D keep it as RV = 1e-8 (~0), which is harmless inside a mean.
- At h = 30 it touches one origin in the whole pull (a NEM halt); at h = 5 up to 1.4% of a ticker's buckets.
- ``row``: minute-row index inside the ticker's file, only kept to reproduce the notebook's lookback filter.
"""

from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ivol.features.target import BASE_H, SESSION_MINUTES, add_target, bucket_of, is_zero_rv, n_buckets

D_DAYS = 21
READ_COLS = ["timestamp", "y", "forecast_origin", "vol_20d"]
OWN_FEATS = ["lag_b", "lag_d", "lag_w", "lag_m", "D"]
SPY_FEATS = ["spy_b", "spy_d", "spy_w", "spy_m"]
RET_COLS = ["log_return", "gap"]                  # minute columns for the return-based features (read when present)
RET_FEATS = ["q_b", "lagb_q", "ret_d", "st_ret"]
GAP_FEATS = ["gap_d", "gap_z"]                    # built when the minute frame has ``gap``
SPY_GAP_FEATS = ["spy_gap_z"]
GAP_Z_CLIP = 10.0


def _window_sum(x: np.ndarray, ends: np.ndarray, w: int) -> np.ndarray:
    """Exact sum of x[e-w+1 .. e] for each e in ``ends`` (NaN when the window starts before row 0).

    A gather instead of a rolling sum: a rolling sum carries floating-point residue from rows that left the
    window, so a bucket of all-zero returns could come out as 1e-20 instead of exactly 0.
    """
    out = np.full(len(ends), np.nan)
    ok = ends >= w - 1
    out[ok] = x[ends[ok, None] + np.arange(-w + 1, 1)[None, :]].sum(axis=1)
    return out


def lag_windows(h: int = BASE_H) -> dict[str, int]:
    """HAR lag windows in origins: 1, 5 and 21 trading days of h-minute buckets."""
    n = n_buckets(h)
    return {"lag_d": n, "lag_w": 5 * n, "lag_m": 21 * n}


LAG_WINDOWS = lag_windows(BASE_H)   # {"lag_d": 13, "lag_w": 65, "lag_m": 273}


def origin_features(df: pd.DataFrame, h: int = BASE_H, drop_zero_rv: bool = False) -> pd.DataFrame:
    """Per-origin target and HAR features for one ticker.

    ``df`` = that ticker's minute rows in time order, with columns ``READ_COLS``, where ``y`` and
    ``forecast_origin`` are for horizon ``h`` (the stored ones are h = 30; use ``features.target.add_target``).
    With ``log_return`` (and optionally ``gap``) in ``df``, the ``RET_FEATS`` columns are added as well.
    """
    o = np.flatnonzero(df["forecast_origin"].to_numpy() == 1)
    ts = df["timestamp"].iloc[o].reset_index(drop=True)
    mins = (ts.dt.hour * 60 + ts.dt.minute - 570).to_numpy()
    assert ((mins + 1) % h == 0).all(), f"origins are not on the h={h} grid: pass y/forecast_origin built for h={h}"
    O = pd.DataFrame({"row": o, "ts": ts, "y": df["y"].to_numpy(np.float64)[o]})
    O["bucket"] = bucket_of(ts, h)
    O["date"] = ts.dt.tz_localize(None).dt.normalize()
    same_day = (O["date"].to_numpy()[1:] == O["date"].to_numpy()[:-1])
    assert (np.diff(O["bucket"].to_numpy())[same_day] == 1).all(), \
        f"origins skip buckets within a day: y/forecast_origin were built for a longer horizon than h={h}"
    zero = is_zero_rv(df["y"].to_numpy()[o])
    O["zero_rv"] = zero.astype(np.int8)
    with np.errstate(divide="ignore"):
        O["base_vol"] = np.log(float(h) * df["vol_20d"].to_numpy(np.float64)[o] ** 2)

        rv = np.exp(O["y"])                 # RV of the bucket after each origin
        rv_prev = rv.shift(1)               # at origin t: RV of the bucket that just ended (known at t)
        O["lag_b"] = np.log(rv_prev)
        for name, w in lag_windows(h).items():
            O[name] = np.log(rv_prev.rolling(w).mean())

        # Diurnal term: within each origin bucket, mean of that bucket's RV over its previous D_DAYS occurrences.
        # shift(1) inside the bucket group = only *earlier days* of the same bucket, never today's target.
        O["D"] = np.log(rv.groupby(O["bucket"]).transform(lambda s: s.shift(1).rolling(D_DAYS).mean()))
    if drop_zero_rv:
        O.loc[zero, "y"] = np.nan
        O.loc[np.r_[False, zero[:-1]], "lag_b"] = np.nan
    if "log_return" in df:
        r = df["log_return"].to_numpy(np.float64)
        rv_b = _window_sum(r ** 2, o, h)                    # the h returns ending at t: the bucket lag_b measures
        rq_b = (h / 3.0) * _window_sum(r ** 4, o, h)
        with np.errstate(divide="ignore", invalid="ignore"):
            q = np.where(rv_b > 0, np.sqrt(rq_b) / rv_b, np.nan)
        O["q_b"] = q
        O["lagb_q"] = O["lag_b"] * q
        full = r + (df["gap"].to_numpy(np.float64) if "gap" in df else 0.0)   # close-to-close minute returns
        O["ret_d"] = _window_sum(full, o, SESSION_MINUTES)
        O["st_ret"] = O["ret_d"] / np.sqrt(n_buckets(h) * np.exp(O["lag_m"]))
        if "gap" in df:
            day = df["timestamp"].dt.tz_localize(None).dt.normalize().to_numpy()
            first = np.r_[True, day[1:] != day[:-1]]                          # first minute row of each session
            start = np.maximum.accumulate(np.where(first, np.arange(len(df)), 0))
            g = df["gap"].to_numpy(np.float64)[start[o]]                       # the origin's own session's gap
            if len(df):
                g[start[o] == 0] = np.nan          # the data's first session: no previous close in this frame
            O["gap_d"] = g
            O["gap_z"] = np.minimum(np.abs(g) / np.sqrt(n_buckets(h) * np.exp(O["lag_m"])), GAP_Z_CLIP)
    return O


def gap_slope_cols(h: int = BASE_H, prefix: str = "G") -> list[str]:
    """Names of the bucket-specific gap regressors: G_0 ... G_{n-1} (own gap) or SG_* (SPY's gap)."""
    return [f"{prefix}_{k}" for k in range(n_buckets(h))]


def add_gap_slopes(F: pd.DataFrame, h: int = BASE_H) -> pd.DataFrame:
    """Add G_k = gap_z * 1[bucket = k] (and SG_k from spy_gap_z when present), in place; returns F.

    A row with a NaN gap gets NaN in *every* slope column, so HAR's finite-row filter drops it for every bucket.
    """
    b = F["bucket"].to_numpy()
    for src, prefix in (("gap_z", "G"), ("spy_gap_z", "SG")):
        if src not in F:
            continue
        v = F[src].to_numpy(np.float64)
        nan = np.isnan(v)
        for k, c in enumerate(gap_slope_cols(h, prefix)):
            F[c] = np.where(nan, np.nan, np.where(b == k, v, 0.0))
    return F


def build_origin_frame(data_dir: str, tickers: list[str], end_date: str = "2026-10-30",
                       cache_path: str | None = None, verbose: bool = True,
                       h: int = BASE_H, drop_zero_rv: bool = False) -> pd.DataFrame:
    """Origin rows for all ``tickers`` (not SPY itself), with SPY lags joined as columns.

    Every ticker must be on SPY's minute grid (asserted, as in the notebook).
    With ``cache_path``, the result is saved to / loaded from that Parquet file. The cache does not record ``h``
    or ``drop_zero_rv``: use one cache path per setting (``eval/run_har.py`` puts it in a per-horizon folder).
    For h != 30, the target and origins are rebuilt from ``log_return`` (``features.target.add_target``).
    """
    ret_cols = [c for c in RET_COLS if c in pq.read_schema(os.path.join(data_dir, "SPY.parquet")).names]
    want_cols = RET_FEATS if "log_return" in ret_cols else []
    if "log_return" in ret_cols and "gap" in ret_cols:
        want_cols = want_cols + GAP_FEATS + SPY_GAP_FEATS
    if cache_path and os.path.exists(cache_path):
        F = pd.read_parquet(cache_path)
        missing = set(tickers) - set(F["ticker"].unique())
        missing_cols = set(want_cols) - set(F.columns)
        if not missing and not missing_cols:
            return F[F["ticker"].isin(tickers)].reset_index(drop=True)
        if verbose:
            print(f"cache {cache_path} lacks {len(missing)} tickers and columns {sorted(missing_cols)}; rebuilding")

    t0 = time.time()
    end = pd.Timestamp(end_date)
    def read(t):
        cols = READ_COLS + ret_cols
        if h == BASE_H or "log_return" in ret_cols:
            df = pd.read_parquet(os.path.join(data_dir, f"{t}.parquet"), columns=cols)
        else:
            df = pd.read_parquet(os.path.join(data_dir, f"{t}.parquet"), columns=cols + ["log_return"])
        return df if h == BASE_H else add_target(df, h)

    spy = read("SPY")
    n_keep = int((spy["timestamp"].dt.tz_localize(None).dt.normalize() <= end).sum())
    spy = spy.iloc[:n_keep]
    spy_ts = spy["timestamp"].astype("int64").to_numpy()
    S = origin_features(spy, h, drop_zero_rv)
    spy_extra = ["gap_z"] if "gap_z" in S else []
    S = S[["row", "lag_b", "lag_d", "lag_w", "lag_m"] + spy_extra].rename(
        columns={"lag_b": "spy_b", "lag_d": "spy_d", "lag_w": "spy_w", "lag_m": "spy_m", "gap_z": "spy_gap_z"})
    spy_cols = SPY_FEATS + (SPY_GAP_FEATS if spy_extra else [])

    parts = []
    for t in tickers:
        df = read(t)
        assert len(df) >= n_keep and (df["timestamp"].iloc[:n_keep].astype("int64").to_numpy() == spy_ts).all(), \
            f"{t} is not on the SPY minute grid"
        O = origin_features(df.iloc[:n_keep], h, drop_zero_rv)
        assert (O["row"].to_numpy() == S["row"].to_numpy()).all(), f"{t}: origins differ from SPY's"
        O[spy_cols] = S[spy_cols].to_numpy()
        O.insert(0, "ticker", t)
        parts.append(O)
    F = pd.concat(parts, ignore_index=True)
    if verbose:
        print(f"HAR features (h={h}): {len(tickers)} tickers, {len(F):,} origins in {time.time() - t0:.0f}s")
    if cache_path:
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        F.to_parquet(cache_path, index=False)
    return F
