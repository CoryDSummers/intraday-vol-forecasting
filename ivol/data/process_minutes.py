"""Clean minute bars, build volatility-model features and the 30-minute RV target.

**Provenance.** A copy of ``~/PythonForMachineLearning/Project/DataProcessor.py`` (sha256 307d1006...5363d7,
Nov 10 2026), the script that built ``processed_5y/``. The PML original is shared with another project and may
change; this copy is the frozen version for the DL capstone (``locked_test_options.md`` §4, ``PREREG_oop.md`` §2).
Every feature function is unchanged. The only edits are in the paths and ``main()``, each marked ``# DL:``:
    - ``--data-dir`` / ``--out-dir`` (required) / ``--adjust-splits`` / ``--splits``, instead of fixed paths;
    - ``--scaler PATH``: **apply** stored training-fold stats (e.g. ``processed_5y/scaler_stats.json``, fit
      <= 2024-12-31) and never fit or overwrite them. Without it the script fits a new scaler, as before;
    - ``--oop-start DATE``: relabel ``split`` as ``warmup`` (before DATE) / ``oop`` (from DATE). The original
      labels would call every 2018-2021 session "train";
    - ``build_info.json`` in the output folder records the inputs (and the scaler's sha256);
    - the output folder may not be the one that holds the stored scaler (``main`` deletes old *.parquet there).
``tests/test_process_minutes.py`` checks that ``--scaler processed/processed_5y/scaler_stats.json`` on the Massive bars
reproduces ``processed_5y/`` exactly.

Out-of-period build (PREREG_oop.md; Databento bars are raw, so splits are adjusted here):
    python -u ivol/data/process_minutes.py --data-dir external_data/databento_oop --out-dir processed/processed_oop \\
        --adjust-splits --scaler processed/processed_5y/scaler_stats.json --oop-start 2019-01-02

Pipeline:
    1. market calendar from SPY: regular-hours sessions, minus NYSE half-days and
       feed outages (SPY below MIN_CALENDAR_BARS)
    2. for every <data-dir>/<TICKER>.parquet:
        a. split-adjust if ADJUST_SPLITS (dataset/splits.csv, from pullsplits.py),
           keep regular trading hours, drop bad bars (price <= 0, high < low)
        b. fill missing minutes on the full 390-bar grid (return 0, `filled` mask = 1);
           tickers below MIN_COVERAGE are skipped
        c. stationary features: intraday log return (overnight gap split into its own
           feature + `new_day` flag), log range, volume relative to the trailing median
           for the same minute of day, time of day
        d. divide return, range and gap by the ticker's trailing 20-day volatility
        e. target y = log(sum of r^2 over the next 30 minutes + eps), in raw units
        f. tag each session train / val / test, with an embargo session after each boundary
        g. stage the unscaled frame in <output-dir>/_unscaled and keep only its
           training-fold sums, so memory holds one ticker at a time
    3. fit a global z-score on the training fold (all tickers) and save it to
       scaler_stats.json
    4. z-score, clip at +-CLIP_SIGMA, store features as float16 and save each
       ticker to <output-dir>/<TICKER>.parquet

Every per-ticker statistic uses earlier sessions only; every global statistic uses
the training fold only.

Usage (original behaviour, fits a new scaler):
    python -u ivol/data/process_minutes.py --out-dir trial_output --tickers SPY AAPL NVDA
"""

import argparse
import hashlib
import json
import os
import shutil
import sys
from datetime import date, timedelta
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd


def _pml_dir() -> Path:  # DL: the shared PML folder holds the Massive raw bars and splits.csv
    for p in (os.environ.get("PML_DIR"), Path.home() / "PythonForMachineLearning" / "Project",
              Path(r"Z:\PythonForMachineLearning\Project")):
        if p and Path(p).is_dir():
            return Path(p)
    return Path.home() / "PythonForMachineLearning" / "Project"


SCRIPT_DIR = _pml_dir()                                    # DL: was this file's own folder
DATA_DIR = SCRIPT_DIR / "dataset" / "data_5y"              # DL: default; --data-dir overrides
SCALER_NAME = "scaler_stats.json"                          # DL: was SCALER_PATH = OUTPUT_DIR / ...
# Massive bars come split-adjusted (pulldata sends adjusted=true). Databento's are not: pass --adjust-splits.
ADJUST_SPLITS = False
SPLITS_PATH = SCRIPT_DIR / "dataset" / "splits.csv"        # DL: default; --splits overrides

MARKET_TZ = "America/New_York"
SESSION_OPEN_MINUTE = 9 * 60 + 30   # 9:30 as minutes after midnight
SESSION_MINUTES = 390               # 9:30-16:00
DROP_COLUMNS = ["vwap"]
CALENDAR_TICKER = "SPY"             # defines trading sessions
MIN_CALENDAR_BARS = 351             # fewer SPY bars (90% of 390) = feed outage, session dropped
MIN_COVERAGE = 0.90                 # share of real (not filled) bars a ticker needs
PRICE_COLUMNS = ["open", "high", "low", "close"]

TRAIN_END = date(2024, 12, 31)      # last session in the training fold
VAL_END = date(2025, 12, 31)        # last session in the validation fold
EMBARGO_SESSIONS = 1                # sessions after each boundary used by neither fold

VOL_WINDOW_DAYS = 20
CLIP_SIGMA = 10.0
TARGET_MINUTES = 30
RV_EPS = 1e-8                       # keeps log() finite for zero-variance windows

SCALED_FEATURES = ["ret_vol", "range_vol", "rel_log_volume", "gap_vol"]
SPARSE_FEATURES = ["gap_vol"]       # only non-zero on the first bar of a session
TOD_FEATURES = ["tod_linear", "tod_sin1", "tod_cos1", "tod_sin2", "tod_cos2"]
FLAG_FEATURES = ["new_day", "filled"]


@cache
def load_splits() -> dict[str, list[tuple[date, float]]]:
    """ticker -> [(ex_date, ratio)], ratio = new shares per old share."""
    if not SPLITS_PATH.is_file():
        raise FileNotFoundError(f"{SPLITS_PATH} not found; run dataset/scripts/pullsplits.py first")
    splits = pd.read_csv(SPLITS_PATH, parse_dates=["ex_date"])
    return {
        ticker: list(zip(rows["ex_date"].dt.date, rows["ratio"].astype(float)))
        for ticker, rows in splits.groupby("ticker")
    }


def adjust_splits(bars: pd.DataFrame, splits: list[tuple[date, float]]) -> pd.DataFrame:
    """Express every bar before an ex-date in post-split shares (price / ratio, volume * ratio)."""
    if not splits:
        return bars
    bars = bars.copy()
    timestamps = pd.to_datetime(bars["timestamp"], utc=True)
    for ex_date, ratio in splits:
        before = timestamps < pd.Timestamp(ex_date).tz_localize(MARKET_TZ)
        bars.loc[before, PRICE_COLUMNS] /= ratio
        bars.loc[before, "volume"] *= ratio
    return bars


def load_bars(ticker: str) -> pd.DataFrame:
    bars = pd.read_parquet(DATA_DIR / f"{ticker}.parquet")
    if not ADJUST_SPLITS:
        return bars
    return adjust_splits(bars, load_splits().get(ticker, []))


def minutes_since_open(timestamps: pd.Series) -> pd.Series:
    """0 = 9:30 bar ... 389 = 15:59 bar; negative or >= 390 is outside the session."""
    local = pd.to_datetime(timestamps, utc=True).dt.tz_convert(MARKET_TZ)
    return local.dt.hour * 60 + local.dt.minute - SESSION_OPEN_MINUTE


def filter_regular_hours(bars: pd.DataFrame) -> pd.DataFrame:
    """Keep weekday bars inside the session, with timestamps converted to ET."""
    bars = bars.copy()
    bars["timestamp"] = pd.to_datetime(bars["timestamp"], utc=True).dt.tz_convert(MARKET_TZ)

    minutes = minutes_since_open(bars["timestamp"])
    in_session = (minutes >= 0) & (minutes < SESSION_MINUTES)
    is_weekday = bars["timestamp"].dt.dayofweek < 5
    return bars[in_session & is_weekday]


def nyse_early_closes(years: set[int]) -> set[date]:
    """NYSE 13:00 closes: day after Thanksgiving, July 3 and Dec 24 when they are trading days.

    The bars can't show these: after-hours trading fills 13:00-16:00 on early-close days.
    """
    days = set()
    for year in years:
        nov1 = date(year, 11, 1)
        thanksgiving = nov1 + timedelta(days=(3 - nov1.weekday()) % 7 + 21)   # 4th Thursday
        days.add(thanksgiving + timedelta(days=1))
        if date(year, 7, 4).weekday() in (1, 2, 3, 4):    # July 4 on Tue-Fri
            days.add(date(year, 7, 3))
        if date(year, 12, 24).weekday() <= 3:             # Dec 24 on Mon-Thu
            days.add(date(year, 12, 24))
    return days


def market_calendar() -> tuple[list[date], list[date], list[date]]:
    """Full trading sessions, half-days and outage days, taken from CALENDAR_TICKER.

    An outage day is one where the calendar ticker has fewer than MIN_CALENDAR_BARS
    regular-hours bars: the data feed was down, not the market.
    """
    bars = filter_regular_hours(load_bars(CALENDAR_TICKER))
    bars_per_day = bars.groupby(bars["timestamp"].dt.date).size()
    days = set(bars_per_day.index)
    half_days = days & nyse_early_closes({d.year for d in days})
    outages = set(bars_per_day.index[bars_per_day < MIN_CALENDAR_BARS]) - half_days
    return sorted(days - half_days - outages), sorted(half_days), sorted(outages)


def drop_bad_bars(bars: pd.DataFrame) -> pd.DataFrame:
    prices = bars[PRICE_COLUMNS]
    bad = (prices <= 0).any(axis=1) | (bars["high"] < bars["low"]) | (bars["volume"] < 0)
    return bars[~bad].drop_duplicates("timestamp", keep="last")


def fill_missing_minutes(bars: pd.DataFrame, sessions: list[date]) -> pd.DataFrame:
    """Reindex to sessions x 390 minutes; missing bars repeat the last close with volume 0.

    Sessions not in the calendar (half-days, outages) are dropped by the reindex.
    """
    days = pd.DatetimeIndex(sessions).tz_localize(MARKET_TZ)
    grid = days.repeat(SESSION_MINUTES) + pd.to_timedelta(
        np.tile(np.arange(SESSION_MINUTES) + SESSION_OPEN_MINUTE, len(days)), unit="min"
    )

    bars = bars.set_index("timestamp").reindex(grid).rename_axis("timestamp")
    bars["filled"] = bars["close"].isna().astype(np.int8)
    bars["close"] = bars["close"].ffill()
    for col in ("open", "high", "low"):
        bars[col] = bars[col].fillna(bars["close"])
    bars["volume"] = bars["volume"].fillna(0.0)
    if "transactions" in bars:      # only in the Massive.com files
        bars["transactions"] = bars["transactions"].fillna(0).astype(np.int64)
    # Rows before the ticker's first bar have nothing to carry forward
    return bars.dropna(subset=["close"]).drop(columns="ticker").reset_index()


def add_price_features(bars: pd.DataFrame) -> pd.DataFrame:
    """Intraday log return with the overnight gap split off, log range, log volume."""
    bars = bars.copy()
    new_day = minutes_since_open(bars["timestamp"]) == 0
    prev_close = bars["close"].shift(1)

    bars["new_day"] = new_day.astype(np.int8)
    bars["gap"] = np.where(new_day, np.log(bars["open"] / prev_close), 0.0)   # log(O_open / C_prev)
    bars["log_return"] = np.where(
        new_day, np.log(bars["close"] / bars["open"]), np.log(bars["close"] / prev_close)
    )  # first bar: log(C/O), otherwise log(C_t / C_{t-1})
    bars["log_range"] = np.log(bars["high"] / bars["low"])
    bars["log_volume"] = np.log1p(bars["volume"])
    return bars


def add_trailing_vol_features(bars: pd.DataFrame) -> pd.DataFrame:
    """Scale by the previous VOL_WINDOW_DAYS sessions only, so there is no lookahead.

    vol_20d is the per-minute return volatility of those sessions (filled bars excluded).
    Volume is compared with the trailing median for the same minute of day, which
    removes both the ticker's liquidity level and the intraday U-shape.
    """
    bars = bars.copy()
    session = bars["timestamp"].dt.date
    minute = minutes_since_open(bars["timestamp"])
    real = bars["filled"] == 0

    daily_variance = (bars["log_return"] ** 2).where(real).groupby(session).mean()
    trailing_variance = daily_variance.rolling(VOL_WINDOW_DAYS, min_periods=VOL_WINDOW_DAYS).mean().shift(1)
    bars["vol_20d"] = session.map(np.sqrt(trailing_variance))

    bars["ret_vol"] = bars["log_return"] / bars["vol_20d"]
    bars["range_vol"] = bars["log_range"] / bars["vol_20d"]
    bars["gap_vol"] = bars["gap"] / (bars["vol_20d"] * np.sqrt(SESSION_MINUTES))  # daily vol

    key = pd.MultiIndex.from_arrays([session, minute])
    volume = bars["volume"].where(real).set_axis(key).unstack()      # session x minute
    trailing_median = volume.rolling(VOL_WINDOW_DAYS, min_periods=VOL_WINDOW_DAYS // 2).median().shift(1)
    median_log_volume = np.log1p(trailing_median.stack().reindex(key).to_numpy())
    # A minute that was mostly missing has no usable median: call its volume typical (0)
    # so the row isn't dropped and the 390-bar grid stays intact
    bars["rel_log_volume"] = (bars["log_volume"] - median_log_volume).fillna(0.0)
    return bars


def add_time_of_day_features(bars: pd.DataFrame) -> pd.DataFrame:
    """Linear 0->1 position in the session plus 2 sin/cos harmonics (captures the U-shape)."""
    bars = bars.copy()
    minutes = minutes_since_open(bars["timestamp"])
    bars["tod_linear"] = minutes / (SESSION_MINUTES - 1)
    for k in (1, 2):
        angle = 2 * np.pi * k * minutes / SESSION_MINUTES
        bars[f"tod_sin{k}"] = np.sin(angle)
        bars[f"tod_cos{k}"] = np.cos(angle)
    return bars


def add_target(bars: pd.DataFrame) -> pd.DataFrame:
    """y_t = log(sum of r^2 over bars t+1 ... t+30 + eps), in raw (not vol-scaled) units.

    The window runs on across the session boundary, so the 15:59 origin forecasts the
    next session's first 30 minutes; the overnight gap is not part of log_return.
    """
    bars = bars.copy()
    squared = bars["log_return"] ** 2
    forward_sum = squared[::-1].rolling(TARGET_MINUTES, min_periods=TARGET_MINUTES).sum()[::-1].shift(-1)
    bars["y"] = np.log(forward_sum + RV_EPS).astype(np.float32)

    minutes = minutes_since_open(bars["timestamp"])
    bars["forecast_origin"] = ((minutes + 1) % TARGET_MINUTES == 0).astype(np.int8)  # 13 per session
    return bars


def add_split(bars: pd.DataFrame, sessions: list[date]) -> pd.DataFrame:
    """Chronological folds; the first EMBARGO_SESSIONS after each boundary belong to none.

    The embargo also purges: the last training origin's target window lies inside it.
    """
    bars = bars.copy()
    labels = pd.Series("test", index=sessions)
    labels[labels.index <= VAL_END] = "val"
    labels[labels.index <= TRAIN_END] = "train"
    for boundary in (TRAIN_END, VAL_END):
        after = [s for s in sessions if s > boundary][:EMBARGO_SESSIONS]
        labels.loc[after] = "embargo"
    bars["split"] = bars["timestamp"].dt.date.map(labels).astype("category")
    return bars


def process_ticker(ticker: str, sessions: list[date], raw: pd.DataFrame | None = None) -> pd.DataFrame:
    """All per-ticker steps; pass `raw` to use those bars instead of the parquet file."""
    bars = load_bars(ticker) if raw is None else raw
    bars = filter_regular_hours(bars)
    bars = bars.drop(columns=DROP_COLUMNS, errors="ignore")
    bars = drop_bad_bars(bars)
    bars = fill_missing_minutes(bars, sessions)
    bars = add_price_features(bars)
    bars = add_trailing_vol_features(bars)
    bars = add_time_of_day_features(bars)
    bars = add_target(bars)
    bars = add_split(bars, sessions)
    bars.insert(0, "ticker", ticker)
    # Drop the warm-up sessions with no trailing window (and any zero-vol division)
    return bars[np.isfinite(bars[SCALED_FEATURES]).all(axis=1)].reset_index(drop=True)


def scaler_sums(bars: pd.DataFrame) -> dict:
    """One ticker's share of the scaler: count, sum and sum of squares per feature,
    over the real bars of the training fold (sparse features: new-day bars only)."""
    train = bars.loc[(bars["split"] == "train") & (bars["filled"] == 0)]
    sums = {"rows": len(train)}
    for name in SCALED_FEATURES:
        values = train.loc[train["new_day"] == 1, name] if name in SPARSE_FEATURES else train[name]
        values = values.to_numpy(np.float64)
        sums[name] = np.array([len(values), values.sum(), (values ** 2).sum()])
    return sums


def fit_scaler(sums: list[dict]) -> dict:
    """Global mean/std (ddof=1) of each scaled feature from every ticker's scaler_sums."""
    features = {}
    for name in SCALED_FEATURES:
        n, total, total_sq = np.sum([s[name] for s in sums], axis=0)
        mean = total / n
        features[name] = {"mean": float(mean), "std": float(np.sqrt((total_sq - n * mean ** 2) / (n - 1)))}
    return {
        "train_end": TRAIN_END.isoformat(),
        "vol_window_days": VOL_WINDOW_DAYS,
        "clip_sigma": CLIP_SIGMA,
        "train_rows": int(sum(s["rows"] for s in sums)),
        "sparse_features": SPARSE_FEATURES,
        "features": features,
    }


def apply_scaler(bars: pd.DataFrame, stats: dict) -> pd.DataFrame:
    """Z-score with training-fold stats, clip at +-clip_sigma, store as float16.

    Sparse features are only scaled on new-day bars and stay exactly 0 elsewhere.
    """
    bars = bars.copy()
    clip = stats["clip_sigma"]
    for name, s in stats["features"].items():
        z = ((bars[name] - s["mean"]) / s["std"]).clip(-clip, clip)
        if name in stats["sparse_features"]:
            z = z.where(bars["new_day"] == 1, 0.0)
        bars[name] = z.astype(np.float16)
    bars[TOD_FEATURES] = bars[TOD_FEATURES].astype(np.float16)
    bars[FLAG_FEATURES] = bars[FLAG_FEATURES].astype(np.int8)
    return bars


def check_finite(bars: pd.DataFrame, ticker: str) -> None:
    """Model inputs must be finite everywhere; y may only be missing at the very end."""
    features = bars[SCALED_FEATURES + TOD_FEATURES + FLAG_FEATURES].astype(np.float32)
    if not np.isfinite(features.to_numpy()).all():
        raise ValueError(f"{ticker}: non-finite feature values")
    if bars["y"].iloc[:-TARGET_MINUTES].isna().any():
        raise ValueError(f"{ticker}: missing target before the last {TARGET_MINUTES} bars")


def relabel_oop(bars: pd.DataFrame, oop_start: date) -> pd.DataFrame:  # DL: out-of-period labels
    """split = 'warmup' before oop_start (never scored), 'oop' from oop_start on."""
    bars = bars.copy()
    oop = bars["timestamp"].dt.date >= oop_start
    bars["split"] = pd.Categorical(np.where(oop, "oop", "warmup"), categories=["warmup", "oop"])
    return bars


def sha256(path: Path) -> str:  # DL
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Build volatility-model features and targets.")
    parser.add_argument("--tickers", nargs="*", help="only these tickers (default: every file in --data-dir)")
    # DL: paths are arguments; --out-dir is required so nothing is rebuilt in place by accident
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help=f"raw bars (default: {DATA_DIR})")
    parser.add_argument("--out-dir", type=Path, required=True, help="output directory")
    parser.add_argument("--adjust-splits", action="store_true", help="raw (unadjusted) bars, e.g. Databento")
    parser.add_argument("--splits", type=Path, default=SPLITS_PATH, help=f"split table (default: {SPLITS_PATH})")
    parser.add_argument("--scaler", type=Path, default=None,
                        help="apply these stored stats; never fit or overwrite them (default: fit a new scaler)")
    parser.add_argument("--oop-start", type=date.fromisoformat, default=None,
                        help="relabel split as warmup / oop around this date")
    return parser.parse_args(argv)


def main(argv=None):
    global DATA_DIR, ADJUST_SPLITS, SPLITS_PATH  # DL: the feature functions read these module settings
    args = parse_args(argv)
    DATA_DIR, ADJUST_SPLITS, SPLITS_PATH = args.data_dir, args.adjust_splits, args.splits
    load_splits.cache_clear()
    out_dir = args.out_dir
    scaler_path = out_dir / SCALER_NAME
    staging = out_dir / "_unscaled"
    stats = None
    if args.scaler is not None:  # DL: apply-only
        if args.scaler.resolve().parent == out_dir.resolve():
            sys.exit(f"--out-dir {out_dir} holds the stored scaler; pick another folder (main deletes *.parquet there)")
        stats = json.loads(args.scaler.read_text())
    out_dir.mkdir(parents=True, exist_ok=True)

    sessions, half_days, outages = market_calendar()
    print(f"{len(sessions)} sessions from {sessions[0]} to {sessions[-1]}")
    print(f"Dropping {len(half_days)} half-days: {', '.join(map(str, half_days))}")
    print(f"Dropping {len(outages)} outage days: {', '.join(map(str, outages))}")

    paths = sorted(DATA_DIR.glob("*.parquet"))
    if args.tickers:
        missing = set(args.tickers) - {p.stem for p in paths}
        if missing:
            raise SystemExit(f"No data file for: {', '.join(sorted(missing))}")
        paths = [p for p in paths if p.stem in args.tickers]

    # Pass 1: process one ticker at a time, keep only its training-fold sums
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    tickers, sums = [], []
    for i, path in enumerate(paths, 1):
        bars = process_ticker(path.stem, sessions)
        coverage = 1 - bars["filled"].mean()
        if coverage < MIN_COVERAGE:
            print(f"[{i}/{len(paths)}] Skipping {path.stem}: coverage {coverage:.1%} < {MIN_COVERAGE:.0%}")
            continue
        if args.oop_start is not None:  # DL
            bars = relabel_oop(bars, args.oop_start)
        if stats is None:  # DL: sums are only needed to fit a scaler
            sums.append(scaler_sums(bars))
        floats = bars.select_dtypes("float64").columns
        bars.astype({c: np.float32 for c in floats}).to_parquet(staging / f"{path.stem}.parquet")
        tickers.append(path.stem)
        print(f"[{i}/{len(paths)}] Processed {path.stem} (coverage {coverage:.1%}, {len(bars):,} rows)")

    for old in out_dir.glob("*.parquet"):
        old.unlink()
    if stats is None:
        stats = fit_scaler(sums)
        scaler_path.write_text(json.dumps(stats, indent=2))
        print(f"Scaler fitted on {stats['train_rows']:,} training rows -> {scaler_path}")
    else:  # DL: keep an exact copy next to the output, so the folder says how it was scaled
        shutil.copyfile(args.scaler, scaler_path)
        print(f"Applying stored scaler {args.scaler} (fit <= {stats['train_end']}, not refit)")
    (out_dir / "build_info.json").write_text(json.dumps({  # DL
        "script": "ivol/data/process_minutes.py", "data_dir": str(args.data_dir), "adjust_splits": args.adjust_splits,
        "splits": str(args.splits) if args.adjust_splits else None,
        "splits_sha256": sha256(args.splits) if args.adjust_splits else None,
        "scaler": str(args.scaler) if args.scaler else "fitted here", "scaler_sha256": sha256(scaler_path),
        "oop_start": str(args.oop_start) if args.oop_start else None,
        "sessions": [str(sessions[0]), str(sessions[-1]), len(sessions)],
        "half_days_dropped": [str(d) for d in half_days], "outages_dropped": [str(d) for d in outages],
        "tickers": tickers, "skipped_low_coverage": sorted({p.stem for p in paths} - set(tickers)),
    }, indent=2))

    # Pass 2: scale the staged frames
    for ticker in tickers:
        bars = apply_scaler(pd.read_parquet(staging / f"{ticker}.parquet"), stats)
        check_finite(bars, ticker)
        # DL: pandas >= 3 defaults to microsecond timestamps; processed_5y (pandas 2.2.3) has nanoseconds
        bars["timestamp"] = bars["timestamp"].astype(f"datetime64[ns, {MARKET_TZ}]")
        bars.to_parquet(out_dir / f"{ticker}.parquet")
        print(f"  {ticker}: {len(bars):,} rows "
              f"({bars['timestamp'].min():%Y-%m-%d} to {bars['timestamp'].max():%Y-%m-%d})")
    shutil.rmtree(staging, ignore_errors=True)


if __name__ == "__main__":
    main()
