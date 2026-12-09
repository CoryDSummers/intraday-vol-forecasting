"""Download the core 1-minute (or 1-second) bars for the 150-ticker universe from Massive, over a date range.

This is the DL repo's own copy of the pull that made ``processed_5y/`` (PML's ``dataset/scripts/pull_5y.py`` +
``pulldata.py``, and ``pull_seconds.py`` for ``--seconds``). Same requests, same columns, so
``ivol/data/process_minutes.py`` reads the files unchanged.

- Universe: ``ivol/data/ticker_universe_150.csv`` (copied from PML's ``dataset/ticker_universe_150.csv``, Nov 19, 2026:
  129 stocks + 21 ETFs incl. SPY; ``massive_symbol`` is the API symbol). ``--tickers`` limits it.
- Bars: split-adjusted (``adjusted=true``), extended hours 04:00-20:00 ET, stamped with their START time (UTC).
  Only minutes that traded have a bar. META's bars before Jun 9, 2022 come from the symbol FB.
- Range: ``--start`` .. ``--end``, both inclusive. The Starter plan reaches back 5 years from today (plus one day);
  an earlier start just returns nothing for those days, so the script warns.

Output (minute, default): ``<out-dir>/<TICKER>.parquet`` with columns
    ticker, volume, vwap, open, close, high, low, timestamp (tz-aware UTC, ns), transactions
Output (``--seconds``): ``<out-dir>/<TICKER>/<YYYY-MM>.parquet``, same columns, one file per month (a busy ticker
has ~20-25k second bars a day). ``data/build_seconds_features.py --sec-dir <out-dir>`` reads these.

Resumable: a ticker (or month) that already has a file is skipped, unless ``--overwrite``. With ``--seconds`` the
last month of the range is always fetched again, so it fills up while the month is still running. Files are written
under a temporary name and renamed, so a crash never leaves half a file.

Cost and time (Starter plan, unlimited calls): minutes ~1M bars per ticker for 5 years = ~21 pages, 1-3 h for all
150 with --workers 4. Seconds: many hours, ~40-60 GB.

API key: ``ivol/data/massive_client.py`` (``--key-file``, default ``configs/massive_key.txt``; ``MASSIVE_API_KEY``; PML's
api_key.txt). Never printed; masked in error messages.
Terms: Massive allows personal and academic use, **no redistribution**. Nothing here is committed.

Run from the project root:
    python ivol/data/fetch_stocks_massive.py --probe --start 2025-01-02 --end 2025-01-08   # one week of SPY; saves nothing
    python -u ivol/data/fetch_stocks_massive.py --start 2021-11-20 --end 2026-10-30         # -> external_data/stocks_1m/
    python -u ivol/data/fetch_stocks_massive.py --seconds --start 2025-01-01 --end 2025-03-31 --tickers SPY AAPL
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

import massive_client as mc

PROJECT = Path(__file__).resolve().parents[2]
UNIVERSE = Path(__file__).resolve().parent / "ticker_universe_150.csv"
OUT_MIN = PROJECT / "external_data" / "stocks_1m"
OUT_SEC = PROJECT / "external_data" / "seconds_1s"
HISTORY_YEARS = 5
COLUMNS = ["ticker", "volume", "vwap", "open", "close", "high", "low", "timestamp", "transactions"]   # = data_5y


def history_start(today: date) -> date:
    """First day inside the Starter plan's 5-year window."""
    try:
        start = today.replace(year=today.year - HISTORY_YEARS)
    except ValueError:                                            # Feb 29
        start = today.replace(year=today.year - HISTORY_YEARS, day=28)
    return start + timedelta(days=1)


def months(start: date, end: date):
    """(first, last) day of each calendar month overlapping start..end, clipped to it."""
    first = start.replace(day=1)
    while first <= end:
        nxt = (first + timedelta(days=32)).replace(day=1)
        yield max(first, start), min(nxt - timedelta(days=1), end)
        first = nxt


def load_universe(path: Path, only: list[str] | None) -> list[tuple[str, str]]:
    uni = pd.read_csv(path, dtype=str)
    sym = uni["massive_symbol"].fillna(uni["ticker"]) if "massive_symbol" in uni else uni["ticker"]
    pairs = [(t.strip().upper(), s.strip().upper()) for t, s in zip(uni["ticker"], sym)]
    if only:
        want = {t.upper() for t in only}
        unknown = want - {t for t, _ in pairs}
        if unknown:
            sys.exit(f"not in {path.name}: {sorted(unknown)}")
        pairs = [p for p in pairs if p[0] in want]
    return pairs


def tidy(results: list[dict], ticker: str) -> pd.DataFrame:
    df = mc.to_dataframe(results, ticker)
    df["timestamp"] = df["timestamp"].dt.as_unit("ns")            # data_5y uses ns (pandas >= 3 would give ms)
    for c in COLUMNS:
        if c not in df:
            df[c] = pd.NA
    df = df[COLUMNS].drop_duplicates("timestamp", keep="last").reset_index(drop=True)
    df["transactions"] = df["transactions"].fillna(0).astype("int64")
    return df


def fetch(session, ticker, symbol, start, end, timespan, key) -> pd.DataFrame | None:
    results = []
    for api_symbol, a, b in mc.symbol_pieces(ticker, symbol, start, end):
        results += mc.fetch_aggs(session, api_symbol, a, b, 1, timespan, True, key)
    return tidy(results, ticker) if results else None


def write_atomic(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


_local = threading.local()


def _session() -> requests.Session:
    if not hasattr(_local, "s"):
        _local.s = requests.Session()
    return _local.s


def pull_minutes(ticker, symbol, start, end, out_dir: Path, key, overwrite) -> str:
    path = out_dir / f"{ticker}.parquet"
    if path.exists() and not overwrite:
        return "skipped (file exists)"
    df = fetch(_session(), ticker, symbol, start, end, "minute", key)
    if df is None:
        return "NO DATA"
    write_atomic(df, path)
    return f"{len(df):,} bars {df['timestamp'].iloc[0]:%Y-%m-%d} .. {df['timestamp'].iloc[-1]:%Y-%m-%d}"


def pull_seconds(ticker, symbol, start, end, out_dir: Path, key, overwrite) -> str:
    tdir = out_dir / ticker
    tdir.mkdir(parents=True, exist_ok=True)
    spans = list(months(start, end))
    got, skipped, empty = 0, 0, 0
    for i, (a, b) in enumerate(spans):
        path = tdir / f"{a:%Y-%m}.parquet"
        if path.exists() and not overwrite and i < len(spans) - 1:
            skipped += 1
            continue
        df = fetch(_session(), ticker, symbol, a, b, "second", key)
        if df is None:
            empty += 1
            continue
        write_atomic(df, path)
        got += 1
    return f"{got} months fetched, {skipped} already present, {empty} empty"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--start", type=date.fromisoformat, required=True, help="first day (YYYY-MM-DD)")
    ap.add_argument("--end", type=date.fromisoformat, required=True, help="last day, inclusive")
    ap.add_argument("--universe", type=Path, default=UNIVERSE)
    ap.add_argument("--tickers", nargs="*", help="only these tickers (must be in the universe)")
    ap.add_argument("--seconds", action="store_true", help="1-second bars, one file per ticker-month")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help=f"default {OUT_MIN.relative_to(PROJECT)} (minutes) / {OUT_SEC.relative_to(PROJECT)} (seconds)")
    ap.add_argument("--key-file", type=Path, default=mc.DEFAULT_KEY_FILE)
    ap.add_argument("--workers", type=int, default=4, help="tickers downloaded in parallel")
    ap.add_argument("--overwrite", action="store_true", help="fetch again even if the file exists")
    ap.add_argument("--probe", action="store_true", help="one week of SPY from --start; prints, saves nothing")
    a = ap.parse_args(argv)
    if a.end < a.start:
        ap.error("--end is before --start")

    key = mc.load_api_key(a.key_file)
    plan_start = history_start(date.today())
    if a.start < plan_start:
        print(f"WARNING: --start {a.start} is before {plan_start}, the first day the Starter plan's 5-year window "
              f"reaches; those days will come back empty unless your plan has more history.", flush=True)

    if a.probe:
        with requests.Session() as s:
            try:
                df = fetch(s, "SPY", "SPY", a.start, min(a.end, a.start + timedelta(days=7)),
                           "second" if a.seconds else "minute", key)
            except requests.RequestException as e:
                sys.exit(f"Request failed: {str(e).replace(key, '***')}")
        if df is None:
            sys.exit("No SPY bars returned: check the dates and the plan's history window.")
        et = df["timestamp"].dt.tz_convert("America/New_York")
        print(f"OK: {len(df):,} SPY bars, {et.min()} .. {et.max()} ET; columns {list(df.columns)}")
        return

    pairs = load_universe(a.universe, a.tickers)
    out = a.out_dir or (OUT_SEC if a.seconds else OUT_MIN)
    out.mkdir(parents=True, exist_ok=True)
    job = pull_seconds if a.seconds else pull_minutes
    print(f"{len(pairs)} tickers, {a.start} .. {a.end}, {'seconds' if a.seconds else 'minutes'} -> {out} "
          f"({a.workers} workers)", flush=True)

    failed, t0 = [], time.time()
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(job, t, s, a.start, a.end, out, key, a.overwrite): t for t, s in pairs}
        for i, f in enumerate(as_completed(futs), 1):
            t = futs[f]
            try:
                msg = f.result()
            except Exception as e:                                # one bad ticker never stops the run
                msg = f"ERROR {str(e).replace(key, '***')[:200]}"
            if msg.startswith(("ERROR", "NO DATA")):
                failed.append(t)
            print(f"[{i}/{len(pairs)}] {t}: {msg} ({time.time() - t0:.0f} s)", flush=True)

    files = list(out.glob("*/*.parquet" if a.seconds else "*.parquet"))
    size = sum(p.stat().st_size for p in files) / 2**30
    print(f"\n{len(files)} files in {out} ({size:.2f} GB)")
    if failed:
        print(f"Failed or empty ({len(failed)}): {', '.join(sorted(failed))}  (run again to retry)")
        sys.exit(1)


if __name__ == "__main__":
    main()
