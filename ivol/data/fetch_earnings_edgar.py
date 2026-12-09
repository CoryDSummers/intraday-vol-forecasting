"""Download earnings-release events (8-K Item 2.02) for the stock universe from SEC EDGAR (free, public).

For each stock in processed_5y/ (ETFs skipped), it:
  1. maps ticker -> CIK with https://www.sec.gov/files/company_tickers.json;
  2. reads https://data.sec.gov/submissions/CIK##########.json and its older pages (``filings.files``);
  3. keeps 8-K filings (not amendments) whose ``items`` include 2.02, accepted on or after --start.

Output: external_data/earnings_edgar.parquet with columns
    ticker, cik, accession, form, items, filing_date, acceptance_et
and a per-ticker coverage table, external_data/earnings_coverage.csv.

- **Timezone:** EDGAR's ``acceptanceDateTime`` is UTC (the "Z" suffix is real). It's converted to US Eastern,
  with daylight saving handled by the tz database, then stored tz-naive. The first run on Nov 3, 2026 confirmed
  UTC: 98% of acceptance hours fell at 10-14h and 20-23h UTC, i.e. before the open and after the close in ET.
  The script re-checks this every run from the ET hour histogram, since releases cluster before 09:30 and after
  16:00 ET. If the clusters don't show up, it stops instead of guessing.
- **SEC fair-access policy:** every request must declare who is asking. Set your own name and contact once:
      PowerShell:  $env:SEC_USER_AGENT = "Your Name your@email.com"
  The script stays under 8 requests/s (SEC's limit is 10/s).

Run from the project root (on the desktop):
    python ivol/data/fetch_earnings_edgar.py
    python ivol/data/fetch_earnings_edgar.py --tickers AAPL MSFT      # a quick check on a few names
``--end`` drops later events and ``--processed`` picks the ticker list (``data/download_all.py`` passes both).
Out-of-period test (PREREG_oop.md §2): a separate file, so the main one is never overwritten:
    python ivol/data/fetch_earnings_edgar.py --start 2018-07-01 --out external_data/earnings_edgar_oop.parquet
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
DATA = PROJECT / "processed" / "processed_5y"
OUT = PROJECT / "external_data"
ETFS = {"QQQ", "IWM", "DIA", "XLF", "XLE", "XLK", "XLV", "SMH", "XLU", "SPY", "EFA", "GLD", "HYG", "TLT", "VIXY",
        "XLB", "XLC", "XLI", "XLP", "XLRE", "XLY"}
MIN_INTERVAL = 0.125                     # seconds between requests (8/s)
_last = [0.0]


def get_json(url: str, ua: str, tries: int = 5):
    for k in range(tries):
        wait = MIN_INTERVAL - (time.time() - _last[0])
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.time()
        req = urllib.request.Request(url, headers={"User-Agent": ua, "Accept-Encoding": "gzip"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                raw = r.read()
                if r.headers.get("Content-Encoding") == "gzip":
                    raw = gzip.decompress(raw)
                return json.loads(raw)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if e.code in (403, 429, 500, 502, 503) and k < tries - 1:
                time.sleep(2 ** k * 2)       # 403/429 = rate limit or a missing User-Agent
                continue
            raise
        except (urllib.error.URLError, TimeoutError):
            if k < tries - 1:
                time.sleep(2 ** k * 2)
                continue
            raise


def filings_frame(block: dict) -> pd.DataFrame:
    cols = ["accessionNumber", "filingDate", "acceptanceDateTime", "form", "items"]
    return pd.DataFrame({c: block.get(c, []) for c in cols})


def ticker_events(cik: int, ua: str, start: pd.Timestamp) -> pd.DataFrame:
    sub = get_json(f"https://data.sec.gov/submissions/CIK{cik:010d}.json", ua)
    if sub is None:
        return pd.DataFrame()
    parts = [filings_frame(sub["filings"]["recent"])]
    for f in sub["filings"].get("files", []):         # older pages; skip those that end before --start
        if pd.Timestamp(f["filingTo"]) >= start:
            page = get_json(f"https://data.sec.gov/submissions/{f['name']}", ua)
            if page:
                parts.append(filings_frame(page))
    df = pd.concat(parts, ignore_index=True).drop_duplicates("accessionNumber")
    has_202 = df["items"].fillna("").str.split(",").apply(lambda xs: "2.02" in [x.strip() for x in xs])
    df = df[(df["form"] == "8-K") & has_202].copy()
    # acceptanceDateTime is UTC ("...Z"): convert to US Eastern (DST-aware), then drop the tz (checked in main()).
    df["acceptance_et"] = (pd.to_datetime(df["acceptanceDateTime"], utc=True, format="ISO8601")
                           .dt.tz_convert("America/New_York").dt.tz_localize(None))
    df = df[df["acceptance_et"] >= start]
    return df.rename(columns={"accessionNumber": "accession", "filingDate": "filing_date"})[
        ["accession", "form", "items", "filing_date", "acceptance_et"]]


def check_timezone(ev: pd.DataFrame) -> None:
    h = ev["acceptance_et"].dt.hour + ev["acceptance_et"].dt.minute / 60
    et_like = ((h >= 6) & (h < 9.5)) | ((h >= 16) & (h < 18.5))
    utc_like = ((h >= 10) & (h < 14.5)) | ((h >= 20) & (h < 23.5))
    print("acceptance hour histogram (US Eastern):")
    print(ev["acceptance_et"].dt.hour.value_counts().sort_index().to_string())
    print(f"share in ET release windows (06:00-09:30, 16:00-18:30): {et_like.mean():.1%} | "
          f"in the windows a 4-5 h shift would create: {utc_like.mean():.1%}")
    if et_like.mean() < 0.6 or utc_like.mean() > et_like.mean():
        sys.exit("The converted acceptance times do not look like Eastern time. Check a few filings on sec.gov.")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--start", default="2021-11-01")
    p.add_argument("--end", default=None, help="last acceptance day, inclusive (default: no limit)")
    p.add_argument("--tickers", nargs="*")
    p.add_argument("--processed", type=Path, default=DATA, help="ticker list = the stock files in this folder")
    p.add_argument("--out", type=Path, default=OUT / "earnings_edgar.parquet",
                   help="events file; the coverage table goes next to it (default: external_data/earnings_edgar.parquet)")
    args = p.parse_args()
    out = args.out if args.out.is_absolute() else PROJECT / args.out
    cov_path = out.with_name(out.stem.replace("earnings_edgar", "earnings") + "_coverage.csv")
    ua = os.environ.get("SEC_USER_AGENT", "").strip()
    if not ua or "@" not in ua:
        sys.exit('Set SEC_USER_AGENT to your name and email first, e.g. in PowerShell:\n'
                 '    $env:SEC_USER_AGENT = "Your Name your@email.com"\n'
                 "SEC requires it for automated access (https://www.sec.gov/os/accessing-edgar-data).")
    start = pd.Timestamp(args.start)
    tickers = args.tickers or sorted(p.stem for p in args.processed.glob("*.parquet") if p.stem not in ETFS)
    print(f"{len(tickers)} stocks, events from {start.date()}")

    cmap = get_json("https://www.sec.gov/files/company_tickers.json", ua)
    cik_of = {v["ticker"].upper(): int(v["cik_str"]) for v in cmap.values()}
    rows, missing = [], []
    t0 = time.time()
    for i, t in enumerate(tickers, 1):
        cik = cik_of.get(t.replace(".", "-").upper())
        if cik is None:
            missing.append(t)
            continue
        ev = ticker_events(cik, ua, start)
        if len(ev):
            rows.append(ev.assign(ticker=t, cik=cik))
        if i % 20 == 0 or i == len(tickers):
            print(f"  {i}/{len(tickers)}  {time.time() - t0:.0f}s")
    EV = pd.concat(rows, ignore_index=True)[["ticker", "cik", "accession", "form", "items", "filing_date", "acceptance_et"]]
    EV = EV.sort_values(["ticker", "acceptance_et"]).reset_index(drop=True)
    if args.end:
        EV = EV[EV["acceptance_et"] < pd.Timestamp(args.end) + pd.Timedelta(days=1)].reset_index(drop=True)

    check_timezone(EV)
    cov = EV.groupby(["ticker", EV["acceptance_et"].dt.year]).size().unstack(fill_value=0)
    cov = cov.reindex(tickers, fill_value=0)
    full_years = [y for y in cov.columns if start.year < y < pd.Timestamp.today().year]
    odd = cov[(cov[full_years] < 3).any(axis=1) | (cov[full_years] > 6).any(axis=1)] if full_years else cov.iloc[:0]
    out.parent.mkdir(parents=True, exist_ok=True)
    EV.to_parquet(out, index=False)
    cov.to_csv(cov_path)

    print(f"\n{len(EV):,} events, {EV.ticker.nunique()} of {len(tickers)} stocks | per stock per full year: "
          f"median {np.median(cov[full_years].to_numpy()) if full_years else float('nan'):.0f}")
    if missing:
        print("no CIK found for:", " ".join(missing))
    if len(odd):
        print("stocks with an unusual count in some full year (<3 or >6 events; check these):")
        print(odd.to_string())
    aapl = EV[EV.ticker == "AAPL"].tail(4)
    if len(aapl):
        print("\nAAPL's last events (Apple releases at ~16:30 ET, so these should read ~16:30):")
        print(aapl[["filing_date", "acceptance_et"]].to_string(index=False))
    print(f"\nwrote {out} and {cov_path.name}")


if __name__ == "__main__":
    main()
