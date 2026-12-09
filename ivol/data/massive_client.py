"""Massive (formerly Polygon.io) REST helpers used by every Massive download script (``ivol/data/`` and ``data/``).

**Provenance.** The functions below are copied from PML's ``dataset/scripts/pulldata.py`` (key loading, paging,
429 retry, the FB -> META symbol history, ``to_dataframe``) and ``pulloptions.py`` (``fetch_contracts``), the
helpers that made the original pull. Until Nov 19, 2026 the DL scripts imported them from the PML folder; this
copy makes the DL repo reproducible on its own (CLAUDE.md §1: ship download scripts, never data). The request
logic is unchanged, so the same calls return the same bars.

The names match the PML modules, so a script can do ``import massive_client as pulldata``. Both ``fetch_aggs``
and ``fetch_contracts`` look up ``get_with_retry`` in this module at call time, so a script that paces requests
by replacing ``massive_client.get_with_retry`` paces both.

API key (never printed; scripts mask it in error messages), first found wins:
    1. the key file passed in (default ``configs/massive_key.txt``, one line; git-ignored, never commit it);
    2. the ``MASSIVE_API_KEY`` environment variable;
    3. PML's ``dataset/scripts/api_key.txt`` (Cory's machines only).

Terms: Massive allows personal and academic use, no redistribution.
"""

from __future__ import annotations

import os
import sys
import time
from datetime import date
from pathlib import Path

import pandas as pd
import requests

BASE_URL = "https://api.massive.com"
PROJECT = Path(__file__).resolve().parents[2]
DEFAULT_KEY_FILE = PROJECT / "configs" / "massive_key.txt"   # git-ignored (*_key.txt)
MAX_RETRIES = 5
DEFAULT_RETRY_WAIT = 12  # seconds; the free tier allows 5 calls/min

# Tickers that traded under another symbol earlier: (api_symbol, first day, last day), None = open-ended.
# Before 2022-06-09 the symbol META belonged to a Roundhill ETF.
SYMBOL_HISTORY = {
    "META": [("FB", None, date(2022, 6, 8)), ("META", date(2022, 6, 9), None)],
}

COLUMN_MAP = {"t": "timestamp", "o": "open", "h": "high", "l": "low", "c": "close", "v": "volume", "vw": "vwap",
              "n": "transactions"}


def _pml_key_file() -> Path:
    for p in (os.environ.get("PML_DIR"), Path.home() / "PythonForMachineLearning" / "Project",
              Path(r"Z:\PythonForMachineLearning\Project")):
        if p and Path(p).is_dir():
            return Path(p) / "dataset" / "scripts" / "api_key.txt"
    return Path.home() / "PythonForMachineLearning" / "Project" / "dataset" / "scripts" / "api_key.txt"


def load_api_key(path: Path | str | None = DEFAULT_KEY_FILE) -> str:
    for p in (path, None, _pml_key_file()):
        if p is None:
            key = os.environ.get("MASSIVE_API_KEY", "").strip()
        elif Path(p).is_file():
            key = Path(p).read_text(encoding="utf-8-sig").strip()
        else:
            continue
        if key:
            return key
    sys.exit(f"Massive API key not found: put it in {path} or set MASSIVE_API_KEY")


def has_api_key(path: Path | str | None = DEFAULT_KEY_FILE) -> bool:
    """Whether load_api_key would find a key (it reads nothing and prints nothing)."""
    return bool((path and Path(path).is_file()) or os.environ.get("MASSIVE_API_KEY", "").strip() or _pml_key_file().is_file())


def get_with_retry(session: requests.Session, url: str, params: dict) -> dict:
    """GET with a wait on HTTP 429. Never raise_for_status(): its message holds the URL with the key."""
    for attempt in range(MAX_RETRIES + 1):
        resp = session.get(url, params=params, timeout=30)
        if resp.status_code != 429 or attempt == MAX_RETRIES:
            if not resp.ok:
                try:
                    detail = resp.json().get("message") or resp.json().get("error")
                except ValueError:
                    detail = resp.text[:200]
                raise requests.HTTPError(f"HTTP {resp.status_code}: {detail}", response=resp)
            return resp.json()
        wait = int(resp.headers.get("Retry-After", DEFAULT_RETRY_WAIT))
        print(f"  rate limited, waiting {wait}s...")
        time.sleep(wait)


def fetch_aggs(session, ticker, start, end, multiplier, timespan, adjusted, api_key) -> list[dict]:
    """Every aggregate bar of ``ticker`` in [start, end] (both inclusive), following ``next_url`` pages."""
    url = f"{BASE_URL}/v2/aggs/ticker/{ticker}/range/{multiplier}/{timespan}/{start}/{end}"
    params = {"adjusted": str(adjusted).lower(), "sort": "asc", "limit": 50000, "apiKey": api_key}
    results = []
    while url:
        data = get_with_retry(session, url, params)
        results.extend(data.get("results") or [])
        url = data.get("next_url")
        params = {"apiKey": api_key}          # next_url already carries the query, it just needs the key again
    return results


def symbol_pieces(ticker, symbol, start, end):
    """(api_symbol, start, end) for each symbol the ticker used inside start..end."""
    pieces = []
    for api_symbol, first, last in SYMBOL_HISTORY.get(ticker, [(symbol, None, None)]):
        piece_start = max(start, first) if first else start
        piece_end = min(end, last) if last else end
        if piece_start <= piece_end:
            pieces.append((api_symbol, piece_start, piece_end))
    return pieces


def to_dataframe(results, ticker) -> pd.DataFrame:
    df = pd.DataFrame(results).rename(columns=COLUMN_MAP)
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df.insert(0, "ticker", ticker)
    return df.sort_values("timestamp").reset_index(drop=True)


def fetch_contracts(session, underlying, args, api_key) -> list[dict]:
    """Option contracts of ``underlying`` from /v3/reference/options/contracts.

    ``args`` needs ``exp_from``, ``exp_to`` (dates), ``type`` ("call", "put" or "both"), ``strike_min``,
    ``strike_max`` (None = open). The endpoint returns only active contracts unless expired=true, so both sides
    of today are queried, skipping a side the expiration range can't reach.
    """
    url = f"{BASE_URL}/v3/reference/options/contracts"
    base_params = {"underlying_ticker": underlying, "expiration_date.gte": args.exp_from.isoformat(),
                   "expiration_date.lte": args.exp_to.isoformat(), "limit": 1000, "apiKey": api_key}
    if args.type != "both":
        base_params["contract_type"] = args.type
    if args.strike_min is not None:
        base_params["strike_price.gte"] = args.strike_min
    if args.strike_max is not None:
        base_params["strike_price.lte"] = args.strike_max

    today = date.today()
    expired_flags = []
    if args.exp_from <= today:
        expired_flags.append("true")
    if args.exp_to >= today:
        expired_flags.append("false")

    contracts = {}
    for expired in expired_flags:
        next_url, params = url, {**base_params, "expired": expired}
        while next_url:
            data = get_with_retry(session, next_url, params)
            for c in data.get("results") or []:
                contracts.setdefault(c["ticker"], c)
            next_url = data.get("next_url")
            params = {"apiKey": api_key}
    return list(contracts.values())
