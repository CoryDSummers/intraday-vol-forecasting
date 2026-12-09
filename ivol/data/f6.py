"""The locked November (F6) data build, section 6 of ``data_pipeline.ipynb``.

**Run only after the freeze commit** (PREREGISTRATION.md §1). Every function here takes ``frozen`` and refuses
to run unless it is True, so a stray call before the freeze reads nothing from ``sealed/``.

Steps:
    1. ``verify_manifest``: the sha256 of every sealed file must match ``configs/nov2026_pull_manifest.json``
       (a byte copy of the committed ``docs/nov2026_pull_manifest.json``).
    2. ``merge_raw``: per ticker, the dev raw bars (through Oct 30, 2026) plus the sealed bars **after** Oct 30.
       In the October overlap the dev bars win. They are what built ``processed_5y``, and the sealed October
       copy differs in a handful of late-corrected Oct 29-30 bars (manifest, ``checks_before_sealing``).
       The sealed folder is only read.
    3. ``ivol/data/process_minutes.py --scaler configs/scaler_stats.json`` on the merged
       folder. The notebook runs this step, with the stored scaler unchanged.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import date
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
SEALED = PROJECT / "sealed" / "nov2026"
SEALED_STOCKS = SEALED / "external_data" / "stocks_1m"
MANIFEST = PROJECT / "configs" / "nov2026_pull_manifest.json"   # byte copy of docs/nov2026_pull_manifest.json
DEV_END = date(2026, 10, 30)          # last session of the dev pull (processed_5y)
MARKET_TZ = "America/New_York"


def require_frozen(frozen: bool) -> None:
    if frozen is not True:
        raise RuntimeError("F6 is the locked test window: set FROZEN = True only after the freeze commit "
                           "(PREREGISTRATION.md §1)")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_manifest(frozen: bool, sealed_dir: Path = SEALED, manifest: Path = MANIFEST) -> int:
    """Check every file listed in the manifest; raises on a missing or changed file. Returns the file count."""
    require_frozen(frozen)
    m = json.loads(Path(manifest).read_text())
    problems = []
    for f in m["files"]:
        p = Path(sealed_dir) / f["path"]
        if not p.is_file():
            problems.append(f"missing: {f['path']}")
        elif _sha256(p) != f["sha256"]:
            problems.append(f"changed: {f['path']}")
    if problems:
        raise RuntimeError(f"{len(problems)} of {len(m['files'])} sealed files fail the manifest, e.g. "
                           + "; ".join(problems[:5]))
    if len(m["files"]) != m["n_files"]:
        raise RuntimeError(f"manifest lists {len(m['files'])} files but says n_files = {m['n_files']}")
    return len(m["files"])


def _et_date(ts: pd.Series) -> pd.Series:
    return pd.to_datetime(ts, utc=True).dt.tz_convert(MARKET_TZ).dt.date


def merge_raw(frozen: bool, dev_dir: Path, out_dir: Path, sealed_dir: Path = SEALED_STOCKS,
              dev_end: date = DEV_END, tickers: list[str] | None = None) -> pd.DataFrame:
    """Write ``out_dir/<TICKER>.parquet`` = dev bars + sealed bars after ``dev_end``. Returns a per-ticker log."""
    require_frozen(frozen)
    dev_dir, out_dir, sealed_dir = Path(dev_dir), Path(out_dir), Path(sealed_dir)
    if out_dir.resolve() in (dev_dir.resolve(), sealed_dir.resolve()) or SEALED.resolve() in out_dir.resolve().parents:
        raise ValueError(f"out_dir {out_dir} must be a new folder, outside the dev and sealed folders")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for sp in sorted(sealed_dir.glob("*.parquet")):
        ticker = sp.stem
        if tickers and ticker not in set(tickers):
            continue
        dp = dev_dir / sp.name
        if not dp.is_file():
            rows.append({"ticker": ticker, "status": "no dev file: skipped"})
            continue
        dev = pd.read_parquet(dp)
        new = pd.read_parquet(sp)[list(dev.columns)]           # same columns as the dev pull, in the same order
        new["timestamp"] = new["timestamp"].astype(dev["timestamp"].dtype)
        dev_last = _et_date(dev["timestamp"]).max()
        new = new[_et_date(new["timestamp"]) > dev_end]
        merged = pd.concat([dev, new], ignore_index=True).sort_values("timestamp", kind="stable")
        if merged["timestamp"].duplicated().any():
            raise ValueError(f"{ticker}: duplicate timestamps after the merge")
        tmp = out_dir / f".{ticker}.parquet.tmp"
        merged.reset_index(drop=True).to_parquet(tmp)
        os.replace(tmp, out_dir / sp.name)
        rows.append({"ticker": ticker, "status": "ok" if dev_last == dev_end else f"dev ends {dev_last}",
                     "dev_bars": len(dev), "added_bars": len(new),
                     "last_day": _et_date(merged["timestamp"]).max()})
    return pd.DataFrame(rows).set_index("ticker") if rows else pd.DataFrame()
