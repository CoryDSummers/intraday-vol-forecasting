"""Data checks for ``data_pipeline.ipynb``: raw-bar QC before processing, output checks after.

Everything here only reads. The raw QC runs ``process_minutes``' own cleaning steps (regular hours, bad bars,
the 390-minute grid, the price features), so it measures the bars exactly as the processing sees them.

Coverage here is measured over every session from the ticker's first bar. ``process_minutes`` measures it after
dropping the 20-session warm-up, so the two can differ by a few hundredths of a percent. The 90% cut
(``process_minutes.MIN_COVERAGE``) is the only filter that is applied. The 95% rule from CLAUDE.md §2 is reported
here and not enforced: a missing Massive minute is a minute with no trades, so it's a genuine zero return.

Run from a notebook or from the project root:
    python ivol/data/qc.py --raw-dir ~/PythonForMachineLearning/Project/dataset/data_5y --tickers SPY AAPL VRTX
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import process_minutes as pm  # noqa: E402

QC_COVERAGE = 0.95      # CLAUDE.md §2: >= 95% of regular-session minutes present (or the gaps are no-trade minutes)
SPLIT_GAP = 1.8         # an overnight open/close ratio this large either way looks like an unadjusted split


# ----------------------------------------------------------------------------- raw bars
def calendar(raw_dir: Path) -> tuple[list[date], list[date], list[date]]:
    """Sessions, half-days and outage days, from SPY in ``raw_dir`` (the same call process_minutes makes)."""
    pm.DATA_DIR = Path(raw_dir)         # market_calendar reads SPY through this module setting
    pm.ADJUST_SPLITS = False            # Massive bars are already split-adjusted
    return pm.market_calendar()


def raw_ticker_qc(path: Path, sessions: list[date]) -> dict:
    """One ticker's raw-bar statistics on the regular-session grid."""
    path = Path(path)
    raw = pd.read_parquet(path)
    regular = pm.filter_regular_hours(raw).drop(columns=pm.DROP_COLUMNS, errors="ignore")
    clean = pm.drop_bad_bars(regular)
    bars = pm.add_price_features(pm.fill_missing_minutes(clean, sessions))

    real = bars["filled"] == 0
    day = bars["timestamp"].dt.date
    per_day = real.groupby(day).mean()

    gaps = bars.loc[bars["new_day"] == 1, ["timestamp", "gap"]].dropna()
    if len(gaps):
        worst = gaps["gap"].abs().idxmax()
        max_gap_ratio, max_gap_day = float(np.exp(abs(gaps.at[worst, "gap"]))), gaps.at[worst, "timestamp"].date()
    else:
        max_gap_ratio, max_gap_day = np.nan, None

    # Intraday returns between two real bars: the microstructure statistics (bid-ask bounce, price discreteness)
    both_real = real & real.shift(1, fill_value=False) & (bars["new_day"] == 0)
    r = bars["log_return"].where(both_real)
    return {
        "ticker": path.stem,
        "first_day": day.iloc[0] if len(bars) else None,
        "last_day": day.iloc[-1] if len(bars) else None,
        "sessions": int(day.nunique()),
        "raw_bars": len(raw),
        "regular_bars": len(regular),
        "bad_bars": len(regular) - len(clean),          # price <= 0, high < low, negative volume, duplicate stamps
        "coverage": float(real.mean()) if len(bars) else np.nan,
        "worst_day_coverage": float(per_day.min()) if len(per_day) else np.nan,
        "days_under_50pct": int((per_day < 0.5).sum()),
        "max_gap_ratio": max_gap_ratio,
        "max_gap_day": max_gap_day,
        "zero_return_share": float((r == 0).sum() / both_real.sum()) if both_real.any() else np.nan,
        "ac1": float(r.autocorr(1)) if both_real.sum() > 2 else np.nan,
    }


def raw_qc(raw_dir: Path, tickers: list[str] | None = None, workers: int = 3) -> tuple[pd.DataFrame, dict]:
    """QC table for every ``<TICKER>.parquet`` in ``raw_dir`` (or only ``tickers``), plus the calendar summary."""
    raw_dir = Path(raw_dir)
    sessions, half_days, outages = calendar(raw_dir)
    paths = sorted(raw_dir.glob("*.parquet"))
    if tickers:
        missing = sorted(set(tickers) - {p.stem for p in paths})
        if missing:
            raise FileNotFoundError(f"no raw file in {raw_dir} for: {', '.join(missing)}")
        paths = [p for p in paths if p.stem in set(tickers)]
    with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
        rows = list(pool.map(raw_ticker_qc, paths, [sessions] * len(paths)))
    table = pd.DataFrame(rows).set_index("ticker")
    table["under_95pct"] = table["coverage"] < QC_COVERAGE
    table["kept_by_processing"] = table["coverage"] >= pm.MIN_COVERAGE
    table["split_suspect"] = table["max_gap_ratio"] >= SPLIT_GAP
    cal = {"sessions": len(sessions), "first": sessions[0], "last": sessions[-1],
           "half_days_dropped": half_days, "outages_dropped": outages}
    return table, cal


# ----------------------------------------------------------------------------- processed output
def check_processed(out_dir: Path, tickers: list[str] | None = None) -> pd.DataFrame:
    """Per-ticker checks on process_minutes' output: shape, origins, finite inputs, target gaps."""
    out_dir = Path(out_dir)
    paths = sorted(p for p in out_dir.glob("*.parquet") if not tickers or p.stem in set(tickers))
    feats = pm.SCALED_FEATURES + pm.TOD_FEATURES + pm.FLAG_FEATURES
    rows = []
    for p in paths:
        df = pd.read_parquet(p)
        day = df["timestamp"].dt.date
        per_day = df.groupby(day).size()
        origins = df.groupby(day)["forecast_origin"].sum()
        y_missing = df["y"].isna().to_numpy()
        rows.append({
            "ticker": p.stem,
            "rows": len(df),
            "first_day": day.iloc[0],
            "last_day": day.iloc[-1],
            "sessions": len(per_day),
            "all_390_bars": bool((per_day == pm.SESSION_MINUTES).all()),
            "all_13_origins": bool((origins == pm.SESSION_MINUTES // pm.TARGET_MINUTES).all()),
            "inputs_finite": bool(np.isfinite(df[feats].astype(np.float32).to_numpy()).all()),
            "y_missing_only_at_end": not y_missing[:-pm.TARGET_MINUTES].any(),
            "y_min": float(df["y"].min()),
            "y_max": float(df["y"].max()),
            "filled_share": float(df["filled"].mean()),
            **{f"split_{k}": int(v) for k, v in df["split"].value_counts().items()},
        })
    return pd.DataFrame(rows).set_index("ticker") if rows else pd.DataFrame()


def compare_to_reference(out_dir: Path, ref_dir: Path, tickers: list[str] | None = None) -> pd.DataFrame:
    """Frame-by-frame comparison of a rebuild with a stored processed folder (e.g. processed/processed_5y)."""
    out_dir, ref_dir = Path(out_dir), Path(ref_dir)
    rows = []
    for p in sorted(out_dir.glob("*.parquet")):
        if tickers and p.stem not in set(tickers):
            continue
        ref = ref_dir / p.name
        if not ref.is_file():
            rows.append({"ticker": p.stem, "result": "not in the reference folder"})
            continue
        try:
            pd.testing.assert_frame_equal(pd.read_parquet(ref), pd.read_parquet(p), check_exact=True)
            rows.append({"ticker": p.stem, "result": "identical"})
        except AssertionError as e:
            rows.append({"ticker": p.stem, "result": "DIFFERS: " + str(e).splitlines()[0][:120]})
    return pd.DataFrame(rows).set_index("ticker") if rows else pd.DataFrame()


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw-dir", type=Path, required=True)
    ap.add_argument("--tickers", nargs="*")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args(argv)
    table, cal = raw_qc(a.raw_dir, a.tickers, a.workers)
    print(json.dumps({k: (v if isinstance(v, int) else str(v) if not isinstance(v, list) else len(v))
                      for k, v in cal.items()}))
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(table)


if __name__ == "__main__":
    main()
