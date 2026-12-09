"""Tests for ivol/data/process_minutes.py, the in-repo copy of DataProcessor with an apply-only scaler."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("process_minutes", PROJECT / "ivol" / "data" / "process_minutes.py")
pm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pm)

STORED = PROJECT / "processed" / "processed_5y" / "scaler_stats.json"


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _raw(ticker, days, rng, split=None):
    """Massive-format raw bars: every regular-hours minute plus a few pre-market ones. ``split=(ex_date, ratio)``
    makes the bars before ex_date unadjusted (prices x ratio, volume / ratio), like Databento's."""
    ts = pd.DatetimeIndex([d + pd.Timedelta(hours=9, minutes=m) for d in days for m in range(0, 30 + 390)],
                          tz="America/New_York").tz_convert("UTC")
    close = 100 * np.exp(np.cumsum(rng.normal(0, 1e-3, len(ts))))
    df = pd.DataFrame({"ticker": ticker, "volume": rng.integers(100, 1000, len(ts)).astype(float), "vwap": close,
                       "open": close, "close": close, "high": close * 1.0005, "low": close * 0.9995, "timestamp": ts})
    if split:
        before = ts < pd.Timestamp(split[0]).tz_localize("America/New_York")
        df.loc[before, ["open", "close", "high", "low"]] *= split[1]
        df.loc[before, "volume"] /= split[1]
    return df


@pytest.fixture
def synthetic(tmp_path):
    rng = np.random.default_rng(0)
    days = pd.bdate_range("2018-11-01", periods=60)
    data = tmp_path / "raw"
    data.mkdir()
    _raw("SPY", days, rng).to_parquet(data / "SPY.parquet")
    ex = days[40].date()
    _raw("XYZ", days, rng, split=(ex, 4.0)).to_parquet(data / "XYZ.parquet")
    pd.DataFrame({"ticker": ["XYZ"], "ex_date": [ex], "ratio": [4.0]}).to_csv(tmp_path / "splits.csv", index=False)
    sdir = tmp_path / "stored"
    sdir.mkdir()
    stats = dict(train_end="2024-12-31", vol_window_days=20, clip_sigma=10.0, train_rows=1, sparse_features=["gap_vol"],
                 features={f: {"mean": 0.1, "std": 2.0} for f in pm.SCALED_FEATURES})
    (sdir / "scaler_stats.json").write_text(json.dumps(stats, indent=2))
    return tmp_path, days, ex


def test_apply_only_never_refits_and_relabels(synthetic):
    tmp, days, ex = synthetic
    scaler = tmp / "stored" / "scaler_stats.json"
    before = _sha(scaler)
    out = tmp / "out"
    oop_start = days[30].date()
    pm.main(["--data-dir", str(tmp / "raw"), "--out-dir", str(out), "--adjust-splits", "--splits",
             str(tmp / "splits.csv"), "--scaler", str(scaler), "--oop-start", str(oop_start)])
    assert _sha(scaler) == before and _sha(out / "scaler_stats.json") == before          # applied, not refit
    info = json.loads((out / "build_info.json").read_text())
    assert info["scaler_sha256"] == before and info["adjust_splits"] and info["tickers"] == ["SPY", "XYZ"]
    df = pd.read_parquet(out / "XYZ.parquet")
    assert set(df["split"].unique()) == {"warmup", "oop"}
    assert (df.loc[df["timestamp"].dt.date < oop_start, "split"] == "warmup").all()
    assert (df.loc[df["timestamp"].dt.date >= oop_start, "split"] == "oop").all()
    assert str(df["timestamp"].dtype) == "datetime64[ns, America/New_York]"
    # the 4:1 split was adjusted: no ~log(1/4) jump at the ex-date open
    assert df["log_return"].abs().max() < 0.05 and df["gap"].abs().max() < 0.05
    # the stored stats were used: un-scale ret_vol with them and recover log_return / vol_20d
    s = json.loads(scaler.read_text())["features"]["ret_vol"]
    z = (df["log_return"] / df["vol_20d"] - s["mean"]) / s["std"]
    assert np.allclose(df["ret_vol"].astype(float), z.clip(-10, 10), atol=2e-3 * (1 + z.abs()))


def test_refuses_to_write_into_the_stored_scaler_folder(synthetic):
    tmp, _, _ = synthetic
    with pytest.raises(SystemExit):
        pm.main(["--data-dir", str(tmp / "raw"), "--out-dir", str(tmp / "stored"),
                 "--scaler", str(tmp / "stored" / "scaler_stats.json")])


def test_feature_functions_match_the_pml_original():
    """Everything from load_splits to check_finite is a verbatim copy of DataProcessor.py."""
    orig = Path.home() / "PythonForMachineLearning" / "Project" / "DataProcessor.py"
    if not orig.exists():
        pytest.skip("DataProcessor.py not available")

    def block(p):
        t = Path(p).read_text()
        return t[t.index("@cache\ndef load_splits"):t.index("def check_finite")]
    assert block(orig) == block(PROJECT / "ivol" / "data" / "process_minutes.py")


def test_rebuild_matches_processed_5y_exactly(tmp_path):
    """The stored scaler on the Massive raw bars reproduces processed_5y/ bit for bit (2 tickers, ~1 min)."""
    if not os.environ.get("RUN_REAL_DATA"):
        pytest.skip("reads real data (~1 min): run on the desktop with RUN_REAL_DATA=1")
    raw = pm._pml_dir() / "dataset" / "data_5y"          # not pm.DATA_DIR: main() reassigns it
    if not (STORED.exists() and (raw / "AAPL.parquet").exists()):
        pytest.skip("processed/processed_5y/ or the Massive raw bars not available")
    pm.main(["--data-dir", str(raw), "--out-dir", str(tmp_path), "--tickers", "AAPL", "VRTX",
             "--scaler", str(STORED)])
    for t in ("AAPL", "VRTX"):
        pd.testing.assert_frame_equal(pd.read_parquet(STORED.parent / f"{t}.parquet"),
                                      pd.read_parquet(tmp_path / f"{t}.parquet"), check_exact=True)
