"""Tests for ivol/data/f6.py and ivol/data/qc.py (synthetic files only; nothing reads sealed/)."""

import hashlib
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "ivol" / "data"))
import f6  # noqa: E402
import get_data  # noqa: E402
import qc  # noqa: E402


def _bars(ticker, days, value):
    """Massive-format raw bars: two regular-hours minutes per day, close = value."""
    ts = pd.DatetimeIndex([pd.Timestamp(d) + pd.Timedelta(hours=9, minutes=30 + m) for d in days for m in (0, 1)],
                          tz="America/New_York").tz_convert("UTC").astype("datetime64[ns, UTC]")
    n = len(ts)
    return pd.DataFrame({"ticker": ticker, "volume": np.full(n, 100.0), "vwap": value, "open": value,
                         "close": np.full(n, float(value)), "high": value, "low": value, "timestamp": ts,
                         "transactions": np.ones(n, dtype=np.int64)})


def test_everything_refuses_before_the_freeze(tmp_path):
    with pytest.raises(RuntimeError, match="locked test window"):
        f6.require_frozen(False)
    with pytest.raises(RuntimeError, match="locked test window"):
        f6.verify_manifest(False, tmp_path, tmp_path / "m.json")
    with pytest.raises(RuntimeError, match="locked test window"):
        f6.merge_raw(False, tmp_path, tmp_path / "out", sealed_dir=tmp_path)
    with pytest.raises(RuntimeError):
        f6.require_frozen("yes")          # only the boolean True unlocks it


def test_merge_keeps_dev_bars_in_the_overlap(tmp_path):
    dev, sealed, out = tmp_path / "dev", tmp_path / "sealed", tmp_path / "out"
    dev.mkdir(), sealed.mkdir()
    _bars("AAA", ["2026-10-29", "2026-10-30"], 1.0).to_parquet(dev / "AAA.parquet")
    _bars("AAA", ["2026-10-30", "2026-11-02", "2026-11-03"], 2.0).to_parquet(sealed / "AAA.parquet")
    _bars("BBB", ["2026-11-02"], 2.0).to_parquet(sealed / "BBB.parquet")    # no dev file

    log = f6.merge_raw(True, dev, out, sealed_dir=sealed, dev_end=date(2026, 10, 30))
    merged = pd.read_parquet(out / "AAA.parquet")
    et = merged["timestamp"].dt.tz_convert("America/New_York").dt.date
    assert len(merged) == 8 and merged["timestamp"].is_monotonic_increasing
    assert (merged.loc[et <= date(2026, 10, 30), "close"] == 1.0).all()     # dev wins on Oct 30
    assert (merged.loc[et > date(2026, 10, 30), "close"] == 2.0).all()
    assert list(merged.columns) == list(pd.read_parquet(dev / "AAA.parquet").columns)
    assert log.loc["AAA", "added_bars"] == 4 and log.loc["AAA", "status"] == "ok"
    assert log.loc["BBB", "status"].startswith("no dev file") and not (out / "BBB.parquet").exists()


def test_merge_refuses_to_write_into_its_inputs(tmp_path):
    with pytest.raises(ValueError):
        f6.merge_raw(True, tmp_path, tmp_path, sealed_dir=tmp_path / "s")


def test_manifest_catches_a_changed_file(tmp_path):
    (tmp_path / "a.parquet").write_bytes(b"abc")
    entry = {"path": "a.parquet", "bytes": 3, "sha256": hashlib.sha256(b"abc").hexdigest()}
    manifest = tmp_path / "m.json"
    manifest.write_text(json.dumps({"n_files": 1, "files": [entry]}))
    assert f6.verify_manifest(True, tmp_path, manifest) == 1
    (tmp_path / "a.parquet").write_bytes(b"abd")
    with pytest.raises(RuntimeError, match="changed"):
        f6.verify_manifest(True, tmp_path, manifest)


def test_compare_to_reference(tmp_path):
    out, ref = tmp_path / "out", tmp_path / "ref"
    out.mkdir(), ref.mkdir()
    df = pd.DataFrame({"x": [1.0, 2.0]})
    df.to_parquet(out / "A.parquet"), df.to_parquet(ref / "A.parquet")
    df.assign(x=[1.0, 2.5]).to_parquet(out / "B.parquet"), df.to_parquet(ref / "B.parquet")
    df.to_parquet(out / "C.parquet")
    res = qc.compare_to_reference(out, ref)["result"]
    assert res["A"] == "identical" and res["B"].startswith("DIFFERS") and res["C"] == "not in the reference folder"


# Copies of files from the development project this repo was split out of (the repo's parent folder on Cory's
# machine). On a fresh clone the originals are absent and these tests skip.
DEV_PROJECT = PROJECT.parent
EXPLORATION = ["BasicAltArch/alt_arch.py", "BasicAltArch/alt_pipeline.py", "BasicAltArch/mscale_ext.py",
               "BasicAttnTCN/attn_tcn.py", "BasicMamba3/mamba3_fc.py", "BasicTCNMamba3/tcn_mamba3_fc.py",
               "BasicMRMamba3/mr_mamba3.py", "BasicMRMamba3/mr_pipeline.py",
               "BasicWaveletXAttn/wx_pipeline.py", "BasicWaveletXAttn/wavelet_xattn.py"]
HP_FILES = sorted(p.name for p in (PROJECT / "configs" / "hp").glob("*.json"))


@pytest.mark.parametrize("copy, original", [
    ("configs/scaler_stats.json", "processed/processed_5y/scaler_stats.json"),
    ("configs/nov2026_pull_manifest.json", "docs/nov2026_pull_manifest.json"),
    ("configs/earnings_edgar.parquet", "external_data/earnings_edgar.parquet"),
    ("configs/prereg.json", "configs/prereg.json"),
    ("tests/causality_utils.py", "tests/causality_utils.py"),
    *[(f"configs/hp/{name}", f"configs/hp/{name}") for name in HP_FILES],
])
def test_config_copies_match_the_originals(copy, original):
    """The repo is self-contained, so it holds copies; they must stay byte-identical to the originals."""
    assert (PROJECT / copy).is_file(), f"{copy} is missing"
    if not (DEV_PROJECT / original).is_file():
        pytest.skip(f"{original} not available (only on the development machine)")
    assert (PROJECT / copy).read_bytes() == (DEV_PROJECT / original).read_bytes()
    assert f6.MANIFEST == PROJECT / "configs" / "nov2026_pull_manifest.json"


@pytest.mark.parametrize("rel", EXPLORATION)
def test_exploration_copies_match_the_originals(rel):
    """ivol/exploration/ holds the exploration-phase comparator code unchanged, apart from the import prefix."""
    copy, original = PROJECT / "ivol" / "exploration" / rel, DEV_PROJECT / "exploration" / rel
    assert copy.is_file(), f"{copy} is missing"
    if not original.is_file():
        pytest.skip(f"exploration/{rel} not available (only on the development machine)")
    assert copy.read_text().replace("ivol.exploration.", "exploration.") == original.read_text()


# ----------------------------------------------------------------------------- get_data
def _zip(path, members):
    """members: {archive name: bytes}."""
    import zipfile
    with zipfile.ZipFile(path, "w") as z:
        for name, data in members.items():
            z.writestr(name, data)
    return path


def test_download_raw_unpacks_flat_and_skips_the_second_time(tmp_path):
    a = _zip(tmp_path / "data_5y_part1.zip", {"data_5y/SPY.parquet": b"spy", "data_5y/AAA.parquet": b"aaa",
                                               "data_5y/README.txt": b"x"})
    b = _zip(tmp_path / "data_5y_part2.zip", {"BBB.parquet": b"bbb"})
    raw = tmp_path / "raw" / "data_5y"
    sums = ",".join(hashlib.sha256(p.read_bytes()).hexdigest() for p in (a, b))
    get_data.download_raw(f"{a.as_uri()}, {b.as_uri()}", raw, sums, min_files=3)
    assert sorted(p.name for p in raw.iterdir()) == ["AAA.parquet", "BBB.parquet", "SPY.parquet"]
    assert (raw / "SPY.parquet").read_bytes() == b"spy"
    assert not list(raw.parent.glob(".*"))                    # archives and .part files removed
    get_data.download_raw("file:///does/not/exist.zip", raw, min_files=3)   # already there: no download


def test_download_raw_refuses_placeholder_bad_hash_and_unsafe_paths(tmp_path):
    with pytest.raises(ValueError, match="RAW_DATA_URL"):
        get_data.download_raw("https://github.com/YOUR_USER/YOUR_DATA_REPO/releases/download/v1/data_5y.zip",
                              tmp_path / "raw")
    a = _zip(tmp_path / "a.zip", {"SPY.parquet": b"spy"})
    with pytest.raises(ValueError, match="sha256"):
        get_data.download_raw(a.as_uri(), tmp_path / "raw", "0" * 64, min_files=1)
    bad = _zip(tmp_path / "bad.zip", {"../evil.parquet": b"x"})
    with pytest.raises(ValueError, match="unsafe"):
        get_data.download_raw(bad.as_uri(), tmp_path / "raw2", min_files=1)
    assert not (tmp_path / "evil.parquet").exists()


def test_build_processed_skips_a_current_folder(tmp_path, monkeypatch):
    raw, out = tmp_path / "raw", tmp_path / "out"
    raw.mkdir(), out.mkdir()
    for t in ("SPY", "AAA", "LOW"):
        (raw / f"{t}.parquet").write_bytes(b"x")
    for t in ("SPY", "AAA"):
        (out / f"{t}.parquet").write_bytes(b"x")
    scaler = tmp_path / "scaler_stats.json"
    scaler.write_text("{}")
    info = {"tickers": ["AAA", "SPY"], "skipped_low_coverage": ["LOW"],
            "scaler_sha256": hashlib.sha256(b"{}").hexdigest()}
    (out / "build_info.json").write_text(json.dumps(info))
    calls = []
    monkeypatch.setattr(get_data, "run_script", lambda *a, **k: calls.append(a))
    assert get_data.build_processed(raw, out, scaler)["tickers"] == ["AAA", "SPY"] and not calls
    scaler.write_text('{"changed": 1}')                       # another scaler: must rebuild
    with pytest.raises(FileNotFoundError):                    # (the stub wrote no new build_info)
        get_data.build_processed(raw, out / "new", scaler)
    assert len(calls) == 1
