"""End-to-end check of the data processing: rebuild processed_5y from the raw Massive bars and compare it with the
original processed_5y the exploration runs trained on.

It goes through the same call the notebooks make (``get_data.build_processed`` with the committed stored scaler
``configs/scaler_stats.json``), so it tests the code path the grader runs, not only ``process_minutes.main``.

Opt-in, because it reads real data that is never committed:

    RUN_REAL_DATA=1 ../venv/bin/python -m pytest tests/test_rebuild_processed_5y.py            # 6 tickers, ~30 s
    RUN_REAL_DATA=1 REBUILD_ALL=1 ../venv/bin/python -m pytest tests/test_rebuild_processed_5y.py   # all 150, ~5 min, ~3 GB in /tmp

Where the data is looked for (first found wins):
    raw bars   RAW_DATA_DIR, the repo's ``data_5y`` (a git-ignored symlink), PML's ``dataset/data_5y``
    reference  REFERENCE_DIR, the repo's ``processed/processed_5y``

The 6-ticker subset covers the cases most likely to break: SPY (the trading calendar and the market input), AAPL
(a plain liquid stock), VRTX (the lowest coverage, 92.9%: kept, many filled minutes), HYG (the most zero returns),
NVDA (the 10:1 split in Jun 2024) and META (traded as FB until Jun 2022).
"""

import hashlib
import json
import os
import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "ivol" / "data"))
import get_data  # noqa: E402
import process_minutes as pm  # noqa: E402
import qc  # noqa: E402

SUBSET = ["SPY", "AAPL", "VRTX", "HYG", "NVDA", "META"]
FULL = bool(os.environ.get("REBUILD_ALL"))
STORED_SCALER = PROJECT / "configs" / "scaler_stats.json"

pytestmark = pytest.mark.skipif(not os.environ.get("RUN_REAL_DATA"),
                                reason="reads real data: run with RUN_REAL_DATA=1 (add REBUILD_ALL=1 for all 150)")


def _first_dir(*candidates, need):
    for c in candidates:
        if c and (Path(c).expanduser() / need).is_file():
            return Path(c).expanduser()
    return None


RAW_DIR = _first_dir(os.environ.get("RAW_DATA_DIR"), PROJECT / "data_5y", pm._pml_dir() / "dataset" / "data_5y",
                     need="SPY.parquet")
REF_DIR = _first_dir(os.environ.get("REFERENCE_DIR"), PROJECT / "processed" / "processed_5y", need="SPY.parquet")


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def rebuild(tmp_path_factory):
    """Build once per run, the way processing.ipynb does: (output folder, build_info, tickers built)."""
    if RAW_DIR is None or REF_DIR is None:
        pytest.skip("the raw data_5y bars or processed/processed_5y are not available")
    out = tmp_path_factory.mktemp("processed_5y_rebuild")
    tickers = None if FULL else SUBSET
    info = get_data.build_processed(RAW_DIR, out, STORED_SCALER, tickers=tickers)
    return out, info, sorted(p.stem for p in out.glob("*.parquet"))


def test_the_stored_scaler_is_the_one_processed_5y_was_built_with():
    """Precondition: the committed copy of the scaler is byte-identical to processed_5y's."""
    if REF_DIR is None:
        pytest.skip("processed/processed_5y is not available")
    assert _sha(STORED_SCALER) == _sha(REF_DIR / "scaler_stats.json")


def test_every_ticker_is_built_and_none_is_dropped(rebuild):
    """No ticker falls under the 90% coverage rule (VRTX, the lowest, is 92.9%); the full run builds all of them."""
    out, info, built = rebuild
    expected = sorted(p.stem for p in REF_DIR.glob("*.parquet")) if FULL else sorted(SUBSET)
    assert built == expected
    assert sorted(info["tickers"]) == expected
    assert info.get("skipped_low_coverage", []) == []


def test_the_build_applied_the_stored_scaler_and_did_not_refit(rebuild):
    out, info, _ = rebuild
    assert info["scaler_sha256"] == _sha(STORED_SCALER)
    if (out / "scaler_stats.json").is_file():          # if the script writes it, it must be the stored one unchanged
        assert _sha(out / "scaler_stats.json") == _sha(STORED_SCALER)


def test_rebuild_is_identical_to_processed_5y(rebuild):
    """The main check: every rebuilt ticker equals the original frame exactly (values, dtypes, columns, row order)."""
    out, _, built = rebuild
    result = qc.compare_to_reference(out, REF_DIR, built)["result"]
    differs = result[result != "identical"]
    assert differs.empty, f"{len(differs)} of {len(result)} tickers differ from processed_5y:\n{differs.to_string()}"


def test_rebuild_passes_the_output_checks(rebuild):
    """390 bars and 13 forecast origins per session, finite inputs, y missing only in the last half hour."""
    out, _, built = rebuild
    table = qc.check_processed(out, built)
    for col in ("all_390_bars", "all_13_origins", "inputs_finite", "y_missing_only_at_end"):
        bad = table.index[~table[col]].tolist()
        assert not bad, f"{col} fails for {bad}"
    assert table["first_day"].nunique() == 1 and table["last_day"].nunique() == 1   # one shared calendar
    assert table["sessions"].nunique() == 1


def test_a_second_build_is_skipped(rebuild, monkeypatch):
    """Rerunning the notebook cell on a current folder must not reprocess (or touch) anything."""
    out, _, built = rebuild

    def fail(*a, **k):
        raise AssertionError("build_processed re-ran process_minutes on a folder that was already current")
    monkeypatch.setattr(get_data, "run_script", fail)
    info = get_data.build_processed(RAW_DIR, out, STORED_SCALER, tickers=None if FULL else SUBSET)
    assert sorted(info["tickers"]) == built
    assert json.loads((out / "build_info.json").read_text()) == info
