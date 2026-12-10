"""Tests for ivol/eval/figures.py on a small synthetic forecast store (CPU, a few seconds).

Run from the repo root:   ../venv/bin/python -m pytest tests/test_figures.py

Checked:
- make_all writes every figure as PNG and PDF from the scorer's own output folder, plus regime.csv and seeds.csv;
- the seed table's ensemble row is the QLIKE of the seed-mean forecast, i.e. the number the scorer reports;
- the regime split puts every day in exactly one tercile, and the figure models keep one style each.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ivol.eval import figures
from ivol.eval import score as scorer

TICKERS = {"AAA": "stock", "BBB": "stock", "QQQ": "heldout9"}
DAYS = pd.bdate_range("2025-03-03", periods=30)
SEEDS = [0, 1, 2]


def _targets() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for day in DAYS:
        for bucket, origin in enumerate(figures.ORIGIN_LABELS):
            ts = pd.Timestamp(f"{day.date()} {origin}", tz="America/New_York")
            for ticker, group in TICKERS.items():
                rows.append(dict(ticker=ticker, ts=ts, date=day, bucket=bucket, group=group, fold="F3",
                                 y=-11 + 0.3 * rng.standard_normal()))
    return pd.DataFrame(rows)


def _store(targets: pd.DataFrame, tmp_path):
    """har_x: one seed; net_x: three seeds, each a noisy copy of y."""
    rng = np.random.default_rng(1)
    store = tmp_path / "store"
    store.mkdir()
    base = targets[["ticker", "ts", "fold"]].rename(columns={"ts": "timestamp"})
    pd.DataFrame(dict(model="har_x", seed=0, **base, forecast=targets["y"] + 0.4 * rng.standard_normal(len(targets)))
                 )[scorer.STORE_COLS].to_parquet(store / "har_x.parquet", index=False)
    for seed in SEEDS:
        forecast = targets["y"] + 0.3 * rng.standard_normal(len(targets))
        pd.DataFrame(dict(model="net_x", seed=seed, **base, forecast=forecast)
                     )[scorer.STORE_COLS].to_parquet(store / f"net_x_s{seed}.parquet", index=False)
    return store


@pytest.fixture(scope="module")
def scored(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("figs")
    targets = _targets()
    store = _store(targets, tmp_path)
    config = dict(folds=["F3"], groups=["stock", "heldout9"], models=["har_x", "net_x"], n_boot=50,
                  primary=[], secondary=[dict(a="net_x", b="har_x", group="stock")], mcs_groups=["stock"])
    scorer.run(config, targets, store, tmp_path / "score", verbose=False)
    return tmp_path, targets, store


def test_make_all_writes_every_figure(scored):
    tmp_path, targets, store = scored
    out = tmp_path / "figures"
    written = figures.make_all(tmp_path / "score", targets, store, ["har_x", "net_x"], "har_x", out,
                               seed_models=["net_x"])
    assert set(written) == {"level", "by_bucket", "comparisons", "cumulative", "regime", "seeds"}
    for paths in written.values():
        assert [p.suffix for p in paths] == [".png", ".pdf"]
        assert all(p.is_file() and p.stat().st_size > 1000 for p in paths)
    assert (out / "regime.csv").is_file() and (out / "seeds.csv").is_file()


def test_reference_must_be_a_figure_model(scored):
    tmp_path, targets, store = scored
    with pytest.raises(ValueError, match="reference"):
        figures.make_all(tmp_path / "score", targets, store, ["net_x"], "har_x", tmp_path / "bad")


def test_seed_ensemble_matches_the_scorer(scored):
    tmp_path, targets, store = scored
    seeds = figures.seed_scores(targets, store, ["net_x"])
    assert sorted(seeds["seed"]) == [-1] + SEEDS
    level = pd.read_csv(tmp_path / "score" / "tables" / "level.csv")
    scorer_value = level.query("group == 'stock' and model == 'net_x'")["loss"].item()
    assert seeds.query("seed == -1")["loss"].item() == pytest.approx(scorer_value, rel=1e-9)
    # averaging in log space beats the typical single seed here (independent noise)
    assert seeds.query("seed == -1")["loss"].item() < seeds.query("seed >= 0")["loss"].mean()


def test_regime_terciles_cover_every_day(scored):
    _, targets, store = scored
    rows = figures.aligned_rows(targets, store, ["har_x", "net_x"])
    table = figures.regime_table(rows, ["har_x", "net_x"])
    assert list(table.index) == ["low", "mid", "high"]
    assert table["days"].sum() == len(DAYS)


def test_styles_are_distinct_for_six_models():
    styles = figures.model_styles([f"m{i}" for i in range(6)])
    keys = {(s["color"], s["linestyle"], s["marker"]) for s in styles.values()}
    assert len(keys) == 6
