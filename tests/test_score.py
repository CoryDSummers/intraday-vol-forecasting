"""Tests for ivol/eval/score.py (the unified scorer), on synthetic data with known answers."""

import json

import numpy as np
import pandas as pd
import pytest

from ivol.eval import score as S


def test_qlike_zero_at_truth_and_positive_elsewhere():
    y = np.array([-1.0, 0.0, 2.0])
    assert np.allclose(S.qlike(y, y), 0)
    assert (S.qlike(y, y + 0.3) > 0).all() and (S.qlike(y, y - 0.3) > 0).all()
    assert S.qlike(0.0, -0.3) > S.qlike(0.0, 0.3)       # under-prediction costs more


def test_long_run_var_matches_variance_with_zero_lags():
    x = np.random.default_rng(0).normal(size=500)
    assert S.long_run_var(x, 0) == pytest.approx(x.var())


def test_dm_detects_a_real_gap_and_not_a_null():
    rng = np.random.default_rng(1)
    gap = rng.normal(-0.3, 1.0, 400)
    null = rng.normal(0.0, 1.0, 400)
    assert S.dm_test(gap)["p"] < 1e-4 and S.dm_test(gap)["stat"] < 0
    assert S.dm_test(null)["p"] > 0.05


def test_dm_null_rejection_rate_near_alpha_with_ar1_days():
    rng = np.random.default_rng(2)
    rej = 0
    for _ in range(400):
        e = rng.normal(size=300)
        d = np.empty(300)
        d[0] = e[0]
        for t in range(1, 300):                         # autocorrelated, like volatility-driven loss gaps
            d[t] = 0.4 * d[t - 1] + e[t]
        rej += S.dm_test(d)["p"] < 0.05
    assert 0.02 < rej / 400 < 0.10


def test_holm_known_values():
    adj = S.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj["a"] == pytest.approx(0.03)
    assert adj["c"] == pytest.approx(0.06)
    assert adj["b"] == pytest.approx(0.06)               # monotone: never below the previous step
    assert S.holm({"x": 0.9, "y": 0.8})["x"] == 1.0


def test_block_indices_shape_and_range():
    idx = S.block_indices(37, 5, 10, np.random.default_rng(0))
    assert idx.shape == (10, 37) and idx.min() >= 0 and idx.max() < 37


def test_mcs_keeps_the_best_and_drops_a_clearly_worse_model():
    rng = np.random.default_rng(3)
    T = 300
    common = rng.normal(0.15, 0.03, T)                   # shared market component
    L = pd.DataFrame({"good": common + rng.normal(0, 0.005, T),
                      "same": common + rng.normal(0, 0.005, T),
                      "bad": common + 0.01 + rng.normal(0, 0.005, T)})
    out = S.mcs(L, alpha=0.10, n_boot=500)
    assert "bad" not in out["set"] and "good" in out["set"]
    assert out["pvalues"]["bad"] < 0.10


def _synthetic(tmp_path, days=60, tickers=8, gap=0.25):
    """Targets and a store where model ``good`` is closer to y than ``base``; ``tie`` equals ``base`` in law."""
    rng = np.random.default_rng(4)
    dates = pd.bdate_range("2026-11-02", periods=days)
    rows = []
    for d in dates:
        shock = rng.normal(0, 0.5)
        for k in range(tickers):
            for b in range(13):
                ts = pd.Timestamp(d.date()).tz_localize("America/New_York") + pd.Timedelta(hours=9.5, minutes=30 * b)
                rows.append((f"T{k}", ts, d, b, "stock" if k < 6 else "heldout9", "F6", shock + rng.normal(0, 0.5)))
    tg = pd.DataFrame(rows, columns=S.TARGET_COLS)
    store = tmp_path / "store"
    store.mkdir()
    for m, noise in [("base", 0.6), ("good", 0.6 - gap), ("tie", 0.6)]:
        nseed = 1 if m == "base" else 3
        parts = []
        for s in range(nseed):
            f = tg["y"].to_numpy() + rng.normal(0, noise, len(tg)) * np.sqrt(nseed)
            parts.append(pd.DataFrame(dict(model=m, seed=s, fold="F6", ticker=tg["ticker"], timestamp=tg["ts"],
                                           forecast=f)))
        pd.concat(parts).to_parquet(store / f"{m}.parquet")
    return tg, store


def test_score_end_to_end(tmp_path):
    tg, store = _synthetic(tmp_path)
    cfg = dict(models=["base", "good", "tie"], groups=["stock", "heldout9"],
               primary=[dict(a="good", b="base"), dict(a="tie", b="base")],
               secondary=[dict(a="good", b="base", group="heldout9")], n_boot=300)
    res = S.score(cfg, tg, S.load_store(store, cfg["models"]))
    assert res["rows_scored"] == len(tg) and res["seeds"] == {"base": 1, "good": 3, "tie": 3}
    c = {(r["a"], r["b"], r["group"]): r for r in res["comparisons"]}
    good = c[("good", "base", "stock")]
    assert good["diff"] < 0 and good["hi"] < 0 and good["pass"]
    assert not c[("tie", "base", "stock")]["pass"]
    assert not c[("good", "base", "heldout9")]["pass"]  # secondary rows never "pass"
    assert good["p_holm"] >= good["dm_p"]
    assert "good" in res["mcs"]["stock"]["set"]


def test_score_uses_only_rows_every_model_covers(tmp_path):
    tg, store = _synthetic(tmp_path, days=10)
    df = pd.read_parquet(store / "good.parquet")
    df[df["ticker"] != "T0"].to_parquet(store / "good.parquet")
    cfg = dict(models=["base", "good"], groups=["stock"], primary=[dict(a="good", b="base")], n_boot=100)
    res = S.score(cfg, tg, S.load_store(store, cfg["models"]))
    assert res["rows_dropped_uncovered"] == (tg["ticker"] == "T0").sum()


def test_load_store_fails_on_missing_model_and_duplicates(tmp_path):
    tg, store = _synthetic(tmp_path, days=3)
    with pytest.raises(KeyError):
        S.load_store(store, ["base", "nope"])
    df = pd.read_parquet(store / "base.parquet")
    pd.concat([df, df.head(5)]).to_parquet(store / "base.parquet")
    with pytest.raises(ValueError, match="duplicate"):
        S.load_store(store, ["base"])


def test_cli_writes_outputs(tmp_path):
    tg, store = _synthetic(tmp_path, days=15)
    tpath = tmp_path / "targets.parquet"
    tg.to_parquet(tpath)
    cfg = dict(models=["base", "good"], groups=["stock"], folds=["F6"], primary=[dict(a="good", b="base")],
               n_boot=100)
    cpath = tmp_path / "cfg.json"
    cpath.write_text(json.dumps(cfg))
    S.main(["--config", str(cpath), "--targets", str(tpath), "--store", str(store), "--out", str(tmp_path / "o")])
    out = json.loads((tmp_path / "o" / "summary.json").read_text())
    assert out["comparisons"][0]["pass"]
    for t in ("level", "comparisons", "by_bucket"):
        assert (tmp_path / "o" / "tables" / f"{t}.csv").exists()


def test_store_accepts_several_dirs_and_globs(tmp_path):
    """--store takes directories and glob patterns; a pattern skips other parquet files in the same folder."""
    a, b = tmp_path / "har", tmp_path / "net"
    a.mkdir(); b.mkdir()
    row = dict(seed=0, fold="F3", ticker="AAPL", timestamp=pd.Timestamp("2025-01-02 10:00", tz="America/New_York"),
               forecast=-10.0)
    pd.DataFrame([dict(model="har", **row)]).to_parquet(a / "forecasts_har.parquet")
    pd.DataFrame({"x": [1]}).to_parquet(a / "features.parquet")              # not a store file
    pd.DataFrame([dict(model="net", **row)]).to_parquet(b / "net.parquet")
    out = S.load_store([str(a / "forecasts_*.parquet"), b], ["har", "net"])
    assert set(out) == {"har", "net"}
    with pytest.raises(FileNotFoundError):
        S.store_files(str(a / "nothing_*.parquet"))
