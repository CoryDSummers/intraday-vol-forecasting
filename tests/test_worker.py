"""Tests for the training worker (ivol/train/worker.py) on a tiny synthetic cache (CPU, seconds).

Run from the repo root:   ../venv/bin/python -m pytest tests/test_worker.py

The cache has the layout cell dp04cach writes (X_eval.npy, fold_<F>.pt, val_<F>.parquet, run_cfg.json), with ptcn's
real stored settings and a few hundred rows. Checked:
- both twins (EMA under the plain name, raw as <model>_raw) land in the forecast store in exactly score.STORE_COLS,
  tz-aware, one row per val row, and score.load_store reads them back;
- a rerun skips finished seeds and leaves their files untouched (resume); a missing file means "not done";
- the locked fold is refused before the freeze, edited settings are refused, a wrong dense-channel layout is refused,
  and a short (--max-epochs) run can't write into the real output folder;
- the log's per-group QLIKE sums equal the QLIKE of the stored forecasts;
- ladder rungs (apply_rung): a rung with nothing dropped and the cached base changes nothing; dropped channels and
  context columns end up exactly 0; the base swap re-standardizes the context's base column; a rung may never drop
  the dense-target channels; a rung trains end to end and records itself in the saved model.
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import pytest
import torch

from ivol.eval import score
from ivol.models import registry
from ivol.train import worker

N_VARS, N_CTX, LOOKBACK = 16, 34, 390
ROWS_PER_TICKER = 1200
TICKERS = {"AAA": "stock", "QQQ": "heldout9"}
SPLIT_ROWS = dict(train=96, es=40, val=48)
SEEDS = [0, 1]
# the real layout (cell dp01load): the dense targets read 0, 5, 6; the ladder rungs drop channels by name
CHANNELS = ["ret_vol", "abs_ret_vol", "range_vol", "gap_vol", "rel_log_volume", "filled", "new_day",
            "tod_sin1", "tod_cos1", "tod_sin2", "tod_cos2",
            "spy_ret_vol", "spy_abs_ret_vol", "spy_range_vol", "spy_gap_vol", "spy_rel_log_volume"]
CTX_COLS = ["base", "base_vol", "D", "lag_b", "lag_d", "lag_w", "lag_m", "spy_b", "spy_d", "spy_w", "spy_m"]
FLAG_COLS = registry.CALENDAR_FLAGS + registry.EARNINGS_FLAGS
assert len(CHANNELS) == N_VARS and len(CTX_COLS) + len(FLAG_COLS) + 13 == N_CTX


def _split(rng, n):
    """n origin rows of one split, alternating between the two tickers' minute blocks."""
    tick = np.arange(n) % len(TICKERS)
    first = tick * ROWS_PER_TICKER + LOOKBACK - 1
    grow = first + rng.integers(0, ROWS_PER_TICKER - LOOKBACK, n)
    y = rng.normal(-9.0, 1.0, n)
    return dict(grow=torch.as_tensor(grow, dtype=torch.long), ctx=torch.as_tensor(rng.normal(size=(n, N_CTX)), dtype=torch.float32),
                base=torch.as_tensor(y + rng.normal(0, 0.5, n), dtype=torch.float32),
                y=torch.as_tensor(y, dtype=torch.float32), n=n), tick


def make_cache(path, **config_overrides):
    """A cache folder in dp04cach's format; returns its path. config_overrides go into run_cfg['config']."""
    path.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    np.save(path / "X_eval.npy", rng.normal(size=(len(TICKERS) * ROWS_PER_TICKER, N_VARS)).astype(np.float16))
    fold = dict(name="F3", n_ctx=N_CTX, ctx_mu={c: 0.0 for c in CTX_COLS}, ctx_sd={c: 1.0 for c in CTX_COLS},
                rung_base_stats={})
    for split, n in SPLIT_ROWS.items():
        fold[split], tick = _split(rng, n)
        # the ladder's residual bases (dp03harf): the cached base plus noise, one per rung base
        fold[split]["bases"] = {name: fold[split]["base"] + torch.as_tensor(rng.normal(0, 0.3, n), dtype=torch.float32)
                                for name in registry.RUNG_BASES}
    for name in registry.RUNG_BASES:
        train_base = fold["train"]["bases"][name].double()
        fold["rung_base_stats"][name] = dict(mu=float(train_base.mean()), sd=float(train_base.std()))
        if split == "val":
            names = np.array(list(TICKERS))[tick]
            # unique (ticker, ts): every row gets its own half hour
            ts = pd.date_range("2025-06-02 10:00", periods=n, freq="30min", tz="America/New_York")
            pd.DataFrame(dict(ticker=names, ts=ts, bucket=np.arange(n) % 13,
                              group=[TICKERS[t] for t in names])).to_parquet(path / "val_F3.parquet", index=False)
    torch.save(fold, path / "fold_F3.pt")
    config = dict(test_folds=["F6"], frozen=False, grad_clip=1.0,
                  train_config=dict(samples_per_epoch=64, max_epochs=1, patience=1, ema_halflife=0.5, seeds=SEEDS),
                  sched_config=dict(threads_per_worker=1))
    config.update(config_overrides)
    run_cfg = dict(pass_="dev", folds=["F3"], n_vars=N_VARS, n_ctx=N_CTX, out_dir=str(path / "out"), git_sha=None,
                   config=config, models=["ptcn", "ptcn_dense", "pd_lags"],
                   hp={m: registry.load_hp(m) for m in ("ptcn", "ptcn_dense", "pd_lags")}, lookback=LOOKBACK,
                   base="hard_ce", meta=dict(ctx_cols=CTX_COLS, flag_cols=FLAG_COLS, base_col="har_d_ce_base", channels=CHANNELS, train_stocks=1,
                             tick_order=list(TICKERS), n_keep=ROWS_PER_TICKER, fold_dates={"F3": {}}))
    (path / "run_cfg.json").write_text(json.dumps(run_cfg))
    return path


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """One finished ptcn job (2 seeds, 1 epoch) shared by the read-only tests."""
    cache = make_cache(tmp_path_factory.mktemp("cache"))
    rc = worker.main(["--cache", str(cache), "--model", "ptcn", "--fold", "F3", "--device", "cpu"])
    assert rc == 0
    return cache, cache / "out"


def _val(cache):
    fold = torch.load(cache / "fold_F3.pt", weights_only=False)
    return fold["val"], pd.read_parquet(cache / "val_F3.parquet")


# ----------------------------------------------------------------------------------------------- outputs
def test_both_twins_in_store_schema(trained):
    cache, out = trained
    val, val_frame = _val(cache)
    for twin in worker.twin_names("ptcn"):
        for seed in SEEDS:
            frame = pd.read_parquet(worker.store_path(out, twin, "F3", seed))
            assert list(frame.columns) == score.STORE_COLS
            assert len(frame) == val["n"] and not frame.duplicated(["ticker", "timestamp"]).any()
            assert pd.DatetimeIndex(frame["timestamp"]).tz is not None
            assert (frame["model"] == twin).all() and (frame["seed"] == seed).all() and (frame["fold"] == "F3").all()
            assert np.isfinite(frame["forecast"]).all()
            assert (frame["ticker"].to_numpy() == val_frame["ticker"].to_numpy()).all()
            assert worker.model_path(out, twin, "F3", seed).is_file()
    assert worker.twin_names("ptcn") == ["ptcn", "ptcn_raw"]
    assert worker.job_done(out, "ptcn", "F3", SEEDS)
    assert json.loads(worker.status_path(cache, "final:ptcn:F3").read_text())["state"] == "done"
    assert not list(out.rglob("*.tmp")), "temporary files left behind"


def test_scorer_reads_the_store(trained):
    cache, out = trained
    val, _ = _val(cache)
    loaded = score.load_store(out / "store", ["ptcn", "ptcn_raw"])
    for twin in ("ptcn", "ptcn_raw"):
        assert len(loaded[twin]) == val["n"] and (loaded[twin]["n_seeds"] == len(SEEDS)).all()


def test_log_group_sums_match_the_store(trained):
    cache, out = trained
    val, val_frame = _val(cache)
    for twin in worker.twin_names("ptcn"):
        frame = pd.read_parquet(worker.store_path(out, twin, "F3", 0))
        loss = score.qlike(val["y"].double().numpy(), frame["forecast"].to_numpy(np.float64))
        logged = json.loads(worker.log_path(out, twin, "F3", 0).read_text())["val_qlike"]
        for group in ("stock", "heldout9"):
            mask = (val_frame["group"] == group).to_numpy()
            assert logged[group]["n"] == int(mask.sum())
            assert logged[group]["sum"] == pytest.approx(loss[mask].sum(), rel=1e-4)
        assert logged["etf_other"]["n"] == 0


def test_ema_and_raw_are_different_weights(trained):
    _, out = trained
    ema = pd.read_parquet(worker.store_path(out, "ptcn", "F3", 0))["forecast"].to_numpy()
    raw = pd.read_parquet(worker.store_path(out, "ptcn_raw", "F3", 0))["forecast"].to_numpy()
    assert not np.array_equal(ema, raw)


# ------------------------------------------------------------------------------------------------ resume
def test_rerun_skips_finished_seeds(trained, capsys):
    cache, out = trained
    files = sorted(p for p in out.rglob("*") if p.is_file())
    stamps = {p: p.stat().st_mtime_ns for p in files}
    assert worker.main(["--cache", str(cache), "--model", "ptcn", "--fold", "F3", "--device", "cpu"]) == 0
    assert "seeds to do: []" in capsys.readouterr().out
    assert {p: p.stat().st_mtime_ns for p in files} == stamps


def test_a_missing_file_means_not_done(trained):
    _, out = trained
    for path_of in (worker.store_path, worker.model_path, worker.log_path):
        path = path_of(out, "ptcn_raw", "F3", 1)
        moved = path.with_name(path.name + ".away")
        os.replace(path, moved)
        try:
            assert not worker.run_done(out, "ptcn", "F3", 1)
            assert worker.run_done(out, "ptcn", "F3", 0)
        finally:
            os.replace(moved, path)
    assert worker.run_done(out, "ptcn", "F3", 1)


# ------------------------------------------------------------------------------------------------ guards
def _refused(cache, capsys, *extra, model="ptcn", fold="F3"):
    rc = worker.main(["--cache", str(cache), "--model", model, "--fold", fold, "--device", "cpu", *extra])
    return rc, capsys.readouterr().err


def test_locked_fold_refused_before_the_freeze(tmp_path, capsys):
    cache = make_cache(tmp_path)
    rc, err = _refused(cache, capsys, fold="F6")
    assert rc == 1 and "locked test fold" in err
    assert not (cache / "out").exists()
    assert json.loads(worker.status_path(cache, "final:ptcn:F6").read_text())["state"] == "failed"


def test_edited_settings_refused(tmp_path, capsys):
    cache = make_cache(tmp_path)
    run_cfg = json.loads((cache / "run_cfg.json").read_text())
    run_cfg["hp"]["ptcn"]["lr"] *= 2
    (cache / "run_cfg.json").write_text(json.dumps(run_cfg))
    rc, err = _refused(cache, capsys)
    assert rc == 1 and "differ from configs/hp" in err


def test_wrong_dense_channels_refused(tmp_path, capsys):
    cache = make_cache(tmp_path)
    run_cfg = json.loads((cache / "run_cfg.json").read_text())
    run_cfg["meta"]["channels"][5], run_cfg["meta"]["channels"][6] = "new_day", "filled"
    (cache / "run_cfg.json").write_text(json.dumps(run_cfg))
    rc, err = _refused(cache, capsys, model="ptcn_dense")
    assert rc == 1 and "wrong channels" in err


def test_short_runs_need_their_own_output_folder(tmp_path, capsys):
    cache = make_cache(tmp_path)
    rc, err = _refused(cache, capsys, "--max-epochs", "1")
    assert rc == 1 and "separate --out" in err
    rc, _ = _refused(cache, capsys, "--max-epochs", "1", "--seeds", "0", "--out", str(tmp_path / "smoke"))
    assert rc == 0 and worker.run_done(tmp_path / "smoke", "ptcn", "F3", 0)
    assert not (cache / "out").exists()


# ------------------------------------------------------------------------------------------ ladder rungs
def _loaded(cache):
    """(X, fold, meta) as run_job holds them before training."""
    X = torch.as_tensor(np.load(cache / "X_eval.npy"))
    fold = torch.load(cache / "fold_F3.pt", weights_only=False)
    meta = json.loads((cache / "run_cfg.json").read_text())["meta"]
    return X, fold, meta


def test_ladder_registry_mirrors_the_har_ladder():
    assert registry.LADDER_ORDER == ["pd_lags", "pd_lags_d", "pd_spy", "pd_cal", "pd_ce", "ptcn_dense"]
    assert list(registry.LADDER_HAR_MIRROR.values()) == ["har_lags", "har_lags_d", "har_d", "har_d_cal", "har_d_ce",
                                                         "har_d_ce_v"]
    for name in registry.LADDER_RUNGS:          # exactly ptcn_dense apart from the inputs
        spec = registry.MODEL_SPECS[name]
        for key in ("build", "hp_file", "hp_override", "trainer", "window_extra"):
            assert spec[key] == registry.MODEL_SPECS["ptcn_dense"][key]
        assert registry.load_hp(name) == registry.load_hp("ptcn_dense")
    assert registry.rung("ptcn_dense") is None
    # cumulative: each rung drops a subset of what the rung below it drops
    for lower, upper in zip(registry.LADDER_ORDER[:-2], registry.LADDER_ORDER[1:-1]):
        for key in ("drop_channels", "drop_context"):
            assert set(registry.rung(upper)[key]) <= set(registry.rung(lower)[key])


def test_rung_with_nothing_dropped_changes_nothing(tmp_path):
    X, fold, meta = _loaded(make_cache(tmp_path))
    X0, fold0 = X.clone(), {s: {k: v.clone() for k, v in fold[s].items() if torch.is_tensor(v)} for s in SPLIT_ROWS}
    worker.apply_rung(X, fold, dict(base=registry.FULL_BASE, drop_channels=[], drop_context=[]), meta)
    assert torch.equal(X, X0)
    for split in SPLIT_ROWS:
        for key, value in fold0[split].items():
            assert torch.equal(fold[split][key], value), (split, key)


def test_rung_zeroes_inputs_and_swaps_the_base(tmp_path):
    X, fold, meta = _loaded(make_cache(tmp_path))
    X0, fold0 = X.clone(), torch.load(tmp_path / "fold_F3.pt", weights_only=False)
    rung = registry.rung("pd_lags")
    worker.apply_rung(X, fold, rung, meta)
    names = CTX_COLS + FLAG_COLS
    dropped_ch = [CHANNELS.index(c) for c in rung["drop_channels"]]
    kept_ch = [i for i in range(N_VARS) if i not in dropped_ch]
    assert (X[:, dropped_ch] == 0).all() and torch.equal(X[:, kept_ch], X0[:, kept_ch])
    stats = fold["rung_base_stats"]["har_lags"]
    for split in SPLIT_ROWS:
        ctx, ctx0 = fold[split]["ctx"], fold0[split]["ctx"]
        dropped = [names.index(c) for c in rung["drop_context"]]
        assert (ctx[:, dropped] == 0).all()
        assert torch.equal(fold[split]["base"], fold0[split]["bases"]["har_lags"])
        expected = ((fold0[split]["bases"]["har_lags"].double() - stats["mu"]) / stats["sd"]).float()
        assert torch.allclose(ctx[:, names.index("base")], expected)
        untouched = [i for i in range(N_CTX) if i not in dropped and i != names.index("base")]
        assert torch.equal(ctx[:, untouched], ctx0[:, untouched])          # incl. the bucket one-hot
        assert torch.equal(fold[split]["y"], fold0[split]["y"]) and torch.equal(fold[split]["grow"], fold0[split]["grow"])
    assert fold["ctx_mu"]["base"] == stats["mu"] and fold["ctx_sd"]["base"] == stats["sd"]


def test_rung_may_not_drop_the_dense_channels(tmp_path):
    X, fold, meta = _loaded(make_cache(tmp_path))
    with pytest.raises(ValueError, match="must keep"):
        worker.apply_rung(X, fold, dict(base=registry.FULL_BASE, drop_channels=["filled"], drop_context=[]), meta)
    with pytest.raises(KeyError, match="doesn't have"):
        worker.apply_rung(X, fold, dict(base=registry.FULL_BASE, drop_channels=["nope"], drop_context=[]), meta)
    del fold["rung_base_stats"]
    with pytest.raises(KeyError, match="rebuild"):
        worker.apply_rung(X, fold, dict(base="har_lags", drop_channels=[], drop_context=[]), meta)


def test_rung_trains_end_to_end(tmp_path):
    from ivol.exploration.BasicMRMamba3 import mr_pipeline as mp
    cache = make_cache(tmp_path)
    assert worker.main(["--cache", str(cache), "--model", "pd_lags", "--fold", "F3", "--device", "cpu",
                        "--seeds", "0"]) == 0
    out = cache / "out"
    assert worker.run_done(out, "pd_lags", "F3", 0)
    frame = pd.read_parquet(worker.store_path(out, "pd_lags", "F3", 0))
    assert (frame["model"] == "pd_lags").all() and np.isfinite(frame["forecast"]).all()
    _, saved = mp.load_model(str(worker.model_path(out, "pd_lags", "F3", 0)), torch.device("cpu"), None)
    assert saved["rung"]["base"] == "har_lags" and "spy_ret_vol" in saved["rung"]["drop_channels"]


def test_rung_refused_on_the_test_fold(tmp_path, capsys):
    cache = make_cache(tmp_path, frozen=True)
    rc, err = _refused(cache, capsys, model="pd_lags", fold="F6")
    assert rc == 1 and "dev only" in err
