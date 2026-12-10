"""Training worker: trains ONE (model, fold) job, all its seeds, in its own process (processing.ipynb section 5).

    python -m ivol.train.worker --cache /content/vol_cache/dev --model ptcn_dense --fold F3

Pipeline code (drafted by Claude, reviewed by Cory), adapted from exploration/BasicMRMamba3/mr_worker.py
(`run_final` and `main`). The GPU scheduler (ivol/exploration/BasicAltArch/gpu_scheduler.py) runs several of these
processes at once so they share one GPU. Each process sets its own seed per run, so sharing the GPU doesn't change
which seed a run uses.

Everything comes from the cache the notebook wrote (cell dp04cach):
    <cache>/X_eval.npy           every ticker's minute array (fp16)
    <cache>/fold_<F>.pt          train / es / val tensors (row index, context, base, y)
    <cache>/val_<F>.parquet      the val rows' ticker, ts, bucket, group (same order as the val tensors)
    <cache>/run_cfg.json         settings, model hyperparameters, metadata

Per seed, one train_mr run gives two "twins": the EMA weights (the headline, stored under the plain model name)
and the raw weights (stored as <model>_raw). For each twin it writes
    <out>/store/<twin>_<fold>_s<seed>.parquet   forecast store: model, seed, fold, ticker, timestamp, forecast
    <out>/models/<twin>_<fold>_s<seed>.pt       the trained weights + everything needed to rebuild the model
    <out>/logs/<twin>_<fold>_s<seed>.json       early-stopping history and the val QLIKE sum / rows per group
Every file is written under a temporary name and renamed, so a killed worker never leaves a file that looks done.
A seed whose files all exist is skipped: rerunning a job resumes it.

A ladder rung (registry.LADDER_RUNGS: pd_lags ... pd_ce, the dev-only information ladder) is ptcn_dense trained on
fewer inputs: apply_rung zeroes the rung's dropped channels and context columns and swaps in its residual base before
training. The saved model's metadata records the rung.

The scheduler contract is mr_worker's: exit 0 = done, 3 = CUDA out of memory (the scheduler reruns the job alone),
1 = any other error. A status JSON in <cache>/status/ records the peak GPU memory.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ivol.eval.score import STORE_COLS
from ivol.exploration.BasicMRMamba3 import mr_pipeline as mp
from ivol.models import registry

OOM_EXIT = 3
TWIN_SUFFIX = {"ema": "", "raw": "_raw"}      # the EMA twin keeps the plain name: it is the headline forecast
GROUPS = ("stock", "heldout9", "etf_other")


def log(*parts):
    print(time.strftime("%H:%M:%S"), *parts, flush=True)


# ----------------------------------------------------------------------------------------------- file paths
def twin_names(model: str) -> list[str]:
    """['ptcn_dense', 'ptcn_dense_raw'] for model 'ptcn_dense'."""
    return [model + suffix for suffix in TWIN_SUFFIX.values()]


def store_path(out, twin, fold, seed) -> Path:
    return Path(out) / "store" / f"{twin}_{fold}_s{seed}.parquet"


def model_path(out, twin, fold, seed) -> Path:
    return Path(out) / "models" / f"{twin}_{fold}_s{seed}.pt"


def log_path(out, twin, fold, seed) -> Path:
    return Path(out) / "logs" / f"{twin}_{fold}_s{seed}.json"


def run_done(out, model, fold, seed) -> bool:
    """True when both twins of this seed have their forecasts, weights and log on disk."""
    return all(path(out, twin, fold, seed).is_file()
               for twin in twin_names(model) for path in (store_path, model_path, log_path))


def job_done(out, model, fold, seeds) -> bool:
    """The scheduler's is_done: every seed of (model, fold) is finished."""
    return all(run_done(out, model, fold, seed) for seed in seeds)


def status_path(cache, name) -> Path:
    return Path(cache) / "status" / (name.replace(":", "__") + ".json")


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str))
    os.replace(tmp, path)


def _write_parquet(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    frame.to_parquet(tmp, index=False)
    os.replace(tmp, path)


# --------------------------------------------------------------------------------------------------- guards
def check_fold_allowed(config: dict, fold: str) -> None:
    """The locked-test guard: a test fold (F6) trains only after the freeze commit (the notebook's FROZEN)."""
    if fold in config.get("test_folds", []) and not config.get("frozen", False):
        raise RuntimeError(f"{fold} is a locked test fold: it can only be trained after the freeze (FROZEN = True)")


def check_settings(run_cfg: dict, model: str) -> dict:
    """The model's settings in run_cfg.json must be exactly its configs/hp file (+ the registry's override)."""
    if model not in run_cfg["hp"]:
        raise KeyError(f"{model} has no settings in run_cfg.json (models there: {sorted(run_cfg['hp'])})")
    cached = json.loads(json.dumps(run_cfg["hp"][model]))
    stored = json.loads(json.dumps(registry.load_hp(model)))
    if cached != stored:
        raise ValueError(f"{model}: the settings in run_cfg.json differ from configs/hp: {cached} vs. {stored}")
    return run_cfg["hp"][model]


def check_dense_channels(run_cfg: dict) -> None:
    """The dense targets read three minute channels by index; refuse to train if the cached layout differs."""
    from ivol.exploration.BasicMRMamba3.mr_mamba3 import FILLED_IDX, NEW_DAY_IDX, RET_IDX
    channels = run_cfg["meta"]["channels"]
    wanted = {RET_IDX: "ret_vol", FILLED_IDX: "filled", NEW_DAY_IDX: "new_day"}
    wrong = {i: (channels[i] if i < len(channels) else None, name) for i, name in wanted.items()
             if i >= len(channels) or channels[i] != name}
    if wrong:
        raise ValueError(f"dense targets read the wrong channels (index: (found, expected)): {wrong}")


def check_val_frame(val_frame: pd.DataFrame, n_rows: int, fold: str) -> None:
    if len(val_frame) != n_rows:
        raise ValueError(f"{fold}: val_{fold}.parquet has {len(val_frame):,} rows, the val tensors {n_rows:,}")
    if pd.DatetimeIndex(val_frame["ts"]).tz is None:
        raise ValueError(f"{fold}: val timestamps are naive; the forecast store needs time-zone aware ones")
    if val_frame.duplicated(["ticker", "ts"]).any():
        raise ValueError(f"{fold}: duplicate (ticker, ts) rows in the val frame")


# ----------------------------------------------------------------------------------------- information ladder
def apply_rung(X: torch.Tensor, fold_data: dict, rung: dict, meta: dict) -> dict:
    """Turn the full inputs into one ladder rung's inputs, in place (registry.LADDER_RUNGS).

    - X (this process's own copy of the minute array): the dropped channels are set to 0.
    - Context, every split: the dropped columns are set to 0. A standardized column's 0 is its training mean and a
      flag's 0 is "off", so the column carries no information; n_ctx doesn't change, so the model is built as usual.
    - Residual base: unless the rung uses the cached base (registry.FULL_BASE), fold[split]['base'] becomes the
      rung's base (cached as fold[split]['bases'][name]) and the context's 'base' column is re-standardized with that
      base's training mean and sd (fold['rung_base_stats'][name]). ctx_mu / ctx_sd['base'] follow, so a saved model
      records the scaling it was trained with.
    The context layout is dp03harf's: [standardized ctx_cols, raw flag_cols, one-hot bucket (13)].
    Returns what was done, for the saved model's metadata.
    """
    channels, ctx_cols, flag_cols = meta["channels"], meta["ctx_cols"], meta["flag_cols"]
    context_names = ctx_cols + flag_cols
    bad = {name for name in rung["drop_channels"] if name in registry.NEVER_DROPPED_CHANNELS} | \
          {name for name in rung["drop_context"] if name in registry.NEVER_DROPPED_CONTEXT}
    if bad:
        raise ValueError(f"the rung drops inputs every rung must keep: {sorted(bad)}")
    unknown = [n for n in rung["drop_channels"] if n not in channels] + \
              [n for n in rung["drop_context"] if n not in context_names]
    if unknown:
        raise KeyError(f"the rung names inputs the cache doesn't have: {unknown}")
    channel_idx = [channels.index(name) for name in rung["drop_channels"]]
    context_idx = [context_names.index(name) for name in rung["drop_context"]]

    if channel_idx:
        X[:, channel_idx] = 0
    swap_base = rung["base"] != registry.FULL_BASE
    if swap_base:
        stats = fold_data.get("rung_base_stats", {}).get(rung["base"])
        if stats is None:
            raise KeyError(f"the cache has no residual base {rung['base']!r}: rebuild it (cell dp04cach)")
        base_col = ctx_cols.index("base")
    for split in ("train", "es", "val"):
        part = fold_data[split]
        ctx = part["ctx"].clone()
        if context_idx:
            ctx[:, context_idx] = 0
        if swap_base:
            base = part["bases"][rung["base"]].to(part["base"].device, part["base"].dtype)
            if not torch.isfinite(base).all():
                raise ValueError(f"{split}: non-finite values in the residual base {rung['base']}")
            part["base"] = base
            ctx[:, base_col] = ((base.double() - stats["mu"]) / stats["sd"]).to(ctx.dtype)
        part["ctx"] = ctx
    if swap_base:
        fold_data["ctx_mu"] = {**fold_data["ctx_mu"], "base": stats["mu"]}
        fold_data["ctx_sd"] = {**fold_data["ctx_sd"], "base": stats["sd"]}
    return dict(base=rung["base"], drop_channels=list(rung["drop_channels"]), drop_context=list(rung["drop_context"]))


# --------------------------------------------------------------------------------------------------- outputs
def store_frame(twin, seed, fold, val_frame, forecast: np.ndarray) -> pd.DataFrame:
    """One run's forecasts in the forecast-store schema (score.STORE_COLS)."""
    if not np.isfinite(forecast).all():
        raise ValueError(f"{twin} {fold} seed {seed}: {int((~np.isfinite(forecast)).sum())} non-finite forecasts")
    frame = pd.DataFrame({"model": twin, "seed": int(seed), "fold": fold,
                          "ticker": val_frame["ticker"].to_numpy(), "timestamp": val_frame["ts"].to_numpy(),
                          "forecast": forecast.astype(np.float32)})
    return frame[STORE_COLS]


def group_qlike(y: torch.Tensor, forecast: torch.Tensor, groups: np.ndarray) -> dict:
    """{group: {'sum': QLIKE summed over the group's rows, 'n': rows}}: sums, so seeds pool across folds."""
    loss = mp.qlike(y.float(), forecast.float()).double().cpu().numpy()
    finite = np.isfinite(loss)
    return {g: dict(sum=float(loss[(groups == g) & finite].sum()), n=int(((groups == g) & finite).sum()))
            for g in GROUPS}


# ------------------------------------------------------------------------------------------------------- run
def run_job(cache, model, fold, seeds, out, max_epochs, device, amp) -> None:
    run_cfg = json.loads((Path(cache) / "run_cfg.json").read_text())
    config, meta = run_cfg["config"], run_cfg["meta"]
    train_config = config["train_config"]
    check_fold_allowed(config, fold)
    if registry.rung(model) and fold in config.get("test_folds", []):
        raise RuntimeError(f"{model} is a ladder rung: the network ladder is dev only, never trained on {fold}")
    hp = check_settings(run_cfg, model)
    if hp.get("w_aux", 0) > 0:
        check_dense_channels(run_cfg)

    todo = [seed for seed in seeds if not run_done(out, model, fold, seed)]
    log(f"[{model} {fold}] seeds to do: {todo} of {list(seeds)} | out {out} | hp {hp}")
    if not todo:
        return

    registry.use_registry_in_train_mr()                    # train_mr / load_model build models by registry name
    trainer = registry.trainer(model)
    lookback = run_cfg["lookback"]
    X = mp.load_X(str(Path(cache) / "X_eval.npy"), device)
    batcher = mp.Batcher(X, [lookback])
    fold_data = mp.load_fold(str(cache), fold, device)
    val_frame = pd.read_parquet(Path(cache) / f"val_{fold}.parquet")
    val = fold_data["val"]
    check_val_frame(val_frame, val["n"], fold)
    groups = val_frame["group"].to_numpy()
    rung = registry.rung(model)
    rung_meta = apply_rung(X, fold_data, rung, meta) if rung else None   # a ladder rung: fewer inputs, its own base
    if rung_meta:
        log(f"ladder rung {model}: base {rung_meta['base']} | channels zeroed {rung_meta['drop_channels']} | "
            f"context zeroed {rung_meta['drop_context']}")
    log(f"{device} | autocast {amp} | X {tuple(X.shape)} | train {fold_data['train']['n']:,} | "
        f"es {fold_data['es']['n']:,} | val {val['n']:,} rows")

    for k, seed in enumerate(todo):
        start = time.time()
        log(f"  [{model} {fold} seed {seed}] raw + EMA twin from one run")
        raw_model, raw_best, raw_history, ema_model, ema_best, ema_history = trainer(
            batcher, fold_data, dict(kind=model, lookback=lookback), hp, seed, max_epochs,
            train_config["samples_per_epoch"], train_config["patience"], n_vars=run_cfg["n_vars"], amp=amp,
            grad_clip=config["grad_clip"], ema_halflife=train_config["ema_halflife"], verbose=True,
            track_ema=True, log=log)
        minutes = (time.time() - start) / 60
        for twin_kind, net, best_es, history in (("ema", ema_model, ema_best, ema_history),
                                                ("raw", raw_model, raw_best, raw_history)):
            twin = model + TWIN_SUFFIX[twin_kind]
            forecast = mp.predict(net, model, batcher, val, lookback)
            forecast_np = forecast.float().cpu().numpy()
            frame = store_frame(twin, seed, fold, val_frame, forecast_np)   # checks the forecasts are finite
            saved_meta = dict(experiment=twin, twin=twin_kind, kind=model, base=run_cfg["base"], lookback=lookback,
                              hp=dict(hp), fold=fold, seed=seed, best_es=best_es, epochs=len(history),
                              max_epochs=max_epochs, samples_per_epoch=train_config["samples_per_epoch"],
                              patience=train_config["patience"], ema_halflife=train_config["ema_halflife"],
                              n_ctx=fold_data["n_ctx"], n_vars=run_cfg["n_vars"], ctx_cols=meta["ctx_cols"],
                              flag_cols=meta["flag_cols"], ctx_mu=fold_data["ctx_mu"], ctx_sd=fold_data["ctx_sd"],
                              ctx_layout="[standardized ctx_cols, raw flag_cols, one-hot bucket (13)]",
                              base_col=meta["base_col"], channels=meta["channels"], rung=rung_meta,
                              fold_dates=meta["fold_dates"].get(fold), train_stocks=meta["train_stocks"],
                              git_sha=run_cfg.get("git_sha"), torch_version=torch.__version__,
                              saved=time.strftime("%Y-%m-%d %H:%M:%S"))
            path = mp.save_model(net, str(model_path(out, twin, fold, seed)), saved_meta)
            if k == 0:                                     # the saved file must reproduce these forecasts
                reloaded, _ = mp.load_model(path, device, amp)
                reloaded_forecast = mp.predict(reloaded, model, batcher, val, lookback).float().cpu().numpy()
                gap = float(np.abs(reloaded_forecast - forecast_np).max())
                if gap >= 2e-3:
                    raise RuntimeError(f"{path}: the reloaded model differs from the trained one (max {gap:.2e})")
                log(f"    reload check: {Path(path).name} matches (max diff {gap:.1e})")
                del reloaded
            _write_parquet(store_path(out, twin, fold, seed), frame)
            _write_json(log_path(out, twin, fold, seed),
                        dict(model=twin, twin=twin_kind, fold=fold, seed=seed, best_es=best_es, epochs=len(history),
                             max_epochs=max_epochs, minutes=minutes, history=history, hp=hp,
                             val_qlike=group_qlike(val["y"], forecast, groups), git_sha=run_cfg.get("git_sha")))
        log(f"    -> EMA: best es {ema_best:.4f} ({len(ema_history)} epochs) | raw: best es {raw_best:.4f} "
            f"({len(raw_history)} epochs) | {minutes:.1f} min")
        del raw_model, ema_model


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache", required=True, help="the cache folder the notebook wrote (holds run_cfg.json)")
    parser.add_argument("--model", required=True, choices=sorted(registry.MODEL_SPECS))
    parser.add_argument("--fold", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", help="default: run_cfg.json's train_config seeds")
    parser.add_argument("--out", help="output folder; default: run_cfg.json's out_dir. Smoke runs only.")
    parser.add_argument("--max-epochs", type=int, help="default: run_cfg.json's max_epochs. Smoke runs only.")
    parser.add_argument("--name", help="job name for the status file")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto",
                        help="auto = cuda when available (cpu for the tests, or a GPU torch has no kernels for)")
    args = parser.parse_args(argv)

    name = args.name or f"final:{args.model}:{args.fold}"
    status = status_path(args.cache, name)
    start = time.time()
    _write_json(status, dict(state="running", pid=os.getpid(), started=start))
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    amp = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else None

    def peak_gb():
        return torch.cuda.max_memory_reserved() / 1e9 if device.type == "cuda" else 0.0

    try:
        run_cfg = json.loads((Path(args.cache) / "run_cfg.json").read_text())
        config = run_cfg["config"]
        torch.set_num_threads(int(config.get("sched_config", {}).get("threads_per_worker", 2)))
        torch.backends.cudnn.benchmark = True
        out = Path(args.out or run_cfg["out_dir"])
        max_epochs = args.max_epochs or config["train_config"]["max_epochs"]
        if args.max_epochs and out.resolve() == Path(run_cfg["out_dir"]).resolve():
            raise ValueError("--max-epochs is for smoke runs: give a separate --out, so short runs never enter the store")
        seeds = args.seeds or config["train_config"]["seeds"]
        run_job(args.cache, args.model, args.fold, seeds, out, max_epochs, device, amp)
    except torch.cuda.OutOfMemoryError:
        traceback.print_exc()
        _write_json(status, dict(state="oom", peak_mem_gb=peak_gb(), minutes=(time.time() - start) / 60))
        return OOM_EXIT
    except Exception:
        traceback.print_exc()
        _write_json(status, dict(state="failed", peak_mem_gb=peak_gb(), minutes=(time.time() - start) / 60))
        return 1
    _write_json(status, dict(state="done", peak_mem_gb=peak_gb(), minutes=(time.time() - start) / 60))
    log(f"{name}: done in {(time.time() - start) / 60:.1f} min, peak GPU memory {peak_gb():.2f} GB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
