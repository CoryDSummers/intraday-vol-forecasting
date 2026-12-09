"""BasicAltArch: what the notebook and the worker processes share (scaffold, written by Claude at Cory's request).

The training loop, prediction, saving/loading and the attention profile are moved verbatim out of
BasicAttnTCN/basic_attn_tcn2.ipynb (cells 14, 18, 21, 23) into functions with explicit arguments, so the separate
worker processes (alt_worker.py) and the notebook run the same code. Logic unchanged:
  QLIKE loss, AdamW, gradient clipping, early stopping on the fold's es slice, Optuna pruning,
  dual raw/EMA tracking (EMA draws no random numbers, so the raw run is exactly a raw-only run).

The data side (minute arrays, origins, HAR fits per fold) stays in the notebook, which runs it ONCE and writes a cache:
  <cache>/run_cfg.json        settings, experiments, metadata for the saved models
  <cache>/X_eval.npy          (rows, 16) fp16, every ticker (eval folds)
  <cache>/X_tune.npy          (rows, 16) fp16, the 30 tuning stocks only (studies; 'grow' remapped)
  <cache>/fold_<F>.pt         {'train','es','val'}: CPU tensors grow / ctx / base / y + n, and n_ctx, ctx_mu, ctx_sd
  <cache>/val_<F>.parquet     ticker, ts, bucket, group of the val rows (eval folds)
"""

import copy
import json
import math
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from ivol.exploration.BasicAltArch.alt_arch import HAS_WEIGHTS, build_model
from ivol.exploration.BasicAttnTCN.attn_tcn import ema_decay, ema_update
from ivol.exploration.BasicMamba3.mamba3_fc import param_groups

# ----------------------------------------------------------------------------------------------- search spaces
# Shared axes: exactly v2's ptcn space. Trial 0 of every study = the TCN notebooks' default + the extras' defaults.
_TCN_DEFAULT = dict(lr=1e-3, hidden=64, kernel=3, dropout=0.1, weight_decay=1e-4, head_hidden=64, batch_size=512)
EXTRA_SPACE = {
    "gated":   {},
    "film":    dict(film_hidden=[32, 64]),
    "rnn":     dict(rnn=["gru", "lstm"], rnn_layers=[1, 2]),
    "mscale":  dict(scale_levels=[2, 3]),
    "vsn":     dict(d_embed=[8, 16, 32], vsn_hidden=[32, 64]),
    "xmkt":    dict(n_heads=[2, 4]),
    "dayattn": dict(attn_dim=[16, 32, 64], n_heads=[2, 4]),
    "ptcn":    {},
    "mattn":   dict(attn_dim=[16, 32, 64], n_heads=[2, 4]),
    # mscale variants (mscale_ext.py, Nov 8): mscale's space + the addition's axes
    "msmamba": dict(scale_levels=[2, 3], mamba_layers=[1, 2], d_state=[16, 32]),
    "msattn":  dict(scale_levels=[2, 3], n_heads=[2, 4], attn_dim=[16, 32]),
    "msbattn": dict(scale_levels=[2, 3], n_heads=[2, 4], attn_dim=[16, 32]),
}
DEFAULT_HP = {k: dict(_TCN_DEFAULT, **{p: v[0] if p not in ("rnn_layers",) else 2 for p, v in sp.items()})
              for k, sp in EXTRA_SPACE.items()}
DEFAULT_HP["mattn"].update(attn_dim=32, n_heads=2)            # v2's trial 0
DEFAULT_HP["dayattn"].update(attn_dim=32, n_heads=2)          # = mattn's trial 0, so the two studies start alike
DEFAULT_HP["vsn"].update(d_embed=16)
DEFAULT_HP["rnn"].pop("kernel")                               # the RNN has no kernel
# (h) tcnattn: the tcnmamba3 space (BasicTCNMamba3/basic_tcn_mamba3.ipynb) with n_attn_heads in place of d_state.
TCNATTN_SPACE = dict(head_hidden=[32, 64, 128], batch_size=[256, 512], hidden=[32, 64], kernel=[3, 5],
                     tcn_levels=[2, 3, 4], d_model=[64, 128], n_layers=[2, 4], n_attn_heads=[2, 4])
DEFAULT_HP["tcnattn"] = dict(lr=1e-3, dropout=0.1, weight_decay=1e-4, head_hidden=64, batch_size=512,
                             hidden=32, kernel=5, tcn_levels=3, d_model=64, n_layers=2, n_attn_heads=2)


def suggest(trial, kind):
    hp = dict(lr=trial.suggest_float("lr", 3e-4, 3e-3, log=True),
              dropout=trial.suggest_float("dropout", 0.0, 0.3),
              weight_decay=trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True))
    if kind == "tcnattn":
        hp.update({k: trial.suggest_categorical(k, v) for k, v in TCNATTN_SPACE.items()})
        return hp
    hp.update(head_hidden=trial.suggest_categorical("head_hidden", [32, 64, 128]),
              batch_size=trial.suggest_categorical("batch_size", [256, 512]),
              hidden=trial.suggest_categorical("hidden", [32, 64, 96]))
    if kind != "rnn":
        hp["kernel"] = trial.suggest_categorical("kernel", [2, 3, 5])
    hp.update({k: trial.suggest_categorical(k, v) for k, v in EXTRA_SPACE[kind].items()})
    return hp


# --------------------------------------------------------------------------------------------------- basics
def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def qlike(y, yhat):
    d = (y - yhat).clamp(-20, 20)
    return torch.exp(d) - d - 1


def n_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def load_X(path, device, rows_per_chunk=1 << 21, channels=None):
    """Memory-map the fp16 minute array and copy it to `device` in chunks (no full extra host copy).
    ``channels``: optional list of column indices to keep (mscale_ti, Nov 9); None = every column, as before."""
    a = np.load(path, mmap_mode="r")
    n_ch = a.shape[1] if channels is None else len(channels)
    X = torch.empty((a.shape[0], n_ch), dtype=torch.float16, device=device)
    for i in range(0, a.shape[0], rows_per_chunk):
        chunk = np.array(a[i:i + rows_per_chunk])                                          # writable chunk copy
        if channels is not None:
            chunk = np.ascontiguousarray(chunk[:, channels])
        X[i:i + rows_per_chunk] = torch.from_numpy(chunk)
    return X


def select_ctx(fd, ctx_idx):
    """Keep only the context columns ``ctx_idx`` of a loaded fold (in place; returns fd). None = all, unchanged.
    Lets two experiments share one cache whose ctx holds the union of their context columns (mscale_ti)."""
    if ctx_idx is None:
        return fd
    idx = torch.as_tensor(ctx_idx, dtype=torch.long)
    for p in ("train", "es", "val"):
        c = fd[p]["ctx"]
        fd[p]["ctx"] = c.index_select(1, idx.to(c.device)).contiguous()
    fd["n_ctx"] = len(ctx_idx)
    return fd


def load_fold(cache_dir, name, device):
    """fold_<name>.pt -> the same dict shape as v2's prep_fold(...)[kind], tensors on `device`."""
    fd = torch.load(os.path.join(cache_dir, f"fold_{name}.pt"), map_location="cpu", weights_only=False)
    for p in ("train", "es", "val"):
        fd[p] = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in fd[p].items()}
    return fd


class Batcher:
    """v2's get_batch: x = X[grow + (-L+1 .. 0)] as float32 (B, L, C); the last row is the origin t."""

    def __init__(self, X, lookbacks):
        self.X, self.device = X, X.device
        self.offs = {L: torch.arange(-L + 1, 1, device=X.device) for L in lookbacks}

    def __call__(self, P, sel, L):
        x = self.X[P["grow"][sel, None] + self.offs[L]].float()
        return x, P["ctx"][sel], P["base"][sel], P["y"][sel]


def call_model(model, kind, x, c, b, return_attn=False):
    if return_attn and kind in HAS_WEIGHTS:
        return model(x, c, b, return_attn=True)
    y = model(x, c, b)
    return (y, None) if return_attn else y


@torch.no_grad()
def predict(model, kind, bat, P, L, bs=2048):
    model.eval()
    out = []
    for i in range(0, P["n"], bs):
        sel = torch.arange(i, min(i + bs, P["n"]), device=bat.device)
        out.append(call_model(model, kind, *bat(P, sel, L)[:3]))
    return torch.cat(out)


def _state(m):
    return {k: v.detach().clone() for k, v in m.state_dict().items()}


# ------------------------------------------------------------------------------------------- training loop
def train_model(bat, fd, ex, hp, seed, max_epochs, spe, patience, *, n_vars, amp, grad_clip, ema_halflife,
                trial=None, step0=0, verbose=False, track_ema=False, log=print):
    """v2's train_model with explicit arguments. fd = one fold's {'train','es',...,'n_ctx'}; ex = dict(kind, lookback).
    Returns (model, best_es, hist) or, with track_ema, (model, best_es, hist, ema, best_es_ema, hist_ema)."""
    import optuna
    set_seed(seed)
    L, kind = ex["lookback"], ex["kind"]
    Ptr, Pes = fd["train"], fd["es"]
    device = bat.device
    model = build_model(kind, n_vars, fd["n_ctx"], hp, L, amp).to(device)
    if any(getattr(p, "_no_weight_decay", False) for p in model.parameters()):
        # official Mamba-3 marks dt_bias and D: no weight decay on them (BasicMamba3's param_groups)
        opt = torch.optim.AdamW(param_groups(model, hp["weight_decay"]), lr=hp["lr"])
    else:                                       # every other model: exactly the optimizer it always had
        opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    g = torch.Generator(device=device).manual_seed(seed)
    raw = dict(best=math.inf, bad=0, state=None, hist=[], done=False)
    if track_ema:
        ema = copy.deepcopy(model)
        for p in ema.parameters():
            p.requires_grad_(False)
        d = ema_decay(ema_halflife, spe, hp["batch_size"])
        emt = dict(best=math.inf, bad=0, state=None, hist=[], done=False)
    for ep in range(max_epochs):
        model.train(); t0 = time.time()
        tot = torch.zeros((), device=device); cnt = 0
        perm = torch.randperm(Ptr["n"], device=device, generator=g)[:spe]
        for i in range(0, len(perm), hp["batch_size"]):
            x, c, b, y = bat(Ptr, perm[i:i + hp["batch_size"]], L)
            loss = qlike(y, call_model(model, kind, x, c, b)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            if track_ema:
                ema_update(ema, model, d)
            tot += loss.detach() * len(y); cnt += len(y)
        es_q = qlike(Pes["y"], predict(model, kind, bat, Pes, L)).mean().item()
        if not math.isfinite(es_q):
            if trial is not None:
                raise optuna.TrialPruned()
            break
        tr_q = tot.item() / cnt
        if not raw["done"]:
            raw["hist"].append(dict(epoch=ep + 1, train_qlike=tr_q, es_qlike=es_q, sec=time.time() - t0))
            if es_q < raw["best"] - 1e-5:
                raw.update(best=es_q, bad=0, state=_state(model))
            else:
                raw["bad"] += 1
            raw["done"] = raw["bad"] >= patience
        es_e = math.nan
        if track_ema and not emt["done"]:
            es_e = qlike(Pes["y"], predict(ema, kind, bat, Pes, L)).mean().item()
            emt["hist"].append(dict(epoch=ep + 1, train_qlike=tr_q, es_qlike=es_e, sec=time.time() - t0))
            if math.isfinite(es_e) and es_e < emt["best"] - 1e-5:
                emt.update(best=es_e, bad=0, state=_state(ema))
            else:
                emt["bad"] += 1
            emt["done"] = emt["bad"] >= patience
        if verbose:
            log(f"      ep {ep+1:2d} | train {tr_q:.4f} | es raw {es_q:.4f}{' *' if raw['bad'] == 0 and not raw['done'] else ''}"
                + (f" | es EMA {es_e:.4f}{' *' if emt['bad'] == 0 else ''}" if track_ema else '') + f' | {time.time()-t0:.0f}s')
        if trial is not None:
            trial.report(es_q, step0 + ep)
            if trial.should_prune():
                raise optuna.TrialPruned()
        if raw["done"] and (not track_ema or emt["done"]):
            break
    if raw["state"] is None:
        raise RuntimeError("no finite es QLIKE in any epoch (diverged at epoch 1)")
    model.load_state_dict(raw["state"])
    if not track_ema:
        return model, raw["best"], raw["hist"]
    if emt["state"] is None:
        raise RuntimeError("the EMA weights never gave a finite es QLIKE")
    ema.load_state_dict(emt["state"])
    return model, raw["best"], raw["hist"], ema, emt["best"], emt["hist"]


# ------------------------------------------------------------------------------------------- paths and files
def pred_path(out, e, fold, s): return os.path.join(out, "preds", f"{e}_{fold}_s{s}.parquet")
def ckpt_path(out, e, fold, s): return os.path.join(out, "models", f"{e}_{fold}_s{s}.pt")
def runlog_path(out, e, fold, s): return os.path.join(out, "logs", f"{e}_{fold}_s{s}.json")
def attn_path(out, e, fold): return os.path.join(out, "attn_weights", f"{e}_{fold}.json")
def best_hp_path(out, e): return os.path.join(out, f"best_hp_{e}.json")


def run_done(out, e, fold, s):
    return os.path.exists(pred_path(out, e, fold, s)) and os.path.exists(ckpt_path(out, e, fold, s))


def study_done(out, e, n_trials):
    p = best_hp_path(out, e)
    return os.path.exists(p) and json.load(open(p)).get("n_trials", 0) >= n_trials


def final_done(out, e, fold, seeds):
    return all(run_done(out, e, fold, s) and run_done(out, e + "_ema", fold, s) for s in seeds)


def read_best_hp(out, e):
    return json.load(open(best_hp_path(out, e)))["best_hp"]


def save_model(model, path, meta):
    """One self-contained file per trained model (weights + everything needed to rebuild it). Atomic write."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(dict(state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()}, meta=meta), path + ".tmp")
    os.replace(path + ".tmp", path)
    return path


def load_model(path, device, amp=None):
    """Rebuild a saved model on `device`. Returns (model in eval mode, meta)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    meta = ck["meta"]
    model = build_model(meta["kind"], meta["n_vars"], meta["n_ctx"], meta["hp"], meta["lookback"], amp).to(device)
    model.load_state_dict(ck["state_dict"])
    return model.eval(), meta


@torch.no_grad()
def attn_profile(model, kind, bat, P, L, bucket, keep, bs=2048):
    """Mean weights per origin bucket over the rows in `keep` (stocks): {bucket: mean weights}.
    vsn: (channels,) averaged over the window's tokens; xmkt / dayattn / mattn: (heads, keys)."""
    model.eval()
    sums, counts = {}, {}
    idx = np.flatnonzero(keep)
    for i in range(0, len(idx), bs):
        sel_np = idx[i:i + bs]
        sel = torch.as_tensor(sel_np, device=bat.device)
        _, w = call_model(model, kind, *bat(P, sel, L)[:3], return_attn=True)
        w = (w.mean(1) if kind == "vsn" else w).double().cpu().numpy()
        for b in np.unique(bucket[sel_np]):
            m = bucket[sel_np] == b
            sums[int(b)] = sums.get(int(b), 0) + w[m].sum(0)
            counts[int(b)] = counts.get(int(b), 0) + int(m.sum())
    return {b: (sums[b] / counts[b]).tolist() for b in sorted(sums)}, counts
