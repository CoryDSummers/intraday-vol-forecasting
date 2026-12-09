"""BasicWaveletXAttn: what the notebook and the worker processes share (scaffold, written by Claude at Cory's request).

Reused unchanged (imported): BasicAltArch/alt_pipeline.py (seeding, QLIKE, the loaders, the Batcher, predict, the run
files) and BasicMRMamba3/mr_pipeline.py (ptcn / mscale with the dense head, resolve_hp, the file helpers), and
BasicMRMamba3/mr_mamba3.dense_targets (the dense targets, with the Nov 11 halt fix). New here:
- `build_model`: 'wx2' / 'wx7' (wavelet_xattn.py), or any mr_pipeline kind ('ptcn', 'mscale', ...);
- `window(kind, L)`: the input length a kind needs. The wavelet models read L + 63 minutes (the pre-roll), every other
  kind L. The Batcher hands out windows of that length; their last row is still the origin;
- `train_wx`: mr_pipeline.train_mr with the window length and the wavelet models' dense loss. For 'ptcn' (pre-roll 0)
  it is train_mr bit for bit, with and without the dense loss (tests/test_wavelet_xattn.py);
- the study space (`suggest`, `WX_DEFAULT`).
"""

import copy
import math
import time

import torch
import torch.nn as nn

from ivol.exploration.BasicAltArch import alt_pipeline as ap
from ivol.exploration.BasicAltArch.alt_pipeline import (Batcher, best_hp_path, ckpt_path, load_fold, load_X, n_params,  # noqa: F401
                                       pred_path, predict, qlike, read_best_hp, run_done, runlog_path, save_model,
                                       set_seed, study_done)
from ivol.exploration.BasicAttnTCN.attn_tcn import ema_decay, ema_update
from ivol.exploration.BasicMamba3.mamba3_fc import param_groups
from ivol.exploration.BasicMRMamba3 import mr_pipeline as mp
from ivol.exploration.BasicMRMamba3.mr_mamba3 import dense_targets
from ivol.exploration.BasicMRMamba3.mr_pipeline import _write_json, final_done, hp_used_path, resolve_hp  # noqa: F401
from ivol.exploration.BasicWaveletXAttn import wavelet_xattn as WX

WX_KINDS = ("wx2", "wx7")
W_FIXED = 1.0                       # the dense weight: ptcn_dense's and mrmamba3_dense's pilot pick (Nov 11), no pilot

# Study space: v2's ptcn axes (alt_pipeline.suggest) + the number of attention heads. Trial 0 = ptcn's default + 2 heads.
WX_SPACE = dict(head_hidden=[32, 64, 128], batch_size=[256, 512], hidden=[32, 64, 96], kernel=[2, 3, 5], n_heads=[2, 4])
WX_DEFAULT = dict(ap.DEFAULT_HP["ptcn"], n_heads=2)


def suggest(trial):
    hp = dict(lr=trial.suggest_float("lr", 3e-4, 3e-3, log=True),
              dropout=trial.suggest_float("dropout", 0.0, 0.3),
              weight_decay=trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True))
    hp.update({k: trial.suggest_categorical(k, v) for k, v in WX_SPACE.items()})
    return hp


def plan_jobs(experiments, run, folds, part="all", parts=None):
    """The job list of one runtime, as specs: dict(name, job ('study' | 'final' | 'wait'), exp, fold, after).

    part='all' runs every experiment of `run` here. With two runtimes, part='A' or 'B' runs the experiments listed in
    parts[part]. A study runs in the runtime that holds its experiment. A final job whose settings come from a study
    in the OTHER runtime waits on a 'wait:<study exp>' job, which polls Drive until that study's best_hp file is
    complete (wx_wait.py) and uses no GPU. Order: studies, waits, then the finals ('wx2' kinds first, then 'wx7').

    An experiment with hp_stored=True (round 2) takes the settings the notebook copied from an earlier run into
    best_hp_<hp_from>.json before planning: its final jobs wait for nothing."""
    if part == "all":
        mine = list(run)
    else:
        assert parts and part in parts, f"part {part!r} must be 'all' or one of {sorted(parts or {})}"
        assert sorted(sum(parts.values(), [])) == sorted(run), "the parts must split the experiments exactly"
        mine = [e for e in run if e in parts[part]]
    studies = [e for e in mine if experiments[e].get("study")]
    specs = [dict(name=f"study:{e}", job="study", exp=e, fold=None, after=()) for e in studies]
    waits, finals = [], []
    for kind in WX_KINDS:
        for e in mine:
            if experiments[e]["kind"] != kind:
                continue
            src = experiments[e]["hp_from"]
            if experiments[src].get("hp_stored"):
                finals += [dict(name=f"final:{e}:{f}", job="final", exp=e, fold=f, after=()) for f in folds]
                continue
            assert experiments[src].get("study"), f"{e}: its settings come from {src}, which has no study"
            dep = f"study:{src}" if src in studies else f"wait:{src}"
            if dep.startswith("wait:") and dep not in waits:
                waits.append(dep)
            finals += [dict(name=f"final:{e}:{f}", job="final", exp=e, fold=f, after=(dep,)) for f in folds]
    specs += [dict(name=w, job="wait", exp=w.split(":", 1)[1], fold=None, after=()) for w in waits]
    return specs + finals


def preroll(kind):
    return WX.PREROLL if kind in WX_KINDS else 0


def window(kind, L):
    """Minutes of input a kind reads for an L-minute lookback (the last one is the origin)."""
    return L + preroll(kind)


def build_model(kind, n_vars, n_ctx, hp, lookback, amp=None):
    if kind in WX_KINDS:
        return WX.build(kind, n_vars, n_ctx, hp, lookback, amp)
    return mp.build_model(kind, n_vars, n_ctx, hp, lookback, amp)


def load_model(path, device, amp=None):
    """Rebuild a saved model on `device`. Returns (model in eval mode, meta)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    meta = ck["meta"]
    model = build_model(meta["kind"], meta["n_vars"], meta["n_ctx"], meta["hp"], meta["lookback"], amp).to(device)
    model.load_state_dict(ck["state_dict"])
    return model.eval(), meta


def aux_loss(model, x, c, b, y, pre=0):
    """mr_pipeline.aux_loss, with the dense targets read from the last L minutes (after the pre-roll), the minutes the
    tokens cover. (main QLIKE per row, aux QLIKE over the valid tokens, share of valid tokens)."""
    y_hat, aux = model.forward_aux(x, c, b)
    tgt, base, mask = dense_targets(x[:, pre:])
    la = qlike(tgt, base + aux)
    m = mask.to(la.dtype)
    return qlike(y, y_hat), (la * m).sum() / m.sum().clamp_min(1.0), m.mean()


def _state(m):
    return {k: v.detach().clone() for k, v in m.state_dict().items()}


def train_wx(bat, fd, ex, hp, seed, max_epochs, spe, patience, *, n_vars, amp, grad_clip, ema_halflife,
             trial=None, step0=0, verbose=False, track_ema=False, log=print):
    """mr_pipeline.train_mr (same arguments and returns). The only changes, each marked [wx]:
    the model comes from this module's build_model, the batches and predictions use window(kind, L), and the dense
    loss reads its targets after the pre-roll."""
    import optuna
    set_seed(seed)
    L, kind = ex["lookback"], ex["kind"]
    W, pre = window(kind, L), preroll(kind)                                       # [wx]
    w_aux = float(hp.get("w_aux", 0.0))
    Ptr, Pes = fd["train"], fd["es"]
    device = bat.device
    model = build_model(kind, n_vars, fd["n_ctx"], hp, L, amp).to(device)         # [wx]
    if any(getattr(p, "_no_weight_decay", False) for p in model.parameters()):
        opt = torch.optim.AdamW(param_groups(model, hp["weight_decay"]), lr=hp["lr"])
    else:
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
        tot_aux = torch.zeros((), device=device); n_aux = 0; valid = torch.zeros((), device=device)
        perm = torch.randperm(Ptr["n"], device=device, generator=g)[:spe]
        for i in range(0, len(perm), hp["batch_size"]):
            x, c, b, y = bat(Ptr, perm[i:i + hp["batch_size"]], W)                # [wx]
            if w_aux > 0:
                main, la, share = aux_loss(model, x, c, b, y, pre)                # [wx]
                main = main.mean()
                loss = main + w_aux * la
                tot_aux += la.detach(); n_aux += 1; valid += share.detach()
            else:
                loss = main = qlike(y, ap.call_model(model, kind, x, c, b)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            if track_ema:
                ema_update(ema, model, d)
            tot += main.detach() * len(y); cnt += len(y)
        es_q = qlike(Pes["y"], predict(model, kind, bat, Pes, W)).mean().item()   # [wx]
        if not math.isfinite(es_q):
            if trial is not None:
                raise optuna.TrialPruned()
            break
        tr_q = tot.item() / cnt
        extra = dict(train_aux=tot_aux.item() / n_aux, aux_valid=valid.item() / n_aux) if n_aux else {}
        if not raw["done"]:
            raw["hist"].append(dict(epoch=ep + 1, train_qlike=tr_q, es_qlike=es_q, sec=time.time() - t0, **extra))
            if es_q < raw["best"] - 1e-5:
                raw.update(best=es_q, bad=0, state=_state(model))
            else:
                raw["bad"] += 1
            raw["done"] = raw["bad"] >= patience
        es_e = math.nan
        if track_ema and not emt["done"]:
            es_e = qlike(Pes["y"], predict(ema, kind, bat, Pes, W)).mean().item()    # [wx]
            emt["hist"].append(dict(epoch=ep + 1, train_qlike=tr_q, es_qlike=es_e, sec=time.time() - t0, **extra))
            if math.isfinite(es_e) and es_e < emt["best"] - 1e-5:
                emt.update(best=es_e, bad=0, state=_state(ema))
            else:
                emt["bad"] += 1
            emt["done"] = emt["bad"] >= patience
        if verbose:
            log(f"      ep {ep+1:2d} | train {tr_q:.4f}" + (f" (aux {extra['train_aux']:.4f}, "
                f"{100 * extra['aux_valid']:.0f}% tokens)" if extra else "")
                + f" | es raw {es_q:.4f}{' *' if raw['bad'] == 0 and not raw['done'] else ''}"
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
