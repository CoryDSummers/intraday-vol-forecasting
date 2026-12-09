"""BasicMRMamba3: what the notebook and the worker processes share (scaffold, written by Claude at Cory's request).

Reused unchanged from BasicAltArch/alt_pipeline.py (imported): seeding, QLIKE, the minute-array loader, the fold
loader, the Batcher, predict, save_model, the run file paths. New here:
- `build_model`: 'mr' (MRMamba3Forecaster), 'ptcn' or 'mscale' (the stored BasicAltArch models; wrapped in `PTCNAux` /
  `MScaleAux` when hp['w_aux'] > 0);
- `train_mr`: alt_pipeline.train_model plus the dense auxiliary loss
      loss = QLIKE(y, ŷ).mean() + w_aux · masked mean over tokens of QLIKE(target_p, base_p + aux_p)
  With w_aux = 0 it is alt_pipeline.train_model exactly (tests/test_mr_mamba3.py checks bit-for-bit equality).
  The logged train QLIKE is the main term only, so it stays comparable with every other run;
- the study's search space (`suggest`), the w_aux pilot files and the pre-registered pick (`choose_w`);
- `resolve_hp`: the settings a final run uses (study result or stored settings + the experiment's switches + w_aux,
  from the pilot or, when the experiment sets `w_fixed`, that fixed value; Nov 12, the mscale_dense profile).
"""

import copy
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn

from ivol.exploration.BasicAltArch import alt_arch as AA
from ivol.exploration.BasicAltArch import alt_pipeline as ap
from ivol.exploration.BasicAltArch.alt_pipeline import (Batcher, best_hp_path, ckpt_path, load_fold, load_X, n_params,  # noqa: F401
                                       pred_path, predict, qlike, read_best_hp, run_done, runlog_path, save_model,
                                       set_seed, study_done)
from ivol.exploration.BasicAttnTCN.attn_tcn import ema_decay, ema_update
from ivol.exploration.BasicMamba3.mamba3_fc import param_groups
from ivol.exploration.BasicMRMamba3.mr_mamba3 import MRMamba3Forecaster, dense_targets

KINDS = ("mr", "ptcn", "mscale")
W_GRID = (0.1, 0.3, 1.0)               # pre-registered pilot grid for the dense-loss weight
SWITCH_KEYS = ("bands", "trapezoid", "rope", "overnight")

# Study space (mrmamba3): the shared axes of every study + the Mamba-3 axes. patch is fixed at 5 (every patch-1 trial
# lost in BasicMamba3), d_state 64 is dropped (its one trial was the worst). Trial 0 = BasicMamba3's tuned settings.
MR_SPACE = dict(head_hidden=[32, 64, 128], batch_size=[256, 512], d_model=[64, 128], n_layers=[2, 4], d_state=[16, 32])
MR_DEFAULT = dict(lr=1e-3, dropout=0.1, weight_decay=1e-4, head_hidden=64, batch_size=512, patch=5, d_model=64,
                  n_layers=2, d_state=16)


def suggest(trial):
    hp = dict(lr=trial.suggest_float("lr", 3e-4, 3e-3, log=True),
              dropout=trial.suggest_float("dropout", 0.0, 0.3),
              weight_decay=trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True))
    hp.update({k: trial.suggest_categorical(k, v) for k, v in MR_SPACE.items()})
    hp["patch"] = 5
    return hp


# ------------------------------------------------------------------------------------------------------- models
class PTCNAux(nn.Module):
    """The stored ptcn (BasicAttnTCN/attn_tcn.PatchedTCNForecaster) + a zero-init aux head on its last level's tokens.
    forward() is ptcn's forward exactly; forward_aux() also returns the per-token aux prediction (B, T)."""

    def __init__(self, inner, hidden):
        super().__init__()
        self.inner = inner
        self.aux_w = nn.Parameter(torch.zeros(hidden))                    # zeros: no random numbers drawn
        self.aux_b = nn.Parameter(torch.zeros(()))

    def forward(self, x, ctx, base):
        return self.inner(x, ctx, base)

    def encode(self, x):
        return self.inner.encode(x)

    def forward_aux(self, x, ctx, base):
        last = self.inner.encode(x)[-1]                                   # (B, H, T), the last Bai level
        dt = self.inner.head[0].weight.dtype
        h_last = last[..., -1].to(dt)                                     # = PatchedTCNForecaster.forward
        y_hat = base + self.inner.head(torch.cat([h_last, ctx], dim=-1)).squeeze(-1)
        return y_hat, last.transpose(1, 2).to(self.aux_w.dtype) @ self.aux_w + self.aux_b


class MScaleAux(nn.Module):
    """The stored mscale (BasicAltArch/alt_arch.MultiScaleForecaster) + a zero-init aux head on its per-token output.
    encode(x) is (B, n_scales * H, T): every scale's features on the 5-minute grid, each shifted causally, so token p
    only sees bins that end at or before p (tests/test_mr_mamba3.py checks this per token). mscale's readout is the
    last of these tokens, so forward() is mscale's forward exactly; forward_aux() also returns the aux (B, T)."""

    def __init__(self, inner, hidden):
        super().__init__()
        self.inner = inner
        d = hidden * len(inner.scales)
        self.aux_w = nn.Parameter(torch.zeros(d))                         # zeros: no random numbers drawn
        self.aux_b = nn.Parameter(torch.zeros(()))

    def forward(self, x, ctx, base):
        return self.inner(x, ctx, base)

    def encode(self, x, ctx=None):
        return self.inner.encode(x, ctx)

    def forward_aux(self, x, ctx, base):
        if x.shape[1] != self.inner.lookback:
            raise ValueError(f"window has {x.shape[1]} minutes, the model was built for {self.inner.lookback}")
        e = self.inner.encode(x, ctx)                                     # (B, S*H, T)
        z = e[..., -1].to(self.inner._dt())                               # = MultiScaleForecaster.readout
        y_hat = base + self.inner.head(torch.cat([z, ctx.to(z.dtype)], dim=-1)).squeeze(-1)
        return y_hat, e.transpose(1, 2).to(self.aux_w.dtype) @ self.aux_w + self.aux_b


AUX_WRAPPERS = {"ptcn": PTCNAux, "mscale": MScaleAux}


def build_model(kind, n_vars, n_ctx, hp, lookback, amp=None):
    """'mr', 'ptcn' or 'mscale' (the experiments); any other BasicAltArch kind too, for the cost timing only."""
    if kind == "mr":
        return MRMamba3Forecaster(n_vars, n_ctx, hp, lookback, amp)
    if kind in AUX_WRAPPERS:
        m = AA.build_model(kind, n_vars, n_ctx, hp, lookback, amp)
        return AUX_WRAPPERS[kind](m, hp["hidden"]) if hp.get("w_aux", 0) > 0 else m
    if hp.get("w_aux", 0) > 0:
        raise ValueError(f"the dense loss is only wired for {KINDS}, not {kind!r}")
    if hp.get("w_aux", 0) > 0:
        raise ValueError(f"the dense loss is only wired for {KINDS}, not {kind!r}")
    return AA.build_model(kind, n_vars, n_ctx, hp, lookback, amp)


def load_model(path, device, amp=None):
    """Rebuild a saved model on `device`. Returns (model in eval mode, meta)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    meta = ck["meta"]
    model = build_model(meta["kind"], meta["n_vars"], meta["n_ctx"], meta["hp"], meta["lookback"], amp).to(device)
    model.load_state_dict(ck["state_dict"])
    return model.eval(), meta


def aux_loss(model, x, c, b, y):
    """(main QLIKE per row (B,), aux QLIKE averaged over the valid tokens (scalar), share of valid tokens)."""
    y_hat, aux = model.forward_aux(x, c, b)
    tgt, base, mask = dense_targets(x)
    la = qlike(tgt, base + aux)
    m = mask.to(la.dtype)
    return qlike(y, y_hat), (la * m).sum() / m.sum().clamp_min(1.0), m.mean()


# ------------------------------------------------------------------------------------------- training loop
def _state(m):
    return {k: v.detach().clone() for k, v in m.state_dict().items()}


def train_mr(bat, fd, ex, hp, seed, max_epochs, spe, patience, *, n_vars, amp, grad_clip, ema_halflife,
             trial=None, step0=0, verbose=False, track_ema=False, log=print):
    """alt_pipeline.train_model (same arguments and returns) + the dense aux loss when hp.get('w_aux', 0) > 0.
    The only other difference is build_model (this module's), which gives the same model for 'ptcn' at w_aux = 0."""
    import optuna
    set_seed(seed)
    L, kind = ex["lookback"], ex["kind"]
    w_aux = float(hp.get("w_aux", 0.0))
    Ptr, Pes = fd["train"], fd["es"]
    device = bat.device
    model = build_model(kind, n_vars, fd["n_ctx"], hp, L, amp).to(device)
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
            x, c, b, y = bat(Ptr, perm[i:i + hp["batch_size"]], L)
            if w_aux > 0:
                main, la, share = aux_loss(model, x, c, b, y)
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
        es_q = qlike(Pes["y"], predict(model, kind, bat, Pes, L)).mean().item()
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
            es_e = qlike(Pes["y"], predict(ema, kind, bat, Pes, L)).mean().item()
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


# ------------------------------------------------------------------------------------------------ files
def _write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=1, default=str)
    os.replace(path + ".tmp", path)


def pilot_path(out, kind, w): return os.path.join(out, "pilot", f"pilot_{kind}_w{w}.json")
def hp_used_path(out, e): return os.path.join(out, f"hp_used_{e}.json")


def pilot_done(out, kind, w, folds):
    p = pilot_path(out, kind, w)
    return os.path.exists(p) and set(folds) <= set(json.load(open(p))["val_ema"])


def choose_w(out, kind, grid=W_GRID, folds=("F1", "F2")):
    """The pre-registered pick: the w_aux with the lowest mean tuning-fold val QLIKE of the EMA weights
    (ties -> the smaller w). Returns (w, {w: mean EMA val})."""
    table = {w: float(np.mean([json.load(open(pilot_path(out, kind, w)))["val_ema"][f] for f in folds])) for w in grid}
    return min(grid, key=lambda w: (table[w], w)), table


def final_done(out, e, fold, seeds):
    return all(run_done(out, e, fold, s) and run_done(out, e + "_ema", fold, s) for s in seeds)


def base_hp(out, experiments, e):
    """The experiment's settings before w_aux: its source's best_hp + its switches.
    hp_from = e itself (a study, or settings the notebook copied from a stored run) or another experiment's name."""
    ex = experiments[e]
    hp = dict(read_best_hp(out, ex["hp_from"]))
    hp.update(ex.get("hp_over", {}))
    return hp


def resolve_hp(out, experiments, e, folds=("F1", "F2")):
    """The settings a final run of e uses: base_hp + w_aux when the experiment has the dense loss.
    w_aux is the experiment's `w_fixed` if it sets one (no pilot), otherwise the pilot's pick for its kind."""
    hp = base_hp(out, experiments, e)
    ex = experiments[e]
    if ex.get("dense"):
        if "w_fixed" in ex:
            hp["w_aux"] = float(ex["w_fixed"])
        else:
            hp["w_aux"], _ = choose_w(out, ex["kind"], folds=folds)
    return hp
