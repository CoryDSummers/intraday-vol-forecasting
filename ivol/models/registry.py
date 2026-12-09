"""The headline networks for the locked test, in one place (PREREGISTRATION.md §2).

Harness code, not model code: it says where each model comes from, how to build it, and which settings and
trainer it uses. The notebook's model-select cell reads MODEL_SPECS; the forecast store uses the same names
as configs/prereg.json.

    ptcn_dense  Cory's own (ivol/models/ptcn_dense.py)       primary network
    ptcn        exploration code, unchanged                       control
    mscale      exploration code, unchanged                       passed its adoption rule
    wx2_dense   exploration code, unchanged                       passed; best on dev
    tcnattn     exploration code, unchanged                       secondary, descriptive: did not pass its rule;
                                                                  TCN -> attention, the comparison for the
                                                                  dropped TCN -> Mamba-3 design (added Dec 8)

The comparators are imported, not rewritten, so the frozen models are exactly the code that produced the dev
results. HAR baselines (har_d, har_d_ce, har_d_ce_v) need no GPU: eval/run_har.py fits them.

Settings files are in configs/hp/ (copied from Drive Dec 6; sources and hashes in configs/hp/SOURCES.json).
Use load_hp(name) to get a model's full settings: the file's settings plus hp_override.

Training note: mr_pipeline.train_mr builds its model through mr_pipeline.build_model(kind, ...). Call
use_registry_in_train_mr() once; after that, train_mr / mr_pipeline.load_model accept these names as `kind`
(ex = dict(kind='ptcn_dense', lookback=390)) and build them from here. The loop itself is unchanged.
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# trainer: the training loop each model uses (module path, function name).
# window_extra: minutes of input in front of the lookback (wx2 reads lookback + 63 for its wavelet pre-roll).
# cost: rough GPU cost per epoch relative to ptcn (from the exploration timings), for scheduling only.
MODEL_SPECS: dict[str, dict] = {
    "ptcn_dense": dict(
        source="cory",
        build=("ivol.models.ptcn_dense", "PTCNDense"),
        hp_file="configs/hp/hp_used_ptcn_dense_L390_hard_ce.json",   # = ptcn's settings + w_aux 1.0
        hp_override=dict(),
        trainer=("ivol.exploration.BasicMRMamba3.mr_pipeline", "train_mr"),
        window_extra=0,
        cost=1.4,
    ),
    "ptcn": dict(
        source="exploration",
        build=("ivol.exploration.BasicAltArch.alt_arch", "build_model", "ptcn"),
        hp_file="configs/hp/best_hp_ptcn_L390_hard_ce.json",
        hp_override=dict(w_aux=0.0),
        trainer=("ivol.exploration.BasicMRMamba3.mr_pipeline", "train_mr"),
        window_extra=0,
        cost=1.0,
    ),
    "mscale": dict(
        source="exploration",
        build=("ivol.exploration.BasicAltArch.alt_arch", "build_model", "mscale"),
        hp_file="configs/hp/best_hp_mscale_L390_hard_ce.json",
        hp_override=dict(w_aux=0.0),
        trainer=("ivol.exploration.BasicMRMamba3.mr_pipeline", "train_mr"),
        window_extra=0,
        cost=6.0,
    ),
    "wx2_dense": dict(
        source="exploration",
        build=("ivol.exploration.BasicWaveletXAttn.wx_pipeline", "build_model", "wx2"),
        hp_file="configs/hp/hp_used_wx2_dense_L390_hard_ce.json",  # wx2's settings + xattn, bands, w_aux 1.0
        hp_override=dict(),
        trainer=("ivol.exploration.BasicWaveletXAttn.wx_pipeline", "train_wx"),
        window_extra=63,
        cost=None,                                                 # TODO: fill in from the wx timing_alone table
    ),
    "tcnattn": dict(
        source="exploration",
        build=("ivol.exploration.BasicAltArch.alt_arch", "build_model", "tcnattn"),
        hp_file="configs/hp/best_hp_tcnattn_L390_hard_ce.json",    # copied Dec 8 (SOURCES.json)
        hp_override=dict(w_aux=0.0),
        trainer=("ivol.exploration.BasicMRMamba3.mr_pipeline", "train_mr"),
        window_extra=0,
        cost=None,                                                 # TODO: time one epoch in the smoke test
    ),
}


def _attr(module: str, name: str):
    return getattr(importlib.import_module(module), name)


def build_model(name: str, n_vars: int, n_ctx: int, hp: dict, lookback: int, amp=None):
    """Build a headline model by its configs/prereg.json name. Imports lazily, so a missing model only fails
    when it is actually built."""
    if name not in MODEL_SPECS:
        raise ValueError(f"unknown model {name!r}; one of {sorted(MODEL_SPECS)}")
    spec = MODEL_SPECS[name]
    mod, fn, *kind = spec["build"]
    builder = _attr(mod, fn)
    if kind:                                   # an exploration builder that takes a kind string first
        return builder(kind[0], n_vars, n_ctx, hp, lookback, amp)
    return builder(n_vars, n_ctx, hp, lookback, amp)


def trainer(name: str):
    """The training loop for a model, e.g. trainer('ptcn_dense') -> mr_pipeline.train_mr."""
    return _attr(*MODEL_SPECS[name]["trainer"])


def window(name: str, lookback: int) -> int:
    """Minutes of input the model reads (the last one is the origin)."""
    return lookback + MODEL_SPECS[name]["window_extra"]


def use_registry_in_train_mr() -> None:
    """Make mr_pipeline.train_mr and mr_pipeline.load_model build models by their registry names.

    The comparators' entries call alt_arch / wx_pipeline builders directly, never mr_pipeline.build_model,
    so replacing it here can't recurse. Safe to call more than once.
    """
    mp = importlib.import_module("ivol.exploration.BasicMRMamba3.mr_pipeline")
    mp.build_model = build_model


def load_hp(name: str, root: Path | str = ROOT) -> dict:
    """A model's full settings: its configs/hp file (either format) plus the spec's hp_override.

    best_hp_*.json files keep the settings under "best_hp" (an Optuna study's pick); hp_used_*.json under "hp"
    (exactly what a final run trained with).
    """
    spec = MODEL_SPECS[name]
    with open(Path(root) / spec["hp_file"]) as f:
        d = json.load(f)
    hp = d["hp"] if "hp" in d else d["best_hp"]
    return {**hp, **spec["hp_override"]}
