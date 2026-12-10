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
    pd_lags ... pd_ce  ptcn_dense with fewer inputs              dev-only information ladder (LADDER_RUNGS)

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


# ------------------------------------------------------------------------------------- network information ladder
# Dev-only ablation (Dec 9, Cory's decision; not pre-registered, not scored on F6). ptcn_dense retrained with the
# information blocks added one at a time, in the HAR ladder's order (PREREGISTRATION.md §4a):
#
#   rung         residual base   adds over the rung below                       HAR rung it mirrors
#   pd_lags      har_lags        own minute window (no volume) + own RV lags    har_lags
#   pd_lags_d    har_lags_d      + D                                            har_lags_d
#   pd_spy       har_d           + SPY lags and SPY price channels              har_d
#   pd_cal       har_d_cal       + 6 calendar flags                             har_d_cal
#   pd_ce        har_d_ce        + 4 earnings flags                             har_d_ce
#   ptcn_dense   har_d_ce        + volume channels (stock and SPY)              har_d_ce_v
#
# Every rung is exactly ptcn_dense (same class, settings file and trainer); only its inputs differ. The worker
# (ivol/train/worker.py apply_rung) zeroes the dropped minute channels and context columns (0 = the training mean of a
# standardized column; 0 = "off" for a flag) and swaps in the rung's residual base, which the notebook fits per fold on
# training rows (cell dp03harf). The base has to change with the rung: har_d_ce's base already carries D, SPY, the
# calendar and the earnings flags, so keeping it would hand the removed information back to the network.
# Never dropped: ret_vol, filled, new_day (the dense targets read them) and the time-of-day channels.
FULL_BASE = "har_d_ce"                      # the base cached as fold[split]['base'] (BASE_COLUMN har_d_ce_base)
VOLUME_CHANNELS = ["rel_log_volume", "spy_rel_log_volume"]
SPY_PRICE_CHANNELS = ["spy_ret_vol", "spy_abs_ret_vol", "spy_range_vol", "spy_gap_vol"]
SPY_LAG_COLUMNS = ["spy_b", "spy_d", "spy_w", "spy_m"]
CALENDAR_FLAGS = ["C_opex", "C_triple", "C_monthend", "C_russell", "C_fomc1359", "C_fomc1429"]
EARNINGS_FLAGS = ["E_open", "E_1000", "E_rest", "E_intraday"]
NEVER_DROPPED_CHANNELS = ["ret_vol", "filled", "new_day", "tod_sin1", "tod_cos1", "tod_sin2", "tod_cos2"]
NEVER_DROPPED_CONTEXT = ["base", "base_vol", "lag_b", "lag_d", "lag_w", "lag_m"]

LADDER_RUNGS: dict[str, dict] = {
    "pd_lags":   dict(base="har_lags", drop_channels=VOLUME_CHANNELS + SPY_PRICE_CHANNELS,
                      drop_context=["D"] + SPY_LAG_COLUMNS + CALENDAR_FLAGS + EARNINGS_FLAGS),
    "pd_lags_d": dict(base="har_lags_d", drop_channels=VOLUME_CHANNELS + SPY_PRICE_CHANNELS,
                      drop_context=SPY_LAG_COLUMNS + CALENDAR_FLAGS + EARNINGS_FLAGS),
    "pd_spy":    dict(base="har_d", drop_channels=VOLUME_CHANNELS, drop_context=CALENDAR_FLAGS + EARNINGS_FLAGS),
    "pd_cal":    dict(base="har_d_cal", drop_channels=VOLUME_CHANNELS, drop_context=EARNINGS_FLAGS),
    "pd_ce":     dict(base=FULL_BASE, drop_channels=VOLUME_CHANNELS, drop_context=[]),
}
LADDER_ORDER = list(LADDER_RUNGS) + ["ptcn_dense"]                          # bottom to top
LADDER_HAR_MIRROR = dict(zip(LADDER_ORDER, ["har_lags", "har_lags_d", "har_d", "har_d_cal", "har_d_ce", "har_d_ce_v"]))
RUNG_BASES = sorted({rung["base"] for rung in LADDER_RUNGS.values()} - {FULL_BASE})   # bases the cache must hold

for _rung_name, _rung in LADDER_RUNGS.items():
    MODEL_SPECS[_rung_name] = {**MODEL_SPECS["ptcn_dense"], "source": "cory (ladder rung)", "rung": _rung}


def rung(name: str) -> dict | None:
    """The ladder rung of a model name (base, drop_channels, drop_context), or None for an ordinary model."""
    return MODEL_SPECS[name].get("rung")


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
