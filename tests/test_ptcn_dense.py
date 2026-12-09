"""Tests for Cory's ptcn_dense (ivol/models/ptcn_dense.py), the primary network.

Run from the project root:   venv/bin/python -m pytest tests/test_ptcn_dense.py

While the scaffold still raises NotImplementedError, each test SKIPS and names the TODO it is waiting on.
As the pieces get written, the tests go from skipped to passed or failed. test_module_imports is the one test
that fails outright, when the file doesn't import at all.

What is checked (CLAUDE.md §8.5 and the scaffold's requirements):
- the building blocks: shapes, causality, levels_for's receptive field;
- the model: ŷ == base and aux == 0 at init, forward_aux agrees with forward, the lookback checks,
  per-token causality of encode() and of the aux output, future minutes can't reach ŷ, the gradient
  reaches the first minute of the window, bf16 autocast;
- reproduction: the same parameter count as the exploration ptcn_dense (PTCNAux) for the same settings;
- the pipeline: mr_pipeline.train_mr trains it with the dense loss, unchanged.

Exact comparisons use float64, so float rounding can't hide a leak.
Point MODEL_MODULE at another file with  PTCN_DENSE_MODULE=some.module  to test that instead.
"""

from __future__ import annotations

import importlib
import math
import os

import pytest
import torch

from causality_utils import assert_causal

MODEL_MODULE = os.environ.get("PTCN_DENSE_MODULE", "ivol.models.ptcn_dense")

PATCH = 5
N_VARS, N_CTX = 16, 3
HP = dict(lr=1e-3, hidden=8, kernel=3, dropout=0.1, weight_decay=1e-4, head_hidden=8, batch_size=32)
F64 = torch.float64


# ----------------------------------------------------------------------------------------------------- helpers
def _import():
    try:
        return importlib.import_module(MODEL_MODULE), None
    except Exception as e:  # SyntaxError, ImportError, NameError, ...
        return None, e


def _get(name):
    """The class/function `name` from the model module, or skip if the module doesn't import or lacks it."""
    mod, err = _import()
    if mod is None:
        pytest.skip(f"{MODEL_MODULE} does not import yet ({type(err).__name__}: {err})")
    if not hasattr(mod, name):
        pytest.skip(f"{MODEL_MODULE}.{name} is missing")
    return getattr(mod, name)


def _run(fn, *args, **kwargs):
    """Call fn; a NotImplementedError (a scaffold TODO) skips the test and names the TODO."""
    try:
        return fn(*args, **kwargs)
    except NotImplementedError as e:
        pytest.skip(f"not written yet: {e}")


def _model(lookback=60, hp=None, amp=None, dtype=F64, seed=0):
    torch.manual_seed(seed)
    m = _run(_get("PTCNDense"), N_VARS, N_CTX, dict(HP, **(hp or {})), lookback, amp)
    return m.to(dtype)


def _randomize_zeros(m, seed=1):
    """Fill every all-zero parameter (the zero-init heads) with random values, so the checks can't pass vacuously."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in m.parameters():
            if (p == 0).all():
                p.copy_((torch.randn(p.shape, generator=g, dtype=torch.float64) * 0.3).to(p))
    return m


def _inputs(B=4, L=60, dtype=F64, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(B, L, N_VARS, generator=g, dtype=dtype)
    ctx = torch.randn(B, N_CTX, generator=g, dtype=dtype)
    base = torch.randn(B, generator=g, dtype=dtype) - 2.0
    return x, ctx, base


def _rf(n_levels, k):
    """Receptive field (in tokens) of n_levels two-conv blocks with dilations 1, 2, 4, ..."""
    return 1 + 2 * (k - 1) * (2 ** n_levels - 1)


# ------------------------------------------------------------------------------------------------------ module
def test_module_imports():
    _, err = _import()
    assert err is None, f"{MODEL_MODULE} fails to import: {type(err).__name__}: {err}"


# ---------------------------------------------------------------------------------------------- building blocks
@pytest.mark.parametrize("k,d", [(2, 1), (3, 2), (5, 4)])
def test_causal_conv_keeps_length_and_is_causal(k, d):
    torch.manual_seed(0)
    conv = _run(_get("CausalConv1d"), 3, 6, k, d).to(F64)
    x = torch.randn(2, 3, 40, dtype=F64)
    assert conv(x).shape == (2, 6, 40), "the output must keep the input length (pad on the left only)"
    for cut in (1, 17, 39):
        assert_causal(conv, x, cut=cut, n_safe=cut)


@pytest.mark.parametrize("c_in,c_out", [(6, 6), (3, 6)])
def test_temporal_block_shape_and_causality(c_in, c_out):
    torch.manual_seed(0)
    blk = _run(_get("TemporalBlock"), c_in, c_out, 3, 2, 0.2).to(F64)
    x = torch.randn(2, c_in, 40, dtype=F64)
    assert blk(x).shape == (2, c_out, 40)
    for cut in (5, 23):
        assert_causal(blk, x, cut=cut, n_safe=cut)          # train mode too: dropout masks are reseeded


@pytest.mark.parametrize("n_tokens,k", [(1, 3), (12, 2), (78, 3), (78, 5), (390, 3)])
def test_levels_for_is_the_fewest_levels_that_cover(n_tokens, k):
    n = _run(_get("levels_for"), n_tokens, k)
    assert n >= 1
    assert _rf(n, k) >= n_tokens, f"{n} levels cover only {_rf(n, k)} tokens of {n_tokens}"
    assert n == 1 or _rf(n - 1, k) < n_tokens, f"{n - 1} levels already cover {n_tokens} tokens: not the fewest"


def test_patch_stem_shape_and_token_causality():
    torch.manual_seed(0)
    stem = _run(_get("PatchStem"), N_VARS, 8, PATCH).to(F64)
    x = torch.randn(2, 60, N_VARS, dtype=F64)
    assert stem(x).shape == (2, 8, 12)
    for cut in (5, 23, 55):                                  # token n ends at minute 5n + 4, so n_safe = cut // 5
        assert_causal(stem, x, cut=cut, n_safe=cut // PATCH, in_axis=1, out_axis=-1)


def test_patch_stem_rejects_a_partial_patch():
    torch.manual_seed(0)
    stem = _run(_get("PatchStem"), N_VARS, 8, PATCH)
    with pytest.raises(ValueError):
        stem(torch.randn(2, 61, N_VARS))


# ------------------------------------------------------------------------------------------------------- model
def test_attributes_and_depth():
    m = _model(lookback=390)
    assert m.lookback_minutes == 390 and m.n_tokens == 78
    assert m.n_levels == _run(_get("levels_for"), 78, HP["kernel"])
    assert m.autocast_dtype is None


def test_lookback_checks():
    with pytest.raises(ValueError):
        _run(_get("PTCNDense"), N_VARS, N_CTX, HP, 62)       # 62 % 5 != 0
    m = _model(lookback=60)
    x, c, b = _inputs(L=55)
    with pytest.raises(ValueError):
        m(x, c, b)
    with pytest.raises(ValueError):
        m.forward_aux(x, c, b)


def test_shapes():
    m = _model(lookback=60).eval()
    x, c, b = _inputs(B=4, L=60)
    with torch.no_grad():
        z = _run(m.encode, x)
        y = _run(m, x, c, b)
        y2, aux = _run(m.forward_aux, x, c, b)
    assert z.shape == (4, HP["hidden"], 12), "encode: (B, H, T)"
    assert y.shape == (4,) and y2.shape == (4,)
    assert aux.shape == (4, 12), "aux: one prediction per token, (B, T)"


@pytest.mark.parametrize("mode", ["eval", "train"])
def test_fresh_model_returns_base_and_zero_aux(mode):
    m = _model(lookback=60)
    m.train(mode == "train")
    x, c, b = _inputs(L=60)
    with torch.no_grad():
        y = _run(m, x, c, b)
        y2, aux = _run(m.forward_aux, x, c, b)
    assert torch.equal(y, b), "at init ŷ must equal base exactly: zero-init the head's last layer"
    assert torch.equal(y2, b)
    assert torch.equal(aux, torch.zeros_like(aux)), "at init aux must be 0: zero-init aux_w and aux_b"


def test_forward_aux_agrees_with_forward():
    m = _randomize_zeros(_model(lookback=60)).eval()
    x, c, b = _inputs(L=60)
    with torch.no_grad():
        y = _run(m, x, c, b)
        y2, aux = _run(m.forward_aux, x, c, b)
    assert not torch.equal(y, b), "head randomized, so ŷ should move off base"
    assert torch.equal(y, y2), "forward_aux's ŷ must be forward's ŷ"
    assert aux.abs().sum() > 0


def test_encode_is_causal_per_token():
    m = _model(lookback=60)
    x, _, _ = _inputs(L=60)
    for cut in (5, 23, 55):
        assert_causal(m, x, cut=cut, n_safe=cut // PATCH, in_axis=1, out_axis=-1, call=lambda mm, inp: _run(mm.encode, inp))


def test_aux_is_causal_per_token():
    m = _randomize_zeros(_model(lookback=60))
    x, c, b = _inputs(L=60)
    for cut in (10, 33):
        assert_causal(m, x, cut=cut, n_safe=cut // PATCH, in_axis=1, out_axis=-1,
                      call=lambda mm, inp: _run(mm.forward_aux, inp, c, b)[1])


def test_future_minutes_cannot_reach_the_forecast():
    """Through the real windowing (alt_pipeline.Batcher): minutes after each origin never change ŷ;
    minutes inside the window do."""
    from ivol.exploration.BasicAltArch.alt_pipeline import Batcher

    L = 60
    m = _randomize_zeros(_model(lookback=L)).eval()
    g = torch.Generator().manual_seed(3)
    X = torch.randn(400, N_VARS, generator=g, dtype=F64)
    grow = torch.tensor([100, 250])
    P = dict(grow=grow, ctx=torch.randn(2, N_CTX, generator=g, dtype=F64),
             base=torch.randn(2, generator=g, dtype=F64), y=torch.zeros(2, dtype=F64), n=2)

    def predict(X_):
        x, c, b, _ = Batcher(X_, [L])(P, torch.arange(2), L)
        with torch.no_grad():
            return _run(m, x.to(F64), c, b)

    y0 = predict(X)
    for i, t in enumerate(grow.tolist()):
        after, inside = X.clone(), X.clone()
        after[t + 1:] += 5.0 * torch.randn(after[t + 1:].shape, generator=g, dtype=F64) + 3.0
        inside[t - L + 1] += 3.0                              # the first minute of row i's window
        assert torch.equal(predict(after)[i], y0[i]), f"origin {t}: minutes after the origin changed ŷ"
        assert not torch.equal(predict(inside)[i], y0[i]), f"origin {t}: the window's first minute had no effect"


def test_gradient_reaches_the_first_minute():
    """The TCN's receptive field must cover the whole window (levels_for)."""
    m = _randomize_zeros(_model(lookback=390)).eval()
    x, c, b = _inputs(B=2, L=390)
    x.requires_grad_(True)
    _run(m, x, c, b).sum().backward()
    assert x.grad[:, 0].abs().sum() > 0, "minute 0 of the window doesn't reach ŷ: the TCN is too shallow"


def test_bf16_autocast_runs():
    m = _randomize_zeros(_model(lookback=60, amp=torch.bfloat16, dtype=torch.float32)).eval()
    x, c, b = _inputs(L=60, dtype=torch.float32)
    with torch.no_grad():
        y = _run(m, x, c, b)
        y2, aux = _run(m.forward_aux, x, c, b)
    assert y.dtype == torch.float32, "the head runs in its own dtype, so ŷ stays float32"
    assert torch.isfinite(y).all() and torch.isfinite(aux).all()
    assert torch.equal(y, y2)


# ------------------------------------------------------------------------------------------------- reproduction
def test_same_parameter_count_as_the_exploration_ptcn_dense():
    """The reproduction check compares with the exploration ptcn_dense (BasicMRMamba3 PTCNAux around
    BasicAttnTCN's PatchedTCNForecaster). Same settings should give the same architecture, so the same size."""
    from ivol.exploration.BasicMRMamba3 import mr_pipeline as mp

    hp = dict(HP, w_aux=1.0)
    ref = mp.build_model("ptcn", N_VARS, N_CTX, hp, 390)
    mine = _model(lookback=390, hp=dict(w_aux=1.0), dtype=torch.float32)
    n = lambda mm: sum(p.numel() for p in mm.parameters())
    assert n(mine) == n(ref), f"{n(mine)} parameters vs. {n(ref)} in the exploration ptcn_dense"


# ----------------------------------------------------------------------------------------------------- pipeline
def test_train_mr_trains_it_with_the_dense_loss(monkeypatch):
    """The shared loop (mr_pipeline.train_mr) runs unchanged on the registry name 'ptcn_dense'."""
    from ivol.exploration.BasicMRMamba3 import mr_pipeline as mp
    from ivol.exploration.BasicMRMamba3.mr_mamba3 import FILLED_IDX, NEW_DAY_IDX
    from ivol.models import registry

    if MODEL_MODULE != "ivol.models.ptcn_dense":
        pytest.skip("the registry builds ivol.models.ptcn_dense, not the PTCN_DENSE_MODULE override")
    _model(lookback=390, dtype=torch.float32)                 # skips here while the model is still a TODO

    # a synthetic minute array + one fold, shaped like alt_pipeline.load_fold's output
    L, n_rows = 390, 4000
    g = torch.Generator().manual_seed(0)
    X = torch.randn(n_rows, N_VARS, generator=g)
    X[:, NEW_DAY_IDX] = (torch.arange(n_rows) % 390 == 0).float()
    X[:, FILLED_IDX] = (torch.rand(n_rows, generator=g) < 0.02).float()

    def part(n, s):
        gg = torch.Generator().manual_seed(s)
        return dict(grow=torch.randint(L, n_rows, (n,), generator=gg), ctx=torch.randn(n, N_CTX, generator=gg),
                    base=torch.randn(n, generator=gg) - 2, y=torch.randn(n, generator=gg) - 2, n=n)

    fd = dict(train=part(96, 1), es=part(32, 2), val=part(32, 3), n_ctx=N_CTX, name="F1")

    monkeypatch.setattr(mp, "build_model", registry.build_model)   # undone after the test
    out = mp.train_mr(mp.Batcher(X, [L]), fd, dict(kind="ptcn_dense", lookback=L), dict(HP, w_aux=0.3),
                      0, 2, 64, 1, n_vars=N_VARS, amp=None, grad_clip=1.0, ema_halflife=0.5, track_ema=True)
    model, hist = out[0], out[2]
    assert all(math.isfinite(r["train_qlike"]) and math.isfinite(r["train_aux"]) for r in hist)
    assert all(0 < r["aux_valid"] <= 1 for r in hist)
    assert model.aux_w.abs().sum() > 0, "the aux head should have trained"
    pred = mp.predict(model, "ptcn_dense", mp.Batcher(X, [L]), fd["val"], L)
    assert pred.shape == (32,) and torch.isfinite(pred).all()
