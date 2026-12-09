"""BasicMamba3: a plain Mamba-3 stack as the sequence encoder (scaffold).

Written by Claude at Cory's request (Nov 5, 2026) as a test scaffold, like BasicModernTCN/modern_tcn.py and
BasicAttnTCN/attn_tcn.py. It is not Cory's main model. It is CLAUDE.md §5 backbone variant 3 ("plain Mamba",
no wavelets, no TCN), with the same head and residual base as every other Basic* notebook.

    minute window x (B, L, C), last row = the origin t
      └─ PatchStem: Conv1d(C -> D, kernel = stride = P)          -> (B, N, D), N = L / P tokens
           token n covers minutes [nP, nP + P - 1], so the last token ends exactly at t
      └─ n_layers × Mamba3Layer (pre-norm, residual stream kept in fp32):
             h = h + Drop(Mixer(RMSNorm(h)))     Mixer = Mamba-3 (time mixing; causal by construction)
             h = h + Drop(SwiGLU(RMSNorm(h)))    per-token MLP (no time mixing)
      └─ final RMSNorm, read the last token (B, D)
    concat [last token, ctx] -> Linear -> GELU -> Dropout -> Linear (zero-init) -> Δ ;  ŷ = base + Δ

The layer layout (Mamba-3 blocks alternating with SwiGLU MLPs, pre-norm) follows the Mamba-3 paper's
Llama-style block (knowledge/topics/mamba_ssm.md).

Backends for the Mixer (`make_mixer`):
    'official' : mamba_ssm.Mamba3 from github.com/state-spaces/mamba (SISO, Triton kernels; CUDA only).
    'ours'     : Cory's own pure-PyTorch Mamba-3. Not written yet; same interface: (B, N, D) -> (B, N, D), causal.
    'cummean'  : a test stand-in that mixes time causally (a running mean). Lets the wiring be unit-tested on CPU.

Causality: the stem never pads the end, RMSNorm and SwiGLU act on one token at a time, and the Mamba-3 recurrence
only runs forward in time. tests/test_mamba3_fc.py checks this, and the notebook re-checks it on the real pipeline.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

BACKENDS = ("official", "ours", "cummean")


class PatchStem(nn.Module):
    """(B, L, C) -> (B, L/P, D). Non-overlapping patches (kernel = stride = P), so there is no padding at either end.
    With P = 1 it is a per-minute linear map C -> D."""

    def __init__(self, n_vars, d_model, patch):
        super().__init__()
        self.patch = patch
        self.proj = nn.Conv1d(n_vars, d_model, kernel_size=patch, stride=patch)

    def forward(self, x):
        if x.shape[1] % self.patch:
            raise ValueError(f"window of {x.shape[1]} minutes is not a multiple of patch {self.patch}")
        return self.proj(x.transpose(1, 2)).transpose(1, 2)


class SwiGLU(nn.Module):
    """Per-token gated MLP: W_out(silu(W_g h) * W_a h), hidden width = ratio * d."""

    def __init__(self, d, ratio):
        super().__init__()
        self.w_in = nn.Linear(d, 2 * ratio * d, bias=False)
        self.w_out = nn.Linear(ratio * d, d, bias=False)

    def forward(self, h):
        a, g = self.w_in(h).chunk(2, dim=-1)
        return self.w_out(F.silu(g) * a)


class CumMean(nn.Module):
    """Test stand-in for the Mamba-3 mixer: a linear map, then the running mean over tokens 0..n.
    Causal and mixes time, so the CPU tests exercise the same paths a real SSM would."""

    def __init__(self, d):
        super().__init__()
        self.lin = nn.Linear(d, d)

    def forward(self, h):
        n = torch.arange(1, h.shape[1] + 1, device=h.device, dtype=h.dtype)[None, :, None]
        return self.lin(h).cumsum(dim=1) / n


def make_mixer(backend, d_model, hp):
    if backend == "official":
        from mamba_ssm.modules.mamba3 import Mamba3      # lazy: only needed on the GPU
        # SISO (is_mimo=False): MIMO only pays off for autoregressive decoding, which we never do.
        # headdim 16: the official default (64) is sized for language models; d_inner = 2 * d_model must divide by it.
        return Mamba3(d_model=d_model, d_state=hp["d_state"], expand=2, headdim=hp.get("headdim", 16),
                      rope_fraction=0.5, chunk_size=64, is_mimo=False)
    if backend == "ours":
        raise NotImplementedError("backend='ours' is Cory's pure-PyTorch Mamba-3 (not written yet). "
                                  "Interface: nn.Module mapping (B, N, D) -> (B, N, D), causal in N.")
    if backend == "cummean":
        return CumMean(d_model)
    raise ValueError(f"backend must be one of {BACKENDS}, got {backend!r}")


class Mamba3Layer(nn.Module):
    """Pre-norm residual layer: h + Drop(Mixer(RMSNorm(h))), then h + Drop(SwiGLU(RMSNorm(h))).
    The residual stream h stays in fp32 even when the mixer runs in bf16 (Mamba's residual_in_fp32 practice)."""

    def __init__(self, d_model, mixer, mlp_ratio, dropout):
        super().__init__()
        self.norm1, self.mixer = nn.RMSNorm(d_model), mixer
        self.norm2, self.mlp = nn.RMSNorm(d_model), SwiGLU(d_model, mlp_ratio)
        self.drop = nn.Dropout(dropout)

    def forward(self, h):
        h = h + self.drop(self.mixer(self.norm1(h))).to(h.dtype)
        return h + self.drop(self.mlp(self.norm2(h))).to(h.dtype)


class Mamba3Forecaster(nn.Module):
    """hp: patch, d_model, n_layers, d_state, dropout, head_hidden (+ optional headdim, mlp_ratio).
    forward(x (B, L, C), ctx (B, n_ctx), base (B,)) -> ŷ (B,)."""

    def __init__(self, n_vars, n_ctx, hp, lookback, amp=None, backend="official"):
        super().__init__()
        if lookback % hp["patch"]:
            raise ValueError(f"lookback {lookback} is not a multiple of patch {hp['patch']}")
        D = hp["d_model"]
        self.lookback, self.amp, self.backend = lookback, amp, backend
        self.n_tokens = lookback // hp["patch"]
        self.stem = PatchStem(n_vars, D, hp["patch"])
        self.layers = nn.ModuleList([Mamba3Layer(D, make_mixer(backend, D, hp), hp.get("mlp_ratio", 2), hp["dropout"])
                                     for _ in range(hp["n_layers"])])
        self.norm_f = nn.RMSNorm(D)
        self.head = nn.Sequential(nn.Linear(D + n_ctx, hp["head_hidden"]), nn.GELU(), nn.Dropout(hp["dropout"]),
                                  nn.Linear(hp["head_hidden"], 1))
        nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)

    def encode(self, x):
        """x: (B, L, C) -> per-token features (B, N, D) in the parameters' dtype (fp32 in training).
        The stem, mixers and MLPs run under bf16 autocast on GPU; the residual stream stays in the parameters' dtype."""
        dt = self.norm_f.weight.dtype
        with torch.autocast(device_type=x.device.type, dtype=self.amp or torch.float32, enabled=self.amp is not None):
            h = self.stem(x).to(dt)
            for layer in self.layers:
                h = layer(h)
            h = self.norm_f(h)
        return h.to(dt)

    def forward(self, x, ctx, base):
        if x.shape[1] != self.lookback:
            raise ValueError(f"window has {x.shape[1]} minutes, the model was built for {self.lookback}")
        h = self.encode(x)[:, -1].to(self.head[0].weight.dtype)      # the token that ends at the origin t
        return base + self.head(torch.cat([h, ctx], dim=-1)).squeeze(-1)


def param_groups(model, weight_decay):
    """AdamW groups: parameters the official Mamba-3 marks `_no_weight_decay` (dt_bias, D) get no decay.
    For a model without such parameters (the TCNs) this is the same as plain AdamW(model.parameters())."""
    decay, no_decay = [], []
    for p in model.parameters():
        if p.requires_grad:
            (no_decay if getattr(p, "_no_weight_decay", False) else decay).append(p)
    return [dict(params=decay, weight_decay=weight_decay), dict(params=no_decay, weight_decay=0.0)]
