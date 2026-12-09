"""BasicAltArch extension: three mscale variants (scaffold, written by Claude at Cory's request, Nov 8, 2026).

It is NOT Cory's main model (that stays models/hybrid.py). Same interface as alt_arch.py:

    model(x (B, L, C), ctx (B, n_ctx), base (B,), return_attn=False) -> y_hat (B,)   [or (y_hat, weights or None)]
    model.encode(x, ctx) -> per-token body features (B, D, T): token n depends only on minutes <= 5n + 4

All three are MultiScaleForecaster (alt_arch.py, panel d) with one addition. The attention placements are drawn in
docs/figures/mscale_attention_options.png. msmamba is NOT the serial design of docs/figures/mscale_mamba3_full.png
(mscale -> Mamba-3 over 5-min tokens): its Mamba-3 sits inside each scale, before the mixing.

  kind      what is added to mscale
  msmamba   a Mamba-3 stack INSIDE each scale: pool_s -> TCN_s -> Mamba-3 over that scale's own bins -> mixing.
            One stack is shared by the four scales; a learned scale embedding is added to its input (and removed
            again from its output), so the input-dependent step size Δ can differ per scale. Meant for L1950, where
            the 65-min scale has 30 bins for 5 days: the TCN_s see 7 bins, Mamba-3 the whole window.
  msattn    scale attention at the readout: ctx queries the 4 last bins (one per scale), h heads.
  msbattn   bin attention at the readout: [last bins ; ctx] queries every bin of every scale (78 + 39 + 13 + 6 = 136
            at L390), with scale and position embeddings.

Both attention variants KEEP mscale's readout (the concat of the last bins) and add the attention output beside it:
head input = [last bins (4H) ; a (attn_dim) ; ctx]. W_o is zero-initialized, so a = 0 at step 0 and a fresh model's
body is exactly mscale's. No mask is needed: every bin of every scale ends at or before t, and there is one query at t.

The Mamba-3 mixer comes from BasicMamba3/mamba3_fc.py (`make_mixer`):
  'official' : mamba_ssm.Mamba3 (SISO, Triton; CUDA only), pinned to GitHub e9594ce as in BasicMamba3.
  'cummean'  : a causal running-mean stand-in, so the wiring and causality tests run on CPU.
  default    : $MSCALE_MAMBA_BACKEND if set, else 'official' when CUDA is available, else 'cummean'.
tests/test_mscale_ext.py checks causality, init, shapes and that the readouts reuse mscale's last bins.
"""

import math
import os

import torch
import torch.nn as nn

from ivol.exploration.BasicAltArch.alt_arch import MultiScaleForecaster, make_head
from ivol.exploration.BasicMamba3.mamba3_fc import Mamba3Layer, make_mixer


def default_backend():
    b = os.environ.get("MSCALE_MAMBA_BACKEND")
    if b:
        return b
    return "official" if torch.cuda.is_available() else "cummean"


# ------------------------------------------------------------------------------------------------------------------
# msmamba: Mamba-3 inside each scale
# ------------------------------------------------------------------------------------------------------------------
class MScaleMambaForecaster(MultiScaleForecaster):
    """hp: mscale's keys (hidden, kernel, dropout, head_hidden, scale_levels) + mamba_layers, d_state
    (+ optional headdim 16, mlp_ratio 2). Mamba-3 runs at width H = hidden (d_inner = 2H, H / 8 heads of 16).

    per scale s:  z_s = TCN_s(pool_s(h))                                  (B, H, T / r_s)
                  u   = z_s^T + e_s                                       (B, T / r_s, H), fp32 residual stream
                  u   = Mamba3Layer(u)  × mamba_layers                    shared weights across scales
                  z_s = (u - e_s)^T                                       back to (B, H, T / r_s)
    then mscale's bottom-up / top-down mixing and its last-bin readout, unchanged."""

    def __init__(self, n_vars, n_ctx, hp, lookback, amp=None, backend=None):
        super().__init__(n_vars, n_ctx, hp, lookback, amp)
        H = hp["hidden"]
        self.backend = backend or default_backend()
        self.scale_emb = nn.Parameter(0.02 * torch.randn(len(self.scales), H))
        mhp = dict(d_state=hp["d_state"], headdim=hp.get("headdim", 16))
        self.mamba = nn.ModuleList([Mamba3Layer(H, make_mixer(self.backend, H, mhp), hp.get("mlp_ratio", 2),
                                                hp["dropout"]) for _ in range(hp["mamba_layers"])])

    def per_scale(self, i, z):
        dt = self.scale_emb.dtype
        e = self.scale_emb[i]
        u = z.transpose(1, 2).to(dt) + e                  # (B, T / r, H); the residual stream stays in fp32
        for layer in self.mamba:
            u = layer(u)
        return (u - e).transpose(1, 2).to(z.dtype)


# ------------------------------------------------------------------------------------------------------------------
# one-query multi-head attention used by both readouts
# ------------------------------------------------------------------------------------------------------------------
class ReadoutMHA(nn.Module):
    """One query at t over N keys, n_heads heads of size d_attn / n_heads, scaled dot product.

        k~ = LayerNorm(keys) + emb                    emb: (N, d_key) scale (+ position) embedding
        q_h = W_q query,  k_h = W_k k~,  v_h = W_v k~ (split into heads)
        alpha_h = softmax_n(q_h . k_h,n / sqrt(d_head)),   a = W_o [sum_n alpha_h,n v_h,n]_h
    W_o is zero-initialized: a = 0 at step 0. Returns (a (B, d_attn), alpha (B, n_heads, N))."""

    def __init__(self, d_key, d_query, d_attn, n_heads):
        super().__init__()
        if d_attn % n_heads:
            raise ValueError(f"attn_dim {d_attn} must split into {n_heads} heads")
        self.h, self.dh = n_heads, d_attn // n_heads
        self.norm = nn.LayerNorm(d_key)
        self.W_q = nn.Linear(d_query, d_attn)
        self.W_k = nn.Linear(d_key, d_attn)
        self.W_v = nn.Linear(d_key, d_attn)
        self.W_o = nn.Linear(d_attn, d_attn)
        nn.init.zeros_(self.W_o.weight); nn.init.zeros_(self.W_o.bias)

    def forward(self, keys, query, emb):
        B, N, _ = keys.shape
        k_in = self.norm(keys) + emb
        q = self.W_q(query).view(B, self.h, 1, self.dh)
        k = self.W_k(k_in).view(B, N, self.h, self.dh).transpose(1, 2)            # (B, h, N, d_head)
        v = self.W_v(k_in).view(B, N, self.h, self.dh).transpose(1, 2)
        alpha = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(self.dh), dim=-1)  # (B, h, 1, N)
        a = (alpha @ v).reshape(B, self.h * self.dh)
        return self.W_o(a), alpha[:, :, 0]


# ------------------------------------------------------------------------------------------------------------------
# msattn: scale attention (4 keys, query = ctx)
# ------------------------------------------------------------------------------------------------------------------
class MScaleScaleAttnForecaster(MultiScaleForecaster):
    """hp: mscale's keys + n_heads, attn_dim. Keys = the 4 last bins (each (B, H)) + a scale embedding; query = ctx.
    Tests whether the useful horizon depends on time of day / events (a ctx x scale product)."""

    def __init__(self, n_vars, n_ctx, hp, lookback, amp=None):
        super().__init__(n_vars, n_ctx, hp, lookback, amp)
        H, S, d = hp["hidden"], len(self.scales), hp["attn_dim"]
        self.H = H
        self.scale_emb = nn.Parameter(0.02 * torch.randn(S, H))
        self.attn = ReadoutMHA(H, n_ctx, d, hp["n_heads"])
        self.head = make_head(S * H + d + n_ctx, hp)

    def readout(self, x, ctx):
        dt = self._dt()
        last = self.encode(x, ctx)[..., -1].to(dt)                      # (B, S*H): mscale's own readout
        slots = last.view(last.shape[0], len(self.scales), self.H)      # encode() concatenates scale by scale
        a, alpha = self.attn(slots, ctx.to(dt), self.scale_emb)
        return torch.cat([last, a], dim=-1), alpha


# ------------------------------------------------------------------------------------------------------------------
# msbattn: bin attention (every bin of every scale, query = [last bins ; ctx])
# ------------------------------------------------------------------------------------------------------------------
class MScaleBinAttnForecaster(MultiScaleForecaster):
    """hp: mscale's keys + n_heads, attn_dim. Keys = every bin of every scale on its OWN grid (not the up-sampled
    one, which repeats bins and pads zeros) + scale embedding + position embedding; query = [last bins ; ctx]."""

    def __init__(self, n_vars, n_ctx, hp, lookback, amp=None):
        super().__init__(n_vars, n_ctx, hp, lookback, amp)
        H, S, d = hp["hidden"], len(self.scales), hp["attn_dim"]
        self.n_bins = [self.n_tokens // r for r in self.scales]
        self.scale_emb = nn.Parameter(0.02 * torch.randn(S, H))
        self.pos_emb = nn.Parameter(0.02 * torch.randn(sum(self.n_bins), H))
        self.register_buffer("scale_of_key", torch.repeat_interleave(torch.arange(S), torch.tensor(self.n_bins)),
                             persistent=False)
        self.attn = ReadoutMHA(H, S * H + n_ctx, d, hp["n_heads"])
        self.head = make_head(S * H + d + n_ctx, hp)

    def readout(self, x, ctx):
        dt = self._dt()
        z = [zi.to(dt) for zi in self.scale_feats(x)]                   # each (B, H, T / r)
        keys = torch.cat([zi.transpose(1, 2) for zi in z], dim=1)       # (B, N, H), scale by scale, oldest first
        last = torch.cat([zi[..., -1] for zi in z], dim=-1)             # (B, S*H) = mscale's readout
        emb = self.scale_emb[self.scale_of_key] + self.pos_emb
        a, alpha = self.attn(keys, torch.cat([last, ctx.to(dt)], dim=-1), emb)
        return torch.cat([last, a], dim=-1), alpha


EXT_REGISTRY = {"msmamba": MScaleMambaForecaster, "msattn": MScaleScaleAttnForecaster,
                "msbattn": MScaleBinAttnForecaster}
