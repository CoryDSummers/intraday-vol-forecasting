"""BasicTCNMamba3: a short causal TCN feeding a Mamba-3 stack (scaffold).

Written by Claude at Cory's request (Nov 6, 2026) as an overnight test of the CLAUDE.md §5 main design
(decided Nov 6). It is not Cory's main model; his own version goes in models/hybrid.py.

    minute window x (B, L, C), last row = the origin t
      └─ LocalTCN: tcn_levels Bai blocks, dilations 1, 2, 4, ...   -> (B, L, H)   one feature vector per minute
           causal; receptive field 1 + 2(k-1)(2^levels - 1) minutes (13-121 in the search space), NOT the whole window
      └─ PatchStem: Conv1d(H -> D, kernel = stride = 5)             -> (B, L/5, D)  fuses the TCN channels + groups 5 minutes
      └─ n_layers × Mamba3Layer (pre-norm; Mamba-3 mixer, SwiGLU MLP)  -> (B, L/5, D)
      └─ final RMSNorm, read the last token (it ends exactly at t)
    concat [last token, ctx] -> Linear -> GELU -> Dropout -> Linear (zero-init) -> Δ ;  ŷ = base + Δ

Everything after the TCN is BasicMamba3's Mamba3Forecaster with n_vars = H (so the head, the fp32 residual stream,
the backends and the weight-decay groups are the same code). The TCN blocks are the comparator tcn_L390_hard_ce's
blocks (BasicAttnTCN/attn_tcn.py, verbatim from the earnings notebook); only the depth is fixed instead of covering
the window. The roles split: the TCN summarizes minute-level shape locally, Mamba-3 carries the long range.

Causality: the TCN pads on the left only, so its output at minute m sees minutes <= m. Token n of the stem sees
TCN outputs at minutes 5n..5n+4. The Mamba-3 recurrence runs forward. tests/test_tcn_mamba3_fc.py checks it.
"""

import torch
import torch.nn as nn

from ivol.exploration.BasicAttnTCN.attn_tcn import TemporalBlock
from ivol.exploration.BasicMamba3.mamba3_fc import Mamba3Forecaster, param_groups  # noqa: F401  (param_groups re-exported)


def tcn_rf(levels, k):
    """Receptive field in minutes of `levels` Bai blocks (two convs each, dilations 1, 2, 4, ...)."""
    return 1 + 2 * (k - 1) * (2 ** levels - 1)


class LocalTCN(nn.Module):
    """(B, L, C) -> (B, L, H): a fixed-depth causal TCN, one output per minute."""

    def __init__(self, n_vars, hidden, kernel, levels, dropout):
        super().__init__()
        self.net = nn.Sequential(*[TemporalBlock(n_vars if i == 0 else hidden, hidden, kernel, 2 ** i, dropout)
                                   for i in range(levels)])
        self.rf = tcn_rf(levels, kernel)

    def forward(self, x):
        return self.net(x.transpose(1, 2)).transpose(1, 2)


class TCNMamba3Forecaster(Mamba3Forecaster):
    """hp: hidden, kernel, tcn_levels (TCN) + patch, d_model, n_layers, d_state (Mamba-3) + dropout, head_hidden.
    forward(x (B, L, C), ctx (B, n_ctx), base (B,)) -> ŷ (B,)."""

    def __init__(self, n_vars, n_ctx, hp, lookback, amp=None, backend="official"):
        super().__init__(hp["hidden"], n_ctx, hp, lookback, amp=amp, backend=backend)    # the stem reads H channels
        self.local = LocalTCN(n_vars, hp["hidden"], hp["kernel"], hp["tcn_levels"], hp["dropout"])

    def encode(self, x):
        """x: (B, L, C) -> per-token features (B, L/P, D). The TCN runs under the same bf16 autocast as the rest."""
        with torch.autocast(device_type=x.device.type, dtype=self.amp or torch.float32, enabled=self.amp is not None):
            h = self.local(x)
        return super().encode(h)
