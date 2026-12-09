"""BasicAttnTCN: the plain causal TCN with a DeepVol-style additive-attention readout (scaffold).

Written by Claude at Cory's request (Nov 5, 2026) as a baseline scaffold, like BasicModernTCN/modern_tcn.py.
It is not Cory's main model.

Why: the plain TCN reads only the LAST time step of its last level. DeepVol (Moreno-Pino & Zohren 2024, p. 1114)
adds Bahdanau (additive) attention to its dilated causal convs. The paper doesn't say exactly where the attention
sits, and no code is published, so we test the two readings:

    mode='time'  : attend over the last level's output at every minute of the window (L keys).
                   Can the head use the whole window, not just the final step?
    mode='layer' : attend over every level's output at the last minute (n_levels keys).
                   A data-dependent version of DeepVol eq. 27's per-layer weights alpha_l: lets the head pick
                   short- or long-receptive-field features, and the weights show which scale matters when.

In both modes:
    query  q = [h_last, ctx]      (h_last = last level, last minute; ctx has the one-hot time-of-day bucket)
    score  e_i = v^T tanh(W_k k_i + W_q q + p_i)      (Bahdanau et al. 2015, App. A.1.2 p. 12, plus a learned position term p_i)
    alpha  = softmax(e)  over the keys i            (their eq. 6)
    a      = sum_i alpha_i k_i                      (their eq. 5, the 'context vector')
    y_hat  = base + MLP([h_last, a, ctx])             (last MLP layer zero-initialized: y_hat = base at step 0)

Causality: every key comes from a window whose last row is the forecast origin t, and the TCN body is causal.
So no input after t can reach y_hat. Attention over the window is allowed to look at all of it (it is all <= t).
tests/test_attn_tcn.py checks this, and the notebook re-checks it on the real pipeline.

The TCN body (CausalConv1d, TemporalBlock, levels_for) is copied verbatim from
BasicModernTCN/basic_modern_tcn_earnings.ipynb (cell 14), so it is exactly the comparator tcn_L390_hard_ce's body.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm

MODES = ("time", "layer")


# ----------------------------------------------------------------------------------------------------------------
# TCN body: verbatim from the earnings notebook (Bai, Kolter & Koltun 2018 block)
# ----------------------------------------------------------------------------------------------------------------
class CausalConv1d(nn.Module):
    def __init__(self, c_in, c_out, k, d):
        super().__init__()
        self.pad = (k - 1) * d
        conv = nn.Conv1d(c_in, c_out, k, dilation=d)
        nn.init.normal_(conv.weight, 0, 0.01)
        self.conv = weight_norm(conv)

    def forward(self, x):
        return self.conv(F.pad(x, (self.pad, 0)))


class TemporalBlock(nn.Module):
    def __init__(self, c_in, c_out, k, d, p):
        super().__init__()
        self.conv1, self.conv2 = CausalConv1d(c_in, c_out, k, d), CausalConv1d(c_out, c_out, k, d)
        self.drop = nn.Dropout(p)
        self.down = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x):
        h = self.drop(F.relu(self.conv1(x)))
        h = self.drop(F.relu(self.conv2(h)))
        return F.relu(h + self.down(x))


def levels_for(lookback, k):
    """Fewest levels whose receptive field 1 + 2(k-1)(2^n - 1) covers the window."""
    n = 1
    while 1 + 2 * (k - 1) * (2 ** n - 1) < lookback:
        n += 1
    return n


def level_rfs(n_levels, k):
    """Receptive field (in minutes) of each level's output: level i (0-based) sees 1 + 2(k-1)(2^(i+1) - 1) minutes."""
    return [1 + 2 * (k - 1) * (2 ** (i + 1) - 1) for i in range(n_levels)]


class TCNForecaster(nn.Module):
    """The comparator's plain TCN (last-step readout), verbatim apart from n_vars being an argument."""

    def __init__(self, n_vars, n_ctx, hp, lookback, amp=None):
        super().__init__()
        n = levels_for(lookback, hp["kernel"])
        self.net = nn.Sequential(*[TemporalBlock(n_vars if i == 0 else hp["hidden"], hp["hidden"], hp["kernel"], 2 ** i,
                                                 hp["dropout"]) for i in range(n)])
        self.head = nn.Sequential(nn.Linear(hp["hidden"] + n_ctx, hp["head_hidden"]), nn.GELU(), nn.Dropout(hp["dropout"]),
                                  nn.Linear(hp["head_hidden"], 1))
        nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)
        self.amp = amp

    def encode(self, x):
        with torch.autocast(device_type=x.device.type, dtype=self.amp or torch.float32, enabled=self.amp is not None):
            return self.net(x.transpose(1, 2))

    def forward(self, x, ctx, base):
        h = self.encode(x)[..., -1].float()
        return base + self.head(torch.cat([h, ctx], dim=-1)).squeeze(-1)


# ----------------------------------------------------------------------------------------------------------------
# Additive attention (Bahdanau et al. 2015)
# ----------------------------------------------------------------------------------------------------------------
class AdditiveAttention(nn.Module):
    """e_i = v^T tanh(W_k k_i + W_q q + p_i);  alpha = softmax_i(e);  a = sum_i alpha_i k_i.

    keys  : (B, N, d_key)   N = window minutes (time mode) or TCN levels (layer mode)
    query : (B, d_query)
    p_i   : a learned vector per key position (n_pos = N), so the score can depend on WHERE a key is
            (which lag, which level), not only on what it contains.

    Init: v = 0, so every score is 0 and alpha is uniform. At step 0 the readout is plain average pooling, and
    training moves it away from that only if it helps. (Bahdanau et al. also initialize v_a to zero, App. B.)
    """

    def __init__(self, d_key, d_query, d_attn, n_pos, learned=True):
        super().__init__()
        self.W_k = nn.Linear(d_key, d_attn, bias=False)
        self.W_q = nn.Linear(d_query, d_attn)
        self.pos = nn.Parameter(torch.zeros(n_pos, d_attn))
        self.v = nn.Linear(d_attn, 1, bias=False)
        nn.init.zeros_(self.v.weight)
        # learned=False freezes v at 0: every score stays 0, alpha stays uniform, and the readout is plain average
        # pooling. That is the control which separates "the head sees a window summary" from "the model learns
        # where to look".
        self.v.weight.requires_grad_(learned)

    def forward(self, keys, query):
        assert keys.shape[1] == self.pos.shape[0], f"{keys.shape[1]} keys but {self.pos.shape[0]} position vectors"
        e = self.v(torch.tanh(self.W_k(keys) + self.W_q(query)[:, None, :] + self.pos)).squeeze(-1)   # (B, N)
        alpha = torch.softmax(e, dim=-1)
        a = torch.einsum("bn,bnd->bd", alpha, keys)                                                  # (B, d_key)
        return a, alpha


# ----------------------------------------------------------------------------------------------------------------
# TCN + attention readout
# ----------------------------------------------------------------------------------------------------------------
class AttnTCNForecaster(nn.Module):
    """hp: the TCN's keys (hidden, kernel, dropout, head_hidden) + attn_dim.
    learned=False gives the mean-pooling control (uniform alpha; same head and parameter count)."""

    def __init__(self, n_vars, n_ctx, hp, lookback, mode, amp=None, learned=True):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        self.mode, self.lookback, self.amp = mode, lookback, amp
        H, k = hp["hidden"], hp["kernel"]
        self.n_levels = levels_for(lookback, k)
        self.rfs = level_rfs(self.n_levels, k)
        # Same blocks, same order, same init as TCNForecaster.net (a ModuleList so each level's output is kept).
        self.blocks = nn.ModuleList([TemporalBlock(n_vars if i == 0 else H, H, k, 2 ** i, hp["dropout"])
                                     for i in range(self.n_levels)])
        n_pos = lookback if mode == "time" else self.n_levels
        self.attn = AdditiveAttention(d_key=H, d_query=H + n_ctx, d_attn=hp["attn_dim"], n_pos=n_pos, learned=learned)
        self.head = nn.Sequential(nn.Linear(2 * H + n_ctx, hp["head_hidden"]), nn.GELU(), nn.Dropout(hp["dropout"]),
                                  nn.Linear(hp["head_hidden"], 1))
        nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)

    def encode(self, x):
        """x: (B, L, C) -> list of each level's output, each (B, H, L). Runs under bf16 autocast on GPU."""
        with torch.autocast(device_type=x.device.type, dtype=self.amp or torch.float32, enabled=self.amp is not None):
            h, outs = x.transpose(1, 2), []
            for blk in self.blocks:
                h = blk(h)
                outs.append(h)
        return outs

    def keys(self, outs):
        """The attention keys in the parameters' dtype (fp32 in training, even when the body ran in bf16):
        (B, L, H) in time mode, (B, n_levels, H) in layer mode."""
        dt = self.head[0].weight.dtype
        if self.mode == "time":
            return outs[-1].to(dt).transpose(1, 2)
        return torch.stack([o[..., -1] for o in outs], dim=1).to(dt)

    def forward(self, x, ctx, base, return_attn=False):
        if x.shape[1] != self.lookback:
            raise ValueError(f"window has {x.shape[1]} minutes, the model was built for {self.lookback}")
        outs = self.encode(x)
        h_last = outs[-1][..., -1].to(self.head[0].weight.dtype)   # (B, H): what the plain TCN reads (fp32)
        a, alpha = self.attn(self.keys(outs), torch.cat([h_last, ctx], dim=-1))
        y_hat = base + self.head(torch.cat([h_last, a, ctx], dim=-1)).squeeze(-1)
        return (y_hat, alpha) if return_attn else y_hat


# ================================================================================================================
# v2 (Nov 5): 5-minute patching + multi-head additive attention (basic_attn_tcn2.ipynb)
# ================================================================================================================
# Why: v1's attention found one thing (today's opening bar) and the 1-day window gave it little else to find. A long
# window is where attention should beat a TCN, but an unpatched 5-day TCN was 8x slower. So v2 patches the minutes into
# 5-minute tokens first (1950 min -> 390 tokens, the same length v1's TCN ran on), and its attention:
#   - has several heads (each can look at a different place: the open, the last few tokens, yesterday's close, ...);
#   - uses keys [level-1 output ; last-level output] per token: level 1 is barely smoothed, so sharp events survive;
#   - attends over tokens, which are less noisy than single minutes.

class PatchStem(nn.Module):
    """Conv1d(kernel = stride = patch): token n = minutes [patch*n, patch*n + patch - 1] of the window.
    The window's last minute is the origin, so the last token ends at the origin. L must be a multiple of patch."""

    def __init__(self, n_vars, H, patch=5):
        super().__init__()
        self.patch = patch
        self.conv = nn.Conv1d(n_vars, H, kernel_size=patch, stride=patch)

    def forward(self, x):
        """x: (B, L, C) -> (B, H, L // patch)."""
        if x.shape[1] % self.patch:
            raise ValueError(f"window length {x.shape[1]} is not a multiple of the patch size {self.patch}")
        return self.conv(x.transpose(1, 2))


class MultiHeadAdditiveAttention(nn.Module):
    """n_heads independent additive (Bahdanau) attentions over the same keys:
        e_hi = v_h^T tanh(W_k^h k_i + W_q^h q + p_hi),   alpha_h = softmax_i(e_h),   a_h = sum_i alpha_hi W_v k_i
    W_v (d_key -> d_value) is shared by the heads. v_h = 0 at init, so every head starts as average pooling;
    the heads still diverge because their W_k^h, W_q^h start from different random values.
    Returns (a: (B, n_heads * d_value), alpha: (B, n_heads, N))."""

    def __init__(self, d_key, d_query, d_attn, n_pos, n_heads, d_value):
        super().__init__()
        self.n_heads, self.d_attn = n_heads, d_attn
        self.W_k = nn.Linear(d_key, n_heads * d_attn, bias=False)
        self.W_q = nn.Linear(d_query, n_heads * d_attn)
        self.pos = nn.Parameter(torch.zeros(n_heads, n_pos, d_attn))
        self.v = nn.Parameter(torch.zeros(n_heads, d_attn))
        self.W_v = nn.Linear(d_key, d_value)

    def forward(self, keys, query):
        B, N, _ = keys.shape
        assert N == self.pos.shape[1], f"{N} keys but {self.pos.shape[1]} position vectors"
        kh = self.W_k(keys).view(B, N, self.n_heads, self.d_attn).permute(0, 2, 1, 3)        # (B, h, N, d)
        qh = self.W_q(query).view(B, self.n_heads, 1, self.d_attn)                          # (B, h, 1, d)
        e = torch.einsum("bhnd,hd->bhn", torch.tanh(kh + qh + self.pos), self.v)           # (B, h, N)
        alpha = torch.softmax(e, dim=-1)
        a = torch.einsum("bhn,bnd->bhd", alpha, self.W_v(keys))                             # (B, h, d_value)
        return a.reshape(B, -1), alpha


class PatchedTCNForecaster(nn.Module):
    """'ptcn': PatchStem -> the same Bai blocks over tokens -> last token + ctx -> zero-init head.
    hp: the TCN's keys (hidden, kernel, dropout, head_hidden)."""

    def __init__(self, n_vars, n_ctx, hp, lookback, amp=None, patch=5):
        super().__init__()
        if lookback % patch:
            raise ValueError(f"lookback {lookback} is not a multiple of the patch size {patch}")
        H, k = hp["hidden"], hp["kernel"]
        self.lookback, self.amp, self.n_tokens = lookback, amp, lookback // patch
        self.stem = PatchStem(n_vars, H, patch)
        self.n_levels = levels_for(self.n_tokens, k)
        self.rfs = [patch * r for r in level_rfs(self.n_levels, k)]      # receptive field of each level, in minutes
        self.blocks = nn.ModuleList([TemporalBlock(H, H, k, 2 ** i, hp["dropout"]) for i in range(self.n_levels)])
        self.head = self._head(H + n_ctx, hp)

    @staticmethod
    def _head(d_in, hp):
        head = nn.Sequential(nn.Linear(d_in, hp["head_hidden"]), nn.GELU(), nn.Dropout(hp["dropout"]),
                             nn.Linear(hp["head_hidden"], 1))
        nn.init.zeros_(head[-1].weight); nn.init.zeros_(head[-1].bias)
        return head

    def encode(self, x):
        """x: (B, L, C) -> list of each level's output over tokens, each (B, H, L // patch). bf16 autocast on GPU."""
        if x.shape[1] != self.lookback:
            raise ValueError(f"window has {x.shape[1]} minutes, the model was built for {self.lookback}")
        with torch.autocast(device_type=x.device.type, dtype=self.amp or torch.float32, enabled=self.amp is not None):
            h, outs = self.stem(x), []
            for blk in self.blocks:
                h = blk(h)
                outs.append(h)
        return outs

    def forward(self, x, ctx, base):
        h_last = self.encode(x)[-1][..., -1].to(self.head[0].weight.dtype)
        return base + self.head(torch.cat([h_last, ctx], dim=-1)).squeeze(-1)


class PatchedAttnTCNForecaster(PatchedTCNForecaster):
    """'mattn': the ptcn body + multi-head additive attention over all tokens.
    keys k_i = [level-1 output ; last-level output] at token i; query = [h_last, ctx];
    head input = [h_last, a_1 ... a_heads, ctx]. hp adds attn_dim and n_heads."""

    def __init__(self, n_vars, n_ctx, hp, lookback, amp=None, patch=5):
        super().__init__(n_vars, n_ctx, hp, lookback, amp, patch)
        H, nh = hp["hidden"], hp["n_heads"]
        self.attn = MultiHeadAdditiveAttention(d_key=2 * H, d_query=H + n_ctx, d_attn=hp["attn_dim"],
                                               n_pos=self.n_tokens, n_heads=nh, d_value=H)
        self.head = self._head(H + nh * H + n_ctx, hp)

    def forward(self, x, ctx, base, return_attn=False):
        outs = self.encode(x)
        dt = self.head[0].weight.dtype
        h_last = outs[-1][..., -1].to(dt)
        keys = torch.cat([outs[0], outs[-1]], dim=1).transpose(1, 2).to(dt)      # (B, T, 2H)
        a, alpha = self.attn(keys, torch.cat([h_last, ctx], dim=-1))
        y_hat = base + self.head(torch.cat([h_last, a, ctx], dim=-1)).squeeze(-1)
        return (y_hat, alpha) if return_attn else y_hat


# ----------------------------------------------------------------------------------------------------------------
# EMA of weights (the BasicModernTCN/basic_modern_tcn_ema.ipynb recipe, cell 18), for v2's dual raw/EMA tracking
# ----------------------------------------------------------------------------------------------------------------
def ema_decay(halflife_epochs, spe, batch_size):
    """Per-step decay whose half-life is `halflife_epochs` epochs: d ** (steps per epoch * halflife) = 1/2."""
    import math
    return 0.5 ** (1 / (halflife_epochs * math.ceil(spe / batch_size)))


@torch.no_grad()
def ema_update(ema, model, d):
    """ema <- d * ema + (1 - d) * live, parameter by parameter (weight_norm's g and v are averaged). No randomness."""
    for pe, p in zip(ema.parameters(), model.parameters()):
        pe.lerp_(p, 1 - d)
    for be, b in zip(ema.buffers(), model.buffers()):
        be.copy_(b)
