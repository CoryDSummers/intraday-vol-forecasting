"""BasicAltArch: eight alternative bodies / attention readouts for the patched TCN (scaffold).

Written by Claude at Cory's request (Nov 7, 2026) to test the alternatives diagrammed in the Nov 7 session.
It is NOT Cory's main model (that stays models/hybrid.py). Every class has the interface of the earlier scaffolds:

    model(x (B, L, C), ctx (B, n_ctx), base (B,), return_attn=False) -> y_hat (B,)   [or (y_hat, weights or None)]
    y_hat = base + head(cat[z, ctx]),   head's last layer zero-initialized  =>  y_hat = base at step 0
    model.encode(x, ctx) -> per-token body features (B, D, T): token n depends only on minutes <= 5n + 4

The body runs under bf16 autocast on GPU (amp = torch.bfloat16); attention/VSN weights and the head run in the
parameters' dtype (fp32 in training). The token grid is the PatchStem's: token n = minutes [5n, 5n + 4] of the
window, and the window's last minute is the forecast origin t, so the last token ends exactly at t.

  kind      panel  what changes vs. ptcn (PatchStem -> Bai blocks -> last token -> head)
  gated     (a)    WaveNet blocks: tanh(a) * sigmoid(b), 1x1 residual + 1x1 skip; readout = ReLU(sum of skips)
  film      (b)    each Bai block's second conv output is modulated by gamma_l(ctx), beta_l(ctx) (FiLM)
  rnn       (c)    a GRU or LSTM over the tokens instead of convolutions (runs in fp32)
  mscale    (d)    pooled copies of the tokens at x1, x2, x6, x13 (5 to 65 min), a small TCN per scale,
                   bottom-up then top-down mixing; readout = the last token of every scale
  vsn       (e)    variable selection: a per-channel 5-minute embedding, softmax weights over the 16 channels
                   per token (given that token's embeddings and ctx), weighted sum -> Bai blocks
  xmkt      (f)    a stock tower (11 channels) and a SPY tower (5 channels); the last stock token (+ ctx)
                   queries every SPY token with multi-head dot-product attention
  dayattn   (g)    the mattn body (keys = [level 1 ; last level]) but attention only over <= 22 chosen tokens:
                   the last 6 day opens, the same time of day on the 4 previous days, the last 12 tokens (1 h)
  tcnattn   (h)    TCN -> Mamba-3's skeleton with causal self-attention (RoPE) in place of the Mamba-3 mixer

Reused, not copied: TemporalBlock / CausalConv1d / levels_for / PatchStem / MultiHeadAdditiveAttention /
PatchedTCNForecaster (BasicAttnTCN/attn_tcn.py), LocalTCN (BasicTCNMamba3/tcn_mamba3_fc.py),
SwiGLU and Mamba3Layer (BasicMamba3/mamba3_fc.py). tests/test_alt_arch.py checks causality, init and shapes.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ivol.exploration.BasicAttnTCN.attn_tcn import (CausalConv1d, MultiHeadAdditiveAttention, PatchedAttnTCNForecaster,
                                   PatchedTCNForecaster, PatchStem, TemporalBlock, levels_for)
from ivol.exploration.BasicMamba3.mamba3_fc import Mamba3Layer, PatchStem as TokenStem
from ivol.exploration.BasicTCNMamba3.tcn_mamba3_fc import LocalTCN

PATCH = 5
N_STOCK_CH = 11          # CH_NAMES order: 11 stock channels, then 5 SPY channels
NEW_DAY_IDX = 6          # CH_NAMES[6] == 'new_day' (1 on the 09:30 minute, else 0)
TOKENS_PER_DAY = 78      # 390 minutes / 5; processed_5y drops half days, so every day has 390 minutes
KINDS = ("gated", "film", "rnn", "mscale", "vsn", "xmkt", "dayattn", "tcnattn")


def make_head(d_in, hp):
    """Linear -> GELU -> Dropout -> Linear(1), last layer zero-initialized (y_hat = base at step 0)."""
    return PatchedTCNForecaster._head(d_in, hp)


class _AltBase(nn.Module):
    """Shared plumbing: window-length check, autocast context, head, forward."""

    def __init__(self, lookback, amp):
        super().__init__()
        if lookback % PATCH:
            raise ValueError(f"lookback {lookback} is not a multiple of the patch size {PATCH}")
        self.lookback, self.amp, self.n_tokens = lookback, amp, lookback // PATCH

    def _autocast(self, x):
        return torch.autocast(device_type=x.device.type, dtype=self.amp or torch.float32, enabled=self.amp is not None)

    def _dt(self):
        return self.head[0].weight.dtype

    def readout(self, x, ctx):
        """-> (z (B, d_z) in the head's dtype, weights or None). Default: the last token of encode()."""
        return self.encode(x, ctx)[..., -1].to(self._dt()), None

    def forward(self, x, ctx, base, return_attn=False):
        if x.shape[1] != self.lookback:
            raise ValueError(f"window has {x.shape[1]} minutes, the model was built for {self.lookback}")
        z, w = self.readout(x, ctx)
        y_hat = base + self.head(torch.cat([z, ctx.to(z.dtype)], dim=-1)).squeeze(-1)
        return (y_hat, w) if return_attn else y_hat


# ------------------------------------------------------------------------------------------------------------------
# (a) gated TCN + skip-sum readout (WaveNet-style)
# ------------------------------------------------------------------------------------------------------------------
def levels_single(n, k):
    """Fewest WaveNet levels (ONE conv each, dilations 1, 2, 4, ...) whose receptive field 1 + (k-1)(2^L - 1) >= n."""
    L = 1
    while 1 + (k - 1) * (2 ** L - 1) < n:
        L += 1
    return L


class GatedBlock(nn.Module):
    """h -> (h + W_res z, W_skip z),  z = Dropout(tanh(a) * sigmoid(b)),  [a ; b] = causal dilated conv(h) (H -> 2H)."""

    def __init__(self, H, k, d, p):
        super().__init__()
        self.conv = CausalConv1d(H, 2 * H, k, d)
        self.res, self.skip = nn.Conv1d(H, H, 1), nn.Conv1d(H, H, 1)
        self.drop = nn.Dropout(p)

    def forward(self, h):
        a, b = self.conv(h).chunk(2, dim=1)
        z = self.drop(torch.tanh(a) * torch.sigmoid(b))
        return h + self.res(z), self.skip(z)


class GatedTCNForecaster(_AltBase):
    """hp: hidden, kernel, dropout, head_hidden."""

    def __init__(self, n_vars, n_ctx, hp, lookback, amp=None):
        super().__init__(lookback, amp)
        H, k = hp["hidden"], hp["kernel"]
        self.stem = PatchStem(n_vars, H, PATCH)
        self.n_levels = levels_single(self.n_tokens, k)
        self.blocks = nn.ModuleList([GatedBlock(H, k, 2 ** i, hp["dropout"]) for i in range(self.n_levels)])
        self.head = make_head(H + n_ctx, hp)

    def encode(self, x, ctx=None):
        with self._autocast(x):
            h, skips = self.stem(x), 0
            for blk in self.blocks:
                h, s = blk(h)
                skips = skips + s
            return F.relu(skips)


# ------------------------------------------------------------------------------------------------------------------
# (b) FiLM: context-conditioned Bai blocks
# ------------------------------------------------------------------------------------------------------------------
class FiLMBlock(TemporalBlock):
    """The Bai block with h <- gamma * h + beta applied to the second conv's output (before its ReLU):
    drop(relu(conv1 x)) -> conv2 -> FiLM -> drop(relu(.)) -> relu(. + down(x)). Same submodules as TemporalBlock."""

    def forward(self, x, gamma, beta):
        h = self.drop(F.relu(self.conv1(x)))
        h = self.conv2(h) * gamma[..., None] + beta[..., None]
        h = self.drop(F.relu(h))
        return F.relu(h + self.down(x))


class FiLMTCNForecaster(_AltBase):
    """hp: hidden, kernel, dropout, head_hidden, film_hidden. gamma = 1 + MLP(ctx)[:H], beta = MLP(ctx)[H:] per level;
    the MLP's last layer is zero-initialized, so at step 0 every block is exactly the plain Bai block."""

    def __init__(self, n_vars, n_ctx, hp, lookback, amp=None):
        super().__init__(lookback, amp)
        H, k = hp["hidden"], hp["kernel"]
        self.H = H
        self.stem = PatchStem(n_vars, H, PATCH)
        self.n_levels = levels_for(self.n_tokens, k)
        self.blocks = nn.ModuleList([FiLMBlock(H, H, k, 2 ** i, hp["dropout"]) for i in range(self.n_levels)])
        self.film = nn.Sequential(nn.Linear(n_ctx, hp["film_hidden"]), nn.GELU(),
                                  nn.Linear(hp["film_hidden"], 2 * H * self.n_levels))
        nn.init.zeros_(self.film[-1].weight); nn.init.zeros_(self.film[-1].bias)
        self.head = make_head(H + n_ctx, hp)

    def film_params(self, ctx):
        """-> gamma, beta, each (B, n_levels, H)."""
        g = self.film(ctx.to(self.film[0].weight.dtype)).view(-1, self.n_levels, 2, self.H)
        return 1 + g[:, :, 0], g[:, :, 1]

    def encode(self, x, ctx):
        gamma, beta = self.film_params(ctx)
        with self._autocast(x):
            h = self.stem(x)
            for i, blk in enumerate(self.blocks):
                h = blk(h, gamma[:, i].to(h.dtype), beta[:, i].to(h.dtype))
            return h


# ------------------------------------------------------------------------------------------------------------------
# (c) recurrent body
# ------------------------------------------------------------------------------------------------------------------
class RNNForecaster(_AltBase):
    """hp: hidden, rnn ('gru' | 'lstm'), rnn_layers, dropout, head_hidden. PatchStem tokens -> unidirectional RNN.
    The RNN runs in fp32 with autocast off (cuDNN's bf16 RNN support is not guaranteed); 78 tokens are cheap."""

    def __init__(self, n_vars, n_ctx, hp, lookback, amp=None):
        super().__init__(lookback, amp)
        H, n_layers = hp["hidden"], hp["rnn_layers"]
        if hp["rnn"] not in ("gru", "lstm"):
            raise ValueError(f"rnn must be 'gru' or 'lstm', got {hp['rnn']!r}")
        self.stem = PatchStem(n_vars, H, PATCH)
        cls = nn.GRU if hp["rnn"] == "gru" else nn.LSTM
        self.rnn = cls(H, H, num_layers=n_layers, batch_first=True, dropout=hp["dropout"] if n_layers > 1 else 0.0)
        self.head = make_head(H + n_ctx, hp)

    def encode(self, x, ctx=None):
        with self._autocast(x):
            h = self.stem(x)                                                 # (B, H, T)
        with torch.autocast(device_type=x.device.type, enabled=False):
            out, _ = self.rnn(h.transpose(1, 2).to(self.stem.conv.weight.dtype))
        return out.transpose(1, 2)                                           # (B, H, T)


# ------------------------------------------------------------------------------------------------------------------
# (d) learned multiscale (TimeMixer-style), strictly causal per token
# ------------------------------------------------------------------------------------------------------------------
def pool_to(h, r):
    """(B, D, T) -> (B, D, T / r): mean over bins [j r, j r + r - 1]. T % r == 0, so the last bin ends at t."""
    return h if r == 1 else F.avg_pool1d(h, r, r)


def up_causal(z, r, T, shift=True):
    """Coarse (B, D, T / r) -> fine grid (B, D, T). Fine token p gets the last COMPLETED coarse bin,
    floor((p + 1) / r) - 1 (zeros before the first one), so it never sees a token after p.
    shift=False is the leaky version (bin floor(p / r)), kept only so the tests can show the check catches it."""
    if r == 1:
        return z
    up = z.repeat_interleave(r, dim=-1)
    return F.pad(up, (r - 1, 0))[..., :T] if shift else up


class MultiScaleForecaster(_AltBase):
    """hp: hidden, kernel, dropout, head_hidden, scale_levels. Scales (in tokens) 1, 2, 6, 13 = 5, 10, 30, 65 min.

    tokens h (B, H, T) -> z_s = TCN_s(pool_s(h))  for every scale s
    bottom-up (fine -> coarse):  z_s += W_s^bu pool_s(up(z_{s-1}))
    top-down  (coarse -> fine):  z_s += W_s^td pool_s(up(z_{s+1}))
    encode() returns every scale on the fine grid, each shifted causally; the readout is its last token
    (= the last bin of every scale, which ends exactly at t).

    Depth: every scale's TCN has scale_levels Bai blocks (dilations 1, 2, 4, ...), except the COARSEST scale, which gets
    max(scale_levels, levels_for(its number of bins, k)) so its receptive field covers the whole window. The mixing
    can't see further back than the coarsest scale, so without this a long window would be partly invisible.
    (Nov 8.) At L390 the coarsest scale has 6 bins, already covered by 2 levels for every kernel in the search space,
    so L390 models are unchanged (checked bit-for-bit on trained checkpoints). At L1950 it has 30 bins: 3-4 levels."""

    SCALES = (1, 2, 6, 13)

    def __init__(self, n_vars, n_ctx, hp, lookback, amp=None, scales=SCALES, causal_up=True):
        super().__init__(lookback, amp)
        H, k, nl = hp["hidden"], hp["kernel"], hp["scale_levels"]
        self.scales = tuple(r for r in scales if self.n_tokens % r == 0)
        if self.scales != tuple(scales):
            raise ValueError(f"{self.n_tokens} tokens are not divisible by every scale {scales}")
        self.causal_up = causal_up
        self.stem = PatchStem(n_vars, H, PATCH)
        self.depths = [nl] * (len(self.scales) - 1) + [max(nl, levels_for(self.n_tokens // self.scales[-1], k))]
        self.tcns = nn.ModuleList([nn.Sequential(*[TemporalBlock(H, H, k, 2 ** i, hp["dropout"]) for i in range(d)])
                                   for d in self.depths])
        self.bu = nn.ModuleList([nn.Conv1d(H, H, 1) for _ in self.scales[1:]])
        self.td = nn.ModuleList([nn.Conv1d(H, H, 1) for _ in self.scales[:-1]])
        self.head = make_head(H * len(self.scales) + n_ctx, hp)

    def per_scale(self, i, z):
        """Hook between scale i's TCN and the mixing: (B, H, T / r) -> (B, H, T / r). Identity here;
        mscale_ext.MScaleMambaForecaster puts a Mamba-3 stack in it."""
        return z

    def scale_feats(self, x):
        """-> list of every scale's mixed features on ITS OWN grid, each (B, H, T / r). Bin j of scale r covers
        tokens [j r, j r + r - 1], so every bin ends at or before the origin t."""
        T = self.n_tokens
        with self._autocast(x):
            h = self.stem(x)
            z = [self.per_scale(i, tcn(pool_to(h, r))) for i, (tcn, r) in enumerate(zip(self.tcns, self.scales))]
            for i in range(1, len(z)):                                           # bottom-up
                fine = up_causal(z[i - 1], self.scales[i - 1], T, self.causal_up)
                z[i] = z[i] + self.bu[i - 1](pool_to(fine, self.scales[i]))
            for i in range(len(z) - 2, -1, -1):                                  # top-down
                fine = up_causal(z[i + 1], self.scales[i + 1], T, self.causal_up)
                z[i] = z[i] + self.td[i](pool_to(fine, self.scales[i]))
            return z

    def encode(self, x, ctx=None):
        z = self.scale_feats(x)
        with self._autocast(x):
            return torch.cat([up_causal(zi, r, self.n_tokens, self.causal_up) for zi, r in zip(z, self.scales)], dim=1)

    def readout(self, x, ctx):
        """The last bin of every scale (it ends at t). Read directly, not through the shifted fine grid,
        whose last position equals it anyway."""
        e = self.encode(x, ctx)
        return e[..., -1].to(self._dt()), None


# ------------------------------------------------------------------------------------------------------------------
# (e) variable selection over the input channels (TFT VSN / DA-RNN input attention), per 5-minute token
# ------------------------------------------------------------------------------------------------------------------
class VSNForecaster(_AltBase):
    """hp: hidden, kernel, dropout, head_hidden, d_embed, vsn_hidden.

    e_c   = Conv1d_c(x_c; kernel = stride = 5)            per-channel 5-minute embedding, (B, C, d, T)  (grouped conv)
    w_t   = softmax_c( W_o ELU(W_a [e_1 .. e_C]_t + W_c ctx) )                                 (B, T, C)
    x~_t  = sum_c w_tc e_tc                                                                    (B, d, T)
    x~ -> 1x1 conv (d -> H) -> Bai blocks (as ptcn) -> last token -> head.
    W_o = 0 at init: every channel starts with weight 1/C. The gate is a GRN simplified to one hidden layer."""

    def __init__(self, n_vars, n_ctx, hp, lookback, amp=None):
        super().__init__(lookback, amp)
        H, k, d = hp["hidden"], hp["kernel"], hp["d_embed"]
        self.C, self.d = n_vars, d
        self.embed = nn.Conv1d(n_vars, n_vars * d, kernel_size=PATCH, stride=PATCH, groups=n_vars)
        self.w_a = nn.Linear(n_vars * d, hp["vsn_hidden"])
        self.w_c = nn.Linear(n_ctx, hp["vsn_hidden"], bias=False)
        self.w_o = nn.Linear(hp["vsn_hidden"], n_vars)
        nn.init.zeros_(self.w_o.weight); nn.init.zeros_(self.w_o.bias)
        self.proj = nn.Conv1d(d, H, 1)
        self.n_levels = levels_for(self.n_tokens, k)
        self.blocks = nn.ModuleList([TemporalBlock(H, H, k, 2 ** i, hp["dropout"]) for i in range(self.n_levels)])
        self.head = make_head(H + n_ctx, hp)

    def select(self, x, ctx):
        """-> (x~ (B, d, T), weights (B, T, C)) in the parameters' dtype."""
        dt = self.w_o.weight.dtype
        B = x.shape[0]
        with self._autocast(x):
            e = self.embed(x.transpose(1, 2))                                   # (B, C*d, T)
        e = e.to(dt).view(B, self.C, self.d, -1)                                # (B, C, d, T)
        a = e.permute(0, 3, 1, 2).reshape(B, -1, self.C * self.d)               # (B, T, C*d)
        logits = self.w_o(F.elu(self.w_a(a) + self.w_c(ctx.to(dt))[:, None, :]))
        w = torch.softmax(logits, dim=-1)                                       # (B, T, C)
        xt = torch.einsum("btc,bcdt->bdt", w, e)
        return xt, w

    def encode(self, x, ctx):
        xt, _ = self.select(x, ctx)
        with self._autocast(x):
            h = self.proj(xt)
            for blk in self.blocks:
                h = blk(h)
            return h

    def readout(self, x, ctx):
        xt, w = self.select(x, ctx)
        with self._autocast(x):
            h = self.proj(xt)
            for blk in self.blocks:
                h = blk(h)
        return h[..., -1].to(self._dt()), w


# ------------------------------------------------------------------------------------------------------------------
# (f) stock -> market cross-attention
# ------------------------------------------------------------------------------------------------------------------
class _Tower(nn.Module):
    """PatchStem + Bai blocks over tokens (the ptcn body) for a subset of channels."""

    def __init__(self, n_vars, H, k, n_tokens, p):
        super().__init__()
        self.stem = PatchStem(n_vars, H, PATCH)
        self.blocks = nn.Sequential(*[TemporalBlock(H, H, k, 2 ** i, p) for i in range(levels_for(n_tokens, k))])

    def forward(self, x):
        return self.blocks(self.stem(x))                                        # (B, H, T)


class CrossMarketForecaster(_AltBase):
    """hp: hidden, kernel, dropout, head_hidden, n_heads. Needs the SPY channels (n_vars = 11 + 5).
    q = W_q [s_last ; ctx]  (one query: the last stock token),  keys/values = every SPY token (all <= t),
    a = MHA(q, M, M);  head input = [s_last ; m_last ; a ; ctx]. With one query at t, no mask is needed."""

    def __init__(self, n_vars, n_ctx, hp, lookback, amp=None, n_stock=N_STOCK_CH):
        super().__init__(lookback, amp)
        if n_vars <= n_stock:
            raise ValueError(f"xmkt needs the SPY channels: n_vars {n_vars} <= n_stock {n_stock}")
        H, k = hp["hidden"], hp["kernel"]
        self.n_stock = n_stock
        self.stock = _Tower(n_stock, H, k, self.n_tokens, hp["dropout"])
        self.market = _Tower(n_vars - n_stock, H, k, self.n_tokens, hp["dropout"])
        self.q = nn.Linear(H + n_ctx, H)
        self.mha = nn.MultiheadAttention(H, hp["n_heads"], batch_first=True)
        self.head = make_head(3 * H + n_ctx, hp)

    def encode(self, x, ctx=None):
        with self._autocast(x):
            return torch.cat([self.stock(x[..., :self.n_stock]), self.market(x[..., self.n_stock:])], dim=1)

    def readout(self, x, ctx):
        dt = self._dt()
        with self._autocast(x):
            S, M = self.stock(x[..., :self.n_stock]), self.market(x[..., self.n_stock:])
        s_last, M = S[..., -1].to(dt), M.to(dt).transpose(1, 2)                  # (B, H), (B, T, H)
        q = self.q(torch.cat([s_last, ctx.to(dt)], dim=-1))[:, None, :]
        a, w = self.mha(q, M, M, need_weights=True, average_attn_weights=False)  # (B, 1, H), (B, heads, 1, T)
        return torch.cat([s_last, M[:, -1], a[:, 0]], dim=-1), w[:, :, 0]


# ------------------------------------------------------------------------------------------------------------------
# (g) structured, day-aligned attention (mattn body, chosen keys only)
# ------------------------------------------------------------------------------------------------------------------
class MaskedMultiHeadAdditiveAttention(MultiHeadAdditiveAttention):
    """attn_tcn's multi-head additive attention with a key mask: e = -inf where mask is False.
    pos holds one learned vector per key SLOT (here: open k days back, same time of day k days back, recent j)."""

    def forward(self, keys, query, mask):
        B, N, _ = keys.shape
        kh = self.W_k(keys).view(B, N, self.n_heads, self.d_attn).permute(0, 2, 1, 3)
        qh = self.W_q(query).view(B, self.n_heads, 1, self.d_attn)
        e = torch.einsum("bhnd,hd->bhn", torch.tanh(kh + qh + self.pos), self.v)
        e = e.masked_fill(~mask[:, None, :], float("-inf"))
        alpha = torch.softmax(e, dim=-1)
        a = torch.einsum("bhn,bnd->bhd", alpha, self.W_v(keys))
        return a.reshape(B, -1), alpha


class DayAttnForecaster(PatchedTCNForecaster):
    """hp: the ptcn keys + attn_dim, n_heads. Same body and keys as mattn ([level 1 ; last level] per token),
    but the attention sees only these slots (most recent first), not all tokens:
      n_open = 6   tokens whose first minute is a day's 09:30 (from the new_day channel); masked if fewer exist
      n_tod  = 4   the token at the origin's time of day, 1..4 days back: T - 1 - 78k (exact: every day has 390 min)
      n_recent = 12  the last 12 tokens (one hour), ending at t
    query = [h_last ; ctx]; head input = [h_last ; a_1 .. a_heads ; ctx]. v = 0 at init (uniform over valid slots)."""

    def __init__(self, n_vars, n_ctx, hp, lookback, amp=None, new_day_idx=NEW_DAY_IDX, n_open=6, n_tod=4, n_recent=12,
                 tokens_per_day=TOKENS_PER_DAY):
        super().__init__(n_vars, n_ctx, hp, lookback, amp, PATCH)
        T = self.n_tokens
        if T < n_tod * tokens_per_day + 1 or T < n_recent:
            raise ValueError(f"dayattn needs >= {n_tod} days of history: {T} tokens < {n_tod * tokens_per_day + 1}")
        self.new_day_idx, self.n_open, self.n_recent = new_day_idx, n_open, n_recent
        self.register_buffer("tod_pos", torch.tensor([T - 1 - tokens_per_day * k for k in range(1, n_tod + 1)]),
                             persistent=False)
        self.register_buffer("recent_pos", torch.arange(T - 1, T - 1 - n_recent, -1), persistent=False)
        self.n_slots = n_open + n_tod + n_recent
        H, nh = hp["hidden"], hp["n_heads"]
        self.attn = MaskedMultiHeadAdditiveAttention(d_key=2 * H, d_query=H + n_ctx, d_attn=hp["attn_dim"],
                                                     n_pos=self.n_slots, n_heads=nh, d_value=H)
        self.head = self._head(H + nh * H + n_ctx, hp)

    def slots(self, x):
        """-> (positions (B, n_slots) long, mask (B, n_slots) bool). Opens come from the window itself."""
        B, T = x.shape[0], self.n_tokens
        is_open = x[:, ::PATCH, self.new_day_idx] > 0.5                          # token's first minute is 09:30
        idx = torch.arange(T, device=x.device).expand(B, T)
        top = torch.where(is_open, idx, torch.full_like(idx, -1)).topk(self.n_open, dim=1).values  # newest first
        pos = torch.cat([top.clamp(min=0), self.tod_pos.expand(B, -1), self.recent_pos.expand(B, -1)], dim=1)
        mask = torch.cat([top >= 0, torch.ones(B, len(self.tod_pos) + self.n_recent, dtype=torch.bool,
                                               device=x.device)], dim=1)
        return pos, mask

    def forward(self, x, ctx, base, return_attn=False):
        outs = self.encode(x)
        dt = self.head[0].weight.dtype
        h_last = outs[-1][..., -1].to(dt)
        keys = torch.cat([outs[0], outs[-1]], dim=1).transpose(1, 2).to(dt)      # (B, T, 2H)
        pos, mask = self.slots(x)
        k = torch.gather(keys, 1, pos[..., None].expand(-1, -1, keys.shape[-1]))  # (B, n_slots, 2H)
        a, alpha = self.attn(k, torch.cat([h_last, ctx.to(dt)], dim=-1), mask)
        y_hat = base + self.head(torch.cat([h_last, a, ctx.to(dt)], dim=-1)).squeeze(-1)
        return (y_hat, alpha) if return_attn else y_hat


# ------------------------------------------------------------------------------------------------------------------
# (h) TCN -> causal self-attention layers (the TCN -> Mamba-3 skeleton with an attention mixer)
# ------------------------------------------------------------------------------------------------------------------
def rope(q, base=10000.0):
    """Rotary position embedding on (B, heads, N, d) with d even: pairs (2i, 2i+1) rotate by n / base^(2i/d)."""
    N, d = q.shape[-2], q.shape[-1]
    inv = base ** (-torch.arange(0, d, 2, device=q.device, dtype=torch.float32) / d)
    ang = torch.arange(N, device=q.device, dtype=torch.float32)[:, None] * inv[None, :]      # (N, d/2)
    cos, sin = ang.cos().to(q.dtype), ang.sin().to(q.dtype)
    q1, q2 = q[..., 0::2], q[..., 1::2]
    return torch.stack([q1 * cos - q2 * sin, q1 * sin + q2 * cos], dim=-1).flatten(-2)


class CausalSelfAttention(nn.Module):
    """(B, N, D) -> (B, N, D): multi-head self-attention with a causal mask and RoPE on q, k (SDPA kernel)."""

    def __init__(self, d_model, n_heads):
        super().__init__()
        if d_model % n_heads or (d_model // n_heads) % 2:
            raise ValueError(f"d_model {d_model} must split into {n_heads} heads of even size")
        self.h = n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x):
        B, N, D = x.shape
        q, k, v = self.qkv(x).view(B, N, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)    # each (B, h, N, d)
        y = F.scaled_dot_product_attention(rope(q), rope(k), v, is_causal=True)
        return self.out(y.transpose(1, 2).reshape(B, N, D))


class TCNAttnForecaster(_AltBase):
    """hp: hidden, kernel, tcn_levels (LocalTCN) + d_model, n_layers, n_attn_heads + dropout, head_hidden.
    x -> LocalTCN (per minute) -> TokenStem(H -> D, 5) -> n_layers x Mamba3Layer(mixer = CausalSelfAttention)
      -> RMSNorm -> last token -> head. Mamba3Layer keeps the residual stream in fp32, exactly as in tcnmamba3."""

    def __init__(self, n_vars, n_ctx, hp, lookback, amp=None):
        super().__init__(lookback, amp)
        D = hp["d_model"]
        self.local = LocalTCN(n_vars, hp["hidden"], hp["kernel"], hp["tcn_levels"], hp["dropout"])
        self.stem = TokenStem(hp["hidden"], D, PATCH)
        self.layers = nn.ModuleList([Mamba3Layer(D, CausalSelfAttention(D, hp["n_attn_heads"]), hp.get("mlp_ratio", 2),
                                                 hp["dropout"]) for _ in range(hp["n_layers"])])
        self.norm_f = nn.RMSNorm(D)
        self.head = make_head(D + n_ctx, hp)

    def encode(self, x, ctx=None):
        dt = self.norm_f.weight.dtype
        with self._autocast(x):
            h = self.stem(self.local(x)).to(dt)                                  # (B, T, D)
            for layer in self.layers:
                h = layer(h)
            h = self.norm_f(h)
        return h.to(dt).transpose(1, 2)                                          # (B, D, T)


# ------------------------------------------------------------------------------------------------------------------
REGISTRY = {"gated": GatedTCNForecaster, "film": FiLMTCNForecaster, "rnn": RNNForecaster,
            "mscale": MultiScaleForecaster, "vsn": VSNForecaster, "xmkt": CrossMarketForecaster,
            "dayattn": DayAttnForecaster, "tcnattn": TCNAttnForecaster,
            # the controls, so the timing cell can time them in the same session
            "ptcn": PatchedTCNForecaster, "mattn": PatchedAttnTCNForecaster}
EXT_KINDS = ("msmamba", "msattn", "msbattn")               # mscale variants in mscale_ext.py (Nov 8)
HAS_WEIGHTS = {"vsn", "xmkt", "dayattn", "mattn", "msattn", "msbattn"}   # forward(..., return_attn=True) returns weights


def build_model(kind, n_vars, n_ctx, hp, lookback, amp=None, **kw):
    """kw: only 'backend' for msmamba (the Mamba-3 mixer; see mscale_ext.default_backend)."""
    if kind in EXT_KINDS:
        from ivol.exploration.BasicAltArch.mscale_ext import EXT_REGISTRY        # lazy: mscale_ext imports this module
        return EXT_REGISTRY[kind](n_vars, n_ctx, hp, lookback, amp, **kw)
    if kind not in REGISTRY:
        raise ValueError(f"unknown model kind {kind!r}; one of {sorted(REGISTRY) + list(EXT_KINDS)}")
    return REGISTRY[kind](n_vars, n_ctx, hp, lookback, amp, **kw)


def body_tokens(model, x, ctx):
    """Per-token body output (B, D, T) for the causality tests, whatever the class."""
    if isinstance(model, PatchedTCNForecaster):          # ptcn, mattn, dayattn: a list of levels
        return torch.cat(model.encode(x), dim=1)
    return model.encode(x, ctx)
