"""BasicWaveletXAttn: wavelet streams that exchange information by causal cross-attention (scaffold).

Written by Claude at Cory's request (Nov 12, 2026). It is NOT Cory's main model (that stays models/hybrid.py).

Why: the old wavelet front end (BasicWaveletTCN, Nov 2) tied the plain TCN. Its bands met only at the head: the last
step of every band TCN was concatenated and read once. WaveDSTN (Liao et al. 2026, Entropy 28(5) 548, eqs. 14-16) lets
a slow "trend" stream and a fast "fluctuation" stream query each other along the whole window, by cross-attention,
before the readout. Their ablation credits that exchange with part of their gain (no CIs). This module tests the idea
on our task, causally, in two forms:

    streams='two'    slow = {d5, d6, a6} (>= 32 min), fast = {d1 .. d4} (2-32 min)       (the paper's split)
    streams='seven'  one stream per band: d1 .. d6, a6                                    (finer; a scale x scale map)

The model, for x (B, L + 63, C) whose last row is the forecast origin t:

    bands   causal a trous Haar, J = 6, on ret_vol and |ret_vol|  -> 7 bands x 2 channels, standardized by fixed
            per-(channel, band) mean/sd (fit on training windows before F1's train end), cropped to the last L minutes
    stream  s: [its bands (2 x g_s channels) ; the 14 other channels, raw] -> its own PatchStem (Conv1d k = stride = 5)
            -> H channels per 5-min token. The stem's bias is the stream's identity (no separate embedding).
    body    ONE TCN (ptcn's Bai blocks, levels_for(T, k)) shared by the streams: (B * S, H, T) -> (B * S, H, T)
    xattn   one pre-norm multi-head cross-attention layer over all (stream, token) pairs:
              query (s, t) attends to keys (s', t') with s' != s and t' <= t      (cross only, causal in time)
              RoPE on the token time t, so a score can depend on how far back the key is;
              out-projection zero-initialized, so at step 0 the layer adds nothing
            S_s <- S_s + Attn(S)_s      (residual; the paper adds the two attention outputs without one)
    mix     Z = sum over streams of S_s                                 (WaveDSTN eq. 16)
    head    Z at the last token (ends exactly at t) + ctx -> zero-init MLP -> delta;   y_hat = base + delta

    xattn=False is the paper's "w/o cross-attention" control: the same streams, Z = sum of S_s.

Causality. The wavelet uses x[t - 63 .. t] only (left padding; the 63-minute pre-roll means no cropped coefficient
sees padding). The stems and TCN are causal over tokens. The attention mask keeps t' <= t. So token t of encode()
depends only on input minutes <= PREROLL + 5t + 4, and y_hat only on minutes <= the origin.

Why the mask matters here: with a last-token readout, an UNmasked attention could not leak (every key is <= t anyway).
But the dense loss trains every token on the next 30 minutes after IT, which lie inside the window; without the mask,
an early token could read those minutes through a later key. tests/test_wavelet_xattn.py plants that leak
(mask='none') and checks the per-token test catches it.

Interface (as every Basic* scaffold): model(x, ctx, base) -> y_hat (B,); model.encode(x) -> (B, H, T);
model.forward_aux(x, ctx, base) -> (y_hat, aux (B, T)) when built with hp['w_aux'] > 0.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ivol.exploration.BasicAttnTCN.attn_tcn import PatchedTCNForecaster, PatchStem, TemporalBlock, levels_for

PATCH = 5
J = 6
PREROLL = 2 ** J - 1                       # 63 extra minutes in front of the window: the support of a_J minus 1
N_BANDS = J + 1                            # d1 .. d6, a6
DEC_IDX = (0, 1)                           # CH_NAMES[0] = 'ret_vol', CH_NAMES[1] = 'abs_ret_vol' (decomposed)
BAND_NAMES = tuple(f"d{l} ({2 ** l}-{2 ** (l + 1)} min)" for l in range(1, J + 1)) + (f"a{J} (>{2 ** J} min avg)",)
GROUPS = {"two": ((4, 5, 6), (0, 1, 2, 3)),                # slow (d5, d6, a6), fast (d1 .. d4): band indices
          "seven": tuple((b,) for b in range(N_BANDS))}
STREAM_NAMES = {"two": ("slow (d5 d6 a6, >= 32 min)", "fast (d1-d4, 2-32 min)"), "seven": BAND_NAMES}
MASKS = ("causal", "none")                 # 'none' is the planted leak, for the tests only
NEW_DAY_IDX = 6                            # CH_NAMES[6] = 'new_day' (1 on each session's 09:30 minute); reset_open


class CausalHaarATrous(nn.Module):
    """Causal undecimated Haar transform (verbatim from BasicWaveletTCN/basic_wavelet_tcn.ipynb, cell 14).
    x (B, C, T) -> (B, C, J + 1, T) with bands [d1 .. dJ, aJ]. No parameters.
    a_l[t] = (a_{l-1}[t] + a_{l-1}[t - 2^{l-1}]) / 2,  d_l = a_{l-1} - a_l,  so x = a_J + sum_l d_l exactly.
    Output at time t depends only on x[t - 2^J + 1 .. t].

    Session reset (round 2, Nov 13; `sess` given): sess (B, T) is a session id per minute. Where the partner minute
    t - 2^{l-1} lies in an earlier session (or before the start), the step HOLDS: a_l[t] = a_{l-1}[t], so d_l[t] = 0.
    Then no coefficient at t uses a minute of an earlier session, the telescoping x = a_J + sum_l d_l still holds,
    and inside a session, from minute 2^J - 1 on, the output equals the plain transform. sess=None is the plain
    transform, bit for bit."""

    def __init__(self, J=J):
        super().__init__()
        self.J = J
        self.support = 2 ** J              # minutes of history behind each coefficient (incl. t)

    def forward(self, x, sess=None):
        a, bands = x, []
        for l in range(1, self.J + 1):
            s = 2 ** (l - 1)
            a_past = F.pad(a, (s, 0))[..., :-s]       # a[t - s]; zeros before the start (left pad only)
            a_next = 0.5 * (a + a_past)
            if sess is not None:                      # hold where the partner is in an earlier session
                same = sess == F.pad(sess, (s, 0), value=-1)[..., :-s]                  # (B, T)
                a_next = torch.where(same[:, None, :], a_next, a)
            bands.append(a - a_next)                  # d_l
            a = a_next
        bands.append(a)                               # a_J
        return torch.stack(bands, dim=2)


def rope_at(q, pos, base=10000.0):
    """Rotary position embedding on (B, heads, N, d), d even, with an explicit position per row: pos (N,) float.
    Pairs (2i, 2i+1) rotate by pos / base^(2i/d). The score q_i . k_j then depends on pos_i - pos_j."""
    d = q.shape[-1]
    inv = base ** (-torch.arange(0, d, 2, device=q.device, dtype=torch.float32) / d)
    ang = pos.to(torch.float32)[:, None] * inv[None, :]                            # (N, d/2)
    cos, sin = ang.cos().to(q.dtype), ang.sin().to(q.dtype)
    q1, q2 = q[..., 0::2], q[..., 1::2]
    return torch.stack([q1 * cos - q2 * sin, q1 * sin + q2 * cos], dim=-1).flatten(-2)


class StreamCrossAttention(nn.Module):
    """One pre-norm multi-head attention layer over S streams x T tokens, cross-stream only.

    seq (B, S*T, H), row s*T + t = stream s, token t.
      q, k, v = W_q n, W_k n, W_v n    with n = RMSNorm(seq)          (one shared norm)
      RoPE(q), RoPE(k) at the token time t (not the flat row index)
      allowed[(s, t), (s', t')] = (s' != s) and (t' <= t)            (mask='causal')
      out = W_o concat_h softmax(q k^T / sqrt(d) | allowed) v       W_o = 0 at init
    Every query has at least one allowed key ((s', t' = 0) for any s' != s), so no row is fully masked."""

    def __init__(self, H, n_heads, n_streams, n_tokens, mask="causal"):
        super().__init__()
        if H % n_heads or (H // n_heads) % 2:
            raise ValueError(f"hidden {H} must split into {n_heads} heads of even size (RoPE)")
        if n_streams < 2:
            raise ValueError("cross-attention needs at least 2 streams")
        if mask not in MASKS:
            raise ValueError(f"mask must be one of {MASKS}, got {mask!r}")
        self.h, self.S, self.T = n_heads, n_streams, n_tokens
        self.norm = nn.RMSNorm(H)
        self.qkv = nn.Linear(H, 3 * H, bias=False)
        self.out = nn.Linear(H, H, bias=False)
        nn.init.zeros_(self.out.weight)                                             # starts as the identity layer
        s = torch.arange(n_streams).repeat_interleave(n_tokens)                    # stream of each row
        t = torch.arange(n_tokens).repeat(n_streams)                               # token time of each row
        allowed = s[:, None] != s[None, :]
        if mask == "causal":
            allowed &= t[None, :] <= t[:, None]
        self.register_buffer("allowed", allowed, persistent=False)
        self.register_buffer("pos", t.float(), persistent=False)

    def qkv_heads(self, seq):
        B, N, H = seq.shape
        n = self.norm(seq.to(self.norm.weight.dtype))                              # the norm runs in fp32
        q, k, v = self.qkv(n).view(B, N, 3, self.h, H // self.h).permute(2, 0, 3, 1, 4)         # (B, h, N, d)
        return rope_at(q, self.pos), rope_at(k, self.pos), v

    def forward(self, seq):
        B, N, H = seq.shape
        q, k, v = self.qkv_heads(seq)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=self.allowed)
        return self.out(y.transpose(1, 2).reshape(B, N, H))

    @torch.no_grad()
    def weights(self, seq, rows):
        """The attention probabilities of the query rows `rows` (list of flat row indices): (B, heads, len(rows), N).
        Computed explicitly (same arithmetic as SDPA), for the interpretability profile only."""
        q, k, _ = self.qkv_heads(seq)
        e = torch.einsum("bhqd,bhnd->bhqn", q[:, :, rows], k) / math.sqrt(q.shape[-1])
        e = e.masked_fill(~self.allowed[rows][None, None], float("-inf"))
        return torch.softmax(e.float(), dim=-1)


class WaveletXAttnForecaster(nn.Module):
    """hp: hidden, kernel, dropout, head_hidden, n_heads, band_mu, band_sd (2 x 7 nested lists), optional xattn
    (default True), reset_open (default False: the Haar cascade stops at each session's open, from the new_day
    channel; round 2) and w_aux (> 0 adds the zero-init dense aux head). `lookback` = the tokens' window (390); the input
    has lookback + PREROLL minutes.

    Init order: stems, body, head, then the attention, then the aux head. So a model with xattn=False has exactly
    the same stems, body and head weights as one with xattn=True built from the same seed (tested), and with the
    attention's zero out-projection the two give the same forecast at step 0."""

    def __init__(self, n_vars, n_ctx, hp, lookback, amp=None, streams="two", mask="causal"):
        super().__init__()
        if streams not in GROUPS:
            raise ValueError(f"streams must be one of {tuple(GROUPS)}, got {streams!r}")
        if lookback % PATCH:
            raise ValueError(f"lookback {lookback} is not a multiple of the patch size {PATCH}")
        for key in ("band_mu", "band_sd"):
            if key not in hp:
                raise ValueError(f"hp needs {key!r}: the band scaler (fit in the notebook before any training)")
        H, k = hp["hidden"], hp["kernel"]
        self.lookback, self.window, self.amp = lookback, lookback + PREROLL, amp
        self.n_tokens = lookback // PATCH
        self.streams, self.groups = streams, GROUPS[streams]
        self.S = len(self.groups)
        self.raw_idx = tuple(i for i in range(n_vars) if i not in DEC_IDX)
        self.xattn_on = bool(hp.get("xattn", True))
        self.reset_open = bool(hp.get("reset_open", False))
        if self.reset_open and n_vars <= NEW_DAY_IDX:
            raise ValueError(f"reset_open needs the new_day channel (index {NEW_DAY_IDX}); the input has {n_vars}")
        self.wav = CausalHaarATrous(J)
        mu, sd = torch.tensor(hp["band_mu"], dtype=torch.float32), torch.tensor(hp["band_sd"], dtype=torch.float32)
        if mu.shape != (len(DEC_IDX), N_BANDS) or sd.shape != mu.shape or not (sd > 0).all():
            raise ValueError(f"band_mu / band_sd must be {len(DEC_IDX)} x {N_BANDS} with sd > 0")
        self.register_buffer("band_mu", mu)
        self.register_buffer("band_sd", sd)
        self.stems = nn.ModuleList([PatchStem(len(DEC_IDX) * len(g) + len(self.raw_idx), H, PATCH) for g in self.groups])
        self.n_levels = levels_for(self.n_tokens, k)
        self.blocks = nn.ModuleList([TemporalBlock(H, H, k, 2 ** i, hp["dropout"]) for i in range(self.n_levels)])
        self.head = PatchedTCNForecaster._head(H + n_ctx, hp)
        self.xattn = StreamCrossAttention(H, hp["n_heads"], self.S, self.n_tokens, mask) if self.xattn_on else None
        self.drop = nn.Dropout(hp["dropout"])
        if hp.get("w_aux", 0) > 0:
            self.aux_w = nn.Parameter(torch.zeros(H))                    # zeros: no random numbers drawn
            self.aux_b = nn.Parameter(torch.zeros(()))

    def _autocast(self, x):
        return torch.autocast(device_type=x.device.type, dtype=self.amp or torch.float32, enabled=self.amp is not None)

    def _dt(self):
        return self.head[0].weight.dtype

    def bands(self, x):
        """x (B, L + PREROLL, C) -> standardized bands of the last L minutes, (B, 2, 7, L). Runs outside autocast."""
        if x.shape[1] != self.window:
            raise ValueError(f"window has {x.shape[1]} minutes; this model needs {self.lookback} + {PREROLL} pre-roll")
        sess = torch.cumsum((x[..., NEW_DAY_IDX] > 0.5).long(), dim=1) if self.reset_open else None   # (B, L + PREROLL)
        w = self.wav(x[..., list(DEC_IDX)].transpose(1, 2), sess)                  # (B, 2, 7, L + PREROLL)
        w = (w - self.band_mu[..., None].to(w.dtype)) / self.band_sd[..., None].to(w.dtype)
        return w[..., PREROLL:]

    def stream_inputs(self, x):
        """-> one (B, L, c_s) minute tensor per stream: [its bands of both channels ; the raw channels]."""
        w = self.bands(x)
        raw = x[:, PREROLL:, list(self.raw_idx)]
        B, L = raw.shape[:2]
        return [torch.cat([w[:, :, list(g)].permute(0, 3, 1, 2).reshape(B, L, -1), raw], dim=-1) for g in self.groups]

    def stream_tokens(self, x):
        """-> S (B, S, H, T): every stream after its stem and the shared TCN, before the attention."""
        ins = self.stream_inputs(x)
        with self._autocast(x):
            h = torch.stack([stem(xi) for stem, xi in zip(self.stems, ins)], dim=1)   # (B, S, H, T)
            B, S, H, T = h.shape
            h = h.reshape(B * S, H, T)
            for blk in self.blocks:
                h = blk(h)
            return h.reshape(B, S, H, T)

    def encode(self, x, ctx=None):
        """-> Z (B, H, T) in the parameters' dtype: the streams after the attention, summed. Token t ends at t."""
        h = self.stream_tokens(x)
        B, S, H, T = h.shape
        with self._autocast(x):
            if self.xattn is not None:                                            # residual stream in fp32
                seq = h.permute(0, 1, 3, 2).reshape(B, S * T, H).to(self._dt())   # row s*T + t
                seq = seq + self.drop(self.xattn(seq)).to(seq.dtype)
                h = seq.reshape(B, S, T, H).permute(0, 1, 3, 2)
            z = h.sum(dim=1)                                                      # (B, H, T)
        return z.to(self._dt())

    def forward(self, x, ctx, base):
        z = self.encode(x)[..., -1]
        return base + self.head(torch.cat([z, ctx.to(z.dtype)], dim=-1)).squeeze(-1)

    def forward_aux(self, x, ctx, base):
        """(y_hat exactly as forward, aux (B, T)): the dense head on every token of Z."""
        if not hasattr(self, "aux_w"):
            raise RuntimeError("built without the dense head (hp['w_aux'] = 0)")
        e = self.encode(x)
        y_hat = base + self.head(torch.cat([e[..., -1], ctx.to(e.dtype)], dim=-1)).squeeze(-1)
        return y_hat, e.transpose(1, 2) @ self.aux_w + self.aux_b

    @torch.no_grad()
    def attention_profile(self, x):
        """For the report: at the origin token of every stream, how the attention splits over the OTHER streams and
        how far back it looks. -> (share (B, S_query, S_key), mean age in minutes (B, S_query)), averaged over heads.
        share[b, s, s'] sums to 1 over s' (0 on the diagonal)."""
        if self.xattn is None:
            raise RuntimeError("xattn is off: no attention to profile")
        h = self.stream_tokens(x)
        B, S, H, T = h.shape
        with self._autocast(x):
            seq = h.permute(0, 1, 3, 2).reshape(B, S * T, H).to(self._dt())
            rows = [s * T + T - 1 for s in range(S)]
            w = self.xattn.weights(seq, rows).mean(1)                              # (B, S, S*T)
        w = w.view(B, S, S, T)
        share = w.sum(-1)
        age = PATCH * (T - 1 - torch.arange(T, device=x.device, dtype=w.dtype))   # minutes back to the key token
        return share, (w * age).sum((-1, -2))


def build(kind, n_vars, n_ctx, hp, lookback, amp=None, mask="causal"):
    """'wx2' -> two streams, 'wx7' -> seven streams."""
    streams = {"wx2": "two", "wx7": "seven"}.get(kind)
    if streams is None:
        raise ValueError(f"unknown wavelet kind {kind!r}")
    return WaveletXAttnForecaster(n_vars, n_ctx, hp, lookback, amp, streams=streams, mask=mask)
