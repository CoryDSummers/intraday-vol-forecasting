"""BasicMRMamba3: a multi-rate Mamba-3 in pure PyTorch (scaffold, written by Claude at Cory's request, Nov 10 2026).

It is NOT Cory's main model (models/hybrid.py), and it is not `backend='ours'` in BasicMamba3/mamba3_fc.py, which stays
reserved for Cory's own rewrite. Plan: /home/cory/.claude/plans/lets-go-with-the-logical-lovelace.md.
Diagram: docs/figures/mr_mamba3_proposal.png.

    minute window x (B, L, C), last row = the origin t
      └─ PatchStem: Conv1d(C -> D, kernel = stride = 5)                  -> (B, T, D), T = L / 5 tokens of 5 min
      └─ n_layers × MRLayer (pre-norm, fp32 residual stream; = BasicMamba3's Mamba3Layer + the day flag):
             h = h + Drop(MRMamba3Mixer(RMSNorm(h), nd))
             h = h + Drop(SwiGLU(RMSNorm(h)))
      └─ final RMSNorm -> last token (B, D) -> head (zero-init) -> Δ ;  ŷ = base + Δ
      └─ aux head (training only): Linear(D -> 1) on EVERY token, zero-init (dense supervision, `dense_targets`)

MRMamba3Mixer = the official Mamba-3 SISO mixer (mamba_ssm/modules/mamba3.py at e9594ce), same parameters and names, so
official weights load into it. Per token t and head h (N = d_state, P = headdim):

    in_proj(u_t) -> z, x (P per head) · B, C (N, shared by the heads) · dd_dt, dd_A, trap (1 per head) · θ (N/4)
    Δ_t = softplus(dd_dt + dt_bias)                       input step
    q_t = rot(RMSNorm(C_t) + C_bias_h, φ_t),  k_t = rot(RMSNorm(B_t) + B_bias_h, φ_t),  φ_t = Σ_{i≤t} Δ_i·π·tanh(θ_i)
    log α_t = −r_t                                        decay per token (r = the rate)
    λ_t = σ(trap)                                         exponential-trapezoid weight
    h_t = α_t h_{t−1} + (1 − λ_t) Δ_t α_t · k_{t−1} x_{t−1}ᵀ + λ_t Δ_t · k_t x_tᵀ
    y_t = (h_tᵀ q_t + D_h x_t) ⊙ SiLU(z_t) -> out_proj

The four switches (the experiments of the plan):
    bands     'off'  : r = |A_t|·Δ_t, A_t = −heavy_tail(dd_A) ≤ −A_floor (the official rate, free)
              'init' : the official rate, but dt_bias starts at each band's middle rate instead of log-uniform
                       on [0.001, 0.1]; after that it is free
              'hard' : r = r_lo,b · (r_hi,b / r_lo,b) ^ σ(dd_A + rate_bias_h). Head h belongs to band b; the rate can
                       move inside the band (it is still selective) but never leave it. Δ stays the input step only.
                       Bands, in tokens of 5 min: half-life 1–2, 2–6, 6–13, 13–78 (5–10, 10–30, 30–65, 65–390 min);
                       r = ln 2 / half-life. The heads are split evenly, in order: heads 0..H/4−1 are band 1, ...
    trapezoid False: λ ≡ 1 (Mamba-2's exponential-Euler step; the trap projection is ignored)
    rope      False: θ ≡ 0 (real-valued state; the angle projection is ignored)
    overnight True : r_t += δ_h · nd_t, δ_h = softplus(10 · night_h), night_h starts at −0.5 (δ ≈ 0.007). nd_t = 1 on
                     the token that holds a 09:30 minute, so every head can learn to forget extra across the night.

Two scans, the same arithmetic (tests/test_mr_mamba3.py checks them against each other and against the official
reference `mamba3_siso_step_ref`, copied in tests/mamba3_ref_e9594ce.py):
    'step'      : the token-by-token recurrence above (the definition).
    'quadratic' : y_t = Σ_{s≤t} exp(Σ_{s<i≤t} log α_i) · [λ_s Δ_s + 1(s<t)(1 − λ_{s+1}) Δ_{s+1}] · (q_t·k_s) x_s + D x_t.
                  T = 78 tokens, so the (T × T) weights are small; plain matmuls, no Triton, any GPU or the CPU.
The scan runs in fp32 (float64 if the parameters are float64) with autocast off; in_proj / out_proj follow autocast.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ivol.exploration.BasicMamba3.mamba3_fc import PatchStem, SwiGLU

PATCH = 5
RET_IDX = 0              # CH_NAMES[0] == 'ret_vol' (the minute log return / the day's per-minute vol_20d)
FILLED_IDX = 5           # CH_NAMES[5] == 'filled' (1 on a minute with no trade: Massive emitted no bar)
NEW_DAY_IDX = 6          # CH_NAMES[6] == 'new_day' (1 on the 09:30 minute)
MAX_FILLED_SHARE = 0.5   # dense targets: a span with more no-trade minutes than this is masked (Nov 11, halts)
BANDS = ("off", "init", "hard")
SCANS = ("quadratic", "step")
BAND_HALF_LIVES = ((1.0, 2.0), (2.0, 6.0), (6.0, 13.0), (13.0, 78.0))     # tokens of 5 min
LN2 = math.log(2.0)
OVERNIGHT_SCALE, OVERNIGHT_INIT = 10.0, -0.5                               # δ = softplus(10 · night) ≈ 0.0067 at init
AUX_HORIZON = 6          # dense targets: the next 6 tokens (30 min), from a base of the last 6 tokens


def band_rates(nheads):
    """(r_lo, r_hi), each (nheads,): the per-token rate range of each head's band. Heads are split evenly, in order."""
    nb = len(BAND_HALF_LIVES)
    if nheads % nb:
        raise ValueError(f"nheads = {nheads} must divide by the {nb} bands")
    per = nheads // nb
    lo = [LN2 / t_hi for (_, t_hi) in BAND_HALF_LIVES for _ in range(per)]
    hi = [LN2 / t_lo for (t_lo, _) in BAND_HALF_LIVES for _ in range(per)]
    return torch.tensor(lo, dtype=torch.float64), torch.tensor(hi, dtype=torch.float64)


def heavy_tail(x):
    """The official data-dependent-A activation: 1 + x for x ≥ 0, 1 / (1 − x) for x < 0 (positive, smooth at 0)."""
    return x.clamp_min(0) + torch.reciprocal(1 - x.clamp_max(0))


def rotate_pairs(t, phi):
    """Rotate consecutive pairs (t[2i], t[2i+1]) by phi[i] for i < phi.shape[-1]; the rest pass through (rope 0.5)."""
    A = phi.shape[-1]
    head, tail = t[..., :2 * A], t[..., 2 * A:]
    a, b = head[..., 0::2], head[..., 1::2]
    c, s = torch.cos(phi), torch.sin(phi)
    rot = torch.stack([a * c - b * s, a * s + b * c], dim=-1).flatten(-2)
    return torch.cat([rot, tail], dim=-1)


def segsum(a):
    """a (..., T) -> (..., T, T) with [t, s] = Σ_{s<i≤t} a_i for s ≤ t and −inf above the diagonal (official _segsum)."""
    T = a.shape[-1]
    x = a[..., :, None].expand(*a.shape, T)                               # x[..., i, j] = a_i
    below = torch.tril(torch.ones(T, T, dtype=torch.bool, device=a.device), diagonal=-1)
    x = torch.cumsum(x.masked_fill(~below, 0), dim=-2)
    on_or_below = torch.tril(torch.ones(T, T, dtype=torch.bool, device=a.device), diagonal=0)
    return x.masked_fill(~on_or_below, -torch.inf)


def scan_quadratic(q, k, v, log_alpha, dt, lam, D):
    """q, k (B, T, H, N); v (B, T, H, P); log_alpha, dt, lam (B, T, H); D (H,) -> y (B, T, H, P)."""
    T = q.shape[1]
    decay = torch.exp(segsum(log_alpha.transpose(1, 2)))                  # (B, H, T, T), 0 above the diagonal
    gam = (lam * dt).transpose(1, 2)                                      # λ_s Δ_s
    nxt = F.pad(((1 - lam) * dt).transpose(1, 2)[..., 1:], (0, 1))        # (1 − λ_{s+1}) Δ_{s+1}; 0 for the last s
    strict = torch.tril(torch.ones(T, T, dtype=q.dtype, device=q.device), diagonal=-1)
    coef = gam[..., None, :] + strict * nxt[..., None, :]                 # (B, H, T, T)
    W = decay * coef * torch.einsum("bthn,bshn->bhts", q, k)
    return torch.einsum("bhts,bshp->bthp", W, v) + D[None, None, :, None] * v


def scan_step(q, k, v, log_alpha, dt, lam, D):
    """The same output as scan_quadratic, one token at a time (the recurrence as written in the module docstring)."""
    Bsz, T, H, N = q.shape
    P = v.shape[-1]
    S = q.new_zeros(Bsz, H, P, N)
    k_prev, v_prev = q.new_zeros(Bsz, H, N), q.new_zeros(Bsz, H, P)
    out = []
    for t in range(T):
        alpha = torch.exp(log_alpha[:, t])                                # (B, H)
        beta = (1 - lam[:, t]) * dt[:, t] * alpha
        gamma = lam[:, t] * dt[:, t]
        S = (alpha[..., None, None] * S + beta[..., None, None] * (v_prev[..., :, None] * k_prev[..., None, :])
             + gamma[..., None, None] * (v[:, t, :, :, None] * k[:, t, :, None, :]))
        out.append(torch.einsum("bhpn,bhn->bhp", S, q[:, t]) + D[None, :, None] * v[:, t])
        k_prev, v_prev = k[:, t], v[:, t]
    return torch.stack(out, dim=1)


class MRMamba3Mixer(nn.Module):
    """(B, T, d_model) [+ nd (B, T)] -> (B, T, d_model), causal in T. See the module docstring."""

    def __init__(self, d_model, d_state=16, expand=2, headdim=16, bands="hard", trapezoid=True, rope=True,
                 overnight=False, scan="quadratic", dt_min=0.001, dt_max=0.1, dt_init_floor=1e-4, A_floor=1e-4):
        super().__init__()
        if bands not in BANDS:
            raise ValueError(f"bands must be one of {BANDS}, got {bands!r}")
        if scan not in SCANS:
            raise ValueError(f"scan must be one of {SCANS}, got {scan!r}")
        self.d_model, self.d_state, self.headdim = d_model, d_state, headdim
        self.d_inner = expand * d_model
        if self.d_inner % headdim:
            raise ValueError(f"d_inner = {self.d_inner} must divide by headdim = {headdim}")
        self.nheads = self.d_inner // headdim
        self.bands, self.trapezoid, self.rope, self.overnight, self.scan = bands, trapezoid, rope, overnight, scan
        self.A_floor = A_floor
        split = int(d_state * 0.5)                                       # rope_fraction 0.5, as in BasicMamba3
        split -= split % 2
        self.num_rope_angles = split // 2
        if self.num_rope_angles < 1:
            raise ValueError("d_state too small for the rotary angles")

        # --- the official parameters, same names, shapes and init (load_state_dict-compatible with mamba_ssm.Mamba3)
        H, N = self.nheads, d_state
        self.in_proj = nn.Linear(d_model, 2 * self.d_inner + 2 * N + 3 * H + self.num_rope_angles, bias=False)
        _dt = torch.exp(torch.rand(H) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min))
        r_lo, r_hi = band_rates(H)
        if bands == "init":                                              # the band's geometric middle rate
            _dt = torch.sqrt(r_lo * r_hi).float()                         # (the rand above is still drawn: same RNG)
        _dt = torch.clamp(_dt, min=dt_init_floor)
        self.dt_bias = nn.Parameter(_dt + torch.log(-torch.expm1(-_dt)))  # inverse softplus
        self.dt_bias._no_weight_decay = True
        self.B_bias = nn.Parameter(torch.ones(H, 1, N))
        self.C_bias = nn.Parameter(torch.ones(H, 1, N))
        self.B_norm = nn.RMSNorm(N, eps=1e-5)                            # = RMSNormGated without a gate
        self.C_norm = nn.RMSNorm(N, eps=1e-5)
        self.D = nn.Parameter(torch.ones(H))
        self.D._no_weight_decay = True
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

        # --- new here (no random numbers drawn, so the official parameters' init is unchanged)
        self.register_buffer("log_r_lo", torch.log(r_lo).float())
        self.register_buffer("log_r_span", torch.log(r_hi / r_lo).float())
        if bands == "hard":
            self.rate_bias = nn.Parameter(torch.zeros(H))                # σ(0) = ½: each head starts mid-band
            self.rate_bias._no_weight_decay = True
        if overnight:
            self.night = nn.Parameter(torch.full((H,), OVERNIGHT_INIT))
            self.night._no_weight_decay = True                           # decay would pull δ to softplus(0) = 0.69

    @staticmethod
    def _norm(norm, t, sdt):
        """The RMSNorm `norm` applied in the scan dtype, without converting the module's own weight."""
        return F.rms_norm(t, norm.normalized_shape, norm.weight.to(sdt), norm.eps)

    def coefficients(self, u, nd=None):
        """in_proj + everything up to the scan's inputs, in the scan dtype. Returns a dict (tests read it)."""
        Bsz, T, _ = u.shape
        H, N, P, A = self.nheads, self.d_state, self.headdim, self.num_rope_angles
        zx = self.in_proj(u)                                             # follows the caller's autocast
        with torch.autocast(device_type=u.device.type, enabled=False):
            sdt = torch.promote_types(zx.dtype, torch.float32)
            zx = zx.to(sdt)
            z, x, Bm, Cm, dd_dt, dd_A, trap, ang = torch.split(
                zx, [self.d_inner, self.d_inner, N, N, H, H, H, A], dim=-1)
            dt = F.softplus(dd_dt + self.dt_bias.to(sdt))                # (B, T, H)
            if self.bands == "hard":
                s = torch.sigmoid(dd_A + self.rate_bias.to(sdt))
                rate = torch.exp(self.log_r_lo.to(sdt) + s * self.log_r_span.to(sdt))
            else:
                A_t = torch.clamp(-heavy_tail(dd_A), max=-self.A_floor)
                rate = -A_t * dt
            if self.overnight:
                if nd is None:
                    raise ValueError("overnight=True needs the per-token day flag nd")
                rate = rate + F.softplus(OVERNIGHT_SCALE * self.night.to(sdt)) * nd.to(sdt)[..., None]
            lam = torch.sigmoid(trap) if self.trapezoid else torch.ones_like(trap)
            theta = torch.tanh(ang) * math.pi if self.rope else torch.zeros_like(ang)
            phi = torch.cumsum(theta[:, :, None, :] * dt[..., None], dim=1)        # (B, T, H, A)
            k = self._norm(self.B_norm, Bm, sdt)[:, :, None, :] + self.B_bias[:, 0].to(sdt)   # (B, T, H, N)
            q = self._norm(self.C_norm, Cm, sdt)[:, :, None, :] + self.C_bias[:, 0].to(sdt)
            return dict(q=rotate_pairs(q, phi), k=rotate_pairs(k, phi), v=x.view(Bsz, T, H, P), z=z.view(Bsz, T, H, P),
                        log_alpha=-rate, dt=dt, lam=lam, rate=rate, phi=phi, sdt=sdt)

    def heads_out(self, u, nd=None):
        """The gated per-head output before out_proj, (B, T, H, P) in the scan dtype, plus the coefficients."""
        c = self.coefficients(u, nd)
        with torch.autocast(device_type=u.device.type, enabled=False):
            fn = scan_quadratic if self.scan == "quadratic" else scan_step
            y = fn(c["q"], c["k"], c["v"], c["log_alpha"], c["dt"], c["lam"], self.D.to(c["sdt"]))
            return y * F.silu(c["z"]), c

    def forward(self, u, nd=None):
        y, _ = self.heads_out(u, nd)
        Bsz, T = u.shape[:2]
        y = y.reshape(Bsz, T, self.d_inner)
        if not torch.is_autocast_enabled(u.device.type):
            y = y.to(self.out_proj.weight.dtype)
        return self.out_proj(y)

    @torch.no_grad()
    def band_split(self, u, nd=None, t=-1):
        """Interpretability: at token t, each band's share of the mixer output. out_proj is linear, so the output is
        the sum of out_proj(y with every other band's heads zeroed). Returns (contrib (B, n_bands, d_model) whose sum
        over bands is the mixer output at t, half_life (B, n_bands) = the band's mean ln 2 / rate at t, in tokens)."""
        y, c = self.heads_out(u, nd)
        y_t = y[:, t]                                                    # (B, H, P)
        nb = len(BAND_HALF_LIVES)
        band = torch.arange(self.nheads, device=u.device) * nb // self.nheads
        W = self.out_proj.weight.to(y_t.dtype)
        contrib = torch.stack([(y_t * (band == b)[None, :, None]).reshape(len(y_t), -1) @ W.T for b in range(nb)], 1)
        hl = LN2 / c["rate"][:, t]                                       # (B, H)
        return contrib, torch.stack([hl[:, band == b].mean(-1) for b in range(nb)], 1)


class MRLayer(nn.Module):
    """BasicMamba3's Mamba3Layer (pre-norm, fp32 residual stream) with the day flag passed to the mixer."""

    def __init__(self, d_model, mixer, mlp_ratio, dropout):
        super().__init__()
        self.norm1, self.mixer = nn.RMSNorm(d_model), mixer
        self.norm2, self.mlp = nn.RMSNorm(d_model), SwiGLU(d_model, mlp_ratio)
        self.drop = nn.Dropout(dropout)

    def forward(self, h, nd=None):
        h = h + self.drop(self.mixer(self.norm1(h), nd)).to(h.dtype)
        return h + self.drop(self.mlp(self.norm2(h))).to(h.dtype)


class MRMamba3Forecaster(nn.Module):
    """hp: d_model, n_layers, d_state, dropout, head_hidden (+ optional patch 5, headdim 16, mlp_ratio 2, bands 'hard',
    trapezoid True, rope True, overnight False, scan 'quadratic'). Other keys (lr, batch_size, w_aux, ...) are ignored.
    forward(x (B, L, C), ctx (B, n_ctx), base (B,)) -> ŷ (B,);  forward_aux(...) -> (ŷ, aux (B, T))."""

    def __init__(self, n_vars, n_ctx, hp, lookback, amp=None):
        super().__init__()
        patch = hp.get("patch", PATCH)
        if lookback % patch:
            raise ValueError(f"lookback {lookback} is not a multiple of patch {patch}")
        D = hp["d_model"]
        self.lookback, self.amp, self.patch = lookback, amp, patch
        self.n_tokens = lookback // patch
        self.overnight = bool(hp.get("overnight", False))
        if self.overnight and n_vars <= NEW_DAY_IDX:
            raise ValueError(f"overnight needs the new_day channel (index {NEW_DAY_IDX}); the input has {n_vars}")
        self.stem = PatchStem(n_vars, D, patch)
        self.layers = nn.ModuleList([
            MRLayer(D, MRMamba3Mixer(D, hp["d_state"], headdim=hp.get("headdim", 16), bands=hp.get("bands", "hard"),
                                     trapezoid=hp.get("trapezoid", True), rope=hp.get("rope", True),
                                     overnight=self.overnight, scan=hp.get("scan", "quadratic")),
                    hp.get("mlp_ratio", 2), hp["dropout"])
            for _ in range(hp["n_layers"])])
        self.norm_f = nn.RMSNorm(D)
        self.head = nn.Sequential(nn.Linear(D + n_ctx, hp["head_hidden"]), nn.GELU(), nn.Dropout(hp["dropout"]),
                                  nn.Linear(hp["head_hidden"], 1))
        nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)
        # dense-supervision head (training only; never in ŷ). Zeros, no random numbers drawn.
        self.aux_w = nn.Parameter(torch.zeros(D))
        self.aux_b = nn.Parameter(torch.zeros(()))

    def day_flags(self, x):
        """(B, L, C) -> (B, T): 1 on a token that holds a 09:30 minute (max of new_day over its 5 minutes)."""
        return x[..., NEW_DAY_IDX].reshape(x.shape[0], self.n_tokens, self.patch).amax(-1)

    def encode(self, x):
        """x (B, L, C) -> per-token features (B, T, D) in the parameters' dtype. Token n covers minutes 5n..5n+4."""
        if x.shape[1] != self.lookback:
            raise ValueError(f"window has {x.shape[1]} minutes, the model was built for {self.lookback}")
        nd = self.day_flags(x) if self.overnight else None
        dt = self.norm_f.weight.dtype
        with torch.autocast(device_type=x.device.type, dtype=self.amp or torch.float32, enabled=self.amp is not None):
            h = self.stem(x).to(dt)
            for layer in self.layers:
                h = layer(h, nd)
            h = self.norm_f(h)
        return h.to(dt)

    def _predict(self, h, ctx, base):
        hl = h[:, -1].to(self.head[0].weight.dtype)                      # the token that ends at the origin t
        return base + self.head(torch.cat([hl, ctx], dim=-1)).squeeze(-1)

    def forward(self, x, ctx, base):
        return self._predict(self.encode(x), ctx, base)

    def forward_aux(self, x, ctx, base):
        h = self.encode(x)
        return self._predict(h, ctx, base), h.to(self.aux_w.dtype) @ self.aux_w + self.aux_b

    @torch.no_grad()
    def band_profile(self, x):
        """Per layer, at the last token (the origin t): the norm of each band's contribution to the mixer output and the
        band's mean half-life (tokens). Returns (norms, half_lives), each (B, n_layers, n_bands). Same path as encode()."""
        nd = self.day_flags(x) if self.overnight else None
        dt = self.norm_f.weight.dtype
        norms, hls = [], []
        with torch.autocast(device_type=x.device.type, dtype=self.amp or torch.float32, enabled=self.amp is not None):
            h = self.stem(x).to(dt)
            for layer in self.layers:
                contrib, hl = layer.mixer.band_split(layer.norm1(h), nd)
                norms.append(contrib.float().norm(dim=-1)); hls.append(hl.float())
                h = layer(h, nd)
        return torch.stack(norms, 1), torch.stack(hls, 1)


def dense_targets(x, patch=PATCH, horizon=AUX_HORIZON, eps=1e-8):
    """Dense supervision from returns already inside the window (no data after the origin is used).

    x (B, L, C) float -> (target, base, mask), each (B, T). For token p (minutes 5p .. 5p+4):
        target_p = log Σ ret_vol² over minutes 5p+5 .. 5p+5·horizon+4   (the next 30 min after token p)
        base_p   = log Σ ret_vol² over minutes 5p−5·horizon+5 .. 5p+4  (the last 30 min, up to token p)
    The aux head predicts target_p as base_p + aux_p, the same residual form as ŷ = har_d_ce + Δ.
    ret_vol = log return / the day's per-minute vol_20d, which is constant within a day, so the ratio is scale-free.
    mask_p is True only if both spans fit in the window, lie inside ONE trading day (no 09:30 minute after the first
    minute of the 60-minute span), both sums are > 0, and neither span has more than MAX_FILLED_SHARE no-trade
    minutes (`filled`).
    Why the last rule (added Nov 11, from the first Colab run's training logs, before any scoring): a trading halt
    (UBER, NEM in processed_5y) gives a 30-minute span of no-trade minutes, so a trailing sum near 0 and
    target − base ≈ 16–19 log units, i.e. a QLIKE of up to ~5e8 on one token. About 1 token in 2 million, but enough
    to dominate a batch's aux loss and, through the gradient clip, the first epochs of training.
    """
    B, L, _ = x.shape
    T = L // patch
    r2 = x[..., RET_IDX].double() ** 2
    S = F.pad(torch.cumsum(r2, dim=1), (1, 0))                           # S[m] = Σ_{j<m} r2_j
    nd = F.pad(torch.cumsum((x[..., NEW_DAY_IDX] > 0.5).double(), dim=1), (1, 0))
    nf = F.pad(torch.cumsum((x[..., FILLED_IDX] > 0.5).double(), dim=1), (1, 0))
    p = torch.arange(T, device=x.device)
    w = patch * horizon
    a0, a1 = patch * p + patch - w, patch * p + patch                    # trailing span [a0, a1)
    b0, b1 = a1, a1 + w                                                   # forward span  [b0, b1)
    fits = (a0 >= 0) & (b1 <= L)
    a0c, b1c = a0.clamp(0, L), b1.clamp(0, L)
    trail = S[:, a1.clamp(0, L)] - S[:, a0c]
    fwd = S[:, b1c] - S[:, b0.clamp(0, L)]
    one_day = (nd[:, b1c] - nd[:, (a0c + 1).clamp(max=L)]) == 0          # no 09:30 minute in (a0, b1)
    max_filled = MAX_FILLED_SHARE * w
    traded = ((nf[:, a1.clamp(0, L)] - nf[:, a0c]) <= max_filled) & ((nf[:, b1c] - nf[:, b0.clamp(0, L)]) <= max_filled)
    mask = fits[None] & one_day & traded & (trail > 0) & (fwd > 0)
    target = torch.log(fwd.clamp_min(0) + eps).to(x.dtype)
    base = torch.log(trail.clamp_min(0) + eps).to(x.dtype)
    return target, base, mask
