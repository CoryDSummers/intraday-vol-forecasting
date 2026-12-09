"""HAR-family baselines for next-h-minute log realized variance (h = 30 by default), fit by OLS (or QLIKE, below).

These models have no hyperparameters. Each fold refits them on that fold's own pre-embargo data (CLAUDE.md §8.2).
The specs were fixed before seeing results (decided Nov 2):

| spec          | target    | open (15:59) eq. | variance correction | fit data              |
|---------------|-----------|------------------|---------------------|-----------------------|
| loghar_quick  | log RV    | shared           | one sigma^2         | pooled, <= train_end  |
| har_d         | log RV    | separate         | sigma^2 per bucket  | pooled, <= es_end     |
| har_d_tk      | log RV    | separate         | sigma^2 per bucket  | per ticker, <= es_end |
| har_d_level   | RV level  | separate         | none                | pooled, <= es_end     |
| har_d_cal/ce  | log RV    | separate         | sigma^2 per bucket  | pooled, <= es_end     |
| harq_d/_ce    | log RV    | separate         | sigma^2 per bucket  | pooled, <= es_end     |
| st_har_d/_ce  | log RV    | separate         | sigma^2 per bucket  | pooled, <= es_end     |
| har_d(_ce)_qml| log RV, QLIKE fit | separate | none (not needed)   | pooled, <= es_end     |
| har_d_ce_v    | log RV    | separate         | sigma^2 per bucket  | pooled, <= es_end     |
| har_lags(_d), har_v_* | log RV | separate  | sigma^2 per bucket  | pooled, <= es_end     |

- **loghar_quick:** the stand-in from ``BasicTCN/basic_tcn_next_runs.ipynb``. It's kept to reproduce the BasicTCN numbers.
- **har_d:** the official baseline and the residual base for the neural models. It is Zhang et al. (2024) eq. 10
  (diurnal term D + last bucket + day/week/month), plus SPY lags ("Augmented") and origin-bucket intercepts, with two changes:
  1. **Separate equation for the 15:59 origin.** That origin forecasts the next morning's opening bucket. Across the
     close and overnight, the link between the recent intraday RV and the next bucket differs from the link within
     a session. Zhang avoids the issue by excluding overnight.
  2. **Variance correction per bucket.** OLS on log RV estimates E[log RV]. But the QLIKE-optimal forecast is
     log E[RV] = E[log RV] + sigma^2/2 if the residuals are roughly Gaussian. The residual variance differs a lot by
     time of day (the open is noisiest), so one pooled sigma^2 under-forecasts the noisy buckets, and QLIKE punishes
     under-forecasts most.
- **har_d_level:** the textbook Corsi-style HAR on RV *levels* (all regressors as levels), logged afterwards.
  - It needs no variance correction, because OLS on levels already estimates E[RV].
  - **Insanity filter** (Bollerslev, Patton & Quaedvlieg 2016): a fitted level outside the range of that bucket's
    training RV (negative, or beyond the extremes) is replaced by a local unconditional mean. Here that is the
    ticker's own diurnal level exp(D), i.e. its 21-day mean RV for that bucket.
    - BPQ use the sample mean. For a pooled model across tickers, the ticker's own D is the sensible "mean".
    - Without the filter, clamping a negative fit to the smallest training RV (~1e-8) makes QLIKE explode.
  - Levels are scaled by ``LEVEL_SCALE`` (RV x 1e4) so that the intercept and dummies are readable numbers.
- **har_d_cal / har_d_ce:** ``har_d`` + the 6 calendar flags (``features/calendar_flags.py``) / + the 4 earnings flags
  (``features/earnings_flags.py``). Extra baselines; the networks given those flags are compared with them.
  Same specs as the notebooks' ``SPEC_OFFICIAL_CAL`` / ``SPEC_OFFICIAL_CE``.

Extra baselines added Nov 5, 2026. Specs fixed before seeing any results:
- **harq_d / harq_ce** (log-HARQ; Bollerslev, Patton & Quaedvlieg 2016): ``har_d`` / ``har_d_ce`` plus one regressor
  ``lagb_q`` = lag_b * q_b (``features/har_features.py``). The weight on the last-bucket lag becomes
  beta_b + beta_q * q_b, where q_b = sqrt(RQ_b)/RV_b measures how noisily that bucket's RV was measured.
  Plain OLS; q_b is bounded, so no insanity filter.
  - Reading beta_q: lag_b is an *uncentered* log RV (~ -11), so the interaction also shifts the forecast's level.
    The effect of q on the forecast is beta_q * lag_b, not just a change of slope. BPQ's "beta_Q < 0" is for
    levels, where RV > 0. Here, "a noisier lag lowers the forecast" shows up as beta_q > 0 (Nov 5 dev fit:
    beta_q ~ +0.017, so about -0.18 log RV per unit of q).
- **st_har_d / st_har_ce** (smooth-transition HAR, LSTR1; McAleer & Medeiros 2008):
      y = a_bucket + x'phi + (theta0 + x_s'theta) * G(s),   G(s) = 1 / (1 + exp(-gamma (s - c) / sd(s)))
  - x = all the spec's regressors (linear part); x_s = the 9 ``har_d`` regressors (the part that switches).
    Bucket intercepts and calendar/earnings flags do not switch: they are seasonal/event shifts, not persistence.
  - s = ``st_ret``, the trailing 1-day return z-score (the leverage/asymmetry channel of McAleer & Medeiros).
  - G runs smoothly from 0 (s << c) to 1 (s >> c); gamma sets how sharp the switch is, c where it happens.
  - **Estimation: concentrated least squares.** For fixed (gamma, c) the model is linear, so OLS gives the best
    coefficients and an SSR. (gamma, c) minimize that profile SSR over a fixed grid (``ST_GAMMAS`` x the
    ``ST_C_QUANTILES`` of s), then two zoom rounds of a finer 5 x 5 grid around the best point (``_st_search``).
    Deterministic and no extra dependency. Each equation (intraday, 15:59 open) gets its own (gamma, c).
  - Because G is in (0, 1), the forecast stays between the two regimes' linear forecasts: no insanity filter needed.

Overnight-gap baselines added Nov 5, 2026 (specs fixed before any result; motivated by BasicAttnTCN's attention,
which looked at the session's first bar, the only bar that carries the overnight gap):
- **har_d_ce_gap:** ``har_d_ce`` + ``G_0 .. G_{n-1}``: today's scaled overnight gap ``gap_z``
  (``features/har_features.py``) with a separate slope at every origin bucket, so its effect can fade during the day.
  At 15:59 (the separate open equation) only ``G_{n-1}`` is non-zero; the all-zero columns of each equation get a
  zero coefficient from lstsq's minimum-norm solution, as with the bucket-specific calendar flags.
- **har_d_ce_gap2:** the same + ``SG_*`` (SPY's scaled gap, per bucket).
- Pre-registered pass rule (``eval/score_har_horizons.py``): har_d_ce_gap - har_d_ce has a day-block 95% CI entirely
  below 0 and a gain <= -0.001 all day on stocks or heldout9.

QLIKE-fit (QML) baselines added Nov 13, 2026 (specs and reading rule fixed before any result):
- **har_d_qml / har_d_ce_qml:** the same regressors, equations and fit data as ``har_d`` / ``har_d_ce``, but the
  coefficients minimize the mean QLIKE on the training rows instead of the squared error:
      min_beta  mean[ exp(y - f) - (y - f) - 1 ],   f = design @ beta
  - Why: QLIKE is the negative Gaussian (equivalently exponential) quasi-log-likelihood of a variance, so this is
    QML estimation of log E[RV | x]. It's the loss the networks train on and the metric everything is scored on.
    OLS on log RV instead estimates E[log RV | x] and needs the sigma^2/2 step to reach log E[RV], which is exact only
    if the residuals are Gaussian with one variance per bucket. Here the fit targets log E[RV] directly, so there is
    **no variance correction** (``sigma=None``).
  - A consequence of the bucket dummies: at the optimum, mean(RV / exp(f)) = 1 exactly in every training bucket.
  - Estimation: Newton's method with a backtracking line search (``_qlike_bucket_fe``). The loss is convex in beta
    (its Hessian is Z' diag(exp(y - f)) Z / n), so this finds the global minimum. It starts from the OLS fit with the
    sigma^2/2 shift moved into the bucket intercepts, i.e. from ``har_d``'s own forecast.
  - Reading rule: these are **extra baselines**. ``har_d`` stays the official baseline and ``har_d_ce`` the residual
    base. If har_d_ce_qml - har_d_ce has a day-block CI entirely below 0 on stocks, it is reported next to
    ``har_d_ce`` as the stricter linear comparator (the networks' edge is then also stated against it). Whether the
    residual base changes is Cory's call, not automatic.

Volume baseline added Nov 16, 2026 (Cory's decision, after round 12, ``eval/run_round12.py``):
- **har_d_ce_v:** ``har_d_ce`` + the three volume-surprise lags ``V_b``, ``V_d``, ``SV_b`` (``features/volume_lags.py``).
  - Why: the networks get a minute volume channel; no HAR spec had volume. This is the fairness comparator for
    that: a network's edge is also stated against it.
  - Unlike the specs above, it was added **after** its result was seen (round 12: -0.0030 on stocks, F3-F5, with
    the rule fixed before that run). ``har_d`` stays the official baseline and ``har_d_ce`` the residual base.

Information-ladder specs added Dec 9, 2026 (Cory's decision; specs fixed before any result). They show how much
each block of information lowers QLIKE with the model form held fixed (pooled log OLS, own 15:59 equation,
sigma^2/2 per bucket, bucket intercepts). Ladder order: own past -> diurnal -> market -> calendar -> earnings -> volume.
- **har_lags:** the ticker's own RV lags only (``lag_b/d/w/m``).
- **har_lags_d:** + the diurnal term ``D``. The next steps are ``har_d`` (+ SPY lags), ``har_d_cal``, ``har_d_ce``
  and ``har_d_ce_v``; each step's regressors contain the previous step's.
- Drop-one check of the order (dev only): ``har_d_ce_v`` minus one block: **har_v_noD**, **har_v_nospy**,
  **har_v_nocal**, **har_v_noe** (minus the volume block is ``har_d_ce``).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from ivol.features.calendar_flags import CAL_COLS
from ivol.features.earnings_flags import E_COLS
from ivol.features.har_features import gap_slope_cols
from ivol.features.target import BASE_H, n_buckets, open_bucket
from ivol.features.volume_lags import V_COLS

N_BUCKETS = n_buckets(BASE_H)     # 13: the h = 30 values, kept for existing imports; use spec.n_buckets
OPEN_BUCKET = open_bucket(BASE_H)  # 12: the 15:59 origin -> next morning's 09:30-09:59 RV

LEVEL_SCALE = 1e4                 # level HAR works in RV x 1e4 (better conditioning, readable coefficients)

HAR_D_FEATS = ["D", "lag_b", "lag_d", "lag_w", "lag_m", "spy_b", "spy_d", "spy_w", "spy_m"]
CE_FEATS = HAR_D_FEATS + CAL_COLS + E_COLS        # har_d_ce's regressors, in the notebooks' order
OWN_LAGS = ["lag_b", "lag_d", "lag_w", "lag_m"]
SPY_LAGS = ["spy_b", "spy_d", "spy_w", "spy_m"]
# har_d_ce_v's information blocks, for the drop-one specs (name suffix -> block)
LADDER_BLOCKS = {"noD": ["D"], "nospy": SPY_LAGS, "nocal": CAL_COLS, "noe": E_COLS}

# ST-HAR search grid (fixed before seeing results). gamma is in units of 1/sd(s): gamma = 1 moves G from 0.27 to
# 0.73 across one SD of s; gamma = 32 is close to a hard threshold.
ST_GAMMAS = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
ST_C_QUANTILES = tuple(np.round(np.arange(0.10, 0.901, 0.05), 2))   # 17 values: c in the middle 80% of s
ST_C_BOUNDS = (0.05, 0.95)                        # the zoom rounds keep c between these quantiles of s
ST_GAMMA_MAX = 100.0
ST_ZOOM_ROUNDS = 2

# QLIKE (QML) fit. Newton stops when the predicted loss decrease (half the Newton decrement) falls below QML_TOL.
QML_MAX_ITER = 50
QML_TOL = 1e-16                   # ~ float64 precision of a loss ~0.2: Newton is quadratic, so this costs ~1 step
QML_CHUNK = 262_144               # rows per block when forming X' diag(w) X (bounds the temporary memory)
QML_CLIP = 20.0                   # |y - f| is clipped as in the scorers' ql()


@dataclass(frozen=True)
class Spec:
    feats: tuple[str, ...]
    target: str = "log"           # "log": OLS on log RV; "level": OLS on RV, then log
    open_separate: bool = True    # own coefficients for the 15:59 origin
    sigma: str | None = "bucket"  # "bucket", "pooled" or None (no correction)
    window: str = "es"            # fit on dates <= fold["es_end"] ("es") or <= fold["train_end"] ("train")
    per_ticker: bool = False
    h: int = BASE_H               # forecast horizon in minutes; sets the number of origin buckets per day
    kind: str = "linear"          # "linear" (OLS) or "st" (smooth-transition, see the module docstring)
    st_var: str | None = None     # "st": the transition variable s
    switch: tuple[str, ...] = ()  # "st": the regressors whose slopes switch (an intercept switches too)
    loss: str = "ols"             # "ols" (least squares) or "qlike" (QML: minimize mean QLIKE; use with sigma=None)

    @property
    def n_buckets(self) -> int:
        return n_buckets(self.h)

    @property
    def open_bucket(self) -> int:
        return open_bucket(self.h)


SPECS = {
    "loghar_quick": Spec(feats=("lag_b", "lag_d", "lag_w", "lag_m", "spy_b", "spy_d"),
                         open_separate=False, sigma="pooled", window="train"),
    "har_d":        Spec(feats=tuple(HAR_D_FEATS)),
    "har_d_tk":     Spec(feats=tuple(HAR_D_FEATS), per_ticker=True),
    "har_d_level":  Spec(feats=tuple(HAR_D_FEATS), target="level", sigma=None),
    "har_d_cal":    Spec(feats=tuple(HAR_D_FEATS + CAL_COLS)),
    "har_d_ce":     Spec(feats=tuple(CE_FEATS)),
    "harq_d":       Spec(feats=tuple(HAR_D_FEATS + ["lagb_q"])),
    "harq_ce":      Spec(feats=tuple(CE_FEATS + ["lagb_q"])),
    "st_har_d":     Spec(feats=tuple(HAR_D_FEATS), kind="st", st_var="st_ret", switch=tuple(HAR_D_FEATS)),
    "st_har_ce":    Spec(feats=tuple(CE_FEATS), kind="st", st_var="st_ret", switch=tuple(HAR_D_FEATS)),
    "har_d_qml":    Spec(feats=tuple(HAR_D_FEATS), loss="qlike", sigma=None),
    "har_d_ce_qml": Spec(feats=tuple(CE_FEATS), loss="qlike", sigma=None),
    "har_d_ce_v":   Spec(feats=tuple(CE_FEATS + V_COLS)),
    "har_lags":     Spec(feats=tuple(OWN_LAGS)),
    "har_lags_d":   Spec(feats=tuple(["D"] + OWN_LAGS)),
}
for _sfx, _block in LADDER_BLOCKS.items():          # har_v_noD, har_v_nospy, har_v_nocal, har_v_noe
    SPECS[f"har_v_{_sfx}"] = Spec(feats=tuple(c for c in CE_FEATS + V_COLS if c not in _block))
GAP_SPECS = {"har_d_ce_gap": False, "har_d_ce_gap2": True}     # name -> also SPY's gap


def gap_feats(h: int = BASE_H, spy: bool = False) -> tuple[str, ...]:
    """har_d_ce's regressors + the bucket-specific gap slopes for horizon h."""
    return tuple(CE_FEATS + gap_slope_cols(h, "G") + (gap_slope_cols(h, "SG") if spy else []))


for _name, _spy in GAP_SPECS.items():
    SPECS[_name] = Spec(feats=gap_feats(BASE_H, _spy))


def needs(spec: Spec) -> set[str]:
    """Every column of the origin frame the spec reads (besides ticker/date/bucket)."""
    return {"y", *spec.feats, *spec.switch} | ({spec.st_var} if spec.st_var else set())


def coef_names(spec: Spec) -> list[str]:
    """Names of the non-dummy coefficients, in ``beta``'s order (after the intercept)."""
    names = list(spec.feats)
    if spec.kind == "st":
        names += ["G"] + [f"G*{f}" for f in spec.switch]
    return names


def specs_for(h: int) -> dict[str, Spec]:
    """``SPECS`` with every spec set to horizon ``h`` (the gap specs get that horizon's G_k/SG_k columns)."""
    out = {k: replace(v, h=h) for k, v in SPECS.items()}
    for k, spy in GAP_SPECS.items():
        out[k] = replace(out[k], feats=gap_feats(h, spy))
    return out


def equations(spec: Spec) -> dict[str, list[int]]:
    """Which origin buckets share one set of coefficients."""
    if spec.open_separate:
        return {"intraday": list(range(spec.open_bucket)), "open": [spec.open_bucket]}
    return {"all": list(range(spec.n_buckets))}


def features(spec: Spec, df: pd.DataFrame) -> np.ndarray:
    """The regressors without the intercept and bucket dummies."""
    X = df[list(spec.feats)].to_numpy(np.float64)
    if spec.target == "level":
        X = LEVEL_SCALE * np.exp(X)   # features are stored as log of mean RV -> back to (scaled) mean RV
    return X


def design(spec: Spec, df: pd.DataFrame, buckets: list[int]) -> np.ndarray:
    """[1, features, one-hot of the equation's buckets minus the first]. ``df`` holds only rows of ``buckets``.

    This is the full design matrix the coefficients refer to. ``fit``/``predict`` never build it (it is
    ~7 GB at h = 5); they use ``_ols_bucket_fe`` / ``_linear``, which give the same numbers.
    """
    oh = (df["bucket"].to_numpy()[:, None] == np.asarray(buckets[1:])[None, :]).astype(np.float64)
    return np.column_stack([np.ones(len(df)), features(spec, df), oh])


def _ols_bucket_fe(X: np.ndarray, y: np.ndarray, b: np.ndarray, buckets: list[int]) -> np.ndarray:
    """OLS of y on ``design`` = [1, X, one-hot(buckets[1:])], without building the one-hot block.

    Frisch-Waugh-Lovell: the slope on X equals the slope from regressing y on X after subtracting each bucket's
    mean from both. Each bucket's intercept is then a_b = mean(y_b) - mean(X_b) @ slope.
    Returned in ``design``'s layout: [a_first, slope, a_b - a_first for the other buckets].
    A bucket with no rows gets a dummy of 0 (what lstsq's minimum-norm solution gives for an all-zero column).
    """
    nb = len(buckets)
    idx = np.searchsorted(buckets, b)
    cnt = np.bincount(idx, minlength=nb).astype(np.float64)
    seen = cnt > 0
    ybar = np.bincount(idx, y, nb) / np.maximum(cnt, 1)
    Xbar = np.stack([np.bincount(idx, X[:, j], nb) for j in range(X.shape[1])], axis=1) / np.maximum(cnt, 1)[:, None]
    slope, *_ = np.linalg.lstsq(X - Xbar[idx], y - ybar[idx], rcond=None)
    a = ybar - Xbar @ slope
    assert seen[0], "the equation's first bucket has no rows"
    dummies = np.where(seen[1:], a[1:] - a[0], 0.0)
    return np.concatenate([[a[0]], slope, dummies])


def _linear(beta: np.ndarray, X: np.ndarray, b: np.ndarray, buckets: list[int]) -> np.ndarray:
    """``design(...) @ beta`` without building the one-hot block."""
    k = X.shape[1]
    dummy = np.concatenate([[0.0], beta[1 + k:]])
    return beta[0] + X @ beta[1:1 + k] + dummy[np.searchsorted(buckets, b)]


# ---------------------------------------------------------------------------------------------------------------
# QLIKE (QML) fit
# ---------------------------------------------------------------------------------------------------------------
def qlike_loss(y: np.ndarray, f: np.ndarray) -> float:
    """Mean QLIKE in log space, exp(d) - d - 1 with d = y - f (clipped as in the scorers)."""
    d = np.clip(y - f, -QML_CLIP, QML_CLIP)
    return float(np.mean(np.exp(d) - d - 1))


def _shift_intercepts(beta: np.ndarray, k: int, add: np.ndarray, seen: np.ndarray) -> np.ndarray:
    """Add ``add[j]`` to bucket j's intercept, in ``design``'s layout [a_first, slope, a_b - a_first]."""
    out = beta.copy()
    out[0] += add[0]
    out[1 + k:] += np.where(seen[1:], add[1:] - add[0], 0.0)
    return out


def _qlike_bucket_fe(X: np.ndarray, y: np.ndarray, b: np.ndarray, buckets: list[int], beta0: np.ndarray):
    """Minimize mean QLIKE(y - design @ beta) over beta, by Newton's method from ``beta0``.

    ``design`` = [1, X, one-hot(buckets[1:])], as in ``_ols_bucket_fe``; the one-hot block is never built.
    - With w = exp(d), d = y - f: gradient = -Z'(w - 1)/n, Hessian = Z' diag(w) Z / n (positive semi-definite,
      so the loss is convex and a stationary point is the global minimum).
    - The regressors are standardized inside (Newton's steps don't depend on scaling, but the k x k solve is better
      conditioned); the result is mapped back to the raw layout.
    - The step solves H step = g by least squares, so an all-zero column or an empty bucket keeps the coefficient
      it starts with (0, as in the OLS fit's minimum-norm solution).
    - Backtracking line search: halve the step until the loss decreases.
    Returns (beta in ``design``'s layout, info dict).
    """
    n, k = X.shape
    nb = len(buckets)
    idx = np.searchsorted(buckets, b)
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    Xs = (X - mu) / sd

    def to_std(beta):
        th = beta.copy()
        th[1:1 + k] = beta[1:1 + k] * sd
        th[0] = beta[0] + mu @ beta[1:1 + k]
        return th

    def to_raw(th):
        beta = th.copy()
        beta[1:1 + k] = th[1:1 + k] / sd
        beta[0] = th[0] - mu @ beta[1:1 + k]
        return beta

    def lin(th):
        dummy = np.concatenate([[0.0], th[1 + k:]])
        return th[0] + Xs @ th[1:1 + k] + dummy[idx]

    def grad_hess(th):
        d = np.clip(y - lin(th), -QML_CLIP, QML_CLIP)
        w = np.exp(d)
        v = w - 1.0
        p = 1 + k + nb - 1
        g = np.empty(p)
        g[0], g[1:1 + k], g[1 + k:] = -v.sum(), -(Xs.T @ v), -np.bincount(idx, v, nb)[1:]
        H = np.zeros((p, p))
        sw = np.bincount(idx, w, nb)
        XtwX = np.zeros((k, k))
        for i in range(0, n, QML_CHUNK):
            A = Xs[i:i + QML_CHUNK]
            XtwX += A.T @ (A * w[i:i + QML_CHUNK, None])
        Xw_b = np.stack([np.bincount(idx, Xs[:, j] * w, nb) for j in range(k)], axis=1)   # (nb, k)
        H[0, 0] = w.sum()
        H[0, 1:1 + k] = H[1:1 + k, 0] = Xs.T @ w
        H[0, 1 + k:] = H[1 + k:, 0] = sw[1:]
        H[1:1 + k, 1:1 + k] = XtwX
        H[1:1 + k, 1 + k:] = Xw_b[1:].T
        H[1 + k:, 1:1 + k] = Xw_b[1:]
        H[1 + k:, 1 + k:] = np.diag(sw[1:])
        return g / n, H / n

    th = to_std(beta0)
    L0 = L = qlike_loss(y, lin(th))
    it, converged = 0, False
    for it in range(1, QML_MAX_ITER + 1):
        g, H = grad_hess(th)
        step, *_ = np.linalg.lstsq(H, g, rcond=None)
        dec = float(g @ step)                     # Newton decrement^2; the predicted decrease is dec / 2
        if dec / 2 < QML_TOL:
            converged = True
            break
        t = 1.0
        while True:
            L_new = qlike_loss(y, lin(th - t * step))
            if L_new <= L or t < 1e-6:
                break
            t /= 2
        if L_new > L:                             # no decrease even at a tiny step: at the minimum to precision
            converged = True
            break
        th, L = th - t * step, L_new
    return to_raw(th), dict(iters=it, converged=converged, loss_start=L0, loss_end=L, n=n)


# ---------------------------------------------------------------------------------------------------------------
# Smooth-transition HAR
# ---------------------------------------------------------------------------------------------------------------
def transition(s: np.ndarray, gamma: float, c: float, sd: float) -> np.ndarray:
    """Logistic G(s) = 1 / (1 + exp(-gamma (s - c) / sd)), computed without overflow."""
    z = np.clip(gamma * (s - c) / sd, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-z))


def st_regressors(spec: Spec, df: pd.DataFrame, st: dict) -> np.ndarray:
    """[x, G, x_s * G]: the linear regressors, then the switching intercept and slopes at the fitted (gamma, c)."""
    G = transition(df[spec.st_var].to_numpy(np.float64), st["gamma"], st["c"], st["sd"])
    Xs = df[list(spec.switch)].to_numpy(np.float64)
    return np.column_stack([features(spec, df), G, Xs * G[:, None]])


class _Profile:
    """Profile SSR of the ST model at a given (gamma, c), fast enough to evaluate ~170 times on ~2M rows.

    The exact fit at the chosen point goes through ``_ols_bucket_fe``; this class only ranks candidate (gamma, c).
    - Bucket fixed effects: by Frisch-Waugh-Lovell, demean y and every regressor within bucket, then no intercepts.
    - The linear block X never changes, so its demeaned cross-products X'X and X'y are computed once.
      Each (gamma, c) only adds the switching block W = [G, x_s G] (10 columns): W'W, W'X, W'y.
    - The coefficients solve the normal equations; SSR = y'y - beta'(Z'y) at the least-squares solution.
      Columns are scaled to unit SD first, which keeps the small (k x k) system well conditioned.
    """

    def __init__(self, X, Xs, s, y, b, buckets):
        self.idx = np.searchsorted(buckets, b)
        self.nb = len(buckets)
        self.cnt = np.maximum(np.bincount(self.idx, minlength=self.nb), 1).astype(np.float64)
        self.s, self.sd = s, float(np.std(s))
        self.S1 = np.column_stack([np.ones(len(s)), Xs])        # the switching block before multiplying by G
        Xd, self.yd = self._demean(X), self._demean(y[:, None])[:, 0]
        self.Xd = Xd / self._scale(Xd)
        self.XtX, self.Xty, self.yty = self.Xd.T @ self.Xd, self.Xd.T @ self.yd, float(self.yd @ self.yd)

    def _demean(self, A):
        means = np.stack([np.bincount(self.idx, A[:, j], self.nb) for j in range(A.shape[1])], axis=1) / self.cnt[:, None]
        return A - means[self.idx]

    @staticmethod
    def _scale(A):
        sd = A.std(axis=0)
        return np.where(sd > 0, sd, 1.0)          # an all-zero column (e.g. a flag never on) stays 0

    def ssr_linear(self) -> float:
        beta, *_ = np.linalg.lstsq(self.XtX, self.Xty, rcond=None)
        return self.yty - float(beta @ self.Xty)

    def ssr(self, gamma: float, c: float) -> float:
        W = self._demean(self.S1 * transition(self.s, gamma, c, self.sd)[:, None])
        W = W / self._scale(W)
        XW = self.Xd.T @ W
        A = np.block([[self.XtX, XW], [XW.T, W.T @ W]])
        rhs = np.concatenate([self.Xty, W.T @ self.yd])
        beta, *_ = np.linalg.lstsq(A, rhs, rcond=None)
        return self.yty - float(beta @ rhs)


def _st_search(P: _Profile) -> dict:
    """Minimize the profile SSR over (gamma, c): a coarse grid, then ``ST_ZOOM_ROUNDS`` finer 5 x 5 grids.

    The zoom works in (log gamma, c-quantile) coordinates, so a step means the same thing everywhere on the grid.
    Each round centers on the best point so far and spans +-1 step of the previous grid, at half the step.
    """
    qs = np.quantile(P.s, np.arange(0.0, 1.0001, 0.01))      # c as a quantile: c(u) = interpolated quantile u of s
    c_at = lambda u: float(np.interp(u, np.linspace(0, 1, len(qs)), qs))
    lg = np.log(ST_GAMMAS)
    tried = {}

    def ev(log_g, u):
        key = (round(float(log_g), 9), round(float(u), 9))
        if key not in tried:
            tried[key] = P.ssr(float(np.exp(log_g)), c_at(u))
        return tried[key]

    grid = [(g, u) for g in lg for u in ST_C_QUANTILES]
    for g, u in grid:
        ev(g, u)
    best = min(tried, key=tried.get)
    grid_best = best
    dg, du = np.log(2.0), 0.05                                # the coarse grid's step sizes
    for _ in range(ST_ZOOM_ROUNDS):
        dg, du = dg / 2, du / 2
        for g in best[0] + dg * np.arange(-2, 3):
            for u in best[1] + du * np.arange(-2, 3):
                g = min(g, np.log(ST_GAMMA_MAX))
                u = float(np.clip(u, *ST_C_BOUNDS))
                ev(g, u)
        best = min(tried, key=tried.get)
    gamma, u = float(np.exp(best[0])), best[1]
    edge = bool(np.isclose(grid_best[0], lg[0]) or np.isclose(grid_best[0], lg[-1])
                or np.isclose(grid_best[1], ST_C_QUANTILES[0]) or np.isclose(grid_best[1], ST_C_QUANTILES[-1]))
    return dict(gamma=gamma, c=c_at(u), c_quantile=float(u), sd=P.sd, grid_edge=edge,
                ssr=float(tried[best]), ssr_linear=float(P.ssr_linear()), n_evals=len(tried))


def target(spec: Spec, df: pd.DataFrame) -> np.ndarray:
    y = df["y"].to_numpy(np.float64)
    return LEVEL_SCALE * np.exp(y) if spec.target == "level" else y


def usable(spec: Spec, df: pd.DataFrame) -> np.ndarray:
    """Rows with a finite target and finite features (drops warm-up rows and zero-RV buckets)."""
    cols = sorted(needs(spec))
    return np.isfinite(df[cols].to_numpy(np.float64)).all(axis=1)


def fit(spec: Spec, df: pd.DataFrame, cutoff) -> dict:
    """OLS fit on ``df``. Every row must be dated <= ``cutoff`` (the caller selects the fold's training rows)."""
    assert df["date"].max() <= pd.Timestamp(cutoff), "fit() got rows after the cutoff: leakage"
    df = df[usable(spec, df)]
    nb = spec.n_buckets
    assert df["bucket"].between(0, nb - 1).all(), f"bucket out of range for h={spec.h}: features built for another h?"
    if spec.loss == "qlike":
        assert spec.kind == "linear" and spec.target == "log" and spec.sigma is None, \
            "the QLIKE fit is defined for linear log-RV specs without a variance correction"
    params = dict(beta={}, st={}, qml={}, sigma2=np.zeros(nb), lo=np.full(nb, np.nan), hi=np.full(nb, np.nan),
                  n=len(df))
    resid = np.full(len(df), np.nan)
    b_all = df["bucket"].to_numpy()
    for name, buckets in equations(spec).items():
        m = np.isin(b_all, buckets)
        assert m.any(), f"no training rows for equation {name}"
        X, y, b = features(spec, df[m]), target(spec, df[m]), b_all[m]
        if spec.kind == "st":
            assert spec.target == "log", "ST-HAR is defined on log RV only"
            sub = df[m]
            P = _Profile(X, sub[list(spec.switch)].to_numpy(np.float64), sub[spec.st_var].to_numpy(np.float64),
                         y, b, buckets)
            params["st"][name] = _st_search(P)
            del P
            X = st_regressors(spec, sub, params["st"][name])
        beta = _ols_bucket_fe(X, y, b, buckets)
        if spec.loss == "qlike":      # start from OLS + sigma^2/2 per bucket (har_d's forecast), then Newton
            r = y - _linear(beta, X, b, buckets)
            bi = np.searchsorted(buckets, b)
            cnt = np.bincount(bi, minlength=len(buckets))
            m1 = np.bincount(bi, r, len(buckets)) / np.maximum(cnt, 1)
            s2 = np.bincount(bi, r * r, len(buckets)) / np.maximum(cnt, 1) - m1 ** 2
            beta = _shift_intercepts(beta, X.shape[1], 0.5 * s2, cnt > 0)
            beta, params["qml"][name] = _qlike_bucket_fe(X, y, b, buckets, beta)
        params["beta"][name] = beta
        resid[m] = y - _linear(beta, X, b, buckets)
    if spec.sigma == "pooled":
        params["sigma2"][:] = np.var(resid)
    elif spec.sigma == "bucket":
        for b in range(nb):
            params["sigma2"][b] = np.var(resid[b_all == b])
    if spec.target == "level":       # training range per bucket, for the insanity filter
        assert "D" in spec.feats, "the level insanity filter falls back to D"
        rv = target(spec, df)
        for b in range(nb):
            pos = rv[(b_all == b) & (rv > 0)]
            params["lo"][b], params["hi"][b] = pos.min(), pos.max()
    return params


def predict(spec: Spec, params: dict, df: pd.DataFrame, return_filtered: bool = False):
    """Log-RV forecasts for every row of ``df`` (NaN where a feature is missing).

    With ``return_filtered``, it also returns a mask of the level forecasts replaced by the insanity filter.
    """
    out = np.full(len(df), np.nan)
    filtered = np.zeros(len(df), dtype=bool)
    b_all = df["bucket"].to_numpy()
    for name, buckets in equations(spec).items():
        m = np.isin(b_all, buckets)
        if not m.any():
            continue
        X = st_regressors(spec, df[m], params["st"][name]) if spec.kind == "st" else features(spec, df[m])
        f = _linear(params["beta"][name], X, b_all[m], buckets)
        if spec.target == "level":
            bad = (f < params["lo"][b_all[m]]) | (f > params["hi"][b_all[m]])
            f = np.where(bad, LEVEL_SCALE * np.exp(df["D"].to_numpy(np.float64)[m]), f)
            filtered[m] = bad
            f = np.log(f / LEVEL_SCALE)
        else:
            f = f + 0.5 * params["sigma2"][b_all[m]]
        out[m] = f
    return (out, filtered) if return_filtered else out


def cutoff_for(spec: Spec, fold: dict):
    return fold["es_end"] if spec.window == "es" else fold["train_end"]


def fit_predict_fold(spec: Spec, F: pd.DataFrame, fold: dict, train_tickers, pred_tickers):
    """Fit on ``train_tickers`` up to the spec's cutoff and forecast ``pred_tickers`` over the fold's val block.

    Returns (val rows with a ``forecast`` column, fitted params). The params are None for a per-ticker spec,
    where each ticker in ``pred_tickers`` is fit on its own history (so it must also be in ``train_tickers``).
    """
    cutoff = cutoff_for(spec, fold)
    d = F["date"]
    tr = F[F["ticker"].isin(train_tickers) & (d <= cutoff)]
    va = F[F["ticker"].isin(pred_tickers) & (d >= fold["val_start"]) & (d <= fold["val_end"])].copy()
    va["filtered"] = False
    if spec.per_ticker:
        assert set(pred_tickers) <= set(train_tickers), "per-ticker fits need each ticker's own training data"
        fc = np.full(len(va), np.nan)
        for t, idx in va.groupby("ticker").indices.items():
            p = fit(spec, tr[tr["ticker"] == t], cutoff)
            fc[idx] = predict(spec, p, va.iloc[idx])
        va["forecast"] = fc
        return va, None
    p = fit(spec, tr, cutoff)
    va["forecast"], va["filtered"] = predict(spec, p, va, return_filtered=True)
    return va, p
