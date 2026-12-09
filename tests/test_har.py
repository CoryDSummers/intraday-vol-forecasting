"""Tests for the HAR features, folds and HAR-family baselines (CLAUDE.md §8.1, 8.2, 8.5, 8.6).

Run from the project root:  python -m pytest tests/test_har.py

All tests use synthetic data, except the last one. That one reproduces the BasicTCN notebook's Log-HAR from the real
data and is skipped when ``processed_5y/`` or the BasicTCN outputs are absent.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

from dataclasses import replace

from ivol.features.calendar_flags import CAL_COLS
from ivol.features.earnings_flags import E_COLS
from ivol.features.har_features import (D_DAYS, GAP_FEATS, GAP_Z_CLIP, OWN_FEATS, RET_FEATS, SPY_FEATS, add_gap_slopes,
                                   build_origin_frame, gap_slope_cols, origin_features)
from ivol.features.target import add_target, n_buckets, open_bucket
from ivol.features.volume_lags import V_COLS
from ivol.models.har import (CE_FEATS, GAP_SPECS, HAR_D_FEATS, N_BUCKETS, OPEN_BUCKET, SPECS, Spec, _linear, _ols_bucket_fe,
                        _Profile, design, equations, fit, fit_predict_fold, predict, qlike_loss, specs_for,
                        st_regressors, usable)
from ivol.splits.folds import make_folds

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the project root
TZ = "America/New_York"


# ---------------------------------------------------------------------------------------------------------------
# Synthetic data helpers
# ---------------------------------------------------------------------------------------------------------------
HS = (5, 15, 30)


def origin_rows(n_days: int, start="2024-01-02", seed=0, h=30) -> pd.DataFrame:
    """One row per origin (09:59 ... 15:59, 13 per day at h = 30), shaped like the minute files after keeping
    origins only."""
    days = pd.bdate_range(start, periods=n_days)
    mins = [570 + h * b + h - 1 for b in range(n_buckets(h))]
    ts = [pd.Timestamp(d) + pd.Timedelta(minutes=m) for d in days for m in mins]
    rng = np.random.default_rng(seed)
    n = len(ts)
    return pd.DataFrame({"timestamp": pd.DatetimeIndex(ts).tz_localize(TZ), "y": -11 + 0.6 * rng.standard_normal(n),
                         "forecast_origin": np.ones(n, np.int8), "vol_20d": np.full(n, 1e-3, np.float32)})


def feature_frame(n_days=80, tickers=("AAA", "BBB", "CCC"), seed=0, h=30) -> pd.DataFrame:
    """Origin frame with every column a spec in SPECS reads. The flag and return columns are synthetic
    (random, not built from minute returns); they exist so every spec can be fit and tested."""
    parts = []
    spy = origin_features(origin_rows(n_days, seed=99, h=h), h)
    for k, t in enumerate(tickers):
        O = origin_features(origin_rows(n_days, seed=seed + k, h=h), h)
        O[SPY_FEATS] = spy[["lag_b", "lag_d", "lag_w", "lag_m"]].to_numpy()
        O.insert(0, "ticker", t)
        rng = np.random.default_rng(1000 + seed + k)
        for c in CAL_COLS + E_COLS:
            O[c] = (rng.random(len(O)) < 0.05).astype(np.float64)
        O["q_b"] = rng.uniform(0.6, 3.0, len(O))
        O["lagb_q"] = O["lag_b"] * O["q_b"]
        O["ret_d"] = 0.01 * rng.standard_normal(len(O))
        O["st_ret"] = rng.standard_normal(len(O))
        O["gap_z"] = np.abs(rng.standard_normal(len(O)))
        O["spy_gap_z"] = np.abs(rng.standard_normal(len(O)))
        add_gap_slopes(O, h)
        O = pd.concat([O, pd.DataFrame(rng.standard_normal((len(O), len(V_COLS))), columns=V_COLS, index=O.index)], axis=1)
        parts.append(O)
    return pd.concat(parts, ignore_index=True)


def session_minutes(n_days, seed=0, zero_bucket=None) -> pd.DataFrame:
    """Minute rows (09:30-15:59) with prices, ``log_return`` and the overnight ``gap`` built like DataProcessor:
    gap = log(open / previous close) on a session's first bar, log_return = log(close / open) there, close-to-close
    elsewhere. ``zero_bucket`` = (day, first minute) of 30 minutes whose returns are all 0."""
    days = pd.bdate_range("2024-01-02", periods=n_days)
    ts = [d + pd.Timedelta(minutes=570 + k) for d in days for k in range(390)]
    rng = np.random.default_rng(seed)
    n = len(ts)
    r = 1e-3 * rng.standard_normal(n)
    r[::17] *= 6                                      # some spikes, so q_b varies
    first = np.arange(n) % 390 == 0
    gap = np.where(first, 0.01 * rng.standard_normal(n), 0.0)
    if zero_bucket is not None:
        i0 = zero_bucket[0] * 390 + zero_bucket[1]
        r[i0:i0 + 30] = 0.0
    close = 100 * np.exp(np.cumsum(r + gap))
    return pd.DataFrame({"timestamp": pd.DatetimeIndex(ts).tz_localize(TZ), "log_return": r, "gap": gap,
                         "close": close, "vol_20d": np.full(n, 1e-3, np.float32)})


def same(a, b):
    return np.array_equal(np.asarray(a, np.float64), np.asarray(b, np.float64), equal_nan=True)


# ---------------------------------------------------------------------------------------------------------------
# 1. Feature causality: changing the future never changes a feature at or before t
# ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("cut", [300, 700, 1000])
def test_features_causal(cut):
    df = origin_rows(90)
    dp = df.copy()
    dp.loc[cut:, "y"] += 3 + np.random.default_rng(1).standard_normal(len(df) - cut)  # y(t) for t >= cut is future RV
    A, B = origin_features(df), origin_features(dp)
    for c in OWN_FEATS:
        assert same(A[c].iloc[: cut + 1], B[c].iloc[: cut + 1]), f"{c} at an origin <= t changed: LEAK"
    # non-vacuous: the perturbation does reach the features right after the cut
    assert not same(A["lag_b"].iloc[cut + 1:], B["lag_b"].iloc[cut + 1:])
    assert not same(A["D"].iloc[cut + 1:], B["D"].iloc[cut + 1:])


def test_spy_join_causal(tmp_path):
    """The SPY lags joined onto a ticker are causal too, and they line up by timestamp."""
    def minute_file(origins: pd.DataFrame) -> pd.DataFrame:
        # put two non-origin minutes before every origin, as in the real minute files
        rows = []
        for _, r in origins.iterrows():
            for k in (2, 1):
                rows.append(dict(timestamp=r.timestamp - pd.Timedelta(minutes=k), y=np.nan, forecast_origin=0, vol_20d=1e-3))
            rows.append(r.to_dict())
        return pd.DataFrame(rows).astype({"forecast_origin": np.int8, "vol_20d": np.float32, "y": np.float32})

    spy, aaa = origin_rows(60, seed=5), origin_rows(60, seed=6)
    minute_file(aaa).to_parquet(tmp_path / "AAA.parquet")
    minute_file(spy).to_parquet(tmp_path / "SPY.parquet")
    A = build_origin_frame(str(tmp_path), ["AAA"], end_date="2030-01-01", verbose=False)
    assert same(A["spy_b"].iloc[1:], np.log(np.exp(spy["y"].astype(np.float32).astype(np.float64))).iloc[:-1])

    cut = 400
    spy.loc[cut:, "y"] += 4
    minute_file(spy).to_parquet(tmp_path / "SPY.parquet")
    B = build_origin_frame(str(tmp_path), ["AAA"], end_date="2030-01-01", verbose=False)
    for c in SPY_FEATS:
        assert same(A[c].iloc[: cut + 1], B[c].iloc[: cut + 1]), f"{c} changed before the cut: LEAK"
    assert not same(A["spy_b"], B["spy_b"])


@pytest.mark.parametrize("h", HS)
@pytest.mark.parametrize("frac", [0.4, 0.75])
def test_return_features_causal(h, frac):
    """q_b, lagb_q, ret_d and st_ret at an origin <= t never change when returns or gaps after minute t change."""
    df = session_minutes(30, seed=2)
    cut = int(frac * len(df))
    dp = df.copy()
    rng = np.random.default_rng(5)
    dp.loc[cut + 1:, "log_return"] = 3e-3 * rng.standard_normal(len(df) - cut - 1)
    dp.loc[cut + 1:, "gap"] *= 5.0
    A, B = origin_features(add_target(df, h), h), origin_features(add_target(dp, h), h)
    past = (A["row"] <= cut).to_numpy()
    for c in RET_FEATS:
        assert same(A.loc[past, c], B.loc[past, c]), f"{c} at an origin <= t changed (h={h}): LEAK"
    for c in ("q_b", "ret_d"):                       # non-vacuous
        assert not same(A.loc[~past, c], B.loc[~past, c])


@pytest.mark.parametrize("h", HS)
def test_return_features_brute_force(h):
    df = session_minutes(25, seed=4)
    O = origin_features(add_target(df, h), h)
    r, close = df["log_return"].to_numpy(), df["close"].to_numpy()
    for i in [h - 1, 389, 390 + h - 1, len(df) - 1 - 390, len(df) - 1]:
        k = int(np.flatnonzero(O["row"].to_numpy() == i)[0])
        w = r[i - h + 1:i + 1]
        want_q = np.sqrt(h / 3 * (w ** 4).sum()) / (w ** 2).sum()
        assert np.isclose(O["q_b"].iloc[k], want_q, rtol=1e-12)
        assert np.isclose(O["lag_b"].iloc[k], np.log((w ** 2).sum() + 1e-8), atol=1e-4) or i < h  # same bucket as lag_b
        c0 = np.r_[100.0, close]                      # c0[j + 1] = close at minute j; c0[0] = the starting price
        want_ret = np.log(c0[i + 1] / c0[i + 1 - 390]) if i >= 389 else np.nan
        assert np.allclose(O["ret_d"].iloc[k], want_ret, rtol=1e-9, equal_nan=True), "ret_d != log(C_t / C_t-390)"
    q = O["q_b"].dropna().to_numpy()                  # Cauchy-Schwarz bounds
    assert (q >= np.sqrt(1 / 3) - 1e-12).all() and (q <= np.sqrt(h / 3) + 1e-12).all()
    assert np.allclose(O["lagb_q"], O["lag_b"] * O["q_b"], equal_nan=True)
    assert np.allclose(O["st_ret"], O["ret_d"] / np.sqrt(n_buckets(h) * np.exp(O["lag_m"])), equal_nan=True)


# ---------------------------------------------------------------------------------------------------------------
# 2b. Overnight gap (har_d_ce_gap*)
# ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("h", HS)
def test_gap_brute_force(h):
    """gap_d = the origin's own session's first-bar gap (15:59 included); gap_z = |gap_d| / sqrt(n exp(lag_m)), clipped."""
    df = session_minutes(25, seed=4)
    O = origin_features(add_target(df, h), h)
    gaps = df["gap"].to_numpy()[::390]                       # one per session
    day = (O["row"].to_numpy() // 390)
    assert np.isnan(O.loc[day == 0, "gap_d"]).all(), "the first session has no previous close"
    later = day > 0
    assert np.array_equal(O.loc[later, "gap_d"].to_numpy(), gaps[day[later]])
    last = O["bucket"].to_numpy() == open_bucket(h)          # 15:59: today's gap, not tomorrow's
    assert np.array_equal(O.loc[last & later, "gap_d"].to_numpy(), gaps[day[last & later]])
    want = np.minimum(np.abs(O["gap_d"]) / np.sqrt(n_buckets(h) * np.exp(O["lag_m"])), GAP_Z_CLIP)
    assert np.allclose(O["gap_z"], want, equal_nan=True) and np.isfinite(O["gap_z"]).any()


@pytest.mark.parametrize("h", HS)
def test_gap_ignores_tomorrows_gap(h):
    """Changing only tomorrow's opening gap leaves every origin of today (incl. 15:59) unchanged."""
    df = session_minutes(30, seed=7)
    d = 25                                                   # perturb session d's gap; today = session d - 1
    dp = df.copy()
    dp.loc[d * 390, "gap"] += 0.05
    A, B = origin_features(add_target(df, h), h), origin_features(add_target(dp, h), h)
    day = A["row"].to_numpy() // 390
    for c in GAP_FEATS:
        assert same(A.loc[day < d, c], B.loc[day < d, c]), f"{c} before session {d} changed: LEAK"
        assert not same(A.loc[day == d, c], B.loc[day == d, c]), "non-vacuous: session d's own origins must change"


@pytest.mark.parametrize("h", HS)
def test_gap_slopes(h):
    df = session_minutes(30, seed=3)
    O = add_gap_slopes(origin_features(add_target(df, h), h), h)
    G = O[gap_slope_cols(h)].to_numpy()
    b = O["bucket"].to_numpy()
    ok = np.isfinite(O["gap_z"]).to_numpy()
    assert np.isnan(G[~ok]).all(), "a NaN gap must be NaN in every slope column"
    for k in range(n_buckets(h)):
        assert (G[ok & (b != k), k] == 0).all()
    assert np.allclose(G[ok].sum(axis=1), O.loc[ok, "gap_z"])


def test_gap_specs():
    for h in (30, 15):
        sp = specs_for(h)
        assert sp["har_d_ce_gap"].feats == tuple(CE_FEATS) + tuple(gap_slope_cols(h))
        assert sp["har_d_ce_gap2"].feats == tuple(CE_FEATS) + tuple(gap_slope_cols(h)) + tuple(gap_slope_cols(h, "SG"))
        assert sp["har_d_ce_gap"].feats[:len(CE_FEATS)] == sp["har_d_ce"].feats
    assert set(GAP_SPECS) <= set(SPECS)


def test_spy_gap_join(tmp_path):
    """spy_gap_z is SPY's own gap_z, identical for every ticker at the same origin."""
    spy = add_target(session_minutes(30, seed=11), 30)
    for t, seed in (("AAA", 12), ("BBB", 13)):
        add_target(session_minutes(30, seed=seed), 30).to_parquet(tmp_path / f"{t}.parquet")
    spy.to_parquet(tmp_path / "SPY.parquet")
    F = build_origin_frame(str(tmp_path), ["AAA", "BBB"], end_date="2030-01-01", verbose=False)
    a, b = F[F.ticker == "AAA"], F[F.ticker == "BBB"]
    assert same(a["spy_gap_z"], b["spy_gap_z"]) and not same(a["gap_z"], b["gap_z"])
    assert same(a["spy_gap_z"], origin_features(spy, 30)["gap_z"])


def test_gap_spec_recovers_fading_effect():
    """y = ... + beta_k * gap_z with beta falling over the day: the per-bucket slopes recover it."""
    rng = np.random.default_rng(9)
    n = 60_000
    df = pd.DataFrame({c_: rng.normal(-11, 0.6, n) for c_ in CE_FEATS})
    df["bucket"] = rng.integers(0, N_BUCKETS, n)
    df["date"] = pd.Timestamp("2024-01-02")
    df["gap_z"] = np.abs(rng.standard_normal(n))
    df["spy_gap_z"] = np.abs(rng.standard_normal(n))
    add_gap_slopes(df, 30)
    beta = np.linspace(0.4, 0.05, N_BUCKETS)
    df["y"] = -3 + 0.5 * df["lag_b"] + beta[df["bucket"]] * df["gap_z"] + 0.3 * rng.standard_normal(n)
    spec = SPECS["har_d_ce_gap"]
    p = fit(spec, df, df["date"].max())
    names = list(spec.feats)
    got = [p["beta"]["intraday"][1 + names.index(f"G_{k}")] for k in range(OPEN_BUCKET)]
    assert np.allclose(got, beta[:OPEN_BUCKET], atol=0.03)
    assert abs(p["beta"]["open"][1 + names.index(f"G_{OPEN_BUCKET}")] - beta[OPEN_BUCKET]) < 0.03
    assert p["beta"]["open"][1 + names.index("G_0")] == 0.0, "all-zero columns get a zero (min-norm) coefficient"


def test_zero_bucket_q_is_nan():
    df = session_minutes(5, seed=6, zero_bucket=(2, 60))      # day 2, 10:30-10:59 all zero
    O = origin_features(add_target(df, 30), 30, drop_zero_rv=True)
    k = int(np.flatnonzero(O["row"].to_numpy() == 2 * 390 + 89)[0])    # the 10:59 origin: that bucket just ended
    assert np.isnan(O["q_b"].iloc[k]) and np.isnan(O["lagb_q"].iloc[k]) and np.isnan(O["lag_b"].iloc[k])
    assert np.isfinite(O["q_b"].iloc[k + 1])


# ---------------------------------------------------------------------------------------------------------------
# 2. D is the mean RV of the same bucket over the previous 21 days
# ---------------------------------------------------------------------------------------------------------------
def test_diurnal_term_brute_force():
    O = origin_features(origin_rows(40))
    rv, b = np.exp(O["y"].to_numpy()), O["bucket"].to_numpy()
    for i in range(len(O)):
        prev = np.flatnonzero(b[:i] == b[i])[-D_DAYS:]
        want = np.log(rv[prev].mean()) if len(prev) == D_DAYS else np.nan
        assert np.allclose(O["D"].iloc[i], want, equal_nan=True, rtol=0, atol=1e-12), i


# ---------------------------------------------------------------------------------------------------------------
# 3. Fits only see pre-cutoff data
# ---------------------------------------------------------------------------------------------------------------
def test_folds_embargo():
    dates = pd.bdate_range("2021-12-01", "2026-10-30").to_numpy()
    folds = make_folds(dates)
    for f in folds.values():
        ix = lambda d: int(np.searchsorted(dates, d))
        assert ix(f["es_start"]) - ix(f["train_end"]) == 2 and ix(f["val_start"]) - ix(f["es_end"]) == 2
        assert f["train_end"] < f["es_start"] <= f["es_end"] < f["val_start"] <= f["val_end"]


def test_fit_rejects_future_rows():
    F = feature_frame()
    with pytest.raises(AssertionError, match="leakage"):
        fit(SPECS["har_d"], F, F["date"].min() + pd.Timedelta(days=30))


@pytest.mark.parametrize("h", HS)
@pytest.mark.parametrize("name", list(SPECS))
def test_poisoned_val_period_changes_nothing(name, h):
    F = feature_frame(n_days=120, h=h)
    dates = np.sort(F["date"].unique())
    fold = dict(train_end=dates[69], es_start=dates[71], es_end=dates[95], val_start=dates[97], val_end=dates[-1])
    tk = ["AAA", "BBB", "CCC"]
    spec = specs_for(h)[name]
    A, _ = fit_predict_fold(spec, F, fold, tk, tk)
    # Poison only the *targets* after the cutoff, keeping the feature columns fixed (feature causality is tested
    # above). If the fit only used rows <= cutoff, the coefficients, and so every forecast, are identical.
    Fp = F.copy()
    Fp.loc[Fp["date"] > fold["es_end"], "y"] += 5
    B, _ = fit_predict_fold(spec, Fp, fold, tk, tk)
    assert np.isfinite(A["forecast"]).any()
    assert same(A["forecast"], B["forecast"]), "post-cutoff targets changed the forecasts: the fit used them"


# ---------------------------------------------------------------------------------------------------------------
# 4. The 15:59 equation is separate
# ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("h", HS)
def test_open_equation_separate(h):
    F = feature_frame(n_days=100, h=h)
    cutoff = np.sort(F["date"].unique())[80]
    tr, va = F[F["date"] <= cutoff], F[F["date"] > cutoff]
    spec = specs_for(h)["har_d"]
    pa = predict(spec, fit(spec, tr, cutoff), va)
    trp = tr.copy()
    trp.loc[trp["bucket"] == open_bucket(h), "y"] += 2.0
    pb = predict(spec, fit(spec, trp, cutoff), va)
    intraday = (va["bucket"] != open_bucket(h)).to_numpy()
    assert same(pa[intraday], pb[intraday]), "poisoning 15:59 training rows moved intraday forecasts"
    assert not same(pa[~intraday], pb[~intraday])


# ---------------------------------------------------------------------------------------------------------------
# 5. OLS recovers known coefficients; the per-bucket variance correction calibrates exp(forecast)
# ---------------------------------------------------------------------------------------------------------------
def test_recovery_and_variance_correction():
    rng = np.random.default_rng(3)
    n = 200_000
    feats = ("f1", "f2")
    df = pd.DataFrame({"f1": rng.normal(-11, 0.5, n), "f2": rng.normal(-11, 0.5, n),
                       "bucket": rng.integers(0, N_BUCKETS, n), "date": pd.Timestamp("2024-01-02")})
    sig = np.linspace(0.3, 0.9, N_BUCKETS)                       # noise sd differs by bucket
    beta_intra, beta_open = np.array([-2.0, 0.5, 0.3]), np.array([-1.0, 0.2, 0.7])
    X = np.column_stack([np.ones(n), df["f1"], df["f2"]])
    mu = np.where(df["bucket"] == OPEN_BUCKET, X @ beta_open, X @ beta_intra)
    df["y"] = mu + sig[df["bucket"]] * rng.standard_normal(n)
    spec = Spec(feats=feats)
    p = fit(spec, df, df["date"].max())
    assert np.allclose(p["beta"]["intraday"][:3], beta_intra, atol=0.02)
    assert np.allclose(p["beta"]["intraday"][3:], 0, atol=0.02)    # no true bucket effects
    assert np.allclose(p["beta"]["open"], beta_open, atol=0.05)
    assert np.allclose(p["sigma2"], sig ** 2, rtol=0.05)
    f = predict(spec, p, df)
    for b in range(N_BUCKETS):
        m = (df["bucket"] == b).to_numpy()
        ratio = np.exp(df["y"].to_numpy()[m] - f[m]).mean()      # E[RV / forecast] should be ~1
        assert abs(ratio - 1) < 0.03, (b, ratio)


@pytest.mark.parametrize("h", HS)
@pytest.mark.parametrize("target", ["log", "level"])
def test_bucket_fe_ols_equals_dense_lstsq(h, target):
    """The memory-light OLS (bucket means removed) gives the same coefficients as lstsq on the full design."""
    F = feature_frame(n_days=60, h=h)
    spec = Spec(feats=("D", "lag_b", "lag_d", "spy_b"), target=target, h=h)
    for buckets in ([b for b in range(spec.open_bucket)], list(range(spec.n_buckets))):
        df = F[F["bucket"].isin(buckets) & F[list(spec.feats)].notna().all(axis=1)]
        X = design(spec, df, buckets)
        y = df["y"].to_numpy() if target == "log" else 1e4 * np.exp(df["y"].to_numpy())
        want, *_ = np.linalg.lstsq(X, y, rcond=None)
        got = _ols_bucket_fe(X[:, 1:1 + len(spec.feats)], y, df["bucket"].to_numpy(), buckets)
        assert np.allclose(X @ got, X @ want, rtol=1e-9, atol=1e-9 * np.abs(y).max())
        assert np.allclose(got, want, rtol=1e-6, atol=1e-6 * np.abs(want).max())


def test_level_insanity_filter():
    F = feature_frame(n_days=100)
    cutoff = np.sort(F["date"].unique())[80]
    spec = SPECS["har_d_level"]
    p = fit(spec, F[F["date"] <= cutoff], cutoff)
    va = F[(F["date"] > cutoff) & F["D"].notna()].copy()
    p["beta"] = {k: np.zeros_like(v) for k, v in p["beta"].items()}
    for v in p["beta"].values():
        v[0] = -1.0                                               # every fitted level negative
    f, filt = predict(spec, p, va, return_filtered=True)
    assert filt.all() and np.allclose(f, va["D"].to_numpy()), "insane forecasts must fall back to the ticker's D"


# ---------------------------------------------------------------------------------------------------------------
# 5b. Flag specs, HARQ and ST-HAR
# ---------------------------------------------------------------------------------------------------------------
def test_flag_specs_match_notebooks():
    """har_d_cal / har_d_ce here are the notebooks' SPEC_OFFICIAL_CAL / SPEC_OFFICIAL_CE (same regressor order)."""
    cal = replace(SPECS["har_d"], feats=SPECS["har_d"].feats + tuple(CAL_COLS))
    ce = replace(cal, feats=cal.feats + tuple(E_COLS))
    assert SPECS["har_d_cal"] == cal and SPECS["har_d_ce"] == ce
    assert SPECS["harq_d"].feats == SPECS["har_d"].feats + ("lagb_q",)
    assert SPECS["harq_ce"].feats == ce.feats + ("lagb_q",)
    assert SPECS["st_har_ce"].feats == ce.feats and SPECS["st_har_ce"].switch == tuple(HAR_D_FEATS)
    assert SPECS["har_d_ce_v"] == replace(ce, feats=ce.feats + tuple(V_COLS))


LADDER = ["har_lags", "har_lags_d", "har_d", "har_d_cal", "har_d_ce", "har_d_ce_v"]


def test_information_ladder_is_nested():
    """Each ladder step keeps the previous step's regressors and adds one block; the model form never changes."""
    added = [set(SPECS[b].feats) - set(SPECS[a].feats) for a, b in zip(LADDER, LADDER[1:])]
    for a, b in zip(LADDER, LADDER[1:]):
        assert set(SPECS[a].feats) < set(SPECS[b].feats), f"{a} is not nested in {b}"
        assert replace(SPECS[a], feats=()) == replace(SPECS[b], feats=()), f"{a} and {b} differ in more than regressors"
    assert set(SPECS["har_lags"].feats) == {"lag_b", "lag_d", "lag_w", "lag_m"}
    assert added == [{"D"}, {"spy_b", "spy_d", "spy_w", "spy_m"}, set(CAL_COLS), set(E_COLS), set(V_COLS)]


@pytest.mark.parametrize("name, block", [("har_v_noD", ["D"]), ("har_v_nospy", ["spy_b", "spy_d", "spy_w", "spy_m"]),
                                         ("har_v_nocal", CAL_COLS), ("har_v_noe", E_COLS)])
def test_drop_one_specs(name, block):
    """har_d_ce_v minus exactly one block, same form and regressor order otherwise."""
    full = SPECS["har_d_ce_v"]
    assert SPECS[name] == replace(full, feats=tuple(c for c in full.feats if c not in block))
    assert set(full.feats) - set(SPECS[name].feats) == set(block)


def synthetic_st(n=60_000, gamma=4.0, c=0.5, theta=0.3, seed=0, nb=N_BUCKETS):
    """y = bucket effect + 0.5 lag_b + 0.3 lag_d + (theta0 + theta lag_b) G(s; gamma, c) + noise."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({c_: rng.normal(-11, 0.6, n) for c_ in HAR_D_FEATS})
    df["st_ret"] = rng.standard_normal(n)
    df["bucket"] = rng.integers(0, nb, n)
    df["date"] = pd.Timestamp("2024-01-02")
    G = 1 / (1 + np.exp(-gamma * (df["st_ret"] - c) / df["st_ret"].std()))
    mu = (-3 + 0.05 * df["bucket"] + 0.5 * df["lag_b"] + 0.3 * df["lag_d"]
          + (theta * (-11) * -1 + theta * df["lag_b"]) * G)        # switch part is 0 on average at lag_b = -11
    df["y"] = mu + 0.3 * rng.standard_normal(n)
    return df, mu.to_numpy()


def test_st_profile_ssr_matches_exact_fit():
    """The fast profile SSR (normal equations, cached X'X) equals the SSR of the exact bucket-FE OLS."""
    df, _ = synthetic_st(20_000)
    spec = SPECS["st_har_d"]
    buckets = list(range(OPEN_BUCKET))
    d = df[df["bucket"].isin(buckets)]
    X, y, b = d[list(spec.feats)].to_numpy(), d["y"].to_numpy(), d["bucket"].to_numpy()
    P = _Profile(X, d[list(spec.switch)].to_numpy(), d["st_ret"].to_numpy(), y, b, buckets)
    for g, cc in [(0.5, -1.0), (4.0, 0.5), (32.0, 1.2)]:
        Z = st_regressors(spec, d, dict(gamma=g, c=cc, sd=P.sd))
        beta = _ols_bucket_fe(Z, y, b, buckets)
        exact = ((y - _linear(beta, Z, b, buckets)) ** 2).sum()
        assert np.isclose(P.ssr(g, cc), exact, rtol=1e-7), (g, cc)
    beta = _ols_bucket_fe(X, y, b, buckets)
    assert np.isclose(P.ssr_linear(), ((y - _linear(beta, X, b, buckets)) ** 2).sum(), rtol=1e-7)


def test_st_recovers_known_transition():
    df, mu = synthetic_st(80_000, gamma=4.0, c=0.5)
    spec = SPECS["st_har_d"]
    p = fit(spec, df, df["date"].max())
    st = p["st"]["intraday"]
    assert 2.0 <= st["gamma"] <= 8.0, st
    assert abs(st["c"] - 0.5) < 0.15, st
    assert st["ssr"] < st["ssr_linear"]
    f = predict(spec, p, df) - 0.5 * p["sigma2"][df["bucket"].to_numpy()]
    lin = fit(SPECS["har_d"], df, df["date"].max())
    fl = predict(SPECS["har_d"], lin, df) - 0.5 * lin["sigma2"][df["bucket"].to_numpy()]
    assert np.mean((f - mu) ** 2) < 0.25 * np.mean((fl - mu) ** 2), "ST should track the true mean far better"


def test_st_nests_linear():
    """On data with no transition, ST fits at least as well in-sample and forecasts about the same as har_d."""
    df, _ = synthetic_st(40_000, theta=0.0)
    p_st = fit(SPECS["st_har_d"], df, df["date"].max())
    p_lin = fit(SPECS["har_d"], df, df["date"].max())
    for eq in ("intraday", "open"):
        assert p_st["st"][eq]["ssr"] <= p_st["st"][eq]["ssr_linear"] * (1 + 1e-12)
    d = predict(SPECS["st_har_d"], p_st, df) - predict(SPECS["har_d"], p_lin, df)
    assert np.abs(d).mean() < 0.02


def test_harq_recovers_negative_beta_q():
    """The lag_b weight falls with q_b: y = ... + (0.6 - 0.15 q_b) lag_b. HARQ finds beta_q ~ -0.15."""
    rng = np.random.default_rng(8)
    n = 50_000
    df = pd.DataFrame({c_: rng.normal(-11, 0.6, n) for c_ in HAR_D_FEATS})
    df["q_b"] = rng.uniform(0.6, 3.0, n)
    df["lagb_q"] = df["lag_b"] * df["q_b"]
    df["bucket"] = rng.integers(0, N_BUCKETS, n)
    df["date"] = pd.Timestamp("2024-01-02")
    df["y"] = -2 + (0.6 - 0.15 * df["q_b"]) * df["lag_b"] + 0.2 * df["lag_m"] + 0.3 * rng.standard_normal(n)
    df["y"] += 1.65 * df["q_b"]                       # = -0.15 q_b * (-11): keeps q_b's level effect, as lag_b ~ -11
    spec = Spec(feats=tuple(HAR_D_FEATS) + ("lagb_q", "q_b"))
    p = fit(spec, df, df["date"].max())
    k = 1 + list(spec.feats).index("lagb_q")
    assert abs(p["beta"]["intraday"][k] + 0.15) < 0.02


# ---------------------------------------------------------------------------------------------------------------
# 5c. QLIKE (QML) fit
# ---------------------------------------------------------------------------------------------------------------
def test_qml_specs():
    """har_d_qml / har_d_ce_qml differ from har_d / har_d_ce only in the loss (and so drop the sigma^2 step)."""
    for base in ("har_d", "har_d_ce"):
        assert SPECS[f"{base}_qml"] == replace(SPECS[base], loss="qlike", sigma=None)


@pytest.mark.parametrize("h", HS)
def test_qml_first_order_conditions(h):
    """At the fit, the QLIKE gradient on the full design is 0 (convex loss -> global minimum), and the training
    QLIKE is no higher than the OLS + sigma^2/2 fit's."""
    F = feature_frame(n_days=80, h=h)
    cutoff = F["date"].max()
    spec_q, spec_o = specs_for(h)["har_d_ce_qml"], specs_for(h)["har_d_ce"]
    pq, po = fit(spec_q, F, cutoff), fit(spec_o, F, cutoff)
    df = F[usable(spec_q, F)]
    y = df["y"].to_numpy()
    for name, buckets in equations(spec_q).items():
        m = df["bucket"].isin(buckets).to_numpy()
        Z = design(spec_q, df[m], buckets)
        w = np.exp(y[m] - Z @ pq["beta"][name])
        g = Z.T @ (w - 1) / m.sum()
        assert np.abs(g).max() < 1e-7, (name, np.abs(g).max())
        assert pq["qml"][name]["converged"]
    fq, fo = predict(spec_q, pq, df), predict(spec_o, po, df)
    assert qlike_loss(y, fq) <= qlike_loss(y, fo) + 1e-12


def test_qml_calibrates_every_bucket():
    """The bucket dummies' first-order conditions: mean(RV / forecast) = 1 in every training bucket."""
    F = feature_frame(n_days=80)
    spec = SPECS["har_d_qml"]
    p = fit(spec, F, F["date"].max())
    df = F[usable(spec, F)]
    ratio = np.exp(df["y"].to_numpy() - predict(spec, p, df))
    by_b = pd.Series(ratio).groupby(df["bucket"].to_numpy()).mean()
    assert np.allclose(by_b.to_numpy(), 1.0, atol=1e-8), by_b


def test_qml_recovers_log_mean_under_skewed_noise():
    """Noise eps_b = s_b log(E), E ~ Exp(1): skewed, not Gaussian, so the sigma^2/2 step is wrong.
    Truth: log E[RV | x, b] = a_b + x'beta + log Gamma(1 + s_b), since E[E^s] = Gamma(1 + s).
    QML recovers the slopes and log E[RV] in each bucket; OLS + sigma^2/2 misses the high-noise buckets."""
    from math import lgamma
    rng = np.random.default_rng(5)
    n = 300_000
    df = pd.DataFrame({"f1": rng.normal(-11, 0.5, n), "f2": rng.normal(-11, 0.5, n),
                       "bucket": rng.integers(0, N_BUCKETS, n), "date": pd.Timestamp("2024-01-02")})
    s = np.linspace(0.3, 0.9, N_BUCKETS)
    beta = np.array([-2.0, 0.5, 0.3])
    b = df["bucket"].to_numpy()
    mu = beta[0] + beta[1] * df["f1"].to_numpy() + beta[2] * df["f2"].to_numpy()
    df["y"] = mu + s[b] * np.log(rng.exponential(1.0, n))
    truth = mu + np.array([lgamma(1 + v) for v in s])[b]                      # log E[RV | x, b]
    pq = fit(Spec(feats=("f1", "f2"), loss="qlike", sigma=None), df, df["date"].max())
    po = fit(Spec(feats=("f1", "f2")), df, df["date"].max())
    assert np.allclose(pq["beta"]["intraday"][1:3], beta[1:], atol=0.02)
    assert np.allclose(pq["beta"]["open"][1:3], beta[1:], atol=0.05)
    fq = predict(Spec(feats=("f1", "f2"), loss="qlike", sigma=None), pq, df)
    fo = predict(Spec(feats=("f1", "f2")), po, df)
    err_q = pd.Series(fq - truth).groupby(b).mean().abs()
    err_o = pd.Series(fo - truth).groupby(b).mean().abs()
    assert err_q.max() < 0.02, err_q
    assert err_o.iloc[-2] > 0.1, err_o                # s = 0.85: OLS + s^2 pi^2/12 vs log Gamma(1.85), ~0.15 off


def test_qml_rejects_other_kinds():
    with pytest.raises(AssertionError, match="QLIKE fit"):
        F = feature_frame()
        fit(replace(SPECS["har_d_qml"], sigma="bucket"), F, F["date"].max())


# ---------------------------------------------------------------------------------------------------------------
# 6. Integration: reproduce the BasicTCN notebook's quick Log-HAR exactly (proves folds, features, rows line up)
# ---------------------------------------------------------------------------------------------------------------
DATA = os.path.join(ROOT, "processed", "processed_5y")
HAR_F3 = os.path.join(ROOT, "BasicTCN", "runs", "basic_tcn_next", "preds", "har_F3.parquet")


@pytest.mark.skipif(not (os.path.isdir(DATA) and os.path.exists(HAR_F3)), reason="real data / BasicTCN outputs absent")
def test_reproduces_notebook_loghar():
    from ivol.eval.run_har import load_features
    F, stocks, eval_etfs = load_features(DATA, os.path.join(ROOT, "runs", "har"))
    folds = make_folds(F["date"].unique())
    va, _ = fit_predict_fold(SPECS["loghar_quick"], F, folds["F3"], stocks, stocks + eval_etfs)
    R = pd.read_parquet(HAR_F3)
    M = R.merge(va[["ticker", "ts", "forecast"]], on=["ticker", "ts"], how="left")
    assert M["forecast"].notna().all(), "some notebook eval rows have no forecast"
    assert np.abs(M["forecast"] - M["loghar_adj"]).max() < 1e-5
