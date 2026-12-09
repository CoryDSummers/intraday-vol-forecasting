"""Fit every HAR-family baseline per fold and write the forecast store.

    python ivol/eval/run_har.py --horizon 30        # -> runs/confirmatory/har_h30/
    python ivol/eval/run_har.py --horizon 15        # -> runs/confirmatory/har_h15/
    python ivol/eval/run_har.py --horizon 5         # -> runs/confirmatory/har_h5/

Run from the repo root. This is the repo's copy of the exploration-phase ``eval/run_har.py`` (Dec 9, 2026); it imports only the repo's
copies (``ivol.features``, ``ivol.models.har``, ``ivol.splits``) and writes under ``runs/confirmatory/``,
so the exploration stores in ``runs/har_h30/`` are never overwritten.

- ``--horizon`` h (minutes, default 30): forecast the log RV of the next h minutes, with 390/h origins per day.
  For h != 30 the target is rebuilt from ``log_return`` (``features/target.py``).
- Zero-RV targets (all h returns 0) are treated as missing by default (``features/har_features.py``,
  ``drop_zero_rv``); ``--keep-zero-rv`` keeps them as y = log(1e-8), as the original h = 30 runs did.
- The original h = 30 run is in ``runs/har/`` (``--horizon 30 --keep-zero-rv --out runs/har`` reproduces it).

Outputs in ``--out``:
- ``forecasts_<model>.parquet``: forecast store (CLAUDE.md §9). Columns: model, seed, fold, ticker, timestamp, forecast.
  There is one row per val-period origin with finite features. For ``har_d_tk`` that means stocks only.
- ``har_fit_info.json``: per model and fold, the training-row count, the coefficients and sigma^2 per bucket
  (for ``st_har_*`` also gamma, c, the SSR vs. linear and whether the coarse grid's best point was on an edge;
  for ``*_qml`` the Newton iterations and the training QLIKE at the OLS start and at the end);
  under ``"_data"``, the horizon, the zero-RV rule and the zero-RV count per ticker group.
  A run updates the entries of the models it fits and keeps the others (unless the zero-RV rule changed).
- ``har_features.parquet``: cached features. This is a large file: never commit it.

Overnight gap: ``har_d_ce_gap`` / ``har_d_ce_gap2`` read ``gap_z`` / ``spy_gap_z`` from the feature cache (it rebuilds
itself once if an older cache lacks them) and get their bucket-specific slopes from ``add_gap_slopes``.

Volume: ``har_d_ce_v`` reads ``V_b`` / ``V_d`` / ``SV_b``, built from the minute files' ``volume`` column on every run
(``features/volume_lags.py``; not cached).

Flags: the calendar flags (``features/calendar_flags.py``) and earnings flags (``features/earnings_flags.py``, events
from ``--earnings``, default ``external_data/earnings_edgar.parquet``) are joined onto every origin. Without the
earnings file, the specs that need the earnings flags (``har_d_ce``, ``harq_ce``, ``st_har_ce``) are skipped.

Row filter: the origins are the same set as the BasicTCN runs, i.e. minute row >= 1949 (the 5-day lookback) and a
finite ``base_vol``. That only drops warm-up rows at the very start of the data.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the repo root (data and runs/ sit here, git-ignored)
sys.path.insert(0, ROOT)

from ivol.features.calendar_flags import CAL_COLS, calendar_flags  # noqa: E402
from ivol.features.earnings_flags import E_COLS, earnings_flags    # noqa: E402
from ivol.features.har_features import add_gap_slopes, build_origin_frame  # noqa: E402
from ivol.features.target import ALL_H, is_zero_rv                              # noqa: E402
from ivol.features.volume_lags import V_COLS, add_volume                        # noqa: E402
from ivol.models.har import SPECS, coef_names, cutoff_for, equations, fit_predict_fold, needs, specs_for  # noqa: E402
from ivol.splits.folds import make_folds                            # noqa: E402

HELDOUT9 = ["QQQ", "IWM", "DIA", "XLF", "XLE", "XLK", "XLV", "SMH", "XLU"]
ETFS = set(HELDOUT9) | {"SPY", "EFA", "GLD", "HYG", "TLT", "VIXY", "XLB", "XLC", "XLI", "XLP", "XLRE", "XLY"}
L_MAX = 1950                      # longest lookback in the BasicTCN runs; keeps the same origin set


def ticker_lists(data_dir, eval_only=()):
    """``eval_only``: stocks that are scored but never fit on (e.g. the fresh-ticker test set); they join the eval list."""
    avail = sorted(os.path.basename(p)[:-8] for p in glob.glob(os.path.join(data_dir, "*.parquet")))
    assert avail, f"no parquet files in {data_dir}"
    missing = set(eval_only) - set(avail)
    assert not missing, f"--eval-only tickers not in {data_dir}: {sorted(missing)}"
    stocks = [t for t in avail if t not in ETFS and t not in eval_only]
    eval_etfs = [t for t in avail if (t in ETFS and t != "SPY") or t in eval_only]
    return stocks, eval_etfs


def load_features(data_dir, out_dir, end_date="2026-10-30", h=30, drop_zero_rv=False, eval_only=()):
    stocks, eval_etfs = ticker_lists(data_dir, eval_only)
    F = build_origin_frame(data_dir, stocks + eval_etfs, end_date, cache_path=os.path.join(out_dir, "har_features.parquet"),
                           h=h, drop_zero_rv=drop_zero_rv)
    F = F[(F["row"] >= L_MAX - 1) & np.isfinite(F["base_vol"])].reset_index(drop=True)
    if "zero_rv" not in F:          # caches written before the column existed (zero-RV targets were kept then)
        F["zero_rv"] = is_zero_rv(F["y"]).astype(np.int8)
    return F, stocks, eval_etfs


def trading_days(data_dir, end_date):
    """Every trading day up to ``end_date``, from SPY's minute file (as in the notebooks' TRADING_DAYS)."""
    ts = pd.read_parquet(os.path.join(data_dir, "SPY.parquet"), columns=["timestamp"])["timestamp"]
    d = ts.dt.tz_localize(None).dt.normalize().unique()
    return d[d <= pd.Timestamp(end_date)]


def add_flags(F, data_dir, end_date, h, earnings_path):
    """Join the calendar flags, and the earnings flags when ``earnings_path`` exists. Returns whether it did."""
    td = trading_days(data_dir, end_date)
    F[CAL_COLS] = calendar_flags(F["date"].to_numpy(), F["bucket"].to_numpy(), td, h).to_numpy()
    if not (earnings_path and os.path.exists(earnings_path)):
        return False
    events = pd.read_parquet(earnings_path)
    F[E_COLS] = earnings_flags(F["ticker"].to_numpy(), F["date"].to_numpy(), F["bucket"].to_numpy(), td, events, h).to_numpy()
    return True


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.path.join(ROOT, "processed", "processed_5y"))
    ap.add_argument("--out", default=None, help="default: runs/confirmatory/har_h<horizon>")
    ap.add_argument("--horizon", type=int, default=30, choices=ALL_H)
    ap.add_argument("--keep-zero-rv", action="store_true", help="keep zero-RV targets as log(1e-8) (old behavior)")
    ap.add_argument("--models", nargs="+", default=list(SPECS))
    ap.add_argument("--end-date", default="2026-10-30")
    ap.add_argument("--eval-only", default=None, help="CSV with a 'ticker' column: scored, never fit on (fresh-ticker set)")
    ap.add_argument("--earnings", default=os.path.join(ROOT, "external_data", "earnings_edgar.parquet"))
    a = ap.parse_args(argv)
    h, drop = a.horizon, not a.keep_zero_rv
    out = a.out or os.path.join(ROOT, "runs", "confirmatory", f"har_h{h}")
    os.makedirs(out, exist_ok=True)

    eval_only = tuple(pd.read_csv(a.eval_only)["ticker"]) if a.eval_only else ()
    F, stocks, eval_etfs = load_features(a.data, out, a.end_date, h=h, drop_zero_rv=drop, eval_only=eval_only)
    folds = make_folds(F["date"].unique(), a.end_date)
    print(f"h={h}: {len(stocks)} stocks, {len(eval_etfs)} eval-only ETFs, {len(F):,} origins, folds {list(folds)}")
    is_stock = F["ticker"].isin(stocks)
    zero = {"stocks": int(F.loc[is_stock, "zero_rv"].sum()), "etfs": int(F.loc[~is_stock, "zero_rv"].sum()),
            "share_stocks": float(F.loc[is_stock, "zero_rv"].mean()), "share_etfs": float(F.loc[~is_stock, "zero_rv"].mean()),
            "by_ticker": {t: int(n) for t, n in F.groupby("ticker")["zero_rv"].sum().items() if n}}
    print(f"zero-RV targets ({'dropped' if drop else 'kept as log(1e-8)'}): {zero['stocks']:,} stock origins "
          f"({zero['share_stocks']:.3%}), {zero['etfs']:,} ETF origins ({zero['share_etfs']:.3%})")

    specs = specs_for(h)
    have_e = add_flags(F, a.data, a.end_date, h, a.earnings)
    models = list(a.models)
    if not have_e:
        skip = [m for m in models if set(E_COLS) & needs(specs[m])]
        if skip:
            print(f"WARNING: no earnings file at {a.earnings}; skipping {skip}")
        models = [m for m in models if m not in skip]
    gap_models = [m for m in models if any(c.startswith(("G_", "SG_")) for c in needs(specs[m]))]
    if gap_models:
        if {"gap_z", "spy_gap_z"} <= set(F.columns):
            add_gap_slopes(F, h)
        else:
            print(f"WARNING: the minute files have no 'gap' column; skipping {gap_models}")
            models = [m for m in models if m not in gap_models]
    if any(set(V_COLS) & needs(specs[m]) for m in models):       # har_d_ce_v: volume lags from the minute files
        add_volume(F, a.data, h)
    info = {"_data": dict(horizon=h, drop_zero_rv=drop, n_origins=int(len(F)), zero_rv=zero, earnings=have_e)}
    for name in models:
        spec, t0, parts = specs[name], time.time(), []
        pred_tickers = stocks if spec.per_ticker else stocks + eval_etfs
        info[name] = {}
        for fn, fold in folds.items():
            va, p = fit_predict_fold(spec, F, fold, stocks, pred_tickers)
            va = va[np.isfinite(va["forecast"])]
            parts.append(pd.DataFrame({"model": name, "horizon": h, "seed": 0, "fold": fn, "ticker": va["ticker"].to_numpy(),
                                       "timestamp": va["ts"].to_numpy(), "forecast": va["forecast"].to_numpy()}))
            fi = dict(n_val=int(len(va)), filtered_share=float(va["filtered"].mean()),
                      cutoff=str(pd.Timestamp(cutoff_for(spec, fold)).date()))
            if p is not None:           # pooled coefficients, for interpretation
                cols = ["const"] + coef_names(spec)
                fi.update(n_train=p["n"],
                          st={eq: {k: (round(v, 6) if isinstance(v, float) else v) for k, v in d.items()}
                              for eq, d in p["st"].items()},
                          qml={eq: {k: (round(v, 8) if isinstance(v, float) else v) for k, v in d.items()}
                               for eq, d in p["qml"].items()},
                          sigma2=np.round(p["sigma2"], 5).tolist(),
                          beta={eq: dict(zip(cols + [f"bucket{b}" for b in bk[1:]], np.round(p["beta"][eq], 5).tolist()))
                                for eq, bk in equations(spec).items()})
            info[name][fn] = fi
        store = pd.concat(parts, ignore_index=True)
        store["forecast"] = store["forecast"].astype(np.float32)
        path = os.path.join(out, f"forecasts_{name}.parquet")
        store.to_parquet(path, index=False)
        print(f"  {name:12s} {len(store):>9,} forecasts -> {path} ({time.time() - t0:.0f}s)")

    # Merge into the existing file, so a run of a few --models keeps the other models' entries.
    info_path = os.path.join(out, "har_fit_info.json")
    old = {}
    if os.path.exists(info_path):
        with open(info_path) as f:
            old = json.load(f)
        if old.get("_data", {}).get("drop_zero_rv", drop) != drop:
            print("WARNING: the zero-RV rule differs from the run in this folder; replacing its fit info")
            old = {}
    old.update(info)
    with open(info_path, "w") as f:
        json.dump(old, f, indent=1)


if __name__ == "__main__":
    main()
