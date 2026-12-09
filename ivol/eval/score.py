"""Unified scorer for the confirmatory rig (TBR-25). Added Nov 24, 2026.

One command scores every model in the forecast store against the same targets, so the locked test has no
decisions left in it. The comparisons, groups and test settings come from a JSON config (the pre-registered
one is ``configs/prereg.json``), not from CLI options.

Inputs
- ``--targets``: parquet with columns ``ticker, ts, date, bucket, group, fold, y``. ``ts`` is tz-aware.
- ``--store``: one or more directories (or quoted glob patterns) of parquet files, any number per model, with the
  forecast-store columns ``model, seed, fold, ticker, timestamp, forecast`` (CLAUDE.md §9). ``forecast`` is the
  log-RV forecast.

What it computes
- Each model's forecast = the **mean of its seeds in log space** (the project's ensemble convention). HAR models
  have one "seed".
- QLIKE ``exp(e) - e - 1`` with e = y - f (the training loss) and MSE ``e**2``, per group and per origin bucket.
- For each comparison (a, b): the mean loss difference a - b with a day-block bootstrap CI (``eval/bootstrap.py``)
  and a Diebold–Mariano test on the **daily** mean difference with a Newey–West (Bartlett) long-run variance.
  Rows on the same day share market shocks, so the day is the unit of the test, as in the bootstrap.
- Holm correction across the ``primary`` comparisons only.
- Model Confidence Set (Hansen, Lunde & Nason 2011), T_max statistic, moving-block bootstrap over days.

Usage (from the project root)
    venv/bin/python ivol/eval/score.py --config configs/prereg.json --targets <targets.parquet> --store <dir> [<dir> ...] \
        --out runs/score_<name>
Writes ``summary.json`` and ``tables/*.csv`` under ``--out``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]      # the repo root
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
from ivol.eval.bootstrap import day_block_ci  # noqa: E402

STORE_COLS = ["model", "seed", "fold", "ticker", "timestamp", "forecast"]
TARGET_COLS = ["ticker", "ts", "date", "bucket", "group", "fold", "y"]


# ----------------------------------------------------------------------------- losses
def qlike(y, f) -> np.ndarray:
    e = np.asarray(y, np.float64) - np.asarray(f, np.float64)
    return np.exp(e) - e - 1


def mse(y, f) -> np.ndarray:
    return (np.asarray(y, np.float64) - np.asarray(f, np.float64)) ** 2


LOSSES = {"qlike": qlike, "mse": mse}


# ----------------------------------------------------------------------------- tests
def nw_lags(T: int) -> int:
    """Newey–West rule-of-thumb bandwidth floor(4 (T/100)^(2/9)); at least 1."""
    return max(1, int(np.floor(4 * (T / 100) ** (2 / 9))))


def long_run_var(x: np.ndarray, lags: int) -> float:
    """Bartlett-kernel long-run variance of a series (demeaned inside)."""
    x = np.asarray(x, np.float64) - np.mean(x)
    T = len(x)
    v = x @ x / T
    for k in range(1, min(lags, T - 1) + 1):
        v += 2 * (1 - k / (lags + 1)) * (x[k:] @ x[:-k]) / T
    return float(v)


def dm_test(daily_diff, lags: int | None = None) -> dict:
    """Diebold–Mariano on a daily loss-difference series. Two-sided normal p-value.

    A negative ``stat`` means the first model has the lower loss.
    """
    from scipy.stats import norm

    d = np.asarray(daily_diff, np.float64)
    d = d[np.isfinite(d)]
    T = len(d)
    L = nw_lags(T) if lags is None else lags
    v = long_run_var(d, L)
    if T < 2 or v <= 0:
        return dict(stat=float("nan"), p=float("nan"), T=T, lags=L)
    stat = d.mean() / np.sqrt(v / T)
    return dict(stat=float(stat), p=float(2 * norm.sf(abs(stat))), T=T, lags=L)


def holm(pvals: dict[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p-values (monotone, capped at 1)."""
    names = sorted(pvals, key=lambda k: pvals[k])
    m, out, run = len(names), {}, 0.0
    for i, k in enumerate(names):
        run = max(run, min(1.0, (m - i) * pvals[k]))
        out[k] = run
    return out


def block_indices(T: int, block: int, n_boot: int, rng) -> np.ndarray:
    """Moving-block bootstrap index matrix (n_boot, T) over T days, circular wrap."""
    nb = int(np.ceil(T / block))
    starts = rng.integers(0, T, (n_boot, nb))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % T
    return idx.reshape(n_boot, -1)[:, :T]


def mcs(daily_loss: pd.DataFrame, alpha: float = 0.10, block: int = 5, n_boot: int = 2000, seed: int = 0) -> dict:
    """Model Confidence Set with the T_max statistic (Hansen, Lunde & Nason 2011, §3.1.2).

    ``daily_loss``: rows = days, columns = models (daily mean loss). Returns the models in the set and each model's
    MCS p-value (the running max of the elimination p-values).
    """
    L = daily_loss.dropna().to_numpy(np.float64)
    names = list(daily_loss.columns)
    T = L.shape[0]
    idx = block_indices(T, block, n_boot, np.random.default_rng(seed))
    alive = list(range(len(names)))
    pval, run = {}, 0.0
    while len(alive) > 1:
        X = L[:, alive]
        d = X - X.mean(1, keepdims=True)                  # d_i. = loss_i - mean over alive models
        dbar = d.mean(0)
        boot = d[idx].mean(1)                             # (n_boot, k)
        se = np.sqrt(((boot - dbar) ** 2).mean(0))
        t = dbar / se
        tb = ((boot - dbar) / se).max(1)                  # T_max under the null (recentred)
        p = float((tb >= t.max()).mean())
        run = max(run, p)
        worst = alive[int(np.argmax(t))]
        if p >= alpha:
            break
        pval[names[worst]] = run
        alive.remove(worst)
    for i in alive:
        pval[names[i]] = 1.0 if len(alive) == 1 else max(run, pval.get(names[i], 0.0))
    return dict(set=[names[i] for i in alive], pvalues=pval, alpha=alpha, block=block, n_boot=n_boot)


# ----------------------------------------------------------------------------- data
def utc_ns(ts) -> np.ndarray:
    idx = pd.DatetimeIndex(ts)
    if idx.tz is None:
        raise ValueError("naive timestamps: targets and forecasts must be time-zone aware")
    return idx.tz_convert("UTC").as_unit("ns").asi8


def store_files(store) -> list[Path]:
    """Parquet files of the store. ``store``: a directory (all its ``*.parquet``), a glob pattern such as
    ``runs/confirmatory/har_h30/forecasts_*.parquet``, or a list of either (e.g. the HAR store plus the networks' store)."""
    entries = store if isinstance(store, (list, tuple)) else [store]
    files = []
    for e in map(Path, entries):
        found = sorted(e.glob("*.parquet")) if e.is_dir() else sorted(e.parent.glob(e.name))
        if not found:
            raise FileNotFoundError(f"no parquet files in {e}")
        files += found
    return sorted(set(files))


def load_store(store, models: list[str]) -> dict[str, pd.DataFrame]:
    """Seed-mean forecast per (ticker, timestamp) for each requested model. Fails loudly on anything missing."""
    files = store_files(store)
    df = pd.concat([pd.read_parquet(f, columns=STORE_COLS) for f in files], ignore_index=True)
    missing = sorted(set(models) - set(df["model"]))
    if missing:
        raise KeyError(f"models missing from the store: {missing}")
    df = df[df["model"].isin(models)]
    df["key_ts"] = utc_ns(df["timestamp"])
    out = {}
    for m, g in df.groupby("model"):
        dup = g.duplicated(["seed", "ticker", "key_ts"])
        if dup.any():
            raise ValueError(f"{m}: {int(dup.sum())} duplicate (seed, ticker, timestamp) rows")
        out[m] = g.groupby(["ticker", "key_ts"], as_index=False).agg(forecast=("forecast", "mean"),
                                                                     n_seeds=("seed", "nunique"))
    return out


def align(targets: pd.DataFrame, fc: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Targets plus one forecast column per model, on rows every model covers (same rows for all)."""
    t = targets.copy()
    t["key_ts"] = utc_ns(t["ts"])
    t["date"] = pd.to_datetime(t["date"]).dt.normalize()
    for m, g in fc.items():
        t = t.merge(g[["ticker", "key_ts", "forecast"]].rename(columns={"forecast": m}), on=["ticker", "key_ts"],
                    how="left")
    return t


# ----------------------------------------------------------------------------- scoring
def score(cfg: dict, targets: pd.DataFrame, fc: dict[str, pd.DataFrame]) -> dict:
    models, groups = cfg["models"], cfg["groups"]
    loss_fn = LOSSES[cfg.get("loss", "qlike")]
    n_boot, seed = cfg.get("n_boot", 2000), cfg.get("seed", 0)
    t = align(targets, fc)
    covered = t[models].notna().all(axis=1)
    t_all = t
    t = t[covered].copy()
    for m in models:
        t[f"L_{m}"] = loss_fn(t["y"], t[m])
        t[f"S_{m}"] = mse(t["y"], t[m])

    level = []
    for g in groups:
        tg = t[t["group"] == g]
        for m in models:
            level.append(dict(group=g, model=m, n=len(tg), loss=float(tg[f"L_{m}"].mean()),
                              mse=float(tg[f"S_{m}"].mean())))
    by_bucket = (t.melt(id_vars=["group", "bucket"], value_vars=[f"L_{m}" for m in models], var_name="model",
                        value_name="loss")
                 .assign(model=lambda d: d["model"].str[2:])
                 .groupby(["group", "bucket", "model"], as_index=False)["loss"].mean())

    def compare(kind: str, a: str, b: str, g: str) -> dict:
        tg = t[t["group"] == g]
        diff = tg[f"L_{a}"] - tg[f"L_{b}"]
        mean, lo, hi = day_block_ci(diff, tg["date"], n_boot=n_boot, seed=seed)
        daily = diff.groupby(tg["date"].to_numpy()).mean()
        return dict(kind=kind, a=a, b=b, group=g, n=len(tg), days=int(daily.size), diff=mean, lo=lo, hi=hi,
                    **{f"dm_{k}": v for k, v in dm_test(daily.to_numpy()).items()})

    rows = []
    for kind in ("primary", "secondary"):
        for c in cfg.get(kind, []):
            rows.append(compare(kind, c["a"], c["b"], c.get("group", "stock")))
    prim = {f"{r['a']} - {r['b']} [{r['group']}]": r["dm_p"] for r in rows if r["kind"] == "primary"}
    adj = holm(prim) if prim else {}
    for r in rows:
        key = f"{r['a']} - {r['b']} [{r['group']}]"
        r["p_holm"] = adj.get(key, float("nan"))
        r["pass"] = bool(r["kind"] == "primary" and r["p_holm"] < cfg.get("alpha", 0.05) and r["diff"] < 0)

    mcs_out = {}
    for g in cfg.get("mcs_groups", ["stock"]):
        tg = t[t["group"] == g]
        daily = tg.groupby("date")[[f"L_{m}" for m in models]].mean()
        daily.columns = models
        mcs_out[g] = mcs(daily, alpha=cfg.get("mcs_alpha", 0.10), block=cfg.get("mcs_block", 5),
                         n_boot=n_boot, seed=seed)

    return dict(
        rows_total=int(len(t_all)), rows_scored=int(len(t)),
        rows_dropped_uncovered=int((~covered).sum()),
        seeds={m: int(fc[m]["n_seeds"].max()) for m in models},
        level=level, comparisons=rows, mcs=mcs_out, by_bucket=by_bucket,
    )


def run(cfg: dict, targets: pd.DataFrame, store, out: Path | None = None, verbose: bool = True) -> dict:
    """Score one config: the same steps as the command line, callable from the notebook.

    ``targets``: the ``TARGET_COLS`` frame (filtered to ``cfg["folds"]`` here); ``store``: as in ``load_store``.
    With ``out``, writes ``tables/{level,comparisons,by_bucket}.csv`` and ``summary.json`` there.
    """
    if "folds" in cfg:
        targets = targets[targets["fold"].isin(cfg["folds"])]
    res = score(cfg, targets[TARGET_COLS], load_store(store, cfg["models"]))
    by_bucket = res.pop("by_bucket")
    res["config"] = cfg
    if out is not None:
        out = Path(out)
        (out / "tables").mkdir(parents=True, exist_ok=True)
        pd.DataFrame(res["level"]).to_csv(out / "tables" / "level.csv", index=False)
        pd.DataFrame(res["comparisons"]).to_csv(out / "tables" / "comparisons.csv", index=False)
        by_bucket.to_csv(out / "tables" / "by_bucket.csv", index=False)
        (out / "summary.json").write_text(json.dumps(res, indent=2, default=float))
    if verbose:
        for r in res["comparisons"]:
            flag = " PASS" if r["pass"] else ""
            print(f"{r['kind']:9s} {r['a']} - {r['b']} [{r['group']}]: {r['diff']:+.5f} "
                  f"({r['lo']:+.5f}, {r['hi']:+.5f})  DM p={r['dm_p']:.4f}  Holm={r['p_holm']:.4f}{flag}")
        for g, m in res["mcs"].items():
            print(f"MCS {g} (alpha {m['alpha']}): {m['set']}")
    res["by_bucket"] = by_bucket
    return res


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--targets", type=Path, required=True)
    ap.add_argument("--store", nargs="+", required=True,
                    help="forecast-store directories or glob patterns (quote the pattern)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    cfg = json.loads(a.config.read_text())
    targets = pd.read_parquet(a.targets, columns=TARGET_COLS)
    return run(cfg, targets, a.store, a.out)


if __name__ == "__main__":
    main()
