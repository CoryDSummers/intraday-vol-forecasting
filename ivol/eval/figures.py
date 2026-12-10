"""Report figures from the scorer's output files and the forecast store (processing.ipynb section 7).

Every figure reads files the notebook has already written; nothing is re-fit or re-scored here.
- From a score folder (``ivol/eval/score.py`` ``run(..., out=...)``):
    ``tables/level.csv``        -> ``level``:        QLIKE per model, one panel per group
    ``tables/by_bucket.csv``    -> ``by_bucket``:    QLIKE by forecast origin (time of day), one panel per group
    ``tables/comparisons.csv``  -> ``comparisons``:  forest plot of each comparison's difference and 95% day-block CI
- From the forecast store + targets (row level, through ``score.load_store`` / ``score.align``):
    ``cumulative``:   cumulative daily QLIKE difference of each model vs. a reference (where the gains come from)
    ``regime``:       QLIKE on low / mid / high volatility days
    ``seeds``:        each network's per-seed QLIKE next to its seed-mean ensemble (the number the scorer reports)

Grayscale rule (course requirement): models differ by line style, marker and shade of gray, never by colour alone.
Each figure is saved as PNG (for the notebook) and PDF (for the report).

The regime split is descriptive: a day's regime is the tercile of that day's mean realized log RV over the
group's rows, which is known only after the fact. It sorts days for the error analysis; no model sees it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from ivol.eval import score as scorer

ORIGIN_LABELS = ["09:59", "10:29", "10:59", "11:29", "11:59", "12:29", "12:59",
                 "13:29", "13:59", "14:29", "14:59", "15:29", "15:59"]          # bucket 0 .. 12 (ivol/features/target.py)
GROUP_TITLES = {"stock": "Stocks (trained on)", "heldout9": "Held-out ETFs", "etf_other": "Other ETFs (scored only)"}
GRAYS = ["0.0", "0.5", "0.7", "0.3"]               # with 4 line styles: the first 4 models differ in shade and style
LINESTYLES = ["-", "--", ":", "-."]
MARKERS = ["o", "s", "^", "D", "v", "X", "P", "*"]
DPI = 200


# --------------------------------------------------------------------------------------------- styling
def model_styles(models: list[str]) -> dict[str, dict]:
    """A fixed shade/line style/marker per model, by its position in ``models``, so a model looks the same in every figure."""
    return {m: dict(color=GRAYS[i % len(GRAYS)], linestyle=LINESTYLES[i % len(LINESTYLES)],
                    marker=MARKERS[i % len(MARKERS)])
            for i, m in enumerate(models)}


def save(fig: Figure, out_dir: Path, name: str) -> list[Path]:
    """Write ``<name>.png`` and ``<name>.pdf`` to ``out_dir``. Returns the two paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / f"{name}.png", out_dir / f"{name}.pdf"]
    for path in paths:
        fig.savefig(path, dpi=DPI, bbox_inches="tight")
    return paths


def _panels(n: int, width: float = 4.2, height: float = 3.4, sharey: bool = False):
    fig = Figure(figsize=(width * n, height), layout="constrained")
    axes = fig.subplots(1, n, sharey=sharey, squeeze=False)[0]
    return fig, axes


# ------------------------------------------------------------------------------------- score-table figures
def plot_level(level: pd.DataFrame, models: list[str] | None = None, groups: list[str] | None = None) -> Figure:
    """Dot chart: QLIKE of every model, one panel per group. Each panel has its own x scale (the groups differ)."""
    models = models or list(dict.fromkeys(level["model"]))
    groups = groups or list(dict.fromkeys(level["group"]))
    fig, axes = _panels(len(groups), width=3.6, height=0.32 * len(models) + 1.2, sharey=True)
    positions = np.arange(len(models))[::-1]                     # first model at the top
    for ax, group in zip(axes, groups):
        values = level[level["group"] == group].set_index("model")["loss"].reindex(models)
        ax.hlines(positions, values.min(), values, color="0.8", linewidth=1)
        ax.plot(values.to_numpy(), positions, "o", color="0.0")
        ax.set_title(GROUP_TITLES.get(group, group), fontsize=10)
        ax.set_xlabel("QLIKE (lower is better)")
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.grid(axis="x", color="0.9")
    axes[0].set_yticks(positions, models)
    return fig


def plot_by_bucket(by_bucket: pd.DataFrame, models: list[str], groups: list[str] | None = None) -> Figure:
    """QLIKE at each forecast origin (time of day), one line per model, one panel per group."""
    groups = groups or list(dict.fromkeys(by_bucket["group"]))
    styles = model_styles(models)
    fig, axes = _panels(len(groups))
    for ax, group in zip(axes, groups):
        part = by_bucket[by_bucket["group"] == group]
        for m in models:
            series = part[part["model"] == m].sort_values("bucket")
            if series.empty:
                continue
            s = styles[m]
            ax.plot(series["bucket"], series["loss"], color=s["color"], linestyle=s["linestyle"], marker=s["marker"],
                    markersize=4, linewidth=1.3, label=m)
        ax.set_title(GROUP_TITLES.get(group, group), fontsize=10)
        ax.set_xticks(range(0, 13, 2), ORIGIN_LABELS[::2], rotation=45)
        ax.set_xlabel("forecast origin (ET)")
        ax.grid(color="0.9")
    axes[0].set_ylabel("QLIKE")
    axes[-1].legend(fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    return fig


def plot_comparisons(comparisons: pd.DataFrame) -> Figure:
    """Forest plot: mean loss difference a - b with its 95% day-block CI. Filled = the CI excludes 0."""
    rows = comparisons.reset_index(drop=True)
    labels = [f"{r.a} − {r.b}  [{r.group}]" for r in rows.itertuples()]
    positions = np.arange(len(rows))[::-1]
    fig = Figure(figsize=(6.4, 0.3 * len(rows) + 1.2), layout="constrained")
    ax = fig.subplots()
    ax.axvline(0, color="0.5", linewidth=1)
    for pos, r in zip(positions, rows.itertuples()):
        excludes_zero = (r.hi < 0) or (r.lo > 0)
        ax.hlines(pos, r.lo, r.hi, color="0.0", linewidth=1.2)
        ax.plot(r.diff, pos, "o", color="0.0", markerfacecolor="0.0" if excludes_zero else "white", markersize=5)
    ax.set_yticks(positions, labels, fontsize=8)
    ax.set_xlabel("QLIKE difference a − b (negative: a is better); 95% day-block CI")
    ax.grid(axis="x", color="0.9")
    return fig


# ----------------------------------------------------------------------------------- row-level figures
def aligned_rows(targets: pd.DataFrame, stores, models: list[str]) -> pd.DataFrame:
    """Targets + each model's seed-mean forecast, on the rows every model covers (the scorer's rule)."""
    t = scorer.align(targets[scorer.TARGET_COLS], scorer.load_store(stores, models))
    t = t[t[models].notna().all(axis=1)].copy()
    for m in models:
        t[f"L_{m}"] = scorer.qlike(t["y"], t[m])
    return t


def plot_cumulative(rows: pd.DataFrame, models: list[str], reference: str, group: str = "stock") -> Figure:
    """Cumulative sum over days of the daily mean QLIKE difference (model - reference). A falling line is a model
    gaining on the reference; a step shows a single day that moved the total."""
    part = rows[rows["group"] == group]
    daily = part.groupby("date")[[f"L_{m}" for m in dict.fromkeys(models + [reference])]].mean()
    styles = model_styles(models)
    fig = Figure(figsize=(7.2, 3.6), layout="constrained")
    ax = fig.subplots()
    ax.axhline(0, color="0.5", linewidth=1)
    for m in models:
        if m == reference:
            continue
        s = styles[m]
        ax.plot(daily.index, (daily[f"L_{m}"] - daily[f"L_{reference}"]).cumsum(), color=s["color"],
                linestyle=s["linestyle"], linewidth=1.3, label=m)
    ax.set_ylabel(f"cumulative daily QLIKE − {reference}")
    ax.set_title(GROUP_TITLES.get(group, group), fontsize=10)
    ax.grid(color="0.9")
    ax.legend(fontsize=8, frameon=False)
    fig.autofmt_xdate()
    return fig


def regime_table(rows: pd.DataFrame, models: list[str], group: str = "stock", n_bins: int = 3) -> pd.DataFrame:
    """Mean QLIKE per model on days split into ``n_bins`` quantiles of the day's mean realized log RV (descriptive)."""
    part = rows[rows["group"] == group]
    day_level = part.groupby("date")["y"].mean()
    names = ["low", "mid", "high"] if n_bins == 3 else [f"q{i + 1}" for i in range(n_bins)]
    regime = pd.qcut(day_level, n_bins, labels=names)
    part = part.assign(regime=part["date"].map(regime))
    table = part.groupby("regime", observed=True)[[f"L_{m}" for m in models]].mean()
    table.columns = models
    table["days"] = regime.value_counts().reindex(table.index)
    return table


def plot_regime(rows: pd.DataFrame, models: list[str], group: str = "stock") -> Figure:
    """QLIKE on low / mid / high volatility days, one line per model (same styles as the time-of-day figure)."""
    table = regime_table(rows, models, group)
    styles = model_styles(models)
    x = np.arange(len(table))
    fig = Figure(figsize=(6.0, 3.6), layout="constrained")
    ax = fig.subplots()
    for m in models:
        s = styles[m]
        ax.plot(x, table[m], color=s["color"], linestyle=s["linestyle"], marker=s["marker"], markersize=5,
                linewidth=1.3, label=m)
    ax.set_xticks(x, [f"{name} vol\n({int(n)} days)" for name, n in zip(table.index, table["days"])])
    ax.set_xlim(-0.3, len(table) - 0.7)
    ax.set_ylabel("QLIKE")
    ax.set_title(f"{GROUP_TITLES.get(group, group)}: days split by realized volatility (terciles)", fontsize=10)
    ax.grid(color="0.9")
    ax.legend(fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    return fig


def seed_scores(targets: pd.DataFrame, stores, models: list[str], group: str = "stock") -> pd.DataFrame:
    """QLIKE of each seed of each model on ``group``, and of the seed-mean ensemble, on the rows every model and
    seed covers. Columns: model, seed, loss (seed = -1 marks the ensemble)."""
    files = scorer.store_files(stores)
    df = pd.concat([pd.read_parquet(f, columns=scorer.STORE_COLS) for f in files], ignore_index=True)
    df = df[df["model"].isin(models)].assign(key_ts=lambda d: scorer.utc_ns(d["timestamp"]))
    t = targets[targets["group"] == group][scorer.TARGET_COLS].assign(key_ts=lambda d: scorer.utc_ns(d["ts"]))
    wide = df.pivot_table(index=["ticker", "key_ts"], columns=["model", "seed"], values="forecast")
    runs = list(wide.columns)                                    # (model, seed) pairs
    wide.columns = [f"{m}|{s}" for m, s in runs]
    merged = t.merge(wide.reset_index(), on=["ticker", "key_ts"], how="inner").dropna(subset=list(wide.columns))
    out = []
    for m in models:
        cols = [f"{model}|{s}" for model, s in runs if model == m]
        for col in cols:
            out.append(dict(model=m, seed=int(col.split("|")[1]),
                            loss=float(scorer.qlike(merged["y"], merged[col]).mean())))
        if cols:
            ensemble = merged[cols].mean(axis=1)
            out.append(dict(model=m, seed=-1, loss=float(scorer.qlike(merged["y"], ensemble).mean())))
    return pd.DataFrame(out, columns=["model", "seed", "loss"])


def plot_seeds(scores: pd.DataFrame, group: str = "stock") -> Figure:
    """Each seed's QLIKE (open circles) and the seed-mean ensemble (black X), one row per model."""
    models = list(dict.fromkeys(scores["model"]))
    positions = np.arange(len(models))[::-1]
    fig = Figure(figsize=(6.0, 0.5 * len(models) + 1.3), layout="constrained")
    ax = fig.subplots()
    for pos, m in zip(positions, models):
        part = scores[scores["model"] == m]
        seeds = part[part["seed"] >= 0]["loss"]
        ax.plot(seeds, np.full(len(seeds), pos), "o", color="0.0", markerfacecolor="white", markersize=6,
                label="one seed" if pos == positions[0] else None)
        ensemble = part[part["seed"] < 0]["loss"]
        ax.plot(ensemble, np.full(len(ensemble), pos), "X", color="0.0", markersize=8,
                label="seed-mean ensemble" if pos == positions[0] else None)
    ax.set_yticks(positions, models)
    ax.set_ylim(positions.min() - 0.7, positions.max() + 0.7)
    ax.set_xlabel("QLIKE (lower is better)")
    ax.set_title(f"{GROUP_TITLES.get(group, group)}: spread across seeds", fontsize=10)
    ax.grid(axis="x", color="0.9")
    ax.legend(fontsize=8, frameon=False)
    return fig


# ------------------------------------------------------------------------------------------------ all
def make_all(score_dir: Path, targets: pd.DataFrame, stores, models: list[str], reference: str, out_dir: Path,
             seed_models: list[str] | None = None) -> dict[str, list[Path]]:
    """Every figure for one scored config. ``models``: the few models drawn as lines (keep it to ~6 so the
    grayscale styles stay distinct); the level and forest plots show every model the config scored.
    ``seed_models``: models with several seeds (the networks); the seed figure is skipped when there are none."""
    score_dir = Path(score_dir)
    level = pd.read_csv(score_dir / "tables" / "level.csv")
    by_bucket = pd.read_csv(score_dir / "tables" / "by_bucket.csv")
    comparisons = pd.read_csv(score_dir / "tables" / "comparisons.csv")
    groups = list(dict.fromkeys(level["group"]))
    if reference not in models:
        raise ValueError(f"the reference {reference!r} must be one of the figure models {models}")

    written = {}
    written["level"] = save(plot_level(level, groups=groups), out_dir, "level")
    written["by_bucket"] = save(plot_by_bucket(by_bucket, models, groups), out_dir, "by_bucket")
    if not comparisons.empty:
        written["comparisons"] = save(plot_comparisons(comparisons), out_dir, "comparisons")

    rows = aligned_rows(targets, stores, models)
    written["cumulative"] = save(plot_cumulative(rows, models, reference), out_dir, "cumulative")
    regime_table(rows, models).to_csv(Path(out_dir) / "regime.csv")
    written["regime"] = save(plot_regime(rows, models), out_dir, "regime")

    if seed_models:
        scores = seed_scores(targets, stores, seed_models)
        scores.to_csv(Path(out_dir) / "seeds.csv", index=False)
        written["seeds"] = save(plot_seeds(scores), out_dir, "seeds")
    return written
