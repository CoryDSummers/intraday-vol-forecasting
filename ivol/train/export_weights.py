"""Package the trained weights of one pass into a zip that can be downloaded (processing.ipynb section 8).

The training worker (``ivol/train/worker.py``) already saves every run to the run folder:
    <run_dir>/models/<twin>_<fold>_s<seed>.pt   weights + everything needed to rebuild the model (``meta``)
    <run_dir>/logs/<twin>_<fold>_s<seed>.json   early-stopping history, best es QLIKE, val QLIKE per group
``build_archive`` collects the files of the chosen models and folds into one zip:
    models/...  logs/...      the files above, unchanged
    manifest.json             one entry per weight file: model, twin, fold, seed, best es QLIKE, epochs, sha256,
                              plus the code commit; and the (model, fold, seed) runs that were expected but missing
    README.txt                how to load a file

A weight file is a pickle (``torch.load(..., weights_only=False)``): load only files you made or trust.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import zipfile
from pathlib import Path

from ivol.train import worker

README = """Trained weights: intraday volatility forecasting (next-30-minute log realized volatility)

One file per (model twin, fold, seed): models/<twin>_<fold>_s<seed>.pt
  <twin> = <model> is the EMA weights (the headline forecasts); <model>_raw is the raw weights of the same run.
Each file holds {"state_dict": ..., "meta": ...}. meta has the model kind, settings (hp), lookback, context
columns and their train-fold mean / sd (ctx_mu, ctx_sd), the fold dates, the seed and the code commit (git_sha).
The forecast is log RV = the HAR-D base (har_d_ce) + the network's output, so the base is an input.

Load (from the repo root, at the commit in manifest.json):
    import torch
    from ivol.exploration.BasicMRMamba3 import mr_pipeline as mp
    model, meta = mp.load_model("models/ptcn_dense_F3_s0.pt", torch.device("cpu"))

Files are pickles (torch.load with weights_only=False): load only files from a source you trust.
manifest.json lists each file's sha256, to check a download.
"""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def collect(run_dir, models: list[str], folds: list[str], seeds: list[int], include_raw: bool = True):
    """(entries, missing): one entry per weight file found; ``missing`` lists (twin, fold, seed) with no weights."""
    entries, missing = [], []
    for model in models:
        twins = worker.twin_names(model) if include_raw else [model]
        for twin in twins:
            for fold in folds:
                for seed in seeds:
                    weights = worker.model_path(run_dir, twin, fold, seed)
                    if not weights.is_file():
                        missing.append(dict(twin=twin, fold=fold, seed=seed))
                        continue
                    log_file = worker.log_path(run_dir, twin, fold, seed)
                    log = json.loads(log_file.read_text()) if log_file.is_file() else {}
                    entries.append(dict(model=model, twin=twin, fold=fold, seed=seed,
                                        weights=f"models/{weights.name}", weights_path=weights,
                                        log=f"logs/{log_file.name}" if log_file.is_file() else None,
                                        log_path=log_file if log_file.is_file() else None,
                                        best_es=log.get("best_es"), epochs=log.get("epochs"),
                                        val_qlike=log.get("val_qlike"), bytes=weights.stat().st_size,
                                        sha256=sha256(weights)))
    return entries, missing


def build_archive(run_dir, out_zip, models: list[str], folds: list[str], seeds: list[int],
                  include_raw: bool = True, git_sha: str | None = None, pass_name: str | None = None) -> dict:
    """Write ``out_zip`` (atomically) and return the manifest. Raises if no weight file is found."""
    entries, missing = collect(run_dir, models, folds, seeds, include_raw)
    if not entries:
        raise FileNotFoundError(f"no trained weights in {Path(run_dir) / 'models'} for {models} on {folds}")
    manifest = dict(pass_=pass_name, git_sha=git_sha, created=time.strftime("%Y-%m-%d %H:%M:%S"),
                    models=models, folds=folds, seeds=seeds, include_raw=include_raw,
                    files=[{k: v for k, v in e.items() if not k.endswith("_path")} for e in entries],
                    missing=missing)
    out_zip = Path(out_zip)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_zip.with_name(out_zip.name + ".tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for e in entries:
            archive.write(e["weights_path"], e["weights"])
            if e["log_path"] is not None:
                archive.write(e["log_path"], e["log"])
        archive.writestr("manifest.json", json.dumps(manifest, indent=1, default=str))
        archive.writestr("README.txt", README)
    os.replace(tmp, out_zip)
    return manifest
