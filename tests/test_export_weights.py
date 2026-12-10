"""Tests for ivol/train/export_weights.py: the downloadable zip of a pass's trained weights.

Run from the repo root:   ../venv/bin/python -m pytest tests/test_export_weights.py

The run folder is faked with small files at the paths the training worker writes (worker.model_path / log_path).
Checked: the zip holds exactly the chosen models' weights and logs; the manifest's sha256 matches the bytes in the
zip; missing seeds are listed, not hidden; raw twins can be left out; an empty run folder is an error.
"""

from __future__ import annotations

import hashlib
import json
import zipfile

import pytest

from ivol.train import export_weights, worker

FOLDS, SEEDS = ["F3", "F4"], [0, 1]


def _fake_run(run_dir, models, skip=()):
    for model in models:
        for twin in worker.twin_names(model):
            for fold in FOLDS:
                for seed in SEEDS:
                    if (twin, fold, seed) in skip:
                        continue
                    weights = worker.model_path(run_dir, twin, fold, seed)
                    weights.parent.mkdir(parents=True, exist_ok=True)
                    weights.write_bytes(f"weights {twin} {fold} {seed}".encode() * 50)
                    log = worker.log_path(run_dir, twin, fold, seed)
                    log.parent.mkdir(parents=True, exist_ok=True)
                    log.write_text(json.dumps(dict(best_es=0.13 + seed / 1000, epochs=7, val_qlike={})))


def test_archive_contents_and_manifest(tmp_path):
    _fake_run(tmp_path, ["ptcn", "ptcn_dense"], skip={("ptcn_dense", "F4", 1)})
    out = tmp_path / "weights_dev.zip"
    manifest = export_weights.build_archive(tmp_path, out, ["ptcn_dense"], FOLDS, SEEDS, git_sha="abc", pass_name="dev")

    with zipfile.ZipFile(out) as archive:
        names = set(archive.namelist())
        assert {"manifest.json", "README.txt"} <= names
        assert not any(name.startswith("models/ptcn_F") for name in names)        # only the chosen model
        assert len([n for n in names if n.startswith("models/")]) == 2 * 2 * 2 - 1  # 2 twins x 2 folds x 2 seeds - 1
        stored = json.loads(archive.read("manifest.json"))
        for entry in stored["files"]:
            assert hashlib.sha256(archive.read(entry["weights"])).hexdigest() == entry["sha256"]
            assert entry["log"] in names and entry["epochs"] == 7
    assert stored["git_sha"] == "abc" and stored["pass_"] == "dev"
    assert manifest["missing"] == [dict(twin="ptcn_dense", fold="F4", seed=1)]


def test_raw_twins_can_be_left_out(tmp_path):
    _fake_run(tmp_path, ["ptcn"])
    manifest = export_weights.build_archive(tmp_path, tmp_path / "w.zip", ["ptcn"], FOLDS, SEEDS, include_raw=False)
    assert {entry["twin"] for entry in manifest["files"]} == {"ptcn"}
    assert len(manifest["files"]) == len(FOLDS) * len(SEEDS)


def test_no_weights_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        export_weights.build_archive(tmp_path, tmp_path / "w.zip", ["ptcn"], FOLDS, SEEDS)
    assert not (tmp_path / "w.zip").exists()
