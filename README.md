# intraday-vol-forecasting

Forecasting next-30-minute realized volatility from 1-minute bars: deep models vs. HAR-D.
CS 4715 Deep Learning capstone (University of Idaho).

- **Target:** log realized variance of the next 30 one-minute returns, forecast at the 13 half-hour boundaries of
  each session (09:30–16:00 ET).
- **Data:** Massive 1-minute bars, Dec 2021 – Oct 2026, 150 tickers. The networks train on
  129 large-cap stocks; 20 ETFs are scored only; SPY is the market input.
- **Models:** `ptcn_dense` (primary network: causal TCN with dense supervision, a residual over HAR-D), `ptcn`
  (control, same settings without dense supervision) and the HAR-D family of OLS baselines.
- **Evaluation:** purged walk-forward folds. Dev pass on F3–F5; locked test on F6 (Nov 2–25, 2026), scored once
  after the freeze commit.

## Quick start (Google Colab)

Everything runs from one notebook, `processing.ipynb`: data download → processing → HAR baselines → smoke test →
training → scoring → figures → weights.

1. **Open the notebook in Colab:**
   [processing.ipynb](https://colab.research.google.com/github/CoryDSummers/intraday-vol-forecasting/blob/main/processing.ipynb)
   (or File → Open notebook → GitHub, and paste this repo's URL).
2. **Pick a GPU runtime:** Runtime → Change runtime type → L4 (an A100 also works; a T4 is much slower).
3. **Set the parameters** (section 1, first form):

   | Parameter | Value | Why |
   |---|---|---|
   | `USE_DRIVE` | ✔ | Trained models and forecasts are saved to `MyDrive/DeepLearning/`. Section 5 refuses to train on Colab without it, because `/content` is wiped when the runtime ends. |
   | `PULL_GITHUB` | ✔ | Clones this repo into `/content/project`. `GITHUB_URL` already points here. |
   | `FROZEN` | ☐ for the dev pass, ✔ for the test pass | See [The two passes](#the-two-passes). |

   Leave everything else at its default: these are the settings the paper's results used.
4. **Runtime → Run all.** Drive asks for permission once. Each step skips work that is already done, so after a
   disconnect just run all again: finished seeds are not retrained.

## The two passes

The notebook runs one pass at a time, chosen by `FROZEN`:

| | Dev pass (`FROZEN = False`) | Test pass (`FROZEN = True`) |
|---|---|---|
| Folds | F3, F4, F5 (val blocks in 2025–Oct 2026) | F6 (Nov 2–25, 2026) |
| Data | release `v1` → `data_5y/`, `processed_5y/` | release `v2` (adds November) → `data_5y_f6/`, `processed_5y_f6/` |
| Earnings events | `configs/earnings_edgar.parquet` | `configs/earnings_edgar_f6.parquet` |
| HAR baselines | information ladder + drop-one + model forms | information ladder |
| Extra checks | reproduction check against the exploration numbers (5c) | — |
| Scoring config | `configs/ladder_dev.json`, `configs/forms_dev.json` | `configs/prereg.json` (the pre-registered comparisons) |

The test pass keeps its data in separate folders, so it never overwrites the dev data. The pre-registration was
frozen at commit `83eea04` of the project repo, and F6 has already been scored once; rerunning it reproduces that
score but is not a new test.

**Run time.** Measured for the paper: the test pass trained `ptcn_dense` + `ptcn` (1 fold × 5 seeds each) in about
9 minutes on an L4. The dev pass, with three folds and the five information-ladder rungs added, took about
1.5 hours on an A100. Building `processed_5y` adds 5–15 minutes on the CPU the first time; the raw download is
about 2.5 GB.

## What each section does

| Section | What it does | Code |
|---|---|---|
| 1. Initialization | Parameters, Drive mount, code clone, commit SHA | — |
| 2. Models | Which networks to train (default: `ptcn_dense`, `ptcn`), and their stored settings, checked against `configs/hp/SOURCES.json` | `ivol/models/registry.py` |
| 3. Data | Download the raw bars, build `processed_5y`, load the minute arrays, build folds, fit the HAR baselines, write the training cache | `ivol/data/`, `ivol/splits/folds.py`, `ivol/eval/run_har.py` |
| 4. Smoke test | Unit tests, causality checks on real windows, a bf16 GPU probe and one timed epoch. Stops the notebook if anything is wrong | `tests/test_ptcn_dense.py` |
| 5. Train | 5a one-epoch dry run; 5b every model × fold × seed, run in parallel worker processes by a GPU scheduler; 5c reproduction check (dev) | `ivol/train/worker.py` |
| 6. Score | QLIKE and MSE per ticker group and time of day, day-block bootstrap CIs, Diebold–Mariano tests | `ivol/eval/score.py` |
| 7. Figures | Grayscale-safe report figures (PNG + PDF) | `ivol/eval/figures.py` |
| 8. Weights | Packs the trained weights, logs and a manifest into a zip and offers it as a download | `ivol/train/export_weights.py` |

Optional, off for the paper: `mscale` and `tcnattn` (section 2), and the dev-only information ladder
(`LADDER_PD_*`: `ptcn_dense` retrained with one block of inputs added per rung, about 45 L4-minutes each; tick
different rungs on different Colab instances to split the work).

## Outputs

Everything goes to `MyDrive/DeepLearning/runs/confirmatory/` (or `<DEFAULT_PATH_PREFIX>/runs/confirmatory/` without
Drive):

| Path | Contents |
|---|---|
| `har_<pass>/` | HAR features and forecasts |
| `store/` | Network forecast store: one parquet per model, fold and seed (`model, seed, fold, ticker, timestamp, forecast`) |
| `models/`, `logs/` | Trained weights and training histories (EMA weights under the model name, raw weights as `<model>_raw`) |
| `smoke_<pass>.json`, `train_<pass>.json`, `reproduction_dev.json` | Smoke-test results, jobs and GPU time, reproduction check |
| `score_<pass>/` | Score tables (`summary.json` per scoring config) |
| `figures_<pass>/` | Report figures |
| `weights_<pass>.zip` | Weights + manifest (sha256 per file, code commit) + loading notes. No data inside |

## Running locally (without Colab)

Tested with Python 3.14 on Linux. A CUDA GPU with bf16 is needed for training at a reasonable speed; everything
else runs on the CPU.

```bash
git clone https://github.com/CoryDSummers/intraday-vol-forecasting.git
cd intraday-vol-forecasting
python -m venv venv && source venv/bin/activate
python -m pip install -r requirements.txt jupyter
jupyter notebook processing.ipynb
```

In the parameters cell set `USE_DRIVE = False` and `DEFAULT_PATH_PREFIX` to a working folder (data, cache and
outputs go there). For the code, either keep `PULL_GITHUB = True` (a fresh clone goes into
`<DEFAULT_PATH_PREFIX>/project`) or set it to `False` and make `<DEFAULT_PATH_PREFIX>/project_code` a link to this
checkout.

## Tests

```bash
python -m pytest
```

from the repo root. Tests that read real data are skipped unless `RUN_REAL_DATA=1` is set: with the raw bars and
`processed_5y` present, they rebuild `processed_5y` (6 tickers; `REBUILD_ALL=1` for all 150) and check it is
identical. The checks that the `ivol/exploration/` copies match their originals skip outside the project folder.

## Rebuilding the data from a Massive API key

`data_pipeline.ipynb` is the from-scratch path: pull the bars from Massive, raw QC (coverage, split check,
microstructure noise), processing, output checks, SEC EDGAR earnings events, and the F6 build (locked behind
`FROZEN`). It needs a Massive API key (`configs/massive_key.txt`, the `MASSIVE_API_KEY` environment variable or a
Colab secret) and, for the earnings step, a `SEC_USER_AGENT` of the form `"Your Name you@example.com"`. Massive's
Starter plan reaches back only 5 years from today, so an exact rebuild of the Dec 2021 start needs a plan with more
history. The grader doesn't need this notebook: `processing.ipynb` gets the same raw bars from the data repo.

## Layout

| Path | What |
|---|---|
| `processing.ipynb` | Main notebook (Colab): get the data, build features, train, score |
| `data_pipeline.ipynb` | Rebuild the data from a Massive API key: pull, raw QC, processing, output checks |
| `ivol/data/` | Download, processing and QC scripts |
| `ivol/features/`, `ivol/splits/` | HAR features, calendar and earnings flags, walk-forward folds |
| `ivol/models/` | `ptcn_dense` (primary network), HAR baselines, model registry |
| `ivol/exploration/` | Comparator networks from the exploration phase, and the GPU job scheduler, unchanged apart from import paths |
| `ivol/train/` | Training worker: one (model, fold) job per process, all seeds, writes the forecast store |
| `ivol/eval/` | HAR runs, targets, scorer, bootstrap, figures |
| `configs/` | Stored scaler, model settings, pre-registration config, earnings events |
| `tests/` | Unit, causality and data-pipeline tests |

## Data

The raw minute bars (`data_5y`, 150 tickers, one parquet each, ~2.5 GB) are kept as release assets in a 
GitHub repo. `processing.ipynb` downloads them through the GitHub API (`ivol/data/get_data.py: download_release`), checks each file against GitHub's sha256, and builds
`processed_5y` from them. `DATA_REPO`, `DATA_RELEASE_TAG` (`v1`, dev) and `TEST_DATA_RELEASE_TAG` (`v2`, test) in
the parameters cell already name the releases.

The earnings events in `configs/` come from SEC EDGAR (public 8-K Item 2.02 filings), not from Massive.
