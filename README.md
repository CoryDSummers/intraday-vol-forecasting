# intraday-vol-forecasting

Forecasting next-30-minute realized volatility from 1-minute bars: deep models vs. HAR-D.
CS 4715 Deep Learning capstone (University of Idaho).

## Layout

| Path | What |
|---|---|
| `processing.ipynb` | Main notebook (Colab): get the data, build features, train, score |
| `data_pipeline.ipynb` | Rebuild the data from a Massive API key: pull, raw QC, processing, output checks |
| `ivol/data/` | Download, processing and QC scripts |
| `ivol/features/`, `ivol/splits/` | HAR features, calendar and earnings flags, walk-forward folds |
| `ivol/models/` | `ptcn_dense` (primary network), HAR baselines, model registry |
| `ivol/exploration/` | Comparator networks from the exploration phase, and the GPU job scheduler, unchanged apart from import paths |
| `ivol/train/` | Training worker: one (model, fold) job per process, all seeds, writes the forecast store (`processing.ipynb` section 5) |
| `ivol/eval/` | HAR runs, targets, scorer, bootstrap |
| `configs/` | Stored scaler, model settings, pre-registration config, earnings events |
| `tests/` | `python -m pytest` from the repo root. With the raw bars and `processed_5y` available, `RUN_REAL_DATA=1` (+ `REBUILD_ALL=1`) rebuilds `processed_5y` and checks that it is identical |

## Data

No market data is committed. Massive's terms allow personal and academic use but no redistribution.

The raw minute bars (`data_5y`, 150 tickers, one parquet each, ~2.5 GB) are kept as release assets in a **private**
GitHub repo, shared only with the course grader as Massive permitted. `processing.ipynb` downloads them through the
GitHub API (`ivol/data/get_data.py: download_release`), checks each file against GitHub's sha256, and builds
`processed_5y` from them.

**Grader access**
1. Accept the invitation to the private data repo.
2. Create a GitHub token that can read it: a classic token with the `repo` scope (GitHub → Settings → Developer
   settings → Personal access tokens).
3. In Colab, open the key icon in the left bar, add a secret named `GITHUB_TOKEN` holding the token, and turn on
   notebook access. Outside Colab, set the `GITHUB_TOKEN` environment variable instead.
4. Run `processing.ipynb`. `DATA_REPO` and `DATA_RELEASE_TAG` in the parameters cell already name the data release.
