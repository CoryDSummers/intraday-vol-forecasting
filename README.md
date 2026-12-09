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
| `ivol/exploration/` | Comparator networks from the exploration phase, unchanged apart from import paths |
| `ivol/eval/` | HAR runs, targets, scorer, bootstrap |
| `configs/` | Stored scaler, model settings, pre-registration config, earnings events |
| `tests/` | `python -m pytest` from the repo root. With the raw bars and `processed_5y` available, `RUN_REAL_DATA=1` (+ `REBUILD_ALL=1`) rebuilds `processed_5y` and checks that it is identical |

## Data

No market data is committed. Massive's terms allow personal and academic use but no redistribution.
