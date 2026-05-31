# Urban Mobility Demand Forecasting

Forecast **hourly taxi demand per pickup zone** in New York City from the public
NYC TLC trip-record data, and benchmark a gradient-boosting model against seasonal
baselines on a held-out month.

> **Why this project.** Predicting "how many pickups each zone needs next hour" is
> the core of driver positioning, surge mitigation, and utilization — the demand-
> shaping problem I worked on at Uber and PedidosYa. This rebuilds that workflow
> end-to-end on **fully public data**, with no proprietary information involved.

**Headline result:** on March 2024 (trained on Jan–Feb), LightGBM reaches an
**MAE of 12.9 pickups/zone-hour (R² = 0.985)**, a **46% lower error** than the best
seasonal-naive baseline (24.2).

| Model | MAE | RMSE | sMAPE | R² |
|---|---:|---:|---:|---:|
| **LightGBM** | **12.9** | **25.6** | **11.7%** | **0.985** |
| Naive — same hour last week (168h) | 24.2 | 43.9 | 20.8% | 0.960 |
| Naive — same hour yesterday (24h) | 25.9 | 47.8 | 21.3% | 0.949 |

---

## Problem

Taxi demand is highly **seasonal** (daily commute peaks, weekend nightlife) and
highly **concentrated** (a few Manhattan zones dominate volume). An operations team
that can forecast next-hour demand per zone can pre-position supply where it will be
needed instead of reacting after wait times spike. The task: predict
`demand(zone, hour)` — the number of pickups in a zone in a given hour — for a
future period, and prove the model beats the obvious "it'll look like last week"
heuristic.

## Data

- **Source:** [NYC TLC Yellow Taxi Trip Records](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page)
  (public, monthly Parquet files) + the official taxi-zone lookup.
- **Window:** Q1 2024 (January–March), ~3M trips per month.
- **Grain:** trips are aggregated to an hourly `(zone, hour) -> demand` panel,
  restricted to the **50 busiest pickup zones** so the series are dense.
- Raw files are **downloaded on demand and cached** under `data/` (git-ignored).
  Nothing proprietary or large is committed — the project rebuilds from source.

## Approach

> 📓 All three notebooks are executed with their plots and outputs saved. If GitHub's
> preview is slow or fails to render, open them via
> [**nbviewer**](https://nbviewer.org/github/ignaciotapia97/urban-mobility-forecast/tree/main/notebooks/) ·
> [**Colab**](https://colab.research.google.com/github/ignaciotapia97/urban-mobility-forecast) — both render straight from this repo.

1. **EDA** (`notebooks/01_eda.ipynb`) — volume over time, hour-of-day and
   day-of-week seasonality, the weekday/weekend interaction, geographic
   concentration, and the (right-skewed, zero-floored) demand distribution.
2. **Feature engineering** (`notebooks/02_feature_engineering.ipynb`) — 20 features
   in three families:
   - *Calendar:* hour, day-of-week, weekend flag, month, US public holidays.
   - *Cyclical:* sin/cos encodings of hour and day-of-week (so 23:00 ≈ 00:00).
   - *Lag & rolling:* per-zone history at 1/2/3/6/24/168h lags and trailing
     rolling means — computed within each zone, strictly backward-looking (no
     leakage across zones or from the future).
3. **Modeling** (`notebooks/03_modeling.ipynb`) — a LightGBM regressor with `zone`
   as a categorical feature, validated on a **chronological split** (train Jan–Feb,
   test March) against daily- and weekly-seasonal naive baselines.

## Results

- LightGBM **beats both seasonal-naive baselines** on the held-out month, cutting
  MAE by **46%** versus the best of them.
- The most important features are the **autoregressive lags** (24h, 168h, 1h) plus
  **hour-of-day** — consistent with the seasonality found in the EDA.
- Absolute error tracks volume (largest at peak hours) but stays a small fraction
  of the level. Natural next steps: modeling `log(demand)`, adding weather features
  (NOAA), and a Plotly demand map (see *Stretch goals* below).

Headline metrics are written to `data/processed/metrics.json` by the modeling
notebook, so the numbers in this README are reproduced, not hand-copied.

## Project structure

```
urban_mobility_forecast/
├── notebooks/
│   ├── 01_eda.ipynb                 # exploratory data analysis
│   ├── 02_feature_engineering.ipynb # feature creation + leakage checks
│   └── 03_modeling.ipynb            # LightGBM vs. baselines, evaluation
├── src/
│   ├── data.py        # download, clean, aggregate -> hourly demand panel
│   ├── features.py    # calendar / cyclical / lag / rolling features
│   └── evaluate.py    # metrics, seasonal-naive baselines, plots
├── tests/             # 22 unit tests (offline, synthetic panel)
├── requirements.txt
└── pyproject.toml
```

## How to reproduce

```bash
# 1. Environment
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# macOS only: LightGBM needs the OpenMP runtime -> `brew install libomp`

# 2. Run the unit tests (offline — no data download needed)
pytest                      # 22 passing

# 3. Run the analysis end-to-end (downloads ~150 MB of TLC data on first run)
jupyter lab                 # run notebooks 01 -> 02 -> 03 in order
```

Or use the modules directly:

```python
from src import data, features, evaluate

panel = data.build_demand_panel(["2024-01", "2024-02", "2024-03"], top_n_zones=50)
feat  = features.build_feature_frame(panel)
train, test = features.time_split(feat, "2024-03-01")
# ... fit a model on features.feature_columns(), then evaluate.compare_models(...)
```

## Stretch goals / next steps

- Interactive Plotly choropleth of predicted demand by zone and hour.
- Weather features from the NOAA public API (precipitation, temperature).
- Forecast `log1p(demand)` and compare; separate peak-hour modeling.
- Multi-step (next-N-hours) forecasting with recursive or direct strategies.

## Tech stack

Python · pandas · LightGBM · scikit-learn · pyarrow · matplotlib / seaborn ·
Jupyter · pytest

## Data attribution

NYC Taxi & Limousine Commission (TLC) Trip Record Data — published by the City of
New York for public use. This project is for educational/portfolio purposes.

---

## Author

**Ignacio Tapia** — Senior Data Analyst with experience in marketplace analytics, demand forecasting, and operations (Uber, PedidosYa, Front).  
[LinkedIn](https://www.linkedin.com/in/ignacio-tapia/) · [GitHub](https://github.com/ignaciotapia97) · [Kaggle](https://www.kaggle.com/ignaciotapialoayza)
