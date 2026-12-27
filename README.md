<p align="center"><img src="assets/banner.png" width="100%"></p>

# Time Series Forecasting with Prophet

Forecasting daily time series with Facebook Prophet, evaluated on a held-out final year against a seasonal-naive baseline.

<p align="center">
<img src=https://github.com/NjoodJ/Time-series-forecasting/assets/93571826/73cfd957-f652-4afd-b196-35b263e1a4f4>
</p>

---

## Overview

Prophet fits a time series as **trend + yearly seasonality + weekly seasonality + noise**, which suits daily data with a strong yearly cycle, such as temperatures or retail orders.

A forecast is only meaningful next to a baseline. This project holds out the **last 365 days**, trains on everything before them, and compares Prophet with a **seasonal-naive** forecast (the value from the same day one year earlier).

---

## Pipeline

```mermaid
flowchart LR
    A[daily CSV] --> B[parse dates · daily frequency<br/>interpolate missing days]
    B --> C{holdout<br/>last 365 days}
    C -->|train| P[Prophet<br/>trend + yearly + weekly]
    C -->|train| N[seasonal naive<br/>same day last year]
    P & N --> E[MAE · RMSE on holdout]
    B --> F[refit on all data] --> G[(365-day forecast<br/>forecast.png · components.png)]
    style C fill:#6a3fb5,color:#fff
```

---

## Project Structure

```
Time-series-forecasting/
│
├── forecast.py
├── metrics.py
├── config.py
├── Prophet.ipynb
├── Prophet_V2.ipynb
├── requirements.txt
├── README.md
│
├── data/
│   └── daily-min-temperatures-melbourne.csv
│
└── assets/
```

| File | Purpose |
|------|---------|
| `forecast.py` | Load → fill missing days → holdout evaluation → full fit → 365-day forecast |
| `metrics.py` | MAE, RMSE, seasonal-naive baseline |
| `Prophet.ipynb` | Exploration on the temperature dataset |
| `Prophet_V2.ipynb` | Same approach on daily order counts from a retail sales dataset |

---

## Data

### Daily Minimum Temperatures (Melbourne)

| Property | Value |
|----------|-------|
| File | `data/daily-min-temperatures-melbourne.csv` |
| Columns | `Date` (M/D/YYYY) · `Daily minimum temperatures` (°C) |
| Range | 1981-01-01 → 1990-12-31 |
| Days | 3,652 (5 missing days filled by interpolation) |

### Superstore Sales (V2 notebook)

`Prophet_V2.ipynb` uses the public Kaggle **Superstore Sales** dataset (`train.csv`, 9,800 orders). It is not stored in this repo; download it and save it as `data/superstore_train.csv`. The notebook counts orders per day and forecasts that count.

---

## Model Output

Forecasts at weekly, monthly, six-month, and yearly horizons:

<p align="center">
<img src=https://github.com/NjoodJ/Time-series-forecasting/assets/93571826/72809aa8-6681-4369-a9ec-b2112c8a8a11>
</p>

---

## Evaluation

Holdout: last 365 days (1990). Lower is better.

| Model | MAE (°C) | RMSE (°C) |
|-------|----------|-----------|
| Seasonal naive (same day last year) | 2.867 | 3.651 |
| Prophet | run `python forecast.py` | run `python forecast.py` |

Daily minimum temperature swings a lot from day to day, so a model that only learns the yearly shape cannot follow every cold or warm spell. The useful question is whether Prophet's smooth seasonal curve beats copying last year's noisy value.

---

## Installation & Running

```bash
conda create -n forecast python=3.11 -y
conda activate forecast

pip install -r requirements.txt

python forecast.py --date-format "%m/%d/%Y"
```

Outputs are saved to `assets/`: `results.json`, `forecast.csv`, `forecast.png`, `components.png`.

---

## CLI Runner

```bash
python forecast.py --date-format "%m/%d/%Y"

python forecast.py --data data/superstore_train.csv --date-col "Order Date" --agg count --date-format "%d/%m/%Y"

python forecast.py --holdout 180 --horizon 90
```

| Option | Default | Meaning |
|--------|---------|---------|
| `--data` | temperature CSV | Any CSV with a date column |
| `--date-col` | first column | Date column name |
| `--value-col` | second column | Value column name |
| `--agg` | `mean` | `mean` · `sum` · `count` per day |
| `--holdout` | 365 | Days held out for evaluation |
| `--horizon` | 365 | Days to forecast after the last date |

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Forecasting | Prophet |
| Data | pandas |
| Visualization | Matplotlib · Plotly |

---

## References

- https://facebook.github.io/prophet/
- Hyndman & Athanasopoulos, *Forecasting: Principles and Practice* — https://otexts.com/fpp3/
