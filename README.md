# Drivera

Drivera scores driving safety (0-100) from accelerometer/gyroscope sensor data.

## Project structure

```
drivera/
  data/
    raw/          Raw dataset CSVs (gitignored)
    processed/     Cleaned/feature-engineered data and plots (gitignored)
  backend/
    app/           API application code (later phase)
    models/        Trained model artifacts (gitignored)
    notebooks/     Data exploration, feature engineering, and training scripts
  frontend/         Web UI (later phase)
```

## Status

Currently in the data + model phase. See `backend/notebooks/README.md` once
the notebooks phase is complete for details on data exploration, feature
engineering, and model training/evaluation.

## Setup

Place the raw dataset CSVs in `data/raw/` before running any notebook scripts
in `backend/notebooks/`.
