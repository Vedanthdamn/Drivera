# Notebooks

Scripts in this folder cover the data + model phase for Drivera, run in order
against the `outofskills/driving-behavior` dataset
(`data/raw/train_motion_data.csv`, `data/raw/test_motion_data.csv`).

## 01_explore.py

Loads both CSVs and reports:
- Class balance (SLOW/NORMAL/AGGRESSIVE counts and percentages)
- Missing values
- Per-feature stats (overall and by class)

Saves distribution plots to `data/processed/plots/`:
- `{train,test}_axis_distributions.png` — histograms of AccX/Y/Z, GyroX/Y/Z by class
- `{train,test}_magnitude_distributions.png` — resultant accel/gyro magnitude by class

**Findings:**
- No missing values in either file.
- Classes are reasonably balanced: train is SLOW 36.5% / NORMAL 32.9% /
  AGGRESSIVE 30.5% (3644 rows); test is SLOW 41.3% / NORMAL 32.3% /
  AGGRESSIVE 26.4% (3084 rows).
- AGGRESSIVE has visibly higher acceleration variance than SLOW/NORMAL
  (std ~1.1-1.3 vs ~0.7-0.9 across AccX/Y/Z), which is the clearest
  separating signal in the raw data.
- Each file is not a shuffled collection of independent samples — it's three
  long contiguous recordings, one per class, in sequence.

## 02_features.py

Adds derived features and saves engineered sets to `data/processed/`
(`train_features.csv`, `test_features.csv`):
- `AccMag`, `GyroMag` — resultant magnitude of accel/gyro vectors
- `JerkX/Y/Z`, `JerkMag` — row-to-row rate of change of acceleration
- `AccMag_roll_mean/std/max`, `GyroMag_roll_mean/std/max` — 10-row rolling
  stats

**Windowing decision:** `Timestamp` diffs are mostly 0 or 1 with occasional
large jumps, so it isn't a reliable clock to compute time-based windows or
divide by for jerk. Row order is reliable, so windows are row-count based (10
rows) instead of time based. Each file is also just three long contiguous
same-class recordings back to back, so jerk and rolling stats are computed
within contiguous same-class blocks (grouped by a block id derived from
consecutive `Class` values) — this stops any window or diff from mixing rows
across a class boundary.

## 03_train_model.py

Trains a `RandomForestClassifier` (300 trees, `min_samples_leaf=2`) on the
engineered features to predict `Class`, evaluates on the held-out test set,
and saves:
- `backend/models/driving_classifier.pkl` — the trained model
- `backend/models/feature_schema.json` — ordered feature column list and class labels

### Results

Test accuracy: **48.96%**

| Class      | Precision | Recall | F1     |
|------------|-----------|--------|--------|
| SLOW       | 0.551     | 0.598  | 0.574  |
| NORMAL     | 0.348     | 0.255  | 0.294  |
| AGGRESSIVE | 0.508     | 0.608  | 0.554  |

Confusion matrix (rows = true, cols = predicted):

|            | SLOW | NORMAL | AGGRESSIVE |
|------------|------|--------|------------|
| SLOW       | 761  | 343    | 169        |
| NORMAL     | 433  | 254    | 310        |
| AGGRESSIVE | 187  | 132    | 495        |

### Why accuracy is below the 75% target

In-sample train accuracy is 99.97% (the model essentially memorizes the
training data), while test accuracy is 48.96% — a large train/test gap that
points to overfitting to session-specific structure, not underfitting. Two
follow-up experiments confirm this:

1. **Removing raw per-axis features** (keeping only orientation-invariant
   magnitude/jerk-magnitude/rolling features) did not recover accuracy
   (46.08% vs 48.96%), so this isn't simply about phone-orientation-dependent
   axis values leaking in.
2. **Constraining model capacity** (`max_depth` from unlimited down to 3)
   drops train accuracy from 99.97% to 53.51% but only nudges test accuracy
   from 48.96% to 49.45% — regularizing away overfitting capacity barely
   moves the ceiling.

Both point to the same root cause: each file is only **three long, contiguous
recordings — one per class**. The model isn't learning "aggressiveness" from
many independent examples; it's learning the specific characteristics of one
SLOW drive, one NORMAL drive, and one AGGRESSIVE drive, then failing to
transfer that to a completely different drive/session recorded separately
for the test set (different road, different calibration/orientation
baseline, different driver behavior within the same nominal class). This is
a data-limitation problem, not a model-capacity problem — a neural network
or XGBoost would hit the same ceiling since there isn't more independent
session variety to learn from. Fixing it would need more independent
recording sessions per class (ideally many short drives rather than one long
one per class), not a fancier algorithm.
