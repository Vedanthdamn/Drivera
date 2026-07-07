# Notebooks

Scripts in this folder cover the data + model phase for Drivera.

## Dataset switch (scripts 01-04 are superseded)

Scripts `01_explore.py` through `04_normalize_and_retrain.py` were run against
the `outofskills/driving-behavior` dataset. That dataset turned out to be
structurally broken for this task: each of its three classes (SLOW/NORMAL/
AGGRESSIVE) was exactly one long recording session, in both the train and
test files. No model, feature set, or normalization technique could fix
this (see the write-ups below) because there was no independent session
variety to learn from - the model could only ever memorize "this one SLOW
drive, this one NORMAL drive, this one AGGRESSIVE drive."

Scripts `05_load_new_dataset.py` onward switch to the "Driver Behavior
Detection Using Smartphone" dataset (Mendeley, DOI 9vr83n7z5j), which has
many independent trips - the thing that was actually missing. The old
sections below are kept as a record of that diagnosis; they no longer
reflect the data in `data/raw/`.

## 01_explore.py (old dataset, superseded)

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

## 02_features.py (old dataset, superseded)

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

## 03_train_model.py (old dataset, superseded)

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

## 04_normalize_and_retrain.py (old dataset, superseded)

Tests a fix for the generalization gap: z-score every feature (raw and
engineered) within its own recording session, separately for train and test
(each session normalized using only its own mean/std, no leakage between
train and test), so the model sees each row relative to its own session's
baseline instead of an absolute, session-specific offset. Retrains both a
RandomForest and an XGBoost classifier on the normalized features.

Saves normalized sets to `data/processed/train_features_normalized.csv` /
`test_features_normalized.csv` (gitignored, like the rest of `data/processed`).

### Results

| Model | Test accuracy |
|---|---|
| Baseline (raw features, RandomForest) | 48.96% |
| Normalized features, RandomForest | 40.27% |
| Normalized features, XGBoost | 43.55% |

Normalization made things **worse**, not better, and stayed well under the
65% bar for treating it as a real fix. Model artifacts in `backend/models/`
were left as the original baseline (RandomForest on raw features) since
nothing here beat it.

### Why: sessions and classes are the same thing in this dataset

Step 2 diagnostics (run automatically since the 65% bar wasn't hit) show why.
A domain classifier trained to tell "is this row from the train session or
the test session" using only the normalized features, within a single class,
scores close to chance (SLOW 47.3%, NORMAL 54.2%, AGGRESSIVE 56.9% — see the
per-class breakdown in the script output). So normalization *did* succeed at
making a session statistically anonymous relative to its own class.

But the overlay plot
(`data/processed/plots/normalized_train_vs_test_by_class.png`, regenerated by
rerunning the script) shows the real problem: after normalization, all
**three classes** collapse on top of each other, not just train vs test
within a class. That's because in this dataset each recording session *is*
exactly one class — SLOW, NORMAL, and AGGRESSIVE are each a single
contiguous session, in both train and test. Z-scoring "within session" is
therefore mathematically the same as z-scoring within class: it forces every
class's mean to 0 and std to 1 by construction, deleting exactly the
between-class magnitude difference (e.g. AGGRESSIVE having reliably higher
`AccMag` than SLOW in both splits) that was the strongest signal the
baseline model had. This isn't a tuning problem — it's a structural
consequence of "1 session = 1 class" in this specific dataset, so no variant
of per-session normalization can work here.

### Conclusion

Per-session normalization is ruled out for this dataset. The original
diagnosis stands: the real fix is more independent recording sessions per
class (many short drives instead of one long one per class), which this
dataset doesn't have. Holding off on a second dataset until we decide
together whether to pursue that next.

---

## New dataset: Driver Behavior Detection Using Smartphone (Mendeley 9vr83n7z5j)

## 05_load_new_dataset.py

Loads and combines the new dataset. The zip's real structure doesn't match
the dataset's short description and isn't documented anywhere in the
download itself, so it was reverse-engineered by extraction + cross-checking
the dataset's companion paper (Wawage, *Data in Brief*, 2022, PMC8914310):

- `data/raw/Daywise data/Day-<N><suffix>/` — a twice-daily commute over 7
  days. The suffix is **trip direction, not a behavior label**: `S` =
  outbound ("start") trip, `R` = return trip (confirmed against the paper's
  Table 4, and against the data itself — Day-5 and Day-7 have no `R` folder,
  exactly matching the two days the paper lists with no return-trip time). A
  few extra `E`/`E1`/`E2`/`E3` folders on Day-3/Day-4 are undocumented.
- `data/raw/Driver-1` … `Driver-7` — a separate, earlier data collection
  (different dates), one continuous trip per folder.
- Two Daywise trips, `Day-2R` and `Day-6R`, have no `Gyroscope.csv` at all
  and are skipped. `Day-4E1` has effectively no data (1 accelerometer row)
  and is dropped as a degenerate recording.
- **The dataset ships with no ground-truth Normal/Aggressive/Risky labels
  anywhere** — confirmed against the companion paper, which describes this
  as a raw dataset meant for others to build classification on top of. There
  is no label column and no separate labels file.

**Sensor alignment:** within a trip, `Accelerometer.csv` and `Gyroscope.csv`
are sampled independently — e.g. 94,627 vs 97,495 rows for the same trip.
The per-row `Timestamp` column is only minute-resolution; the real clock is
`Milliseconds`, a continuously increasing elapsed-time counter since the
trip started (~10ms between samples). The two sensor files are joined with
`pd.merge_asof(..., direction="nearest", tolerance=25ms)` — 25ms was checked
empirically and gives a 100% match rate against the ~10ms sample interval on
a sample trip.

**Label derivation (rule-based, not verified ground truth):** since there's
no ground truth, each session gets a composite "risk score" from four
session-level indicators — std of resultant acceleration magnitude, std of
resultant gyro magnitude, 95th percentile of resultant gyro magnitude, and
95th percentile of absolute jerk — each z-scored across all sessions, then
averaged. Sessions are ranked by this score and split into equal thirds:
bottom third = Normal, middle third = Aggressive, top third = Risky. This is
an explicit heuristic, chosen because it was the option selected over
waiting for a labeled data source or hand-picking an unverified folder-name
mapping (both discussed and rejected). It should be treated as a first-pass
proxy label, not fact.

### Session counts (the number that matters most)

| Class | Sessions |
|---|---|
| Normal | 6 |
| Aggressive | 7 |
| Risky | 7 |
| **Total** | **20** |

Up from **1 session per class** in the old dataset. Combined dataset (row
level, all 20 sessions) saved to `data/processed/combined_sessions.csv`
(1,694,359 rows).

## 06_session_split.py

Splits by whole `session_id` — an entire trip goes to either train or test,
never both — holding out roughly 20-25% of sessions per class (exact
percentages vary since class sizes are small: 1/6, 2/7, 2/7).

| Class | Train sessions | Test sessions | Test % |
|---|---|---|---|
| Normal | 5 | 1 | 16.7% |
| Aggressive | 5 | 2 | 28.6% |
| Risky | 5 | 2 | 28.6% |

Test sessions: `Day-1R, Day-1S, Day-3E, Day-3R, Day-4R`. Saves
`train_sessions_raw.csv` / `test_sessions_raw.csv` / `session_split.json`.

## 07_features_v2.py

Same derived features as `02_features.py` (resultant magnitude, jerk,
10-row rolling mean/std/max), but scoped by `session_id` instead of the old
same-class block, since every session here is a genuinely distinct trip.
Saves `train_features_v2.csv` / `test_features_v2.csv`.

## 08_train_model_v2.py

Trains RandomForest and XGBoost on the session-based split.

### Results

| Model | Test accuracy |
|---|---|
| Old dataset baseline (1 session/class, RandomForest) | 48.96% |
| New dataset, RandomForest | 35.47% |
| New dataset, XGBoost | 31.95% |

Both are **worse** than the old baseline and far below the 65% bar, so
`backend/models/driving_classifier.pkl` and `feature_schema.json` were left
untouched (still the old dataset's model).

Per-class F1 (RandomForest): Normal 0.034, Aggressive 0.510, Risky 0.099.
The model predicts almost everything as Aggressive.

### Diagnosis so far (reported, not chased further per plan)

- **Same overfitting signature as before:** in-sample train accuracy is
  99.999% vs 35.47% test accuracy. More sessions didn't fix the train/test
  gap here.
- **The test set is badly imbalanced and one class is mostly noise:** the
  held-out Risky class is 8,366 rows, but 463 of them are the *entire*
  `Day-3R` trip (a near-empty ~4.6-second recording) — so Risky's test
  metrics are dominated by one tiny, low-signal session.
- **A real candidate cause, not yet confirmed:** labels here are derived
  from a whole-session aggregate rank (risk_score), but the model is asked
  to predict Class from individual rows. A single row or 10-row window
  doesn't necessarily reflect its whole trip's aggregate rank, so there may
  be a hard label-noise ceiling baked into the rule-based labeling approach
  itself, separate from the session-generalization problem the new dataset
  was meant to fix.

Not drawing a firm conclusion or attempting another fix here — reporting the
numbers as instructed so the next diagnostic step can be chosen deliberately
rather than assumed.

---

## Strategy shift: session-level classification

The row-level model above (35.47%) was replaced with a session-level one:
instead of predicting Class per sensor row, aggregate each trip into one row
of summary statistics and predict Class per trip. This directly targets the
label-noise candidate cause flagged above (a per-row model being trained on
a per-session label).

## 07_session_classifier_prep.py

Groups `combined_sessions.csv` by `session_id` and computes one row of
summary statistics per trip: mean acceleration per axis, resultant
acceleration magnitude mean/max/variance/std, resultant gyro magnitude
mean/max/variance/std, and mean/max/std of jerk (rate of change of
acceleration magnitude). Labels reuse the same rule-based Class already
assigned per session in `05_load_new_dataset.py` — not the S/R/E folder
suffix (that was considered and rejected again here for the same reason as
before: S/R means trip direction, not behavior). Saves
`data/processed/session_features.csv` (20 trips x 17 features).

Trips per class: Normal 6, Aggressive 7, Risky 7 — unchanged from the
row-level dataset, since it's the same 20 sessions just aggregated.

## 08_train_session_model.py

70/30 session-level split (stratified by class: 14 train / 6 test, 2 test
trips per class), RandomForest and XGBoost trained on the 17 aggregate
features.

| Model | Test accuracy |
|---|---|
| Row-level classifier (previous approach) | 35.47% |
| Session-level, RandomForest | **66.67%** (4/6) |
| Session-level, XGBoost | 33.33% (2/6) |

RandomForest cleared the 65% bar and was saved to
`backend/models/session_classifier.pkl` /
`backend/models/session_feature_schema.json`. But the confusion matrix shows
this isn't evenly earned: both Normal and both Aggressive test trips were
classified correctly, while **both Risky test trips were misclassified as
Aggressive** (Risky F1 = 0.0 on this split). With only 6 test trips this is
a small-sample result — full detail, including the star-mapping
implications, is in `backend/app/README.md`.
