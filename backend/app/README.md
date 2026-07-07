# backend/app

`star_scorer.py` turns a trip's raw sensor data into a 0-5 star driving
safety rating, using the session-level classifier trained in
`backend/notebooks/08_train_session_model.py`.

## Why session-level instead of row-level

The row-level classifier (`08_train_model_v2.py`, one prediction per sensor
row) topped out at 35.47% test accuracy despite 20 independent trips across
3 classes. A likely cause: its labels were a *whole-trip* aggregate risk
rank, but the model was asked to reproduce that rank from individual rows -
a single 10ms sample or 10-row window doesn't necessarily carry its whole
trip's aggregate signal, so the model was effectively being trained on
noisy, sometimes-contradictory per-row copies of a session-level fact.

The session-level classifier removes that mismatch by construction: each
trip becomes exactly one training example (mean/max/variance of
acceleration, gyro, and jerk across the whole trip), so the label and the
features it's predicted from are at the same level of aggregation.

Labels are the same rule-based Normal/Aggressive/Risky assignment used
throughout this phase (composite z-scored risk score from acceleration/gyro/
jerk statistics, tertile-split across all 20 sessions - see
`backend/notebooks/README.md`) - **not** the trip folder's S/R/E suffix,
which was confirmed earlier in this project to mean trip direction
(outbound/return), not driving behavior.

## Test accuracy (Step 2)

| Model | Test accuracy |
|---|---|
| Row-level classifier (baseline) | 35.47% |
| Session-level, RandomForest | **66.67%** (4/6 test trips) |
| Session-level, XGBoost | 33.33% (2/6 test trips) |

RandomForest was saved as `backend/models/session_classifier.pkl` (schema in
`session_feature_schema.json`).

**Read this number carefully.** With only 20 trips total, a 70/30 split is
14 train / 6 test - 2 sessions per class in test. Test accuracy is quantized
in steps of 1/6 (~16.7%), and the confusion matrix shows the "66.67%" is not
evenly earned: RandomForest got both Normal test trips and both Aggressive
test trips right, but **both Risky test trips were misclassified as
Aggressive** (Risky F1 = 0.0 on this split). So the model has not
demonstrated it can tell Risky apart from Aggressive - it's demonstrated it
can tell calm trips apart from non-calm trips, which is a real but smaller
result than the headline number suggests. This is a small-sample signal,
not a precise estimate; it should improve if the dataset grows.

## Class-to-stars mapping

```
Normal     -> 5 stars  (best)
Risky      -> 3 stars  (middle)
Aggressive -> 2 stars  (worst)
```

Normal driving scores best; Aggressive is treated as the worst category and
Risky as a middle ground between the two. This is a product/semantic choice
(see `CLASS_TO_STARS` in `star_scorer.py`) - tune it there if a different
ordering is wanted.

## Sanity check (Step 4)

Ran 8 trips spanning the dataset's range through the scorer:

| Trip | True class | Predicted | Confidence | Stars | AccMag std | Jerk max | GyroMag std |
|---|---|---|---|---|---|---|---|
| Driver-6 | Normal | Normal | 0.897 | 5 | 0.135 | 3.25 | 0.089 |
| Driver-4 | Normal | Normal | 0.900 | 5 | 0.209 | 7.69 | 0.069 |
| Day-2S | Normal | Normal | 0.497 | 5 | 0.221 | 13.68 | 0.126 |
| Day-4S | Aggressive | Aggressive | 0.900 | 2 | 0.343 | 12.32 | 0.174 |
| Day-6S | Aggressive | Aggressive | 0.380 | 2 | 0.280 | 32.86 | 0.145 |
| Day-3E | Aggressive | Aggressive | 0.837 | 2 | 0.371 | 16.15 | 0.171 |
| Day-4E3 | Risky | **Aggressive** | 0.553 | 2 | 1.142 | 12.57 | 0.223 |
| Day-1S | Risky | Risky | 0.937 | 3 | 0.935 | 22.67 | 0.482 |

**Does the ranking make intuitive sense?** Partly, and in an instructive
way:

- The coarse split is right: the calmest trips (Driver-6, Driver-4, lowest
  acceleration/gyro/jerk variability across the board) land at 5 stars, and
  the visibly rougher trips land at 2-3 stars. That ordering matches
  eyeballing the raw numbers.
- But the fine-grained ordering has a real problem. `Day-4E3` has the
  **single highest acceleration variability of all 20 trips**
  (`AccMag_std` = 1.142, well above every other trip including `Day-1S`) -
  by eye, this looks like the roughest recording in the dataset. It gets
  labeled Risky by the rule-based scheme but predicted Aggressive by the
  model, landing at 2 stars: the same rating as `Day-4S` and `Day-3E`, which
  are visibly calmer by every one of these statistics. That's the same
  Risky/Aggressive confusion the test-set confusion matrix showed, now
  visible on an individual trip a person would look at and call "the jerky
  one." Because of the current star mapping (Risky=3 sits above
  Aggressive=2), a misclassified Risky trip doesn't just get the wrong
  label - it can land on the wrong side of the "worse than a calmer trip"
  comparison a user would actually notice.

Net: the scorer is usable for the easy case (separating clearly calm from
clearly not-calm driving) but not yet reliable for distinguishing
Aggressive from Risky specifically. That's consistent with what the 6-trip
test set already showed, not a new failure - the value of this sanity check
is confirming it's visible on individual, inspectable trips too.

## `star_scorer.py` usage

```python
import pandas as pd
from star_scorer import score_trip

# sensor_df needs columns AccX, AccY, AccZ, GyroX, GyroY, GyroZ,
# ordered by time (sorted by Timestamp if present)
sensor_df = pd.read_csv("some_trip.csv")
result = score_trip(sensor_df)
# {"predicted_class": "Normal", "confidence": 0.897, "stars": 5,
#  "raw_features": {"AccMag_std": 0.135, "Jerk_max": 3.25, ...}}
```

`StarScorer` (the class `score_trip` wraps) loads the model once and can be
reused across multiple `.score(sensor_df)` calls without re-reading the
pickle each time.

## Known limitations

- 20 total trips is a small dataset for a 3-class problem; both the
  session-level split (14/6) and the labels themselves (rule-based, not
  verified ground truth) should be revisited if more data becomes
  available.
- The classifier reliably separates Normal from not-Normal, but not
  Aggressive from Risky - treat the 2-vs-3-star boundary as low confidence
  until that's fixed.
