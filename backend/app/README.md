# backend/app

`star_scorer.py` turns a trip's raw sensor data into a 0-5 star driving
safety rating, using the session-level classifier trained in
`backend/notebooks/08_train_session_model.py`, plus a complementary list of
discrete events from `event_detector.py` - a purely rule-based, physics-
threshold layer that needs no training data or labels at all, so it
sidesteps every labeling problem this project has hit. The two are combined
in one call but kept clearly separate in the output: the star rating comes
from the ML classifier, the event list comes from rules, and the event list
does not feed back into or adjust the star rating.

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

## Star-rating-only sanity check (earlier pass, before events existed)

Ran 8 trips spanning the dataset's range through the classifier alone:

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

The coarse split (calm vs not-calm) was right, but `Day-4E3` - the trip with
the single highest acceleration variability of all 20 trips - got
misclassified as Aggressive instead of Risky, landing at the same 2 stars as
visibly calmer trips. This was the motivation for adding the event detector
below: give a user (or a debugging engineer) a second, independent signal
that doesn't rely on the classifier getting the Aggressive/Risky boundary
right.

## Event detector (Steps 1-2)

`event_detector.py` scans a trip's raw sensor rows for four kinds of
discrete event, each tagged mild/moderate/severe by how far past threshold
it went:

| Event | Signal | Mild | Moderate | Severe | Source |
|---|---|---|---|---|---|
| Harsh braking | dynamic accel, dominant axis, negative | 3 m/s² (~0.3g) | 5 m/s² (~0.5g) | 7 m/s² (~0.7g) | Telematics/fleet "harsh event" thresholds cluster around 0.265-0.3g; naturalistic driving studies (e.g. VTTI teen-driver research) use ≤-0.45g to -0.5g for "hard braking"; severe set near the upper end of commonly cited panic-braking ranges |
| Rapid acceleration | dynamic accel, dominant axis, positive | 3 m/s² | 5 m/s² | 7 m/s² | Same bands applied symmetrically to the positive direction, standard practice in the telematics literature reviewed |
| Sharp turn | resultant gyro magnitude | 15 deg/s | 25 deg/s | 35 deg/s | Vehicle-dynamics/ESC literature: normal driving is under ~5 deg/s, sharp turns run ~10-20 deg/s, stability-control systems typically intervene above ~30 deg/s |
| Excessive jerk | rate of change of dynamic accel magnitude | 5 m/s³ | 10 m/s³ | 20 m/s³ | Scaled up from ISO 22179's adaptive-cruise-control comfort jerk bound (2.5-5 m/s³) - real harsh human driving is expected to exceed automated-comfort limits by a small integer multiple |

Every threshold is a named constant at the top of `event_detector.py`, not
an inline magic number.

**Two dataset-specific calibration decisions, both checked against this
project's actual data rather than assumed:**

1. **Gyro units.** The dataset's own paper labels gyroscope columns as
   degrees/second, but the raw values are implausibly small at that scale -
   the 99.9th percentile of resultant gyro magnitude across the whole
   dataset is only ~2.5 in the raw units, and even the single largest gyro
   spike in the whole dataset (Day-6S, ~15.6) would be a trivial rotation if
   that were really deg/s, yet it lines up in time with a simultaneous
   accel spike of +16.8 m/s² deviation from baseline (checked directly: the
   two extremes co-occur within the same ~80ms window) - a real physical
   jolt large enough to produce that much force should also produce a
   non-trivial rotation, not a token one. Android's gyroscope sensor API
   returns rad/s by default regardless of what an app's documentation
   claims; treating the raw values as rad/s and converting to deg/s
   (x57.2958) puts the data's spike distribution right in line with the
   normal/sharp-turn/emergency bands cited above. `event_detector.py` does
   this conversion; if the phones were somehow reconfigured to report true
   deg/s, every sharp-turn threshold in this table would need dividing by
   ~57.
2. **Gravity/orientation removal.** Raw `AccX/Y/Z` is dominated by gravity
   plus the phone's mounting orientation - resultant magnitude sits around
   9.6-10.6 m/s² at rest, not near 0, and that baseline varies by session
   (confirmed earlier in this project - see `backend/notebooks/README.md`).
   "Dynamic" acceleration is computed per trip by subtracting that trip's
   own median AccX/Y/Z before any threshold is applied, and the "dominant
   axis" used for harsh-braking/rapid-acceleration is whichever axis has
   the largest dynamic variance in that trip (a lightweight proxy for the
   vehicle's primary direction of motion, since true heading isn't
   available without full sensor fusion).

**A data-quality issue that shaped the jerk calculation:** a large fraction
of this dataset's rows share an identical millisecond timestamp (the
recording app appears to batch-deliver sensor readings and timestamp the
whole batch at write time, not per-reading) - as high as 63% of rows in one
trip (`Driver-6`). Computing jerk as `Δaccel / Δt` against a zero or
near-zero `Δt` produces spurious, physically meaningless spikes rather than
real signal. `event_detector.py` leaves jerk undefined (skips it, does not
substitute a fabricated time delta) for any consecutive-sample pair with
less than 5ms of real elapsed time between them, and only computes it
across pairs with a reliable gap. This does not fully solve the underlying
issue - see the Known Limitations section below.

Events within 500ms of each other collapse into a single event (keyed on
its peak value) rather than being counted once per sample, since a single
physical maneuver spans many consecutive samples above threshold.

## Combined sanity check (Step 3)

Reran the same 8 trips through the combined scorer (star rating + events):

| Trip | True class | Stars | Events | Severe/Mod/Mild | Summary |
|---|---|---|---|---|---|
| Driver-6 | Normal | 5 | 48 | 21 / 15 / 12 | 4 sharp turns, 40 excessive jerk events, 4 rapid acceleration events |
| Driver-4 | Normal | 5 | 27 | 3 / 5 / 19 | 16 sharp turns, 2 harsh braking, 7 rapid acceleration, 2 excessive jerk |
| Day-2S | Normal | 5 | 17 | 10 / 4 / 3 | 2 rapid acceleration, 8 sharp turns, 2 harsh braking, 5 excessive jerk |
| Day-4S | Aggressive | 2 | 25 | 10 / 4 / 11 | 9 rapid acceleration, 2 excessive jerk, 1 harsh braking, 13 sharp turns |
| Day-6S | Aggressive | 2 | 23 | 9 / 1 / 13 | 12 rapid acceleration, 1 harsh braking, 2 excessive jerk, 8 sharp turns |
| Day-3E | Aggressive | 2 | 32 | 10 / 4 / 18 | 3 rapid acceleration, 16 sharp turns, 2 excessive jerk, 11 harsh braking |
| **Day-4E3** | Risky | 2 | **31** | **11** / 2 / 18 | 13 rapid acceleration, 2 harsh braking, 13 sharp turns, 3 excessive jerk |
| Day-1S | Risky | 3 | 25 | 11 / 2 / 12 | 16 sharp turns, 4 harsh braking, 1 excessive jerk, 4 rapid acceleration |

**Does `Day-4E3` show a noticeably higher/more severe event count than the
other 2-star trips, the way the star rating alone couldn't surface?**
Weak yes, not a clean win. `Day-4E3`'s severe-event count (11) is the
highest among the four 2-star trips, edging out `Day-3E` (10) and `Day-4S`
(10), and its total event count (31) is close behind `Day-3E`'s (32). So
the event list does put `Day-4E3` at or near the top of its 2-star peer
group on the metric a user would actually look at (severe events), which
`Day-3E` also happens to reach - the margin is real but small, not the
dramatic separation a clean confirmation would show.

**An important caveat that limits how much to trust this table as-is:**
`Driver-6` - the calmest trip in the entire dataset by every session-level
statistic (lowest `AccMag_std`, `Jerk_max`, and `GyroMag_std` of all 20
trips) - shows the *highest* total and severe event count of any trip here
(48 events, 21 severe, 40 of them "excessive jerk"). This is the timestamp-
batching artifact described above: `Driver-6` has the highest proportion of
duplicate/near-zero-gap timestamps in the dataset, and even with the 5ms
reliability floor, enough borderline-reliable gaps remain to generate false
jerk events. `Driver-4` (also from the same "Driver-N" sub-collection,
though less severely affected) shows a similar, smaller effect. Practical
takeaway: the event list is informative and did partially deliver on its
purpose for `Day-4E3`, but jerk-event counts specifically should not be
trusted as comparable across trips from the "Driver-N" sub-collection
without further cleanup of that batch-timestamp issue - flagged in Known
Limitations rather than silently patched further, since this is now the
second layer (after the classifier) to run into this dataset's data-quality
issues.

## Usage

```python
import pandas as pd
from star_scorer import score_trip

# sensor_df needs columns AccX, AccY, AccZ, GyroX, GyroY, GyroZ, Timestamp,
# ordered by time (sorted by Timestamp if present)
sensor_df = pd.read_csv("some_trip.csv")
result = score_trip(sensor_df)
# {
#   "star_rating": {"predicted_class": "Normal", "confidence": 0.897,
#                    "stars": 5, "raw_features": {"AccMag_std": 0.135, ...}},
#   "events": {"list": [{"type": "sharp_turn", "timestamp": 12345.0,
#                         "severity": "moderate", "value": 18.42}, ...],
#              "summary": "4 sharp turns, 2 harsh braking events detected"}
# }
```

`StarScorer` (the class `score_trip` wraps) loads the model once and can be
reused across multiple `.score(sensor_df)` calls without re-reading the
pickle each time. `event_detector.detect_events(sensor_df)` and
`summarize_events(events)` can also be called standalone, independent of the
classifier.

## Known limitations

- 20 total trips is a small dataset for a 3-class problem; both the
  session-level split (14/6) and the labels themselves (rule-based, not
  verified ground truth) should be revisited if more data becomes
  available.
- The classifier reliably separates Normal from not-Normal, but not
  Aggressive from Risky - treat the 2-vs-3-star boundary as low confidence
  until that's fixed.
- The "Driver-N" sub-collection's batched/duplicate timestamps inflate
  jerk-event counts for at least `Driver-6` and, to a lesser extent,
  `Driver-4`. A more thorough fix (e.g. deduplicating or resampling to a
  fixed-rate grid per trip before computing jerk) is worth doing before
  relying on jerk-event counts across the full dataset.
- The "dominant axis" proxy for direction of travel (used for harsh
  braking/rapid acceleration) is a per-trip heuristic, not true vehicle
  heading - it can misattribute a strong lateral (cornering) acceleration
  as if it were longitudinal if cornering dominates a particular trip's
  dynamic variance more than braking/accelerating does.
