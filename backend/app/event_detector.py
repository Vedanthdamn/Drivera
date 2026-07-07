"""Lightweight, purely rule-based driving-event detector.

Complements the session classifier's star rating with a list of discrete,
physically-explainable events (harsh braking, rapid acceleration, sharp
turns, excessive jerk). No training data or labels involved - just physics
thresholds on the raw sensor values, applied directly to a trip's raw
Accelerometer/Gyroscope data. See backend/app/README.md for the full
reasoning behind every constant below and the data-quality issues that
shaped this implementation.

Threshold sources (see README for full citations):
- Harsh braking / rapid acceleration bands are set from the range commonly
  cited in telematics and naturalistic-driving-study literature: mild
  ~0.3g, moderate ~0.5g (naturalistic-driving "hard braking" cutoff),
  severe ~0.7g (near max tire-limited deceleration).
- Sharp turn bands are set from vehicle-dynamics/ESC literature: normal
  driving is under ~5 deg/s, sharp turns run ~10-20 deg/s, and stability
  control systems typically intervene above ~30 deg/s.
- Jerk bands are scaled up from ISO 22179's adaptive-cruise-control comfort
  jerk bound (~2.5-5 m/s^3) - real human harsh-driving jerk is expected to
  exceed automated-comfort limits by a integer multiple.

Two dataset-specific calibration decisions, both empirically verified (not
guessed) against this project's actual data - see README:
- The Mendeley dataset's own paper labels gyroscope units as degrees/second,
  but the raw values are physically implausible at that scale for real
  driving (99.9th percentile of resultant gyro magnitude is ~2.5 "deg/s").
  Android's gyroscope sensor API returns rad/s by default; treating the raw
  values as rad/s and converting to deg/s (x57.2958) produces a spike
  distribution that matches the literature's normal/sharp-turn/emergency
  bands almost exactly. This module therefore treats the raw gyro columns
  as rad/s.
- Raw AccX/Y/Z is dominated by gravity plus the phone's mounting
  orientation (resultant magnitude sits around 9.6-10.6 m/s^2 at rest, not
  near 0), and that offset varies by session/mount. "Dynamic" acceleration
  is computed per trip by subtracting that trip's own median AccX/Y/Z
  (an estimate of its gravity + mounting-offset baseline) before any
  threshold is applied.
"""

import numpy as np
import pandas as pd

RAD_TO_DEG = 57.29577951308232

# Harsh braking / rapid acceleration thresholds, m/s^2, applied to the
# dynamic (gravity-removed) acceleration on a trip's dominant motion axis.
ACCEL_MILD_MS2 = 3.0      # ~0.3g - commonly cited telematics/fleet "harsh event" entry threshold
ACCEL_MODERATE_MS2 = 5.0  # ~0.5g - naturalistic driving studies' "hard braking" cutoff (~0.45-0.5g)
ACCEL_SEVERE_MS2 = 7.0    # ~0.7g - upper end of cited severe/panic-braking range

# Sharp turn thresholds, deg/s, applied to resultant gyro magnitude
# (resultant, not a single raw axis, since phone mounting orientation is
# inconsistent across sessions - see README).
TURN_MILD_DEGS = 15.0      # edge of the commonly cited "sharp turn at city speeds" band (10-20 deg/s)
TURN_MODERATE_DEGS = 25.0
TURN_SEVERE_DEGS = 35.0    # at/above the ~30 deg/s band where ESC systems typically intervene

# Excessive jerk thresholds, m/s^3, applied to the rate of change of dynamic
# acceleration magnitude.
JERK_MILD_MS3 = 5.0        # ~1-2x ISO 22179's adaptive-cruise-control comfort jerk bound (2.5-5 m/s^3)
JERK_MODERATE_MS3 = 10.0
JERK_SEVERE_MS3 = 20.0

# Below this real elapsed time between consecutive samples, jerk is left
# undefined rather than computed - a large fraction of this dataset's rows
# share an identical millisecond timestamp (sensor batching in the logging
# app), and dividing by a near-zero dt produces spurious, physically
# meaningless jerk spikes rather than real signal.
MIN_RELIABLE_DT_S = 0.005

# Events within this many milliseconds of each other are treated as the
# same physical event rather than double-counted.
EVENT_MERGE_WINDOW_MS = 500

REQUIRED_COLUMNS = ["AccX", "AccY", "AccZ", "GyroX", "GyroY", "GyroZ", "Timestamp"]


def _dynamic_acceleration(df):
    """Gravity/mounting-offset-removed acceleration, plus the session's
    dominant motion axis (the axis with the largest dynamic variance - a
    lightweight proxy for the vehicle's primary direction of travel, since
    true heading isn't available without additional sensor fusion)."""
    baseline = df[["AccX", "AccY", "AccZ"]].median()
    dyn = df[["AccX", "AccY", "AccZ"]] - baseline
    dyn.columns = ["DynAccX", "DynAccY", "DynAccZ"]
    primary_axis = dyn.std().idxmax()
    dyn_mag = np.sqrt(dyn["DynAccX"] ** 2 + dyn["DynAccY"] ** 2 + dyn["DynAccZ"] ** 2)
    return dyn, primary_axis, dyn_mag


def _severity(abs_value, mild, moderate, severe):
    if abs_value >= severe:
        return "severe"
    if abs_value >= moderate:
        return "moderate"
    if abs_value >= mild:
        return "mild"
    return None


def _extract_events(timestamps, signal, event_type, mild, moderate, severe):
    """Collapse every run of consecutive threshold-crossing samples (merged
    across small time gaps) into one discrete event, keyed on its peak
    value."""
    valid = signal.notna()
    above = valid & (signal.abs() >= mild)
    if not above.any():
        return []

    ts = timestamps.to_numpy()
    idx = np.where(above.to_numpy())[0]
    breaks = np.where(np.diff(ts[idx]) > EVENT_MERGE_WINDOW_MS)[0] + 1
    groups = np.split(idx, breaks)

    events = []
    for group in groups:
        values = signal.to_numpy()[group]
        peak_pos = group[np.argmax(np.abs(values))]
        peak_value = float(signal.to_numpy()[peak_pos])
        events.append(
            {
                "type": event_type,
                "timestamp": float(ts[peak_pos]),
                "severity": _severity(abs(peak_value), mild, moderate, severe),
                "value": round(peak_value, 4),
            }
        )
    return events


def detect_events(sensor_df):
    """Detect harsh braking, rapid acceleration, sharp turn, and excessive
    jerk events in a trip's raw sensor data.

    sensor_df must have columns AccX, AccY, AccZ, GyroX, GyroY, GyroZ,
    Timestamp (milliseconds, monotonically increasing within the trip).
    Returns a list of event dicts sorted by timestamp, each with keys:
    type, timestamp, severity, value.
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in sensor_df.columns]
    if missing:
        raise ValueError(f"sensor_df is missing required columns: {missing}")

    df = sensor_df.sort_values("Timestamp").reset_index(drop=True)

    dyn, primary_axis, dyn_mag = _dynamic_acceleration(df)
    longitudinal = dyn[primary_axis]
    gyro_mag_degs = (
        np.sqrt(df["GyroX"] ** 2 + df["GyroY"] ** 2 + df["GyroZ"] ** 2) * RAD_TO_DEG
    )

    dt = df["Timestamp"].diff() / 1000.0
    jerk = (dyn_mag.diff() / dt).where(dt >= MIN_RELIABLE_DT_S)

    events = []
    events += _extract_events(
        df["Timestamp"], longitudinal.clip(upper=0), "harsh_braking",
        ACCEL_MILD_MS2, ACCEL_MODERATE_MS2, ACCEL_SEVERE_MS2,
    )
    events += _extract_events(
        df["Timestamp"], longitudinal.clip(lower=0), "rapid_acceleration",
        ACCEL_MILD_MS2, ACCEL_MODERATE_MS2, ACCEL_SEVERE_MS2,
    )
    events += _extract_events(
        df["Timestamp"], gyro_mag_degs, "sharp_turn",
        TURN_MILD_DEGS, TURN_MODERATE_DEGS, TURN_SEVERE_DEGS,
    )
    events += _extract_events(
        df["Timestamp"], jerk, "excessive_jerk",
        JERK_MILD_MS3, JERK_MODERATE_MS3, JERK_SEVERE_MS3,
    )

    events.sort(key=lambda e: e["timestamp"])
    return events


def summarize_events(events):
    """Short human-readable summary, e.g. '3 harsh braking events, 1 sharp
    turn detected'. Returns 'No events detected' if the list is empty."""
    if not events:
        return "No events detected"

    counts = {}
    for e in events:
        counts[e["type"]] = counts.get(e["type"], 0) + 1

    labels = {
        "harsh_braking": "harsh braking event",
        "rapid_acceleration": "rapid acceleration event",
        "sharp_turn": "sharp turn",
        "excessive_jerk": "excessive jerk event",
    }

    parts = []
    for event_type, count in counts.items():
        label = labels[event_type]
        if count != 1:
            label += "s"
        parts.append(f"{count} {label}")

    return ", ".join(parts) + " detected"
