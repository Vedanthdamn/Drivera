"""Load the new "Driver Behavior Detection Using Smartphone" dataset (Mendeley
9vr83n7z5j) and build a session-level combined dataset for Drivera.

Why this replaces the old dataset: the old outofskills/driving-behavior
dataset had exactly one recording session per class, so no model could
learn a generalizable pattern (see backend/notebooks/README.md). This
dataset has many independent trips, which is what was actually missing.

Dataset structure (verified by extracting and inspecting the archive, and by
cross-checking the dataset's companion paper - Wawage, Data in Brief 2022,
PMC8914310 - since the folder-naming convention isn't documented in the
zip itself):

  data/raw/Daywise data/Day-<N><S|R|E...>/Accelerometer.csv, Gyroscope.csv, ...
  data/raw/Driver-<N>/Accelerometer.csv, Gyroscope.csv, Pressure.csv

"Daywise data" covers a 2-way daily commute: S = outbound ("start") trip,
R = return trip - this is trip *direction*, not a behavior label. A few
extra "E"/"E1"/"E2"/"E3" folders on Day-3 and Day-4 are undocumented.
"Driver-1".."Driver-7" is a separate, earlier data collection (different
dates), one continuous trip per folder. Two Daywise trips (Day-2R, Day-6R)
have no Gyroscope.csv at all and are skipped.

Critically, the dataset ships with NO ground-truth Normal/Aggressive/Risky
labels anywhere (confirmed against the companion paper - it explicitly
describes this as a raw dataset for others to build classification on top
of). So Class here is NOT read from folder names; it is derived per-session
by rule-based thresholding on the sensor data itself (see label_sessions()
below). This is a heuristic, not verified ground truth, and is documented as
such throughout.

Sensor alignment: within a trip, Accelerometer.csv and Gyroscope.csv are
sampled independently (different row counts for the same trip) at roughly
100Hz each. The per-row "Timestamp" column is only minute-resolution: the
real clock is "Milliseconds", a continuously increasing elapsed-time counter
since the start of the trip recording. Accel and gyro are aligned with
pandas merge_asof on Milliseconds (nearest, 25ms tolerance - empirically
gives a 100% match rate against a ~10ms sample interval).
"""

import os

import numpy as np
import pandas as pd

RAW_DIR = "data/raw"
PROCESSED_DIR = "data/processed"
MERGE_TOLERANCE_MS = 25
MIN_SESSION_ROWS = 200

DAYWISE_DIR = f"{RAW_DIR}/Daywise data"


def discover_trips():
    """Return {session_id: (accel_path, gyro_path)} for every trip that has both files."""
    trips = {}
    skipped = []

    if os.path.isdir(DAYWISE_DIR):
        for name in sorted(os.listdir(DAYWISE_DIR)):
            trip_dir = f"{DAYWISE_DIR}/{name}"
            if not os.path.isdir(trip_dir):
                continue
            accel_path = f"{trip_dir}/Accelerometer.csv"
            gyro_path = f"{trip_dir}/Gyroscope.csv"
            if os.path.exists(accel_path) and os.path.exists(gyro_path):
                trips[name] = (accel_path, gyro_path)
            else:
                skipped.append(name)

    for name in sorted(os.listdir(RAW_DIR)):
        if not name.startswith("Driver-"):
            continue
        trip_dir = f"{RAW_DIR}/{name}"
        if not os.path.isdir(trip_dir):
            continue
        accel_path = f"{trip_dir}/Accelerometer.csv"
        gyro_path = f"{trip_dir}/Gyroscope.csv"
        if os.path.exists(accel_path) and os.path.exists(gyro_path):
            trips[name] = (accel_path, gyro_path)
        else:
            skipped.append(name)

    return trips, skipped


def load_trip(session_id, accel_path, gyro_path):
    accel = pd.read_csv(accel_path, usecols=["Milliseconds", "X", "Y", "Z"])
    accel = accel.rename(columns={"X": "AccX", "Y": "AccY", "Z": "AccZ"})
    accel = accel.dropna(subset=["Milliseconds"])
    accel["Milliseconds"] = accel["Milliseconds"].astype("float64")
    accel = accel.sort_values("Milliseconds").reset_index(drop=True)

    gyro = pd.read_csv(gyro_path, usecols=["Milliseconds", "X", "Y", "Z"])
    gyro = gyro.rename(columns={"X": "GyroX", "Y": "GyroY", "Z": "GyroZ"})
    gyro = gyro.dropna(subset=["Milliseconds"])
    gyro["Milliseconds"] = gyro["Milliseconds"].astype("float64")
    gyro = gyro.sort_values("Milliseconds").reset_index(drop=True)

    merged = pd.merge_asof(
        accel, gyro, on="Milliseconds", direction="nearest", tolerance=MERGE_TOLERANCE_MS
    )
    n_before = len(merged)
    merged = merged.dropna(subset=["GyroX", "GyroY", "GyroZ"]).reset_index(drop=True)
    n_dropped = n_before - len(merged)

    merged["session_id"] = session_id
    merged = merged.rename(columns={"Milliseconds": "Timestamp"})
    return merged, n_dropped, n_before


def compute_session_stats(df):
    """One row of aggressiveness-related stats per session_id."""
    rows = []
    for session_id, g in df.groupby("session_id"):
        g = g.sort_values("Timestamp")
        acc_mag = np.sqrt(g["AccX"] ** 2 + g["AccY"] ** 2 + g["AccZ"] ** 2)
        gyro_mag = np.sqrt(g["GyroX"] ** 2 + g["GyroY"] ** 2 + g["GyroZ"] ** 2)
        jerk = acc_mag.diff().dropna()

        rows.append(
            {
                "session_id": session_id,
                "accmag_std": acc_mag.std(),
                "gyromag_std": gyro_mag.std(),
                "gyromag_p95": gyro_mag.quantile(0.95),
                "jerk_p95": jerk.abs().quantile(0.95),
            }
        )
    return pd.DataFrame(rows).set_index("session_id")


def label_sessions(session_stats):
    """Derive a Normal/Aggressive/Risky label per session via rule-based
    thresholding on relative aggressiveness, since the dataset has no
    ground-truth labels.

    Method: z-score each of 4 session-level aggressiveness indicators across
    all sessions, average them into one composite risk_score, then split
    sessions into equal thirds by that score (bottom third = Normal, middle
    third = Aggressive, top third = Risky). This is a heuristic ranking, not
    verified ground truth - documented here and in the README.
    """
    z = (session_stats - session_stats.mean()) / session_stats.std()
    risk_score = z.mean(axis=1)

    ranked = risk_score.sort_values()
    n = len(ranked)
    thresholds = [n // 3, 2 * n // 3]

    labels = pd.Series(index=ranked.index, dtype=object)
    labels.iloc[: thresholds[0]] = "Normal"
    labels.iloc[thresholds[0] : thresholds[1]] = "Aggressive"
    labels.iloc[thresholds[1] :] = "Risky"

    result = session_stats.copy()
    result["risk_score"] = risk_score
    result["Class"] = labels
    return result.sort_values("risk_score")


def main():
    os.makedirs(PROCESSED_DIR, exist_ok=True)

    trips, skipped = discover_trips()
    print(f"Discovered {len(trips)} usable trips (both Accelerometer.csv and Gyroscope.csv present).")
    if skipped:
        print(f"Skipped {len(skipped)} folders missing one of the two sensor files: {skipped}")

    all_frames = []
    tiny_sessions = []
    for session_id, (accel_path, gyro_path) in trips.items():
        merged, n_dropped, n_before = load_trip(session_id, accel_path, gyro_path)
        pct_dropped = 100 * n_dropped / n_before if n_before else 0
        print(
            f"  {session_id:<12} accel/gyro aligned: {len(merged)} rows "
            f"({n_dropped} dropped, no gyro match within {MERGE_TOLERANCE_MS}ms, {pct_dropped:.2f}%)"
        )
        if len(merged) < MIN_SESSION_ROWS:
            tiny_sessions.append((session_id, len(merged)))
            continue
        all_frames.append(merged)

    if tiny_sessions:
        print(
            f"\nExcluding {len(tiny_sessions)} session(s) with fewer than "
            f"{MIN_SESSION_ROWS} aligned rows (essentially empty/corrupt recordings): {tiny_sessions}"
        )

    combined = pd.concat(all_frames, ignore_index=True)

    session_stats = compute_session_stats(combined)
    labeled_stats = label_sessions(session_stats)

    print("\nDerived session labels (ranked by composite risk_score, low to high):")
    print(labeled_stats.round(3).to_string())

    combined = combined.merge(
        labeled_stats["Class"], left_on="session_id", right_index=True
    )

    print("\nSessions per class:")
    print(combined.groupby("Class")["session_id"].nunique().reindex(["Normal", "Aggressive", "Risky"]))

    print("\nRows per class:")
    print(combined.groupby("Class").size().reindex(["Normal", "Aggressive", "Risky"]))

    out_cols = ["session_id", "Class", "Timestamp", "AccX", "AccY", "AccZ", "GyroX", "GyroY", "GyroZ"]
    combined = combined[out_cols].sort_values(["session_id", "Timestamp"]).reset_index(drop=True)

    out_path = f"{PROCESSED_DIR}/combined_sessions.csv"
    combined.to_csv(out_path, index=False)
    print(f"\nSaved {out_path} ({len(combined)} rows, {combined['session_id'].nunique()} sessions)")


if __name__ == "__main__":
    main()
