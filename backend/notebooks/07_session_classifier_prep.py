"""Prepare a session-level dataset for the session-level classifier.

Strategy shift from the row-level classifier (08_train_model_v2.py, 35.47%
test accuracy): instead of predicting Class per row, aggregate each trip
into ONE row of summary statistics and predict Class per trip. This removes
the row-vs-whole-session label mismatch that was flagged as a likely cause
of the row-level model's poor generalization - a trip's label was a
whole-session aggregate rank, but the model was asked to reproduce it from
individual rows that don't each carry that whole-trip signal.

Labels: reuses the Class already assigned per session_id in
data/processed/combined_sessions.csv (05_load_new_dataset.py's rule-based
composite risk-score ranking - std/percentile of acceleration, gyro, and
jerk, z-scored across sessions and split into equal thirds). This is a
deliberate choice over the alternative of labeling by the S/R/E folder-name
suffix: S/R is trip direction (outbound/return), not a behavior category -
confirmed against the dataset's companion paper in the prior session - so
that mapping would train the model to detect commute leg/time-of-day rather
than driving behavior. See backend/notebooks/README.md for the full
reasoning.
"""

import numpy as np
import pandas as pd

PROCESSED_DIR = "data/processed"
CLASSES = ["Normal", "Aggressive", "Risky"]


def compute_trip_features(g):
    g = g.sort_values("Timestamp")
    acc_mag = np.sqrt(g["AccX"] ** 2 + g["AccY"] ** 2 + g["AccZ"] ** 2)
    gyro_mag = np.sqrt(g["GyroX"] ** 2 + g["GyroY"] ** 2 + g["GyroZ"] ** 2)
    jerk = acc_mag.diff().dropna().abs()

    return {
        "n_rows": len(g),
        "AccX_mean": g["AccX"].mean(),
        "AccY_mean": g["AccY"].mean(),
        "AccZ_mean": g["AccZ"].mean(),
        "AccMag_mean": acc_mag.mean(),
        "AccMag_max": acc_mag.max(),
        "AccMag_var": acc_mag.var(),
        "AccMag_std": acc_mag.std(),
        "GyroX_mean": g["GyroX"].mean(),
        "GyroY_mean": g["GyroY"].mean(),
        "GyroZ_mean": g["GyroZ"].mean(),
        "GyroMag_mean": gyro_mag.mean(),
        "GyroMag_max": gyro_mag.max(),
        "GyroMag_var": gyro_mag.var(),
        "GyroMag_std": gyro_mag.std(),
        "Jerk_mean": jerk.mean(),
        "Jerk_max": jerk.max(),
        "Jerk_std": jerk.std(),
    }


def main():
    df = pd.read_csv(f"{PROCESSED_DIR}/combined_sessions.csv")

    rows = []
    for session_id, g in df.groupby("session_id"):
        feats = compute_trip_features(g)
        feats["session_id"] = session_id
        feats["Class"] = g["Class"].iloc[0]
        rows.append(feats)

    session_df = pd.DataFrame(rows)
    col_order = ["session_id"] + [c for c in session_df.columns if c not in ("session_id", "Class")] + ["Class"]
    session_df = session_df[col_order].sort_values("session_id").reset_index(drop=True)

    print(f"Built session-level dataset: {len(session_df)} trips, {session_df.shape[1] - 2} feature columns")
    print("\nTrips per class:")
    counts = session_df["Class"].value_counts().reindex(CLASSES)
    print(counts.to_string())
    print(f"\nTotal: {len(session_df)}")

    print("\nFull session feature table:")
    print(session_df.drop(columns=["n_rows"]).round(3).to_string(index=False))

    out_path = f"{PROCESSED_DIR}/session_features.csv"
    session_df.to_csv(out_path, index=False)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
