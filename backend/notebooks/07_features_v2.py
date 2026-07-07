"""Feature engineering for the session-based dataset (adapts 02_features.py).

Same derived features as before - resultant acceleration/gyro magnitude,
jerk, and rolling window stats - but windows are now scoped by session_id
(one id per trip) instead of the old dataset's same-class contiguous block,
since each session here is a real, distinct recording.

Windowing: this dataset's Milliseconds counter is a reliable, continuously
increasing per-trip clock (~10ms between samples, unlike the old dataset's
unusable Timestamp column), so a real time-based window would be possible
here. A 10-row window is kept anyway for consistency with 02_features.py -
at ~10ms/row that's roughly a 100ms window, which is fine at this sampling
rate. Rolling stats and jerk are computed within each session_id only, so
nothing crosses a trip boundary.
"""

import pandas as pd

PROCESSED_DIR = "data/processed"
WINDOW = 10


def engineer(df):
    df = df.copy()

    df["AccMag"] = (df["AccX"] ** 2 + df["AccY"] ** 2 + df["AccZ"] ** 2) ** 0.5
    df["GyroMag"] = (df["GyroX"] ** 2 + df["GyroY"] ** 2 + df["GyroZ"] ** 2) ** 0.5

    grouped = df.groupby("session_id")

    for col in ["AccX", "AccY", "AccZ", "AccMag"]:
        jerk_col = col.replace("Acc", "Jerk") if col != "AccMag" else "JerkMag"
        df[jerk_col] = grouped[col].diff().fillna(0.0)

    for col in ["AccMag", "GyroMag"]:
        roll = grouped[col].rolling(window=WINDOW, min_periods=1)
        df[f"{col}_roll_mean"] = roll.mean().reset_index(level=0, drop=True)
        df[f"{col}_roll_std"] = roll.std().reset_index(level=0, drop=True).fillna(0.0)
        df[f"{col}_roll_max"] = roll.max().reset_index(level=0, drop=True)

    return df


def main():
    train = pd.read_csv(f"{PROCESSED_DIR}/train_sessions_raw.csv")
    test = pd.read_csv(f"{PROCESSED_DIR}/test_sessions_raw.csv")

    train_feat = engineer(train)
    test_feat = engineer(test)

    train_out = f"{PROCESSED_DIR}/train_features_v2.csv"
    test_out = f"{PROCESSED_DIR}/test_features_v2.csv"
    train_feat.to_csv(train_out, index=False)
    test_feat.to_csv(test_out, index=False)

    print(f"Saved {train_out} ({train_feat.shape[0]} rows, {train_feat.shape[1]} cols)")
    print(f"Saved {test_out} ({test_feat.shape[0]} rows, {test_feat.shape[1]} cols)")
    print("\nNew feature columns:")
    new_cols = [c for c in train_feat.columns if c not in train.columns]
    print(new_cols)
    print("\nNaN check:", train_feat.isna().sum().sum(), "train,", test_feat.isna().sum().sum(), "test")


if __name__ == "__main__":
    main()
