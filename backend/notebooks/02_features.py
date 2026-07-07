"""Feature engineering for the Drivera driving-behavior dataset.

Adds resultant acceleration/gyro magnitude, jerk, and rolling window stats,
then saves the engineered train/test sets to data/processed/.

Windowing decision
-------------------
`Timestamp` in this dataset is not a clean, evenly-spaced clock: consecutive
row-to-row diffs are mostly 0 or 1 (with rare large jumps), so it can't be
trusted as a real sampling-rate reference and dividing by it for jerk would
produce division-by-zero or wildly inconsistent scales. Row order is still
reliable, so windows are defined by row count (10 consecutive samples) rather
than by a time span.

Each file (train, test) is also just three long contiguous recordings, one
per class (SLOW, then AGGRESSIVE/NORMAL, then the next), not shuffled
individual events. Rolling stats and jerk are therefore computed within each
contiguous same-class block (grouped by a block id derived from consecutive
Class values) so no window or diff ever mixes rows from two different classes
or recording sessions.
"""

import pandas as pd

RAW_DIR = "data/raw"
PROCESSED_DIR = "data/processed"
WINDOW = 10


def add_block_id(df):
    return (df["Class"] != df["Class"].shift()).cumsum()


def engineer(df):
    df = df.copy()
    df["block"] = add_block_id(df)

    df["AccMag"] = (df["AccX"] ** 2 + df["AccY"] ** 2 + df["AccZ"] ** 2) ** 0.5
    df["GyroMag"] = (df["GyroX"] ** 2 + df["GyroY"] ** 2 + df["GyroZ"] ** 2) ** 0.5

    grouped = df.groupby("block")

    # Jerk: row-to-row rate of change of acceleration, per axis and magnitude.
    # First row of each block has no prior sample, so jerk is set to 0 there.
    for col in ["AccX", "AccY", "AccZ", "AccMag"]:
        jerk_col = col.replace("Acc", "Jerk") if col != "AccMag" else "JerkMag"
        df[jerk_col] = grouped[col].diff().fillna(0.0)

    # Rolling stats (10-row window, block-scoped, min_periods=1 to avoid NaNs
    # at the start of each block).
    for col in ["AccMag", "GyroMag"]:
        roll = grouped[col].rolling(window=WINDOW, min_periods=1)
        df[f"{col}_roll_mean"] = roll.mean().reset_index(level=0, drop=True)
        df[f"{col}_roll_std"] = roll.std().reset_index(level=0, drop=True).fillna(0.0)
        df[f"{col}_roll_max"] = roll.max().reset_index(level=0, drop=True)

    df = df.drop(columns=["block"])
    return df


def main():
    import os
    os.makedirs(PROCESSED_DIR, exist_ok=True)

    train = pd.read_csv(f"{RAW_DIR}/train_motion_data.csv")
    test = pd.read_csv(f"{RAW_DIR}/test_motion_data.csv")

    train_feat = engineer(train)
    test_feat = engineer(test)

    train_out = f"{PROCESSED_DIR}/train_features.csv"
    test_out = f"{PROCESSED_DIR}/test_features.csv"
    train_feat.to_csv(train_out, index=False)
    test_feat.to_csv(test_out, index=False)

    print(f"Saved {train_out} ({train_feat.shape[0]} rows, {train_feat.shape[1]} cols)")
    print(f"Saved {test_out} ({test_feat.shape[0]} rows, {test_feat.shape[1]} cols)")
    print("\nNew feature columns:")
    new_cols = [c for c in train_feat.columns if c not in train.columns]
    print(new_cols)


if __name__ == "__main__":
    main()
