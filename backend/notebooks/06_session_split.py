"""Session-aware train/test split for the new dataset.

Splits by whole session_id (an entire trip goes to either train or test,
never both) rather than by row. This is the correct way to measure
generalization now that the dataset actually has multiple independent
sessions per class - the old dataset's fatal flaw was having exactly one
session per class, which made a row-level split meaningless (train and test
rows came from the same recording).

Holds out roughly 20-25% of sessions per class for test. With only 6-7
sessions per class the exact percentage can't be hit precisely; the script
reports the actual count and percentage achieved per class.
"""

import json

import pandas as pd

PROCESSED_DIR = "data/processed"
CLASSES = ["Normal", "Aggressive", "Risky"]
RANDOM_STATE = 42

# Number of sessions to hold out for test, per class (~20-25% of each class's
# session count, rounded to a whole number of sessions - see README for the
# per-class counts this was chosen against).
TEST_SESSIONS_PER_CLASS = {"Normal": 1, "Aggressive": 2, "Risky": 2}


def main():
    df = pd.read_csv(f"{PROCESSED_DIR}/combined_sessions.csv")

    session_classes = df.groupby("session_id")["Class"].first()

    test_session_ids = []
    for cls in CLASSES:
        sessions = session_classes[session_classes == cls].index.tolist()
        n_test = TEST_SESSIONS_PER_CLASS[cls]
        test_pick = (
            pd.Series(sessions)
            .sample(n=n_test, random_state=RANDOM_STATE)
            .tolist()
        )
        test_session_ids.extend(test_pick)

    train_session_ids = [s for s in session_classes.index if s not in test_session_ids]

    print("Session split (test sessions chosen randomly per class, seed=42):\n")
    print(f"{'Class':<12} {'train sessions':>15} {'test sessions':>15} {'test %':>10}")
    for cls in CLASSES:
        n_total = (session_classes == cls).sum()
        n_test = TEST_SESSIONS_PER_CLASS[cls]
        n_train = n_total - n_test
        print(f"{cls:<12} {n_train:>15} {n_test:>15} {100*n_test/n_total:>9.1f}%")

    print(f"\nTest session_ids: {sorted(test_session_ids)}")
    print(f"Train session_ids: {sorted(train_session_ids)}")

    train_df = df[df["session_id"].isin(train_session_ids)].reset_index(drop=True)
    test_df = df[df["session_id"].isin(test_session_ids)].reset_index(drop=True)

    print(f"\nTrain rows: {len(train_df)}  Test rows: {len(test_df)}")
    print("\nTrain rows per class:")
    print(train_df.groupby("Class").size().reindex(CLASSES))
    print("\nTest rows per class:")
    print(test_df.groupby("Class").size().reindex(CLASSES))

    train_df.to_csv(f"{PROCESSED_DIR}/train_sessions_raw.csv", index=False)
    test_df.to_csv(f"{PROCESSED_DIR}/test_sessions_raw.csv", index=False)

    with open(f"{PROCESSED_DIR}/session_split.json", "w") as f:
        json.dump(
            {"train_session_ids": sorted(train_session_ids), "test_session_ids": sorted(test_session_ids)},
            f,
            indent=2,
        )

    print(f"\nSaved {PROCESSED_DIR}/train_sessions_raw.csv, test_sessions_raw.csv, session_split.json")


if __name__ == "__main__":
    main()
