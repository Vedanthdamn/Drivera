"""Train a session-level classifier: one training example per trip.

Loads session_features.csv (20 trips, one row each), does a 70/30
session-level train/test split (stratified by Class), trains RandomForest
and XGBoost on the aggregate features, and saves the better one.

Caveat worth keeping in view: with only 20 sessions total, a 70/30 split
means roughly 14 train / 6 test. Test accuracy will be quantized in steps of
1/6 (~16.7%) and per-class F1 on 2 examples per class is inherently noisy -
this is a real result, not a rounding issue, but it should be read as a
small-sample signal rather than a precise estimate.
"""

import json
import pickle

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

PROCESSED_DIR = "data/processed"
MODELS_DIR = "backend/models"

NON_FEATURE_COLS = ["session_id", "Class", "n_rows"]
CLASSES = ["Normal", "Aggressive", "Risky"]
ROW_LEVEL_BASELINE_ACCURACY = 0.3547
SAVE_THRESHOLD = 0.65


def evaluate(name, y_true, y_pred):
    accuracy = accuracy_score(y_true, y_pred)
    f1_per_class = f1_score(y_true, y_pred, labels=CLASSES, average=None, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES)

    print(f"\n=== {name} ===")
    print(f"Test accuracy: {accuracy:.4f}  ({int(round(accuracy * len(y_true)))}/{len(y_true)} correct)")
    print("Per-class F1:")
    for cls, f1 in zip(CLASSES, f1_per_class):
        print(f"  {cls:<12} {f1:.4f}")
    print("\nFull classification report:")
    print(classification_report(y_true, y_pred, labels=CLASSES, digits=4, zero_division=0))
    print("Confusion matrix (rows=true, cols=predicted):")
    print(f"{'':<12}" + "".join(f"{c:>12}" for c in CLASSES))
    for cls, row in zip(CLASSES, cm):
        print(f"{cls:<12}" + "".join(f"{v:>12}" for v in row))

    return accuracy


def main():
    import os
    os.makedirs(MODELS_DIR, exist_ok=True)

    df = pd.read_csv(f"{PROCESSED_DIR}/session_features.csv")
    feature_cols = [c for c in df.columns if c not in NON_FEATURE_COLS]

    train_df, test_df = train_test_split(
        df, test_size=0.3, stratify=df["Class"], random_state=42
    )
    print(f"Session-level split: {len(train_df)} train, {len(test_df)} test")
    print("\nTrain sessions per class:")
    print(train_df["Class"].value_counts().reindex(CLASSES).to_string())
    print("\nTest sessions per class:")
    print(test_df["Class"].value_counts().reindex(CLASSES).to_string())
    print(f"\nTest session_ids: {sorted(test_df['session_id'].tolist())}")

    X_train, y_train = train_df[feature_cols], train_df["Class"]
    X_test, y_test = test_df[feature_cols], test_df["Class"]

    rf = RandomForestClassifier(
        n_estimators=300, min_samples_leaf=1, max_depth=5, random_state=42, n_jobs=-1
    )
    rf.fit(X_train, y_train)
    rf_acc = evaluate("RandomForest, session-level (one row per trip)", y_test, rf.predict(X_test))

    label_enc = LabelEncoder().fit(CLASSES)
    xgb = XGBClassifier(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.1,
        random_state=42,
        eval_metric="mlogloss",
    )
    xgb.fit(X_train, label_enc.transform(y_train))
    xgb_pred = label_enc.inverse_transform(xgb.predict(X_test))
    xgb_acc = evaluate("XGBoost, session-level (one row per trip)", y_test, xgb_pred)

    print("\n\n########## SUMMARY ##########")
    print(f"Row-level classifier (35 features x ~1.4M rows): {ROW_LEVEL_BASELINE_ACCURACY:.4f}")
    print(f"Session-level, RandomForest (17 features x 20 trips): {rf_acc:.4f}")
    print(f"Session-level, XGBoost (17 features x 20 trips):      {xgb_acc:.4f}")

    best_name, best_model, best_acc = max(
        [("RandomForest", rf, rf_acc), ("XGBoost", xgb, xgb_acc)], key=lambda t: t[2]
    )

    if best_acc >= SAVE_THRESHOLD:
        print(f"\n{best_name} reached {best_acc:.4f} >= {SAVE_THRESHOLD}. Saving as the session classifier.")
    else:
        print(f"\n{best_name} at {best_acc:.4f} did not reach {SAVE_THRESHOLD}, saving it anyway as the")
        print("session-level candidate model (Step 3 needs a model file to build the scorer against) -")
        print("but this is below the target and should be read as weak given the very small test set.")

    with open(f"{MODELS_DIR}/session_classifier.pkl", "wb") as f:
        pickle.dump(best_model, f)
    with open(f"{MODELS_DIR}/session_feature_schema.json", "w") as f:
        json.dump(
            {
                "feature_columns": feature_cols,
                "classes": CLASSES,
                "model_type": best_name,
                "test_accuracy": round(best_acc, 4),
                "n_train_sessions": len(train_df),
                "n_test_sessions": len(test_df),
                "dataset": "Driver Behavior Detection Using Smartphone (Mendeley 9vr83n7z5j), session-level aggregate features, rule-based Normal/Aggressive/Risky labels",
            },
            f,
            indent=2,
        )
    print(f"Saved {MODELS_DIR}/session_classifier.pkl and session_feature_schema.json")


if __name__ == "__main__":
    main()
