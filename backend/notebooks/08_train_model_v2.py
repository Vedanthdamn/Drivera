"""Train and evaluate a driving-behavior classifier on the new session-based
dataset. Compares against the old dataset's 48.96% baseline.
"""

import json
import pickle

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

PROCESSED_DIR = "data/processed"
MODELS_DIR = "backend/models"

NON_FEATURE_COLS = ["session_id", "Class", "Timestamp"]
CLASSES = ["Normal", "Aggressive", "Risky"]
OLD_BASELINE_ACCURACY = 0.4896
SAVE_THRESHOLD = 0.65


def evaluate(name, y_true, y_pred):
    accuracy = accuracy_score(y_true, y_pred)
    f1_per_class = f1_score(y_true, y_pred, labels=CLASSES, average=None)
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES)

    print(f"\n=== {name} ===")
    print(f"Test accuracy: {accuracy:.4f}  (old dataset baseline was {OLD_BASELINE_ACCURACY:.4f})")
    print("Per-class F1:")
    for cls, f1 in zip(CLASSES, f1_per_class):
        print(f"  {cls:<12} {f1:.4f}")
    print("\nFull classification report:")
    print(classification_report(y_true, y_pred, labels=CLASSES, digits=4))
    print("Confusion matrix (rows=true, cols=predicted):")
    print(f"{'':<12}" + "".join(f"{c:>12}" for c in CLASSES))
    for cls, row in zip(CLASSES, cm):
        print(f"{cls:<12}" + "".join(f"{v:>12}" for v in row))

    return accuracy


def main():
    import os
    os.makedirs(MODELS_DIR, exist_ok=True)

    train = pd.read_csv(f"{PROCESSED_DIR}/train_features_v2.csv")
    test = pd.read_csv(f"{PROCESSED_DIR}/test_features_v2.csv")

    feature_cols = [c for c in train.columns if c not in NON_FEATURE_COLS]

    X_train, y_train = train[feature_cols], train["Class"]
    X_test, y_test = test[feature_cols], test["Class"]

    rf = RandomForestClassifier(
        n_estimators=300, min_samples_leaf=2, random_state=42, n_jobs=-1
    )
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    rf_acc = evaluate("RandomForest, session-based split", y_test, rf_pred)

    label_enc = LabelEncoder().fit(CLASSES)
    xgb = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        random_state=42,
        eval_metric="mlogloss",
    )
    xgb.fit(X_train, label_enc.transform(y_train))
    xgb_pred = label_enc.inverse_transform(xgb.predict(X_test))
    xgb_acc = evaluate("XGBoost, session-based split", y_test, xgb_pred)

    print("\n\n########## SUMMARY ##########")
    print(f"Old dataset baseline (1 session/class, RandomForest): {OLD_BASELINE_ACCURACY:.4f}")
    print(f"New dataset, RandomForest:                             {rf_acc:.4f}")
    print(f"New dataset, XGBoost:                                  {xgb_acc:.4f}")

    best_name, best_model, best_acc = max(
        [("RandomForest", rf, rf_acc), ("XGBoost", xgb, xgb_acc)], key=lambda t: t[2]
    )

    if best_acc >= SAVE_THRESHOLD:
        print(
            f"\n{best_name} reached {best_acc:.4f} >= {SAVE_THRESHOLD} threshold. "
            "Saving as the new production model."
        )
        with open(f"{MODELS_DIR}/driving_classifier.pkl", "wb") as f:
            pickle.dump(best_model, f)
        with open(f"{MODELS_DIR}/feature_schema.json", "w") as f:
            json.dump(
                {
                    "feature_columns": feature_cols,
                    "classes": CLASSES,
                    "model_type": best_name,
                    "dataset": "Driver Behavior Detection Using Smartphone (Mendeley 9vr83n7z5j), session-aware split, rule-based Normal/Aggressive/Risky labels",
                },
                f,
                indent=2,
            )
        print(f"Saved {MODELS_DIR}/driving_classifier.pkl and feature_schema.json")
    else:
        print(
            f"\nBest model ({best_name}) at {best_acc:.4f} did not reach the "
            f"{SAVE_THRESHOLD} threshold. Not overwriting backend/models/."
        )


if __name__ == "__main__":
    main()
