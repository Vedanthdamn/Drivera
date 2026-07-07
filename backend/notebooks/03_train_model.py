"""Train and evaluate a driving-behavior classifier for Drivera.

Loads the engineered train/test feature sets, trains a Random Forest
classifier to predict Class (SLOW/NORMAL/AGGRESSIVE), evaluates it on the
held-out test set, and saves the model plus its expected feature schema.
"""

import json
import pickle

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

PROCESSED_DIR = "data/processed"
MODELS_DIR = "backend/models"

NON_FEATURE_COLS = ["Class", "Timestamp"]
CLASSES = ["SLOW", "NORMAL", "AGGRESSIVE"]


def main():
    import os
    os.makedirs(MODELS_DIR, exist_ok=True)

    train = pd.read_csv(f"{PROCESSED_DIR}/train_features.csv")
    test = pd.read_csv(f"{PROCESSED_DIR}/test_features.csv")

    feature_cols = [c for c in train.columns if c not in NON_FEATURE_COLS]

    X_train, y_train = train[feature_cols], train["Class"]
    X_test, y_test = test[feature_cols], test["Class"]

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    f1_per_class = f1_score(y_test, y_pred, labels=CLASSES, average=None)
    cm = confusion_matrix(y_test, y_pred, labels=CLASSES)

    print(f"Test accuracy: {accuracy:.4f}\n")

    print("Per-class F1:")
    for cls, f1 in zip(CLASSES, f1_per_class):
        print(f"  {cls:<12} {f1:.4f}")

    print("\nFull classification report:")
    print(classification_report(y_test, y_pred, labels=CLASSES, digits=4))

    print("Confusion matrix (rows=true, cols=predicted):")
    print(f"{'':<12}" + "".join(f"{c:>12}" for c in CLASSES))
    for cls, row in zip(CLASSES, cm):
        print(f"{cls:<12}" + "".join(f"{v:>12}" for v in row))

    print("\nFeature importances (top 10):")
    importances = sorted(
        zip(feature_cols, model.feature_importances_), key=lambda x: -x[1]
    )
    for name, imp in importances[:10]:
        print(f"  {name:<20} {imp:.4f}")

    model_path = f"{MODELS_DIR}/driving_classifier.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    print(f"\nSaved model: {model_path}")

    schema_path = f"{MODELS_DIR}/feature_schema.json"
    with open(schema_path, "w") as f:
        json.dump({"feature_columns": feature_cols, "classes": CLASSES}, f, indent=2)
    print(f"Saved feature schema: {schema_path}")


if __name__ == "__main__":
    main()
