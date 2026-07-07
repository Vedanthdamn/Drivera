"""Per-session normalization experiment for Drivera.

The baseline model (03_train_model.py) hits 99.97% train accuracy but only
48.96% test accuracy. Diagnosis so far: each class in each file is one long,
continuous recording session, so the model likely memorizes session-specific
absolute offsets (calibration, phone orientation, road) instead of learning
a driving-behavior pattern that transfers across sessions.

This script tests a fix: z-score every feature within its own session
(train's SLOW/NORMAL/AGGRESSIVE recordings, and separately test's own
SLOW/NORMAL/AGGRESSIVE recordings), so the model can only see each row
relative to its own session's mean/spread, not the session's absolute level.

Leakage guard: train and test sessions are normalized independently, each
using only its own session's mean/std. Test statistics never touch train
rows and vice versa.
"""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

PROCESSED_DIR = "data/processed"
PLOTS_DIR = "data/processed/plots"
MODELS_DIR = "backend/models"

CLASSES = ["SLOW", "NORMAL", "AGGRESSIVE"]
NON_FEATURE_COLS = ["Class", "Timestamp"]
BASELINE_ACCURACY = 0.4896
HELP_THRESHOLD = 0.65


def add_block_id(df):
    """Contiguous same-Class run id, i.e. one id per recording session."""
    return (df["Class"] != df["Class"].shift()).cumsum()


def normalize_per_session(df, feature_cols):
    """Z-score each feature within its own session (block), independently."""
    df = df.copy()
    df["block"] = add_block_id(df)

    grouped = df.groupby("block")[feature_cols]
    means = grouped.transform("mean")
    stds = grouped.transform("std").replace(0, 1.0).fillna(1.0)

    df[feature_cols] = (df[feature_cols] - means) / stds
    return df.drop(columns=["block"])


def evaluate(name, y_true, y_pred):
    accuracy = accuracy_score(y_true, y_pred)
    f1_per_class = f1_score(y_true, y_pred, labels=CLASSES, average=None)
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES)

    print(f"\n=== {name} ===")
    print(f"Test accuracy: {accuracy:.4f}  (baseline was {BASELINE_ACCURACY:.4f})")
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


def step2_diagnose(train_norm, test_norm, feature_cols):
    """If normalization didn't help enough: check whether train/test sessions
    are still distinguishable from each other after normalization, and plot
    normalized distributions by class for train vs test.
    """
    print("\n\n########## STEP 2: diagnosing whether sessions are still separable ##########")
    import os
    os.makedirs(PLOTS_DIR, exist_ok=True)

    key_features = ["AccMag", "GyroMag", "AccMag_roll_std", "GyroMag_roll_std"]

    # Skew/kurtosis by class per split. Mean/std are ~0/~1 everywhere by
    # construction after z-scoring, so they can't reveal a remaining
    # difference - shape statistics can.
    print("\nSkewness / kurtosis of normalized features by class (train vs test):")
    for feat in key_features:
        print(f"\n  {feat}:")
        for cls in CLASSES:
            tr = train_norm.loc[train_norm["Class"] == cls, feat]
            te = test_norm.loc[test_norm["Class"] == cls, feat]
            print(
                f"    {cls:<12} train skew={tr.skew():+.3f} kurt={tr.kurt():+.3f}   "
                f"test skew={te.skew():+.3f} kurt={te.kurt():+.3f}"
            )

    # Overlay density plots of normalized features by class, train vs test.
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, feat in zip(axes.flat, key_features):
        for cls in CLASSES:
            tr = train_norm.loc[train_norm["Class"] == cls, feat]
            te = test_norm.loc[test_norm["Class"] == cls, feat]
            ax.hist(tr, bins=40, histtype="step", density=True, label=f"{cls} (train)", linewidth=1.5)
            ax.hist(te, bins=40, histtype="step", density=True, label=f"{cls} (test)", linestyle="--")
        ax.set_title(f"Normalized {feat}: train vs test by class")
        ax.set_xlabel(feat)
    axes.flat[0].legend(fontsize=7)
    fig.tight_layout()
    out_path = f"{PLOTS_DIR}/normalized_train_vs_test_by_class.png"
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"\nSaved plot: {out_path}")

    # Quantitative check: can a simple classifier still tell train rows from
    # test rows within a single class, using only normalized features? If it
    # can (accuracy well above 50%), the sessions remain distinguishable even
    # after normalization - normalization removed absolute-level differences
    # but not the underlying session identity/shape.
    print("\nSession (train-vs-test) distinguishability within each class, using normalized features:")
    print("(50% = sessions look identical after normalization; higher = still separable)")
    for cls in CLASSES:
        tr = train_norm.loc[train_norm["Class"] == cls, feature_cols]
        te = test_norm.loc[test_norm["Class"] == cls, feature_cols]
        X = pd.concat([tr, te], ignore_index=True)
        y = np.array([0] * len(tr) + [1] * len(te))
        clf = LogisticRegression(max_iter=2000)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        scores = cross_val_score(clf, X, y, cv=cv, scoring="accuracy")
        print(f"  {cls:<12} domain-classifier CV accuracy = {scores.mean():.4f} (+/- {scores.std():.4f})")


def main():
    train = pd.read_csv(f"{PROCESSED_DIR}/train_features.csv")
    test = pd.read_csv(f"{PROCESSED_DIR}/test_features.csv")

    feature_cols = [c for c in train.columns if c not in NON_FEATURE_COLS]

    train_norm = normalize_per_session(train, feature_cols)
    test_norm = normalize_per_session(test, feature_cols)

    train_norm.to_csv(f"{PROCESSED_DIR}/train_features_normalized.csv", index=False)
    test_norm.to_csv(f"{PROCESSED_DIR}/test_features_normalized.csv", index=False)
    print("Saved normalized feature sets to data/processed/")

    X_train, y_train = train_norm[feature_cols], train_norm["Class"]
    X_test, y_test = test_norm[feature_cols], test_norm["Class"]

    rf = RandomForestClassifier(
        n_estimators=300, min_samples_leaf=2, random_state=42, n_jobs=-1
    )
    rf.fit(X_train, y_train)
    rf_acc = evaluate("RandomForest on per-session-normalized features", y_test, rf.predict(X_test))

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
    xgb_acc = evaluate("XGBoost on per-session-normalized features", y_test, xgb_pred)

    print("\n\n########## SUMMARY ##########")
    print(f"Baseline (raw features, RandomForest): {BASELINE_ACCURACY:.4f}")
    print(f"Normalized features, RandomForest:     {rf_acc:.4f}")
    print(f"Normalized features, XGBoost:           {xgb_acc:.4f}")

    best_name, best_model, best_acc, best_pred = max(
        [("RandomForest", rf, rf_acc, rf.predict(X_test)),
         ("XGBoost", xgb, xgb_acc, xgb_pred)],
        key=lambda t: t[2],
    )

    if best_acc >= HELP_THRESHOLD:
        print(
            f"\nNormalization helped meaningfully (best={best_name} at {best_acc:.4f} "
            f">= {HELP_THRESHOLD} threshold). Saving as the new production model."
        )
        import os
        os.makedirs(MODELS_DIR, exist_ok=True)
        import pickle
        with open(f"{MODELS_DIR}/driving_classifier.pkl", "wb") as f:
            pickle.dump(best_model, f)
        with open(f"{MODELS_DIR}/feature_schema.json", "w") as f:
            json.dump(
                {
                    "feature_columns": feature_cols,
                    "classes": CLASSES,
                    "normalization": "per-session z-score (see 04_normalize_and_retrain.py)",
                    "model_type": best_name,
                },
                f,
                indent=2,
            )
        print(f"Saved {MODELS_DIR}/driving_classifier.pkl and feature_schema.json")
    else:
        print(
            f"\nNormalization did NOT reach the {HELP_THRESHOLD} threshold "
            f"(best={best_name} at {best_acc:.4f}). Leaving the existing baseline "
            f"model in backend/models/ untouched. Running Step 2 diagnostics."
        )
        step2_diagnose(train_norm, test_norm, feature_cols)


if __name__ == "__main__":
    main()
