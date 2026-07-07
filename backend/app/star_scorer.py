"""Score a trip's raw sensor data into a 0-5 star driving-safety rating,
plus a complementary list of discrete rule-based events for context.

Two independent, clearly separated layers:
- star_rating: the session-level classifier trained in
  backend/notebooks/08_train_session_model.py. A trip's whole-recording
  aggregate statistics (mean/max/variance of acceleration, gyro, and jerk)
  are fed through a RandomForest that predicts Normal/Aggressive/Risky,
  which is then mapped to a star rating.
- events: backend/app/event_detector.py's purely rule-based, physics-
  threshold event list (harsh braking, rapid acceleration, sharp turns,
  excessive jerk). No training data or labels involved.

The event list does not feed into or adjust the star rating - it exists to
explain context around it (e.g. a trip the classifier can't confidently tell
apart from another can still show a visibly different event profile).
"""

import json
import os
import pickle

import numpy as np
import pandas as pd

from event_detector import detect_events, summarize_events

_APP_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(_APP_DIR, "..", "models", "session_classifier.pkl")
SCHEMA_PATH = os.path.join(_APP_DIR, "..", "models", "session_feature_schema.json")

# Normal driving = best score, Aggressive = worst, Risky = a middle ground
# between the two. Tune here if the product wants different semantics.
CLASS_TO_STARS = {
    "Normal": 5,
    "Risky": 3,
    "Aggressive": 2,
}

REQUIRED_COLUMNS = ["AccX", "AccY", "AccZ", "GyroX", "GyroY", "GyroZ"]


def compute_trip_features(sensor_df):
    """Aggregate a trip's raw sensor rows into the same summary statistics
    the session classifier was trained on. sensor_df must have columns
    AccX, AccY, AccZ, GyroX, GyroY, GyroZ, already ordered by time (sorted
    by Timestamp if present, otherwise assumed to be in row order).
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in sensor_df.columns]
    if missing:
        raise ValueError(f"sensor_df is missing required columns: {missing}")

    df = sensor_df
    if "Timestamp" in df.columns:
        df = df.sort_values("Timestamp")

    acc_mag = np.sqrt(df["AccX"] ** 2 + df["AccY"] ** 2 + df["AccZ"] ** 2)
    gyro_mag = np.sqrt(df["GyroX"] ** 2 + df["GyroY"] ** 2 + df["GyroZ"] ** 2)
    jerk = acc_mag.diff().dropna().abs()

    return {
        "n_rows": len(df),
        "AccX_mean": df["AccX"].mean(),
        "AccY_mean": df["AccY"].mean(),
        "AccZ_mean": df["AccZ"].mean(),
        "AccMag_mean": acc_mag.mean(),
        "AccMag_max": acc_mag.max(),
        "AccMag_var": acc_mag.var(),
        "AccMag_std": acc_mag.std(),
        "GyroX_mean": df["GyroX"].mean(),
        "GyroY_mean": df["GyroY"].mean(),
        "GyroZ_mean": df["GyroZ"].mean(),
        "GyroMag_mean": gyro_mag.mean(),
        "GyroMag_max": gyro_mag.max(),
        "GyroMag_var": gyro_mag.var(),
        "GyroMag_std": gyro_mag.std(),
        "Jerk_mean": jerk.mean(),
        "Jerk_max": jerk.max(),
        "Jerk_std": jerk.std(),
    }


class StarScorer:
    def __init__(self, model_path=MODEL_PATH, schema_path=SCHEMA_PATH):
        with open(model_path, "rb") as f:
            self.model = pickle.load(f)
        with open(schema_path) as f:
            self.schema = json.load(f)
        self.feature_columns = self.schema["feature_columns"]
        self.classes = self.schema["classes"]

    def score(self, sensor_df):
        """Score one trip's raw sensor data. Returns a dict with two
        clearly separate top-level sections:

        - star_rating: predicted_class, confidence, stars, and the raw
          aggregate feature values used (ML classifier output).
        - events: the rule-based event list and a short human-readable
          summary (event_detector output; does not affect star_rating).
        """
        raw_features = compute_trip_features(sensor_df)

        X = pd.DataFrame([{col: raw_features[col] for col in self.feature_columns}])
        predicted_class = self.model.predict(X)[0]

        proba = self.model.predict_proba(X)[0]
        class_index = list(self.model.classes_).index(predicted_class)
        confidence = float(proba[class_index])

        stars = CLASS_TO_STARS[predicted_class]

        events = detect_events(sensor_df)

        return {
            "star_rating": {
                "predicted_class": predicted_class,
                "confidence": round(confidence, 4),
                "stars": stars,
                "raw_features": {
                    k: (None if v != v else round(float(v), 4)) for k, v in raw_features.items()
                },
            },
            "events": {
                "list": events,
                "summary": summarize_events(events),
            },
        }


def score_trip(sensor_df, model_path=MODEL_PATH, schema_path=SCHEMA_PATH):
    """Convenience one-shot function: score a single trip without keeping
    a StarScorer instance around."""
    return StarScorer(model_path=model_path, schema_path=schema_path).score(sensor_df)
