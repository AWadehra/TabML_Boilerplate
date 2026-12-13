"""Predict labels for new rows with a saved model. Press Run in your editor.

Adds two columns: `prediction` and `confidence` (the model's probability for
that prediction, 0-1). Low confidence = a case for the analyst to check.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import joblib
import pandas as pd

from src.data.preprocessing import clean_text
from src.features.build_features import build_features

# ---- settings: edit these --------------------------------------------------
MODEL_PATH = "models/first_try_random_forest.joblib"   # TODO: a model saved by train.py
INPUT_PATH = "data/processed/new_rows.csv"              # TODO: rows to predict
OUTPUT_PATH = "outputs/predictions.csv"
# ----------------------------------------------------------------------------


def main():
    model = joblib.load(MODEL_PATH)
    df = pd.read_csv(INPUT_PATH)
    X = clean_text(build_features(df))       # same steps and order as in training
    X = X[model.feature_names_in_]           # same columns as in training

    df["prediction"] = model.predict(X)
    df["confidence"] = model.predict_proba(X).max(axis=1).round(3)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"{len(df)} rows -> {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
