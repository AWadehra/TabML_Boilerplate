"""Build the features once and save them. Press Run in your editor.

This is the slow step: run it only when you change a feature.
It reads data.processed_path, adds your feature columns and saves the
result to data.features_path, which train.py then reads.
Quick cleaning (lowercase, label fixes) is NOT done here but in train.py,
so it can change without rebuilding features. The text here is still raw:
if a feature depends on upper/lower case, lowercase inside that feature.

Only use information available at each row's date (e.g. "reports from this
customer SO FAR", not "total reports from this customer"), because features
are built before the train/test split.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import pandas as pd
import yaml

from src.data.preprocessing import load_data


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add new columns. Also used by predict.py on new rows, so it must work
    on any rows, not just the training file."""
    df = df.copy()
    # TODO: your feature code from the notebooks, for example:
    # df["domain"] = df["some_code"].str.split(".").str[0]
    # df["amount_per_item"] = df["amount"] / df["items"]
    return df


def main():
    with open("config.yaml") as f:
        cfg = yaml.safe_load(f)
    d = cfg["data"]

    df = load_data(d["processed_path"], d["date_column"])
    df = build_features(df)

    df.to_csv(d["features_path"], index=False)
    print(f"{len(df)} rows x {df.shape[1]} columns -> {d['features_path']}")


if __name__ == "__main__":
    main()
