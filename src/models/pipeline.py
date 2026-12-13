"""Modelling decisions about how columns are turned into numbers for a model:
filling missing values, encoding text columns, scaling numbers.

The encoder is put inside each model's pipeline (see train.py), so it is
fitted on training data only - e.g. the median used to fill missing numbers
never comes from the test set.
"""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def make_encoder(X: pd.DataFrame) -> ColumnTransformer:
    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]

    numeric_steps = Pipeline([
        ("fill_missing", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical_steps = Pipeline([
        ("fill_missing", SimpleImputer(strategy="constant", fill_value="missing")),
        ("one_hot", OneHotEncoder(handle_unknown="ignore")),  # unseen category -> all zeros
    ])
    return ColumnTransformer([
        ("numeric", numeric_steps, numeric),
        ("categorical", categorical_steps, categorical),
    ])
