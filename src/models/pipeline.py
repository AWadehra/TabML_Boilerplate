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
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier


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


class XGBTextLabels(XGBClassifier):
    """XGBoost that accepts text labels like 'billing' (plain XGBoost only takes 0, 1, 2...).
    Labels are turned into numbers inside fit and back into text in predict,
    so reports show real class names.
    Keep this class here, not in train.py: a saved model only stores a
    reference to its class, and evaluator.py / predict.py must be able to import it."""

    def fit(self, X, y, **kwargs):
        self.encoder_ = LabelEncoder().fit(y)
        super().fit(X, self.encoder_.transform(y), **kwargs)
        self.classes_ = self.encoder_.classes_      # text names, not 0..14
        return self

    def predict(self, X):
        return self.encoder_.inverse_transform(super().predict(X))
