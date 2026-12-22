"""Train and compare models. Press Run in your editor.

Reads the finished features file made by src/features/build_features.py.

1. load features, clean text and labels, prepare the label
2. split by time: newest 20% = test set
3. cross-validate every model on the older 80% (time-based folds)
4. fit every model on the whole older 80% and score it on the test set
5. log everything to MLflow, save the best model (by CV f1_macro) to models/

See results:  mlflow ui --backend-store-uri sqlite:///mlflow.db
then open http://127.0.0.1:5000
"""
import os
import sys
from pathlib import Path

# Make the Run button work: find the project folder, run from there.
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import joblib
import mlflow
import yaml
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit, cross_validate
from sklearn.pipeline import Pipeline

from src.data.preprocessing import (clean_text, fix_labels, load_data, prepare_target,
                                    split_X_y, time_split)
from src.models.evaluate import CV_SCORING, save_confusion_matrix, test_metrics
from src.models.pipeline import XGBTextLabels, make_encoder  # noqa: F401 (XGBTextLabels: see below)


def get_models(seed: int) -> dict:
    """Add or remove models here. All of them get the same data and folds.
    Every model needs predict_proba (confidence): models without it are
    wrapped in CalibratedClassifierCV automatically in main()."""
    return {
        # Baseline: always predicts the most common class. A real model must
        # clearly beat this, otherwise it has learned nothing useful.
        "baseline": DummyClassifier(strategy="most_frequent"),
        "logistic_regression": LogisticRegression(max_iter=2000),
        "random_forest": RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1),
        # More models, uncomment to use (names become file names: no spaces):
        # "lightgbm": LGBMClassifier(random_state=seed, verbose=-1),   # from lightgbm import LGBMClassifier
        # "xgboost": XGBTextLabels(random_state=seed),                 # XGBoost with text labels
        # "svc": SVC(probability=True, random_state=seed),             # from sklearn.svm import SVC
        # "linear_svc": LinearSVC(),     # no predict_proba -> wrapped automatically
        # Better-calibrated confidence for any model, wrap it yourself:
        # "rf_calibrated": CalibratedClassifierCV(RandomForestClassifier(random_state=seed), cv=3),
    }


def main():
    with open("config.yaml") as f:
        cfg = yaml.safe_load(f)
    d = cfg["data"]
    Path("models").mkdir(exist_ok=True)
    Path("outputs/figures").mkdir(parents=True, exist_ok=True)

    # 1. data: features file from build_features.py, then the quick cleaning
    #    (cheap, runs every time, so no need to rebuild features for it)
    df = load_data(d["features_path"], d["date_column"])
    df = clean_text(df)
    df = fix_labels(df, d["label_columns"], d["label_separator"])
    df = prepare_target(df, d["target"], d["label_separator"])
    X, y = split_X_y(df, d["target"], d["date_column"], d["drop_columns"])

    # 2. split by time
    X_train, X_test, y_train, y_test = time_split(X, y, cfg["split"]["test_size"])
    print(f"{len(X_train)} train rows, {len(X_test)} test rows, {y.nunique()} classes\n")

    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(d["target"])  # one MLflow experiment per target
    folds = TimeSeriesSplit(n_splits=cfg["split"]["n_splits"])
    results = {}

    for name, model in get_models(cfg["seed"]).items():
        # Safety net: every model must give a confidence (predict_proba).
        # cv=3 inside the training rows only; rare classes need >= 3 rows here.
        if not hasattr(model, "predict_proba"):
            model = CalibratedClassifierCV(model, cv=3)
            print(f"{name}: has no predict_proba -> wrapped in CalibratedClassifierCV")
        pipe = Pipeline([("encode", make_encoder(X_train)), ("model", model)])

        # 3. cross-validation on the training part
        cv = cross_validate(pipe, X_train, y_train, cv=folds, scoring=CV_SCORING)
        cv_metrics = {}
        for metric in CV_SCORING:
            cv_metrics[f"cv_{metric}"] = cv[f"test_{metric}"].mean()
            cv_metrics[f"cv_{metric}_std"] = cv[f"test_{metric}"].std()

        # 4. fit on all training data, score on the test set
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        metrics = {**cv_metrics, **test_metrics(y_test, y_pred)}

        figure = f"outputs/figures/{cfg['run_name']}_{name}_confusion.png"
        save_confusion_matrix(y_test, y_pred, figure, f"{name} - test set")

        # 5. log to MLflow
        with mlflow.start_run(run_name=f"{cfg['run_name']}_{name}"):
            mlflow.set_tag("run_name", cfg["run_name"])
            mlflow.log_params({"model": name, **model.get_params(),
                               "n_train": len(X_train), "n_test": len(X_test)})
            mlflow.log_metrics(metrics)
            mlflow.log_artifact(figure)
            mlflow.log_artifact("config.yaml")

        results[name] = (pipe, metrics)
        print(f"{name:<20} cv_f1_macro {metrics['cv_f1_macro']:.3f} "
              f"(± {metrics['cv_f1_macro_std']:.3f})   test_f1_macro {metrics['test_f1_macro']:.3f}")

    # Best model is picked on CV, not on the test set.
    best = max(results, key=lambda n: results[n][1]["cv_f1_macro"])
    model_path = f"models/{cfg['run_name']}_{best}.joblib"
    joblib.dump(results[best][0], model_path)
    print(f"\nbest on CV: {best} -> saved to {model_path}")


if __name__ == "__main__":
    main()
