# opl-ml

Benchmark classification models on `data/processed/training_dataset.csv`.

## Structure

```
config.yaml                          all settings (columns, split, run_name)
data/processed/                      training data (not in git)
notebooks/                           exploration, feature engineering drafts
notes/                               project notes
src/data/extract_training_data.py    raw data -> one CSV
src/data/preprocessing.py            load, clean text, labels, X/y, time split
src/features/build_features.py       builds features once -> data/processed/features.csv
src/models/pipeline.py               encoding decisions (missing values, one-hot, scaling)
src/models/train.py                  cross-validate + test all models, log to MLflow
src/models/evaluate.py               metrics + confusion matrix
src/models/predict.py                prediction + confidence for new rows
models/                              saved best model per run
outputs/figures/                     confusion matrices
```

## Run

1. `pip install -r requirements.txt`
2. Fill in the TODOs in `config.yaml`.
3. Open `src/features/build_features.py` and press Run. This is the slow
   step: only rerun it when you change a feature.
4. Open `src/models/train.py` and press Run. Do this for every experiment.
5. To see results, run this in a terminal in the project folder, then open
   http://127.0.0.1:5000:
   `mlflow ui --backend-store-uri sqlite:///mlflow.db`

Change `run_name` in `config.yaml` before each new experiment.

## How models are compared

- Rows are sorted by date. The newest 20% is the test set.
- On the older 80%, each model gets 5-fold time-based cross-validation
  (always trained on earlier rows, checked on later rows).
- `baseline` always predicts the most common class. A model that does not
  clearly beat it has not learned anything useful.
- The best model is picked on cross-validation `f1_macro` and saved to `models/`.

## Next steps

- Confidence thresholds: use `confidence` to decide which predictions are
  safe to accept and which go to the analyst.
