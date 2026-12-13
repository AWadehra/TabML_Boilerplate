"""Metrics and the confusion-matrix figure."""
import matplotlib
matplotlib.use("Agg")  # save figures to files, don't open a window
import matplotlib.pyplot as plt
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             balanced_accuracy_score, f1_score)

# Metric names that sklearn's cross_validate understands.
CV_SCORING = ["accuracy", "balanced_accuracy", "f1_macro"]


def test_metrics(y_true, y_pred) -> dict:
    return {
        "test_accuracy": accuracy_score(y_true, y_pred),
        "test_balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "test_f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


def save_confusion_matrix(y_true, y_pred, path: str, title: str):
    fig, ax = plt.subplots(figsize=(8, 8))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, normalize="true", values_format=".2f",
        xticks_rotation=90, ax=ax, colorbar=False)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
