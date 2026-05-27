"""Model evaluation and plot generation utilities."""

from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
)


def evaluate_model(model, X_test, y_test) -> dict:
    """Calculate classification metrics."""
    y_pred = model.predict(X_test)
    y_pred_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
        "f1_score": round(f1_score(y_test, y_pred, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y_test, y_pred_prob), 4),
    }
    return metrics


def create_confusion_matrix_plot(model, X_test, y_test, output_path: str = "artifacts/confusion_matrix.png") -> str:
    """Create and save a confusion matrix plot."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    ConfusionMatrixDisplay.from_estimator(model, X_test, y_test)
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    return output_path


def create_roc_auc_plot(model, X_test, y_test, output_path: str = "artifacts/roc_auc_curve.png") -> str:
    """Create and save a ROC-AUC curve plot."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    RocCurveDisplay.from_estimator(model, X_test, y_test)
    plt.title("ROC-AUC Curve")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    return output_path
