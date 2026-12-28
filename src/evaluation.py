"""Metrics, decision-threshold tuning and cross-validation helpers."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    make_scorer,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate

from . import config

# Scorers used for every cross-validated comparison.  Precision uses
# zero_division=0 so a fold in which a model predicts no positives scores 0
# instead of raising a warning.
SCORING = {
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
    "balanced_accuracy": "balanced_accuracy",
}

METRIC_LABELS = {
    "accuracy": "Accuracy",
    "balanced_accuracy": "Balanced accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1-score",
    "roc_auc": "ROC-AUC",
    "pr_auc": "PR-AUC (avg. precision)",
}


def cv_splitter(n_splits: int = config.CV_FOLDS) -> StratifiedKFold:
    """Stratified, shuffled k-fold splitter (fixed seed for reproducibility)."""
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=config.RANDOM_STATE)


def predict_scores(model, X) -> np.ndarray:
    """Continuous score for the positive class.

    Probability when the model provides it, otherwise the decision function
    (e.g. an SVM without Platt scaling).  Ranking metrics (ROC-AUC, PR-AUC)
    only need the ordering, so both are valid.
    """
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def default_threshold(model) -> float:
    """Threshold used by ``model.predict``: 0.5 on probabilities, 0 on margins."""
    return 0.5 if hasattr(model, "predict_proba") else 0.0


def score_method(model) -> str:
    return "predict_proba" if hasattr(model, "predict_proba") else "decision_function"


def classification_metrics(y_true, y_score, threshold: float) -> dict[str, float]:
    """All threshold-based and ranking metrics for one set of predictions."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    y_pred = (y_score >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_score),
        "pr_auc": average_precision_score(y_true, y_score),
    }


def best_f1_threshold(y_true, y_score) -> float:
    """Decision threshold that maximises F1 on the given (out-of-fold) scores."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    precision, recall = precision[:-1], recall[:-1]   # last point has no threshold
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(denom), where=denom > 0)
    return float(thresholds[int(np.argmax(f1))])


def cross_validated(estimator, X, y, cv=None, n_jobs: int = -1) -> dict[str, float]:
    """Mean and standard deviation of every metric in ``SCORING`` over CV folds."""
    cv = cv or cv_splitter()
    result = cross_validate(estimator, X, y, cv=cv, scoring=SCORING, n_jobs=n_jobs)
    summary: dict[str, float] = {}
    for name in SCORING:
        values = result[f"test_{name}"]
        summary[name] = float(np.mean(values))
        summary[f"{name}_std"] = float(np.std(values))
    summary["fit_time_s"] = float(np.mean(result["fit_time"]))
    return summary


def format_table(df: pd.DataFrame, digits: int = 3) -> pd.DataFrame:
    """Round float columns for display / CSV export."""
    out = df.copy()
    floats = out.select_dtypes(include="float").columns
    out[floats] = out[floats].round(digits)
    return out
