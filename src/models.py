"""Model zoo: every supervised model with its hyper-parameter grid."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from sklearn.base import BaseEstimator, clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from . import config
from .preprocessing import make_preprocessor

RS = config.RANDOM_STATE


@dataclass
class ModelSpec:
    """A classifier, the grid searched for it and how it should be trained."""

    name: str
    estimator: BaseEstimator
    param_grid: dict[str, list[Any]] = field(default_factory=dict)
    # Kernel SVMs scale roughly O(n^2) in time and memory, so they are trained on
    # a stratified subsample of the training set (the dataset documentation
    # itself recommends a smaller sample "for more computationally demanding
    # algorithms (e.g., SVM)").  None = use every training row.
    max_train_rows: int | None = None
    # Parallel jobs for GridSearchCV; limited for memory-hungry models.
    n_jobs: int = -1

    def pipeline(self, features: list[str]) -> Pipeline:
        """Preprocessing + classifier, so encoders/scalers are fit on training folds only."""
        return Pipeline([("pre", make_preprocessor(features)), ("clf", clone(self.estimator))])


def get_model_specs(quick: bool = False) -> list[ModelSpec]:
    """All models compared in the project, in a fixed order (also their chart colours).

    ``class_weight`` is treated as a hyper-parameter wherever the estimator
    supports it: "balanced" re-weights errors on the rare positive class by
    ~1/0.113, which matters a lot for margin-based models such as the SVM.
    With ``quick=True`` grids are trimmed for a fast smoke test.
    """
    cw = [None, "balanced"]
    specs = [
        ModelSpec(
            "Logistic Regression",
            LogisticRegression(max_iter=5000),
            {"clf__C": [0.01, 0.1, 1.0, 10.0], "clf__class_weight": cw},
        ),
        ModelSpec(
            "K-Nearest Neighbors",
            KNeighborsClassifier(),
            {"clf__n_neighbors": [25, 51, 101, 201], "clf__weights": ["uniform", "distance"]},
        ),
        ModelSpec(
            "Naive Bayes",
            GaussianNB(),
            {"clf__var_smoothing": [1e-9, 1e-6, 1e-3, 1e-2, 1e-1, 3e-1]},
        ),
        ModelSpec(
            "SVM (RBF kernel)",
            SVC(kernel="rbf", cache_size=300),
            {"clf__C": [0.1, 1.0], "clf__gamma": [0.001, 0.003, 0.01], "clf__class_weight": cw},
            max_train_rows=12_000,
            n_jobs=8,
        ),
        ModelSpec(
            "Decision Tree",
            DecisionTreeClassifier(random_state=RS),
            {"clf__max_depth": [4, 6, 8, 10, 14], "clf__min_samples_leaf": [1, 20, 50, 100],
             "clf__class_weight": cw},
        ),
        ModelSpec(
            "Random Forest",
            RandomForestClassifier(n_estimators=300, max_features="sqrt", n_jobs=1, random_state=RS),
            {"clf__min_samples_leaf": [2, 5, 10, 20], "clf__class_weight": cw},
            n_jobs=8,   # deep forests are memory-hungry; limit parallel copies
        ),
        ModelSpec(
            # Extension beyond the proposal: a strong modern baseline for tabular data.
            "Gradient Boosting",
            HistGradientBoostingClassifier(max_iter=500, early_stopping=True, random_state=RS),
            {"clf__learning_rate": [0.03, 0.1], "clf__max_leaf_nodes": [15, 31], "clf__class_weight": cw},
        ),
    ]
    if quick:
        for spec in specs:
            spec.param_grid = {k: v[:2] for k, v in spec.param_grid.items()}
            if spec.max_train_rows:
                spec.max_train_rows = 4_000
            if isinstance(spec.estimator, RandomForestClassifier):
                spec.estimator.set_params(n_estimators=100)
    return specs


def baseline_spec() -> ModelSpec:
    """Majority-class baseline: shows why accuracy alone is misleading here."""
    return ModelSpec("Baseline (majority class)", DummyClassifier(strategy="prior"))


MODEL_ORDER = [s.name for s in get_model_specs()]
