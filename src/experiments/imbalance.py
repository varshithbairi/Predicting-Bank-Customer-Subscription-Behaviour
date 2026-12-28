"""Class-imbalance study: what to do when only ~11% of customers subscribe?

Strategies compared with 5-fold CV on the training set (the test set is not used):

* No handling      - plain model, default threshold 0.5
* Class weights    - errors on the rare class weighted ~8x (``class_weight="balanced"``)
* Under-sampling   - randomly drop majority-class rows in each training fold
* SMOTE            - synthesise minority rows by interpolating between neighbours
* Threshold tuning - plain model; threshold picked by an inner CV to maximise F1

Resampling runs inside an imbalanced-learn ``Pipeline``, so it only ever touches
the training part of each fold - validation folds keep the real class ratio.
(SMOTE is applied after one-hot encoding; SMOTENC is the variant that treats
categorical columns natively and is a possible refinement.)
"""
from __future__ import annotations

import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TunedThresholdClassifierCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from .. import config, data, evaluation, plotting
from ..preprocessing import make_preprocessor
from ..reporting import save_table

RS = config.RANDOM_STATE
# (not "None": pandas reads that string back from CSV as a missing value)
STRATEGIES = ["No handling", "Class weights", "Under-sampling", "SMOTE", "Threshold tuning"]


def _models(quick: bool) -> dict:
    """Fixed, reasonable hyper-parameters (close to the tuned values) so only the strategy varies."""
    return {
        "Logistic Regression": (LogisticRegression(C=0.1, max_iter=5000), -1),
        "K-Nearest Neighbors": (KNeighborsClassifier(n_neighbors=51), -1),
        "Decision Tree": (DecisionTreeClassifier(max_depth=6, min_samples_leaf=20, random_state=RS), -1),
        "Random Forest": (RandomForestClassifier(n_estimators=100 if quick else 200, min_samples_leaf=5,
                                                 n_jobs=1, random_state=RS), 8),
    }


def build(clf, strategy: str, features: list[str]):
    """Pipeline implementing one imbalance strategy (None if not applicable)."""
    pre = make_preprocessor(features)
    if strategy == "No handling":
        return Pipeline([("pre", pre), ("clf", clone(clf))])
    if strategy == "Class weights":
        if "class_weight" not in clf.get_params():
            return None    # e.g. KNN has no notion of sample weights
        return Pipeline([("pre", pre), ("clf", clone(clf).set_params(class_weight="balanced"))])
    if strategy == "Under-sampling":
        return ImbPipeline([("pre", pre), ("sampler", RandomUnderSampler(random_state=RS)), ("clf", clone(clf))])
    if strategy == "SMOTE":
        return ImbPipeline([("pre", pre), ("sampler", SMOTE(random_state=RS)), ("clf", clone(clf))])
    if strategy == "Threshold tuning":
        return TunedThresholdClassifierCV(Pipeline([("pre", pre), ("clf", clone(clf))]), scoring="f1", cv=5)
    raise ValueError(strategy)


def run(df: pd.DataFrame | None = None, quick: bool = False) -> dict:
    plotting.apply_style()
    df = data.load_dataset() if df is None else df
    features = config.MODEL_FEATURES
    train, _ = data.split_train_test(df)
    X, y = data.xy(train, features)
    cv = evaluation.cv_splitter(3 if quick else config.CV_FOLDS)

    rows = []
    for name, (clf, n_jobs) in _models(quick).items():
        for strategy in STRATEGIES:
            est = build(clf, strategy, features)
            if est is None:
                continue
            start = time.perf_counter()
            metrics = evaluation.cross_validated(est, X, y, cv=cv, n_jobs=n_jobs)
            rows.append({"model": name, "strategy": strategy, **metrics})
            print(f"  {name:20s} {strategy:16s} recall {metrics['recall']:.3f}  precision "
                  f"{metrics['precision']:.3f}  F1 {metrics['f1']:.3f}  AUC {metrics['roc_auc']:.3f}"
                  f"  ({time.perf_counter() - start:.0f}s)", flush=True)
    table = pd.DataFrame(rows)
    save_table(table, "imbalance_strategies")
    _plot(table)
    return {"strategies": table}


def _plot(table: pd.DataFrame) -> None:
    models_ = list(dict.fromkeys(table["model"]))
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.6), sharey=True)
    keys = ("precision", "recall", "f1")
    labels = {"precision": "Precision", "recall": "Recall", "f1": "F1-score"}
    width = 0.24
    for ax, name in zip(axes.flat, models_):
        t = table[table["model"] == name].set_index("strategy").reindex(STRATEGIES)
        x = np.arange(len(STRATEGIES))
        for i, key in enumerate(keys):
            ax.bar(x + (i - 1) * width, t[key].fillna(0), width=width, color=plotting.METRIC_COLORS[key],
                   edgecolor=plotting.SURFACE, linewidth=1.0, label=labels[key])
        for xi, (strategy, row) in zip(x, t.iterrows()):
            if np.isnan(row["f1"]):
                ax.text(xi, 0.02, "n/a", ha="center", fontsize=8, color=plotting.MUTED)
            else:   # label only the F1 bar - the metric the threshold was tuned for
                ax.text(xi + width, row["f1"] + 0.015, f"{row['f1']:.2f}", ha="center", fontsize=7.5,
                        color=plotting.INK_2)
        ax.set_xticks(x, [s.replace(" ", "\n", 1) for s in STRATEGIES])
        ax.tick_params(axis="x", length=0, labelcolor=plotting.INK_2)
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, 1.0)
        ax.set_title(name, fontsize=10)
    axes.flat[0].set_ylabel("Cross-validated score")
    axes.flat[2].set_ylabel("Cross-validated score")
    axes.flat[0].legend(loc="upper left", ncols=3)
    fig.tight_layout()
    plotting.suptitle(fig, _headline(table),
                      "5-fold CV on the training set; resampling is applied to training folds only "
                      "(value labels = F1; ROC-AUC barely changes - see the CSV table)")
    plotting.save(fig, "imbalance_strategies")


def _headline(table: pd.DataFrame) -> str:
    """Figure title derived from the numbers, so it stays true if results change."""
    none = table[table["strategy"] == "No handling"]["f1"]
    best = table.loc[table.groupby("model")["f1"].idxmax()]
    winners = best["strategy"].unique()
    text = (f"Handling the imbalance lifts F1 from {none.min():.2f}-{none.max():.2f} "
            f"to {best['f1'].min():.2f}-{best['f1'].max():.2f}")
    if len(winners) == 1:
        text += f"; {winners[0].lower()} is best for every model"
    return text
