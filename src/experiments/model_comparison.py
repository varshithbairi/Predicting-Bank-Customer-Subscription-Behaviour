"""Supervised model comparison - the core experiment.

Protocol
--------
1. Stratified 80/20 split: training set (32,940 rows) and hold-out test set (8,236 rows).
2. Each model is tuned with GridSearchCV (5-fold stratified CV, ROC-AUC) on the
   training set only.  ``duration`` is excluded (target leakage).
3. Out-of-fold scores of the tuned model give the decision threshold that
   maximises F1 - again using training data only.
4. The tuned model is evaluated once on the untouched test set, at the default
   threshold and at the F1-tuned threshold.
5. Extra checks: decision-tree depth vs. train/validation AUC (over-fitting)
   and a chronological split (generalisation to *future* calls).
"""
from __future__ import annotations

import json
import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.model_selection import GridSearchCV, cross_val_predict, cross_val_score, train_test_split, validation_curve
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from .. import config, data, evaluation, models, plotting
from ..preprocessing import make_preprocessor
from ..reporting import save_table

GAIN_LEVELS = [5, 10, 20, 30, 50]


def run(df: pd.DataFrame | None = None, quick: bool = False) -> dict:
    plotting.apply_style()
    config.ensure_output_dirs()
    df = data.load_dataset() if df is None else df
    features = config.MODEL_FEATURES
    train, test = data.split_train_test(df)
    X_train, y_train = data.xy(train, features)
    X_test, y_test = data.xy(test, features)
    cv = evaluation.cv_splitter(3 if quick else config.CV_FOLDS)

    specs = [models.baseline_spec(), *models.get_model_specs(quick)]
    results, grids = [], []
    for spec in specs:
        start = time.perf_counter()
        res, grid = _tune_and_evaluate(spec, features, X_train, y_train, X_test, y_test, cv)
        results.append(res)
        grids.append(grid)
        print(f"  {spec.name:26s} CV AUC {res['cv_roc_auc']:.4f}  test AUC {res['metrics_tuned']['roc_auc']:.4f}"
              f"  F1 {res['metrics_tuned']['f1']:.3f}  ({time.perf_counter() - start:.0f}s)", flush=True)

    out = {
        "summary": _summary_table(results),
        "test_metrics": _metrics_table(results),
        "grid_search": pd.concat(grids, ignore_index=True),
        "cumulative_gains": _cumulative_gains(results, y_test),
    }
    save_table(out["grid_search"], "models_grid_search")
    _plot_curves(results, y_test)
    _plot_threshold_metrics(results)
    _plot_confusion_matrices(results, y_test)
    out["tree_depth_curve"] = _tree_depth_curve(features, X_train, y_train, cv, quick)
    out["temporal_check"] = _temporal_check(df, features, specs[1:], results[1:])
    out["champion"] = _save_champion(results[1:], features)
    return out


# --------------------------------------------------------------------------- #
# Tuning + evaluation of one model
# --------------------------------------------------------------------------- #
def _subsample(X: pd.DataFrame, y: pd.Series, max_rows: int | None):
    if max_rows is None or len(X) <= max_rows:
        return X, y
    X_sub, _, y_sub, _ = train_test_split(X, y, train_size=max_rows, stratify=y,
                                          random_state=config.RANDOM_STATE)
    return X_sub, y_sub


def _tune_and_evaluate(spec, features, X_train, y_train, X_test, y_test, cv):
    X_fit, y_fit = _subsample(X_train, y_train, spec.max_train_rows)
    pipe = spec.pipeline(features)
    start = time.perf_counter()
    if spec.param_grid:
        search = GridSearchCV(pipe, spec.param_grid, scoring="roc_auc", cv=cv, n_jobs=spec.n_jobs)
        search.fit(X_fit, y_fit)
        best = search.best_estimator_
        i = search.best_index_
        cv_auc = float(search.cv_results_["mean_test_score"][i])
        cv_std = float(search.cv_results_["std_test_score"][i])
        best_params = {k.removeprefix("clf__"): v for k, v in search.best_params_.items()}
        grid = pd.DataFrame({
            "model": spec.name,
            "params": [json.dumps({k.removeprefix("clf__"): v for k, v in p.items()}) for p in search.cv_results_["params"]],
            "cv_roc_auc_mean": search.cv_results_["mean_test_score"],
            "cv_roc_auc_std": search.cv_results_["std_test_score"],
            "rank": search.cv_results_["rank_test_score"],
            "mean_fit_time_s": search.cv_results_["mean_fit_time"],
        }).sort_values("rank")
    else:
        scores = cross_val_score(pipe, X_fit, y_fit, cv=cv, scoring="roc_auc")
        best = pipe.fit(X_fit, y_fit)
        cv_auc, cv_std, best_params = float(scores.mean()), float(scores.std()), {}
        grid = pd.DataFrame({"model": [spec.name], "params": ["{}"], "cv_roc_auc_mean": [cv_auc],
                             "cv_roc_auc_std": [cv_std], "rank": [1], "mean_fit_time_s": [np.nan]})
    tuning_time = time.perf_counter() - start

    default_thr = evaluation.default_threshold(best)
    if spec.param_grid:   # F1-optimal threshold from out-of-fold training scores
        oof = cross_val_predict(clone(best), X_fit, y_fit, cv=cv, method=evaluation.score_method(best),
                                n_jobs=spec.n_jobs)
        oof = oof[:, 1] if oof.ndim == 2 else oof
        tuned_thr = evaluation.best_f1_threshold(y_fit, oof)
    else:                 # the constant baseline has nothing to tune
        tuned_thr = default_thr

    test_scores = evaluation.predict_scores(best, X_test)
    result = {
        "name": spec.name,
        "model": best,
        "best_params": best_params,
        "cv_roc_auc": cv_auc,
        "cv_roc_auc_std": cv_std,
        "train_rows": len(X_fit),
        "tuning_time_s": tuning_time,
        "threshold_default": default_thr,
        "threshold_tuned": tuned_thr,
        "test_scores": test_scores,
        "metrics_default": evaluation.classification_metrics(y_test, test_scores, default_thr),
        "metrics_tuned": evaluation.classification_metrics(y_test, test_scores, tuned_thr),
    }
    return result, grid


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #
def _summary_table(results) -> pd.DataFrame:
    rows = []
    for r in results:
        m = r["metrics_tuned"]
        rows.append({
            "model": r["name"],
            "cv_roc_auc": r["cv_roc_auc"],
            "cv_roc_auc_std": r["cv_roc_auc_std"],
            "test_roc_auc": m["roc_auc"],
            "test_pr_auc": m["pr_auc"],
            "test_precision": m["precision"],
            "test_recall": m["recall"],
            "test_f1": m["f1"],
            "test_f1_at_default_threshold": r["metrics_default"]["f1"],
            "test_accuracy": m["accuracy"],
            "f1_threshold": r["threshold_tuned"],
            "train_rows": r["train_rows"],
            "tuning_time_s": r["tuning_time_s"],
            "best_params": json.dumps(r["best_params"]),
        })
    table = pd.DataFrame(rows)
    save_table(table, "models_summary")
    return table


def _metrics_table(results) -> pd.DataFrame:
    rows = []
    for r in results:
        for label, key, thr in (("default", "metrics_default", r["threshold_default"]),
                                ("F1-tuned", "metrics_tuned", r["threshold_tuned"])):
            rows.append({"model": r["name"], "threshold": label, "threshold_value": thr, **r[key]})
    table = pd.DataFrame(rows)
    save_table(table, "models_test_metrics")
    return table


def _cumulative_gains(results, y_test) -> pd.DataFrame:
    """Share of all subscribers reached when calling only the top-k% ranked customers."""
    y = np.asarray(y_test)
    rows = []
    for r in results:
        order = np.argsort(-r["test_scores"], kind="stable")
        captured = np.cumsum(y[order]) / y.sum() * 100
        row = {"model": r["name"]}
        for pct in GAIN_LEVELS:
            n = int(round(len(y) * pct / 100))
            row[f"subscribers_reached_calling_top_{pct}pct"] = captured[n - 1]
        rows.append(row)
    table = pd.DataFrame(rows)
    save_table(table, "models_cumulative_gains")

    fig, ax = plt.subplots(figsize=(7.2, 5))
    frac = np.arange(1, len(y) + 1) / len(y) * 100
    for r in results[1:]:
        order = np.argsort(-r["test_scores"], kind="stable")
        captured = np.cumsum(y[order]) / y.sum() * 100
        ax.plot(frac, captured, color=plotting.MODEL_COLORS[r["name"]], label=r["name"], linewidth=1.4)
    ax.plot([0, 100], [0, 100], color=plotting.MUTED, linewidth=1.0, label="Random calling order")
    best = max(results[1:], key=lambda r: r["cv_roc_auc"])
    top20 = table.set_index("model").loc[best["name"], "subscribers_reached_calling_top_20pct"]
    ax.annotate(f"{best['name']}: top 20% of calls\nreach {top20:.0f}% of subscribers",
                xy=(20, top20), xytext=(32, top20 - 22), fontsize=8, color=plotting.INK_2,
                arrowprops={"arrowstyle": "-", "color": plotting.MUTED, "linewidth": 0.8})
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 101)
    ax.set_xlabel("Customers called, ranked by predicted score (%)")
    ax.set_ylabel("Subscribers reached (%)")
    ax.set_title("Cumulative gains on the test set: ranking customers before calling")
    ax.legend(loc="lower right")
    plotting.save(fig, "models_cumulative_gains")
    return table


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def _plot_curves(results, y_test) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.2))
    for r in results[1:]:
        color = plotting.MODEL_COLORS[r["name"]]
        fpr, tpr, _ = roc_curve(y_test, r["test_scores"])
        ax1.plot(fpr, tpr, color=color, linewidth=1.4,
                 label=f"{r['name']}  ({roc_auc_score(y_test, r['test_scores']):.3f})")
        precision, recall, _ = precision_recall_curve(y_test, r["test_scores"])
        ax2.plot(recall, precision, color=color, linewidth=1.4,
                 label=f"{r['name']}  ({average_precision_score(y_test, r['test_scores']):.3f})")
    ax1.plot([0, 1], [0, 1], color=plotting.MUTED, linewidth=1.0, label="Chance  (0.500)")
    prevalence = float(np.mean(y_test))
    ax2.axhline(prevalence, color=plotting.MUTED, linewidth=1.0, label=f"Chance  ({prevalence:.3f})")
    ax1.set(xlabel="False positive rate", ylabel="True positive rate (recall)", xlim=(0, 1), ylim=(0, 1.01))
    ax2.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.01))
    ax1.set_title("ROC curves (legend: ROC-AUC)", fontsize=10)
    ax2.set_title("Precision-recall curves (legend: average precision)", fontsize=10)
    ax1.legend(loc="lower right")
    ax2.legend(loc="lower left")
    fig.tight_layout()
    plotting.suptitle(fig, "Model comparison on the hold-out test set (8,236 customers, duration excluded)")
    plotting.save(fig, "models_roc_pr_curves")


def _plot_threshold_metrics(results) -> None:
    names = [r["name"] for r in results]
    series = {k: np.array([r["metrics_tuned"][k] for r in results]) for k in ("precision", "recall", "f1")}
    fig, ax = plt.subplots(figsize=(8.5, 6.4))
    plotting.grouped_hbar(ax, names, series, plotting.METRIC_COLORS,
                          labels={"precision": "Precision", "recall": "Recall", "f1": "F1-score"})
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("Score on the test set (threshold tuned for F1 on training folds)")
    ax.legend(loc="lower right", ncols=3)
    ax.set_title("Precision, recall and F1 of the 'subscribe' class")
    plotting.save(fig, "models_precision_recall_f1")


def _plot_confusion_matrices(results, y_test) -> None:
    n = len(results)
    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.1 * cols, 3.0 * rows))
    for ax, r in zip(axes.flat, results):
        y_pred = (r["test_scores"] >= r["threshold_tuned"]).astype(int)
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
        share = cm / cm.sum(axis=1, keepdims=True)
        norm = plt.Normalize(0, 1)
        ax.imshow(share, cmap=plotting.SEQUENTIAL, norm=norm)
        for (i, j), v in np.ndenumerate(cm):
            rgb = plotting.SEQUENTIAL(norm(share[i, j]))[:3]
            light = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2] < 0.5
            ax.text(j, i, f"{v:,}\n{share[i, j]:.0%}", ha="center", va="center", fontsize=8.5,
                    color="#ffffff" if light else plotting.INK)
        ax.set_xticks([0, 1], ["no", "yes"])
        ax.set_yticks([0, 1], ["no", "yes"])
        ax.set_xlabel("Predicted", fontsize=8.5)
        ax.set_ylabel("Actual", fontsize=8.5)
        ax.tick_params(length=0, labelcolor=plotting.INK_2)
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(r["name"], fontsize=9.5)
    for ax in list(axes.flat)[n:]:
        ax.set_visible(False)
    fig.tight_layout()
    plotting.suptitle(fig, "Confusion matrices on the test set (count and share of each actual class)")
    plotting.save(fig, "models_confusion_matrices")


# --------------------------------------------------------------------------- #
# Over-fitting and generalisation checks
# --------------------------------------------------------------------------- #
def _tree_depth_curve(features, X_train, y_train, cv, quick) -> pd.DataFrame:
    depths = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25] if not quick else [2, 4, 8, 16]
    pipe = Pipeline([("pre", make_preprocessor(features)),
                     ("clf", DecisionTreeClassifier(random_state=config.RANDOM_STATE))])
    train_scores, val_scores = validation_curve(pipe, X_train, y_train, param_name="clf__max_depth",
                                                param_range=depths, cv=cv, scoring="roc_auc", n_jobs=-1)
    table = pd.DataFrame({
        "max_depth": depths,
        "train_roc_auc": train_scores.mean(axis=1), "train_roc_auc_std": train_scores.std(axis=1),
        "validation_roc_auc": val_scores.mean(axis=1), "validation_roc_auc_std": val_scores.std(axis=1),
    })
    save_table(table, "models_tree_depth_curve")

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for key, label, color in (("train", "Training folds", plotting.SERIES[0]),
                              ("validation", "Validation folds", plotting.SERIES[1])):
        mean, std = table[f"{key}_roc_auc"], table[f"{key}_roc_auc_std"]
        ax.plot(depths, mean, marker="o", color=color, label=label)
        ax.fill_between(depths, mean - std, mean + std, color=color, alpha=0.12, linewidth=0)
    best = table.loc[table["validation_roc_auc"].idxmax()]
    ax.annotate(f"best validation AUC {best['validation_roc_auc']:.3f}\nat depth {int(best['max_depth'])}",
                xy=(best["max_depth"], best["validation_roc_auc"]),
                xytext=(best["max_depth"] + 3, best["validation_roc_auc"] - 0.12), fontsize=8,
                color=plotting.INK_2, arrowprops={"arrowstyle": "-", "color": plotting.MUTED, "linewidth": 0.8})
    ax.set_xlabel("Maximum tree depth")
    ax.set_ylabel("ROC-AUC")
    ax.legend(loc="lower left")
    ax.set_title("Deeper trees memorise the training folds but generalise worse")
    plotting.save(fig, "models_tree_depth_curve")
    return table


def _temporal_check(df, features, specs, results) -> pd.DataFrame:
    """Refit each tuned model on the oldest 80% of calls and score the newest 20%."""
    train, test = data.split_temporal(df)
    X_tr, y_tr = data.xy(train, features)
    X_te, y_te = data.xy(test, features)
    rows = []
    for spec, r in zip(specs, results):
        X_fit, y_fit = _subsample(X_tr, y_tr, spec.max_train_rows)
        model = clone(r["model"]).fit(X_fit, y_fit)
        scores = evaluation.predict_scores(model, X_te)
        rows.append({
            "model": r["name"],
            "random_split_roc_auc": r["metrics_tuned"]["roc_auc"],
            "temporal_split_roc_auc": roc_auc_score(y_te, scores),
            "random_split_pr_auc": r["metrics_tuned"]["pr_auc"],
            "temporal_split_pr_auc": average_precision_score(y_te, scores),
            "temporal_train_positive_rate": float(y_tr.mean()),
            "temporal_test_positive_rate": float(y_te.mean()),
        })
    table = pd.DataFrame(rows)
    save_table(table, "models_temporal_check")
    plot_temporal_check(table)
    return table


def plot_temporal_check(table: pd.DataFrame) -> None:
    """Dot plot of random-split vs chronological-split ROC-AUC (re-drawable from the CSV)."""
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    plotting.dot_plot(
        ax, table["model"],
        {"random": table["random_split_roc_auc"].to_numpy(), "temporal": table["temporal_split_roc_auc"].to_numpy()},
        {"random": plotting.SERIES[0], "temporal": plotting.SERIES[1]},
        labels={"random": "Random 80/20 split", "temporal": "Chronological split (train on past, test on future)"})
    ax.set_xlim(0.5, 0.86)
    ax.set_xlabel("Test ROC-AUC (0.5 = chance)")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncols=2)
    best_random = table.loc[table["random_split_roc_auc"].idxmax(), "model"]
    best_future = table.loc[table["temporal_split_roc_auc"].idxmax()]
    dropped = int((table["temporal_split_roc_auc"] < table["random_split_roc_auc"]).sum())
    title = ("Every model loses accuracy on future calls" if dropped == len(table)
             else f"{dropped} of {len(table)} models lose accuracy on future calls")
    if best_future["model"] != best_random:
        title += (f"; {best_future['model']} holds up best ({best_future['temporal_split_roc_auc']:.3f}), "
                  f"{best_random} drops to {table.set_index('model').loc[best_random, 'temporal_split_roc_auc']:.3f}")
    ax.set_title(title, fontsize=10, pad=30)
    plotting.save(fig, "models_temporal_check")


# --------------------------------------------------------------------------- #
# Champion model (chosen by cross-validated ROC-AUC, never by the test set)
# --------------------------------------------------------------------------- #
def _save_champion(results, features) -> dict:
    best = max(results, key=lambda r: r["cv_roc_auc"])
    meta = {
        "model_name": best["name"],
        "selected_by": "highest cross-validated ROC-AUC on the training set",
        "best_params": {k: (v if isinstance(v, (int, float, str, type(None))) else str(v))
                        for k, v in best["best_params"].items()},
        "decision_threshold": best["threshold_tuned"],
        "threshold_rule": "maximises F1 on out-of-fold training predictions",
        "features": features,
        "cv_roc_auc": best["cv_roc_auc"],
        "test_metrics_at_threshold": best["metrics_tuned"],
    }
    joblib.dump({"pipeline": best["model"], **meta}, config.MODELS_DIR / "best_model.joblib", compress=3)
    (config.MODELS_DIR / "best_model.json").write_text(json.dumps(meta, indent=2, default=float))
    print(f"  champion: {best['name']} -> models/best_model.joblib")
    return meta
