"""How much does each input matter, and which inputs can we drop?

1. Leakage + feature-group ablation: Client -> +Contact -> +History -> +Economic
   (= every pre-call feature) -> +Duration (leaky benchmark), plus each group
   alone.  Logistic regression and random forest, 5-fold CV on the training set.
2. Mutual information between every feature and the target (training set).
3. Permutation importance on the hold-out test set (drop in ROC-AUC when one
   feature's values are shuffled) for logistic regression and random forest.
4. Logistic-regression coefficients on standardised inputs (direction of effect).
5. Feature selection: keep only the top-k features ranked by mutual information.
   (The ranking is computed once on the whole training set, a small optimistic
   bias that is negligible with 33k rows and 20 candidate features.)
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from .. import config, data, evaluation, plotting
from ..preprocessing import make_preprocessor
from ..reporting import save_table

RS = config.RANDOM_STATE
MODEL_KEYS = {"Logistic Regression": "lr", "Random Forest": "rf"}


def _models(quick: bool) -> dict:
    return {
        "Logistic Regression": (LogisticRegression(C=0.1, max_iter=5000), -1),
        "Random Forest": (RandomForestClassifier(n_estimators=100 if quick else 200, min_samples_leaf=5,
                                                 n_jobs=1, random_state=RS), 8),
    }


def _pipe(clf, features):
    return Pipeline([("pre", make_preprocessor(features)), ("clf", clone(clf))])


def run(df: pd.DataFrame | None = None, quick: bool = False) -> dict:
    plotting.apply_style()
    df = data.load_dataset() if df is None else df
    train, test = data.split_train_test(df)
    y_train, y_test = train[config.TARGET], test[config.TARGET]
    cv = evaluation.cv_splitter(3 if quick else config.CV_FOLDS)
    models_ = _models(quick)

    mi = _mutual_information(train, y_train)
    out = {
        "group_ablation": _group_ablation(train, y_train, cv, models_),
        "mutual_information": mi,
        "permutation_importance": _permutation_importance(train, test, models_, quick),
        "lr_coefficients": _lr_coefficients(train, y_train),
        "top_k_selection": _top_k(train, y_train, cv, models_, mi, quick),
    }
    return out


# --------------------------------------------------------------------------- #
def _group_ablation(train, y, cv, models_) -> pd.DataFrame:
    c, k, h, e = (config.CLIENT_FEATURES, config.CONTACT_FEATURES, config.HISTORY_FEATURES,
                  config.ECONOMIC_FEATURES)
    configs = [
        ("Client only", c, "cumulative"),
        ("Client + Contact", c + k, "cumulative"),
        ("Client + Contact + History", c + k + h, "cumulative"),
        ("+ Economic = all pre-call features", c + k + h + e, "cumulative"),
        ("+ Duration (leaks the outcome)", c + k + h + e + config.LEAKY_FEATURES, "leakage"),
        ("Contact only", k, "single group"),
        ("History only", h, "single group"),
        ("Economic only", e, "single group"),
    ]
    rows = []
    for label, feats, kind in configs:
        for name, (clf, n_jobs) in models_.items():
            m = evaluation.cross_validated(_pipe(clf, feats), train[feats], y, cv=cv, n_jobs=n_jobs)
            rows.append({"feature_set": label, "kind": kind, "n_features": len(feats), "model": name, **m})
        print(f"  {label:38s} " + "  ".join(f"{r['model'][:6]} AUC {r['roc_auc']:.3f}" for r in rows[-2:]),
              flush=True)
    table = pd.DataFrame(rows)
    save_table(table, "features_group_ablation")

    wide = table.pivot(index="feature_set", columns="model", values="roc_auc").reindex([c[0] for c in configs])
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    plotting.dot_plot(ax, wide.index, {m: wide[m].to_numpy() for m in models_},
                      {m: plotting.MODEL_COLORS[m] for m in models_})
    ax.axhline(3.5, color=plotting.AXIS, linewidth=0.8)    # separates leakage row
    ax.axhline(2.5, color=plotting.AXIS, linewidth=0.8)    # separates single-group rows
    ax.set_xlim(0.5, 1.0)
    ax.set_xlabel("Cross-validated ROC-AUC (0.5 = chance)")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncols=2)
    ax.set_title("Duration inflates AUC; among pre-call inputs, the economic context matters most", pad=28)
    plotting.save(fig, "features_group_ablation")
    return table


def _mutual_information(train, y) -> pd.DataFrame:
    feats = config.MODEL_FEATURES + config.LEAKY_FEATURES
    X = train[feats].copy()
    cats = [f for f in feats if f in config.CATEGORICAL_FEATURES]
    codes = OrdinalEncoder().fit_transform(X[cats])
    for i, col in enumerate(cats):          # replace each text column by its integer codes
        X[col] = codes[:, i]
    discrete = [f in cats or f == "prev_contacted" for f in feats]
    mi = mutual_info_classif(X.astype(float), y, discrete_features=discrete, random_state=RS)
    table = (pd.DataFrame({"feature": feats, "mutual_information": mi,
                           "group": [_group_of(f) for f in feats]})
             .sort_values("mutual_information", ascending=False).reset_index(drop=True))
    save_table(table, "features_mutual_information")

    fig, ax = plt.subplots(figsize=(7.6, 6.2))
    labels = [f"{f}  (excluded: leakage)" if f in config.LEAKY_FEATURES else f for f in table["feature"]]
    y_pos = np.arange(len(table))[::-1]
    colors = [plotting.MUTED if f in config.LEAKY_FEATURES else plotting.SERIES[0] for f in table["feature"]]
    ax.barh(y_pos, table["mutual_information"], height=0.62, color=colors)
    for yi, v in zip(y_pos, table["mutual_information"]):
        ax.text(v + 0.0006, yi, f"{v:.3f}", va="center", fontsize=7.5, color=plotting.INK_2)
    ax.set_yticks(y_pos, labels)
    ax.tick_params(axis="y", length=0, labelcolor=plotting.INK_2)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Mutual information with the target (nats)")
    ax.set_title("Mutual information: economic indicators and campaign history lead")
    plotting.save(fig, "features_mutual_information")
    return table


def _group_of(feature: str) -> str:
    for name, feats in config.FEATURE_GROUPS.items():
        if feature in feats:
            return name
    return "Leaky"


def _permutation_importance(train, test, models_, quick) -> pd.DataFrame:
    feats = config.MODEL_FEATURES
    rows = []
    for name, (clf, n_jobs) in models_.items():
        model = _pipe(clf, feats).fit(train[feats], train[config.TARGET])
        result = permutation_importance(model, test[feats], test[config.TARGET], scoring="roc_auc",
                                        n_repeats=2 if quick else 5, random_state=RS, n_jobs=8)
        for f, mean, std in zip(feats, result.importances_mean, result.importances_std):
            rows.append({"model": name, "feature": f, "auc_drop_mean": mean, "auc_drop_std": std})
    table = pd.DataFrame(rows)
    save_table(table, "features_permutation_importance")

    wide = table.pivot(index="feature", columns="model", values="auc_drop_mean")
    wide = wide.loc[wide.max(axis=1).sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(8.4, 8.2))
    plotting.grouped_hbar(ax, wide.index, {m: wide[m].to_numpy() for m in models_},
                          {m: plotting.MODEL_COLORS[m] for m in models_}, fmt=None)
    ax.axvline(0, color=plotting.AXIS, linewidth=0.8)
    ax.set_xlabel("Drop in test ROC-AUC when the feature is shuffled")
    ax.legend(loc="lower right")
    ax.set_title("Permutation importance on the test set (collinear features distort it - see README)")
    plotting.save(fig, "features_permutation_importance")
    return table


def _lr_coefficients(train, y, top: int = 20) -> pd.DataFrame:
    feats = config.MODEL_FEATURES
    model = _pipe(LogisticRegression(C=0.1, max_iter=5000), feats).fit(train[feats], y)
    names = model.named_steps["pre"].get_feature_names_out()
    coef = model.named_steps["clf"].coef_.ravel()
    table = (pd.DataFrame({"encoded_feature": names, "coefficient": coef, "odds_ratio": np.exp(coef)})
             .assign(abs_coef=lambda d: d["coefficient"].abs())
             .sort_values("abs_coef", ascending=False).drop(columns="abs_coef").reset_index(drop=True))
    save_table(table, "features_lr_coefficients")

    t = table.head(top)
    fig, ax = plt.subplots(figsize=(8, 6.6))
    y_pos = np.arange(len(t))[::-1]
    pos, neg = plotting.SERIES[0], plotting.SERIES[7]
    colors = [pos if c > 0 else neg for c in t["coefficient"]]
    ax.barh(y_pos, t["coefficient"], height=0.62, color=colors)
    ax.axvline(0, color=plotting.AXIS, linewidth=0.8)
    ax.set_yticks(y_pos, t["encoded_feature"])
    ax.tick_params(axis="y", length=0, labelcolor=plotting.INK_2)
    ax.grid(axis="y", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=pos), plt.Rectangle((0, 0), 1, 1, color=neg)]
    ax.legend(handles, ["Raises the odds of subscribing", "Lowers the odds"], loc="lower right")
    ax.set_xlabel("Coefficient (log-odds per 1 SD, or vs. other categories)")
    ax.set_title(f"Logistic regression: the {top} largest coefficients")
    plotting.save(fig, "features_lr_coefficients")
    return table


def _top_k(train, y, cv, models_, mi, quick) -> pd.DataFrame:
    ranked = [f for f in mi["feature"] if f not in config.LEAKY_FEATURES]
    ks = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, len(ranked)] if not quick else [1, 3, 6, len(ranked)]
    rows = []
    for k in ks:
        feats = ranked[:k]
        for name, (clf, n_jobs) in models_.items():
            m = evaluation.cross_validated(_pipe(clf, feats), train[feats], y, cv=cv, n_jobs=n_jobs)
            rows.append({"k": k, "features": ", ".join(feats), "model": name, **m})
    table = pd.DataFrame(rows)
    save_table(table, "features_top_k_selection")

    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    for name in models_:
        t = table[table["model"] == name]
        color = plotting.MODEL_COLORS[name]
        ax.plot(t["k"], t["roc_auc"], marker="o", color=color, label=name)
        ax.fill_between(t["k"], t["roc_auc"] - t["roc_auc_std"], t["roc_auc"] + t["roc_auc_std"],
                        color=color, alpha=0.12, linewidth=0)
    # smallest k reaching 99.5% of each model's all-feature AUC -> data-driven title
    enough = {}
    for name in models_:
        t = table[table["model"] == name]
        target = t["roc_auc"].iloc[-1] * 0.995
        enough[name] = int(t.loc[t["roc_auc"] >= target, "k"].iloc[0])
    ax.set_xticks(ks)
    ax.set_xlabel("Number of features kept (ranked by mutual information)")
    ax.set_ylabel("Cross-validated ROC-AUC")
    ax.legend(loc="lower right")
    ax.set_title("Features needed to reach 99.5% of the all-feature AUC: "
                 + ", ".join(f"{n} {k}" for n, k in enough.items()), fontsize=10)
    plotting.save(fig, "features_top_k_selection")
    return table
