"""Principal Component Analysis.

* Explained variance of the 63 encoded features (10 scaled numeric + 53 one-hot).
* Loadings: which original features drive the leading components.
* 2-D projection of the customers coloured by outcome.
* Classification performance vs. number of retained components for logistic
  regression, KNN, Gaussian Naive Bayes and a decision tree (5-fold CV).

Note: PCA is fitted inside each CV training fold (it is a pipeline step), so no
information from validation rows leaks into the projection.  Standardised
numeric columns have variance 1 while a one-hot column has variance p(1-p) <= 0.25,
so the leading components are dominated by the numeric (mostly economic) inputs.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from .. import config, data, evaluation, plotting
from ..preprocessing import make_preprocessor
from ..reporting import save_table

RS = config.RANDOM_STATE


def _models() -> dict:
    return {
        "Logistic Regression": LogisticRegression(C=0.1, max_iter=5000),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=51),
        "Naive Bayes": GaussianNB(),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=20, random_state=RS),
    }


def run(df: pd.DataFrame | None = None, quick: bool = False) -> dict:
    plotting.apply_style()
    df = data.load_dataset() if df is None else df
    features = config.MODEL_FEATURES
    train, _ = data.split_train_test(df)
    X, y = data.xy(train, features)

    pre = make_preprocessor(features).fit(X)
    Z = pre.transform(X)
    names = pre.get_feature_names_out()
    pca = PCA(random_state=RS).fit(Z)

    variance = _explained_variance(pca)
    loadings = _loadings(pca, names)
    _scatter(pca.transform(Z)[:, :2], y.to_numpy(), pca.explained_variance_ratio_, loadings)
    sweep = _component_sweep(X, y, features, Z.shape[1], quick)
    return {"explained_variance": variance, "loadings": loadings, "component_sweep": sweep}


def _explained_variance(pca: PCA) -> pd.DataFrame:
    evr = pca.explained_variance_ratio_
    cum = np.cumsum(evr)
    table = pd.DataFrame({"component": np.arange(1, len(evr) + 1), "explained_variance_ratio": evr,
                          "cumulative": cum})
    save_table(table, "pca_explained_variance")
    needed = {t: int(np.searchsorted(cum, t) + 1) for t in (0.80, 0.90, 0.95, 0.99)}
    save_table(pd.DataFrame({"variance_retained": [f"{int(t * 100)}%" for t in needed],
                             "components_needed": list(needed.values())}), "pca_components_needed")

    show = 30
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.4))
    ax1.bar(table["component"][:show], evr[:show] * 100, width=0.7, color=plotting.SERIES[0])
    ax1.set_xlabel("Principal component")
    ax1.set_ylabel("Variance explained (%)")
    ax1.grid(axis="x", visible=False)
    ax1.set_title(f"Individual components (first {show} of {len(evr)})", fontsize=10)
    ax2.plot(table["component"], cum * 100, color=plotting.SERIES[0], marker="o", markersize=3)
    for t, n, dy in ((0.90, needed[0.90], -22), (0.95, needed[0.95], -9)):
        ax2.plot([n], [cum[n - 1] * 100], marker="o", markersize=7, color=plotting.SERIES[0],
                 markeredgecolor=plotting.SURFACE, markeredgewidth=1.5)
        ax2.annotate(f"{int(t * 100)}% with {n} components", xy=(n, cum[n - 1] * 100),
                     xytext=(n + 10, cum[n - 1] * 100 + dy), fontsize=8, color=plotting.INK_2,
                     arrowprops={"arrowstyle": "-", "color": plotting.MUTED, "linewidth": 0.8})
    ax2.set_ylim(0, 101)
    ax2.set_xlabel("Number of components")
    ax2.set_ylabel("Cumulative variance explained (%)")
    ax2.set_title("Cumulative", fontsize=10)
    fig.tight_layout()
    plotting.suptitle(fig, f"{needed[0.90]} of {len(evr)} components keep 90% of the variance",
                      "PCA on standardised numeric + one-hot encoded features (training set)")
    plotting.save(fig, "pca_explained_variance")
    return table


def _loadings(pca: PCA, names, n_components: int = 3, top: int = 8) -> pd.DataFrame:
    rows = []
    for i in range(n_components):
        comp = pca.components_[i]
        for j in np.argsort(-np.abs(comp))[:top]:
            rows.append({"component": f"PC{i + 1}", "encoded_feature": names[j], "loading": comp[j]})
    table = pd.DataFrame(rows)
    save_table(table, "pca_loadings")
    return table


def _scatter(Z2: np.ndarray, y: np.ndarray, evr: np.ndarray, loadings: pd.DataFrame, n: int = 6000) -> None:
    rng = np.random.default_rng(RS)
    idx = rng.choice(len(y), size=min(n, len(y)), replace=False)
    top = {pc: ", ".join(loadings.loc[loadings["component"] == pc, "encoded_feature"].head(3))
           for pc in ("PC1", "PC2")}
    fig, ax = plt.subplots(figsize=(7.4, 5.6))
    for cls in (0, 1):     # draw the rare class last so it stays visible
        m = idx[y[idx] == cls]
        ax.scatter(Z2[m, 0], Z2[m, 1], s=7, alpha=0.35 if cls == 0 else 0.55, linewidths=0,
                   color=plotting.CLASS_COLORS[cls], label=plotting.CLASS_NAMES[cls])
    ax.set_xlabel(f"PC1 ({evr[0]:.0%} of variance) - driven by {top['PC1']}")
    ax.set_ylabel(f"PC2 ({evr[1]:.0%}) - driven by {top['PC2']}")
    legend = ax.legend(loc="upper right", markerscale=3)
    for h in legend.legend_handles:
        h.set_alpha(1)
    ax.set_title(f"Customers projected on the first two components ({len(idx):,} random rows)")
    plotting.save(fig, "pca_scatter")


def _component_sweep(X, y, features, n_total: int, quick: bool) -> pd.DataFrame:
    grid = [1, 2, 3, 5, 8, 10, 15, 20, 30, 40, 50, n_total] if not quick else [2, 10, n_total]
    cv = evaluation.cv_splitter(3 if quick else config.CV_FOLDS)
    rows = []
    for name, clf in _models().items():
        base = Pipeline([("pre", make_preprocessor(features)), ("clf", clone(clf))])
        m = evaluation.cross_validated(base, X, y, cv=cv)
        rows.append({"model": name, "n_components": "no PCA", **m})
        for k in grid:
            pipe = Pipeline([("pre", make_preprocessor(features)), ("pca", PCA(n_components=k, random_state=RS)),
                             ("clf", clone(clf))])
            m = evaluation.cross_validated(pipe, X, y, cv=cv)
            rows.append({"model": name, "n_components": k, **m})
        print(f"  {name:20s} no PCA AUC {rows[-len(grid) - 1]['roc_auc']:.3f}  "
              f"best with PCA {max(r['roc_auc'] for r in rows[-len(grid):]):.3f}", flush=True)
    table = pd.DataFrame(rows)
    table["n_components"] = table["n_components"].astype(str)
    save_table(table, "pca_component_sweep")

    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    for name in _models():
        t = table[table["model"] == name]
        no_pca = float(t.loc[t["n_components"] == "no PCA", "roc_auc"].iloc[0])
        t = t[t["n_components"] != "no PCA"]
        ax.plot(t["n_components"].astype(int), t["roc_auc"], marker="o", markersize=4,
                color=plotting.MODEL_COLORS[name], label=f"{name}  (no PCA: {no_pca:.3f})")
    ax.set_xlabel("Number of principal components kept")
    ax.set_ylabel("Cross-validated ROC-AUC")
    ax.legend(loc="lower right")
    ax.set_title(_headline(table), fontsize=10)
    plotting.save(fig, "pca_component_sweep")
    return table


def _headline(table: pd.DataFrame) -> str:
    """Title derived from the sweep results (smallest k matching LR's full-feature AUC)."""
    def model_rows(name):
        t = table[table["model"] == name]
        full = float(t.loc[t["n_components"] == "no PCA", "roc_auc"].iloc[0])
        t = t[t["n_components"] != "no PCA"].assign(k=lambda d: d["n_components"].astype(int))
        return full, t

    full, lr = model_rows("Logistic Regression")
    k_match = int(lr.loc[lr["roc_auc"] >= full - 0.005, "k"].min())
    gains = {}
    for name in table["model"].unique():
        base, t = model_rows(name)
        gains[name] = float(t["roc_auc"].max()) - base
    text = f"{k_match} components get within 0.005 of logistic regression's full-feature AUC"
    improved = {n: g for n, g in gains.items() if g > 0.003}
    if improved:
        text += "; PCA lifts " + ", ".join(f"{n} (+{g:.3f})" for n, g in improved.items())
    else:
        text += "; no model scores higher with PCA than without"
    return text
