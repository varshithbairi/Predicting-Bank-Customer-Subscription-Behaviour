"""Unsupervised customer segmentation with K-Means.

Customers are clustered on *who they are* - the seven client attributes (age,
job, marital status, education, credit default, housing loan, personal loan) -
without the target, the campaign or the economic variables.  The resulting
segments are then profiled, including their subscription rate, which K-Means
never saw.  Finally we test whether segment membership adds predictive signal
to a supervised model (K-Means is fitted inside each CV training fold).

K-Means on one-hot data is a pragmatic choice; K-Prototypes (k-modes for the
categorical part) is the textbook alternative for mixed data types.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from .. import config, data, evaluation, plotting
from ..preprocessing import make_preprocessor
from ..reporting import save_table

RS = config.RANDOM_STATE
CLUSTER_FEATURES = config.CLIENT_FEATURES


class KMeansOneHot(BaseEstimator, TransformerMixin):
    """Transformer: fit K-Means, output one-hot cluster membership."""

    def __init__(self, n_clusters: int = 4, random_state: int = RS):
        self.n_clusters = n_clusters
        self.random_state = random_state

    def fit(self, X, y=None):
        self.kmeans_ = KMeans(n_clusters=self.n_clusters, n_init=10, random_state=self.random_state).fit(X)
        return self

    def transform(self, X):
        return np.eye(self.n_clusters)[self.kmeans_.predict(X)]


def run(df: pd.DataFrame | None = None, quick: bool = False, n_clusters: int | None = None) -> dict:
    """Cluster all customers into ``n_clusters`` segments (default ``config.N_SEGMENTS``)."""
    plotting.apply_style()
    df = data.load_dataset() if df is None else df
    pre = make_preprocessor(CLUSTER_FEATURES)
    Z = pre.fit_transform(df[CLUSTER_FEATURES])

    selection = _select_k(Z, range(2, 7) if quick else range(2, 11))
    k = n_clusters or config.N_SEGMENTS
    labels = KMeans(n_clusters=k, n_init=10, random_state=RS).fit_predict(Z)
    labels = _relabel_by_rate(labels, df[config.TARGET].to_numpy())
    profiles = _profile(df, labels)
    _plot_selection(selection, k, _rate_spread(Z, df, selection))
    _plot_profiles(profiles, df[config.TARGET].mean() * 100)
    _plot_map(Z, labels, profiles)
    return {"k_selection": selection, "profiles": profiles,
            "cluster_feature": _cluster_as_feature(df, k, quick)}


# --------------------------------------------------------------------------- #
def _select_k(Z: np.ndarray, ks) -> pd.DataFrame:
    rows = []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=RS).fit(Z)
        rows.append({
            "k": k,
            "inertia": km.inertia_,
            "silhouette": silhouette_score(Z, km.labels_, sample_size=min(10_000, len(Z)), random_state=RS),
            "davies_bouldin": davies_bouldin_score(Z, km.labels_),
        })
    table = pd.DataFrame(rows)
    save_table(table, "clustering_k_selection")
    print("  " + "  ".join(f"k={r.k}: sil {r.silhouette:.3f}" for r in table.itertuples()), flush=True)
    return table


def _relabel_by_rate(labels: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Renumber clusters 0..k-1 by decreasing subscription rate (C1 = best segment)."""
    rates = pd.Series(y).groupby(labels).mean().sort_values(ascending=False)
    mapping = {old: new for new, old in enumerate(rates.index)}
    return np.vectorize(mapping.get)(labels)


TRAIT_TEXT = {
    ("housing", "yes"): "has a housing loan", ("housing", "no"): "no housing loan",
    ("loan", "yes"): "has a personal loan", ("loan", "no"): "no personal loan",
    ("default", "unknown"): "credit-default status unknown", ("default", "no"): "no credit default",
    ("marital", "single"): "single", ("marital", "married"): "married",
    ("marital", "divorced"): "divorced or widowed",
}


def _distinctive_trait(df: pd.DataFrame, mask: np.ndarray) -> str:
    """The client attribute value most over-represented in a segment, vs. all customers."""
    best = None
    for col in ["job", "marital", "education", "default", "housing", "loan"]:
        overall = df[col].value_counts(normalize=True)
        seg = df.loc[mask, col].value_counts(normalize=True)
        diff = seg.sub(overall, fill_value=0)
        val = diff.idxmax()
        if best is None or diff[val] > best[0]:
            best = (diff[val], col, val, seg.get(val, 0.0) * 100, overall[val] * 100)
    _, col, val, share, overall = best
    text = TRAIT_TEXT.get((col, val), val if col in ("job", "education") else f"{col} = {val}")
    return f"{text}: {share:.0f}% (vs {overall:.0f}% overall)"


def _mode(s: pd.Series) -> str:
    return str(s.value_counts().index[0])


def _mode_share(s: pd.Series) -> float:
    return float(s.value_counts(normalize=True).iloc[0] * 100)


def _profile(df: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    d = df.assign(cluster=labels)
    g = d.groupby("cluster")
    prof = pd.DataFrame({
        "customers": g.size(),
        "share_pct": g.size() / len(d) * 100,
        "subscription_rate_pct": g[config.TARGET].mean() * 100,
        "mean_age": g["age"].mean(),
        "top_job": g["job"].agg(_mode),
        "top_job_share_pct": g["job"].agg(_mode_share),
        "top_education": g["education"].agg(_mode),
        "top_marital": g["marital"].agg(_mode),
        "default_unknown_pct": g["default"].agg(lambda s: (s == "unknown").mean() * 100),
        "housing_loan_pct": g["housing"].agg(lambda s: (s == "yes").mean() * 100),
        "personal_loan_pct": g["loan"].agg(lambda s: (s == "yes").mean() * 100),
    }).reset_index()
    prof["distinctive_trait"] = [_distinctive_trait(df, labels == c) for c in prof["cluster"]]
    prof["cluster"] = [f"C{i + 1}" for i in prof["cluster"]]
    prof["description"] = [f"avg. age {r.mean_age:.0f} · {r.distinctive_trait}" for r in prof.itertuples()]
    save_table(prof, "clustering_profiles")
    return prof


def _rate_spread(Z: np.ndarray, df: pd.DataFrame, selection: pd.DataFrame) -> float:
    """Max - min subscription rate (percentage points) across the highest-silhouette k's clusters."""
    best_k = int(selection.loc[selection["silhouette"].idxmax(), "k"])
    labels = KMeans(n_clusters=best_k, n_init=10, random_state=RS).fit_predict(Z)
    rates = df[config.TARGET].groupby(labels).mean() * 100
    return float(rates.max() - rates.min())


def _plot_selection(selection: pd.DataFrame, k: int, best_spread: float) -> None:
    best = selection.loc[selection["silhouette"].idxmax()]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.9))
    for ax, col, label in ((ax1, "inertia", "Inertia (within-cluster sum of squares)"),
                           (ax2, "silhouette", "Silhouette score (higher = better separated)")):
        ax.plot(selection["k"], selection[col], marker="o", color=plotting.SERIES[0])
        chosen = selection.loc[selection["k"] == k, col].iloc[0]
        ax.plot([k], [chosen], marker="o", markersize=9, color=plotting.SERIES[0],
                markeredgecolor=plotting.SURFACE, markeredgewidth=1.5)
        ax.annotate(f"k = {k} (used)", xy=(k, chosen), xytext=(8, 8 if col == "inertia" else -16),
                    textcoords="offset points", fontsize=8.5, color=plotting.INK_2)
        ax.set_xlabel("Number of clusters k")
        ax.set_title(label, fontsize=10)
        ax.set_xticks(selection["k"])
    if int(best["k"]) != k:
        ax2.annotate(f"k = {int(best['k'])}: highest silhouette, but its segments'\n"
                     f"subscription rates differ by only {best_spread:.1f} points",
                     xy=(best["k"], best["silhouette"]), xytext=(14, -18), textcoords="offset points",
                     fontsize=8, color=plotting.INK_2, va="top")
    if selection["inertia"].max() > 10_000:
        plotting.thousands(ax1, "y")
    fig.tight_layout()
    plotting.suptitle(fig, f"The silhouette stays low for every k ({selection['silhouette'].min():.2f}-"
                           f"{selection['silhouette'].max():.2f}): customers form no sharply separated groups",
                      "K-Means on the 7 client attributes (scaled age + one-hot categoricals), all 41,176 customers")
    plotting.save(fig, "clustering_k_selection")


def _plot_profiles(profiles: pd.DataFrame, overall: float) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 0.7 * len(profiles) + 1.6))
    labels = [f"{r.cluster} · {r.share_pct:.0f}% of customers\n{r.description}" for r in profiles.itertuples()]
    plotting.hbar(ax, labels, profiles["subscription_rate_pct"].to_numpy(), fmt="{:.1f}%")
    ax.set_xlim(0, profiles["subscription_rate_pct"].max() * 1.25)
    plotting.reference_line(ax, overall, f"overall {overall:.1f}%")
    ax.set_xlabel("Subscription rate within the segment (%) - the target was not used for clustering")
    ax.set_title("Segments found without the target still differ in how often they subscribe", pad=18)
    plotting.save(fig, "clustering_segment_rates")


def _plot_map(Z: np.ndarray, labels: np.ndarray, profiles: pd.DataFrame, n: int = 6000) -> None:
    Z2 = PCA(n_components=2, random_state=RS).fit_transform(Z)
    rng = np.random.default_rng(RS)
    idx = rng.choice(len(Z2), size=min(n, len(Z2)), replace=False)
    k = len(profiles)
    cols = min(k, int(np.ceil(k / 2)) if k > 3 else k)   # 5 segments -> 3 + 2 panels
    rows = int(np.ceil(k / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.0 * rows), sharex=True, sharey=True,
                             squeeze=False)
    for c, ax in enumerate(axes.flat):
        if c >= k:
            ax.set_visible(False)
            continue
        ax.scatter(Z2[idx, 0], Z2[idx, 1], s=4, color=plotting.DEEMPH, linewidths=0)
        m = idx[labels[idx] == c]
        ax.scatter(Z2[m, 0], Z2[m, 1], s=5, color=plotting.SERIES[0], alpha=0.6, linewidths=0)
        r = profiles.iloc[c]
        ax.set_title(f"{r.cluster} ({r.share_pct:.0f}%) · {r.subscription_rate_pct:.1f}% subscribe", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    plotting.suptitle(fig, "Where each segment sits in the first two principal components",
                      "Grey: all customers (random sample); blue: members of the segment")
    plotting.save(fig, "clustering_segment_map")


def _cluster_as_feature(df: pd.DataFrame, k: int, quick: bool) -> pd.DataFrame:
    """Does adding the K-Means segment (fitted on training folds only) help prediction?"""
    features = config.MODEL_FEATURES
    train, _ = data.split_train_test(df)
    X, y = data.xy(train, features)
    cv = evaluation.cv_splitter(3 if quick else config.CV_FOLDS)
    models_ = {
        "Logistic Regression": LogisticRegression(C=0.1, max_iter=5000),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=20, random_state=RS),
    }
    rows = []
    for name, clf in models_.items():
        base = Pipeline([("pre", make_preprocessor(features)), ("clf", clone(clf))])
        with_segment = Pipeline([
            ("features", ColumnTransformer([
                ("base", make_preprocessor(features), features),
                ("segment", Pipeline([("pre", make_preprocessor(CLUSTER_FEATURES)),
                                      ("kmeans", KMeansOneHot(n_clusters=k))]), CLUSTER_FEATURES),
            ])),
            ("clf", clone(clf)),
        ])
        for label, est in (("without segment", base), (f"with K-Means segment (k={k})", with_segment)):
            m = evaluation.cross_validated(est, X, y, cv=cv)
            rows.append({"model": name, "features": label, **m})
    table = pd.DataFrame(rows)
    save_table(table, "clustering_segment_as_feature")
    print(table[["model", "features", "roc_auc", "pr_auc"]].round(4).to_string(index=False), flush=True)
    return table
