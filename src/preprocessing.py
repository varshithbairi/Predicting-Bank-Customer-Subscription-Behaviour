"""Feature preprocessing: one-hot encoding for categoricals, scaling for numerics."""
from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config


def split_types(features: list[str]) -> tuple[list[str], list[str]]:
    """Split a feature list into (numeric, categorical) columns."""
    numeric = [f for f in features if f in config.NUMERIC_FEATURES]
    categorical = [f for f in features if f in config.CATEGORICAL_FEATURES]
    unknown = set(features) - set(numeric) - set(categorical)
    if unknown:
        raise ValueError(f"Features without a declared type: {sorted(unknown)}")
    return numeric, categorical


def make_preprocessor(features: list[str], scale: bool = True) -> ColumnTransformer:
    """Column transformer used by every model.

    * numeric columns -> ``StandardScaler`` (needed by distance / margin based
      models such as KNN, SVM and regularised logistic regression; harmless
      for trees)
    * categorical columns -> dense one-hot encoding; categories never seen
      during ``fit`` are ignored at prediction time instead of raising

    The transformer is always fitted inside a ``Pipeline`` so that scaling
    statistics and categories are learned from training folds only (no leakage
    from validation / test rows).
    """
    numeric, categorical = split_types(features)
    transformers = []
    if numeric:
        transformers.append(("num", StandardScaler() if scale else "passthrough", numeric))
    if categorical:
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                             categorical))
    return ColumnTransformer(transformers, verbose_feature_names_out=False)


def original_feature(encoded_name: str, features: list[str]) -> str:
    """Map an encoded column name (e.g. ``job_admin.``) back to its source feature."""
    if encoded_name in features:
        return encoded_name
    # longest match first so "day_of_week_mon" maps to "day_of_week", not "day"
    for feat in sorted(features, key=len, reverse=True):
        if encoded_name.startswith(feat + "_"):
            return feat
    return encoded_name
