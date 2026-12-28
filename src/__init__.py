"""Predicting bank customer term-deposit subscription with machine learning.

Package layout
--------------
config         paths, constants and feature groups
data           download, load and clean the UCI Bank Marketing dataset
preprocessing  scikit-learn column transformers (encoding + scaling)
models         model zoo with hyper-parameter grids
evaluation     metrics, decision-threshold tuning, cross-validation helpers
plotting       shared chart style and figure helpers
experiments    one module per study (EDA, model comparison, class imbalance,
               feature analysis, PCA, clustering)
"""
