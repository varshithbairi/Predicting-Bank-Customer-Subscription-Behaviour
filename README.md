# Predicting Bank Customer Subscription Behaviour Using Machine Learning

**Term project 2026** · Financial analytics, customer behaviour prediction and machine learning

Banks promote term deposits through telephone campaigns. Calling every customer wastes agent time and annoys
people who will never subscribe. This project uses the UCI *Bank Marketing* data to predict, **before a call is
made**, whether a customer will subscribe. It then studies class imbalance, feature relevance, PCA and K-Means
customer segmentation.

## Key results

Hold-out test set of 8,236 customers, `duration` excluded. Precision, recall and F1 use the decision threshold
that maximised F1 on out-of-fold training predictions.

| Model | CV ROC-AUC | Test ROC-AUC | Test PR-AUC | Precision | Recall | F1 | F1 at 0.5 threshold |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Gradient Boosting (extension) | 0.801 | 0.815 | 0.493 | 0.476 | 0.594 | 0.528 | 0.353 |
| Random Forest | 0.798 | 0.812 | 0.488 | 0.464 | 0.607 | 0.526 | 0.492 |
| Logistic Regression | 0.791 | 0.800 | 0.445 | 0.457 | 0.548 | 0.498 | 0.460 |
| Decision Tree | 0.786 | 0.806 | 0.456 | 0.470 | 0.567 | 0.514 | 0.381 |
| K-Nearest Neighbors | 0.785 | 0.800 | 0.446 | 0.451 | 0.583 | 0.508 | 0.320 |
| SVM (RBF kernel) | 0.774 | 0.782 | 0.408 | 0.460 | 0.565 | 0.507 | 0.463 |
| Naive Bayes | 0.772 | 0.780 | 0.385 | 0.421 | 0.446 | 0.433 | 0.436 |
| Baseline (majority class) | 0.500 | 0.500 | 0.113 | 0.000 | 0.000 | 0.000 | 0.000 |

The majority-class baseline is 88.7% *accurate* and never finds a single subscriber, so accuracy is not used to
compare models.

### Headline findings

1. **Targeting value.** Calling only the 20% of customers ranked highest by gradient boosting reaches **67% of all
   subscribers** (random calling: 20%). The top 10% alone reach 46%.
2. **Leakage.** Adding call `duration` lifts CV ROC-AUC from 0.79 to 0.93-0.95. Duration is only known after the
   call, so it is excluded from every realistic model.
3. **Class imbalance.** At the default threshold of 0.5, models find only about a quarter of the subscribers
   (F1 0.34-0.36). **Tuning the decision threshold gives the best F1 for every model (0.48-0.50).** Class weights,
   under-sampling and SMOTE help too. None of them changes ROC-AUC much: they move the operating point, not the
   ranking.
4. **Features.** The five economic indicators are the most informative group. A random forest using only the top
   two features by mutual information (`euribor3m`, `cons_conf_idx`) reaches 99.5% of its all-feature AUC. Client
   demographics alone are weak (AUC about 0.65).
5. **Drift over time.** Trained on the oldest 80% of calls and tested on the newest 20%, every model loses accuracy
   and **the ranking flips**: gradient boosting falls to 0.633 while logistic regression holds up best (0.745).
6. **PCA.** 20 of the 63 encoded dimensions keep 90% of the variance. Models lose less than 0.01 AUC with 2-15
   components, but none scores higher with PCA than without.
7. **K-Means.** There is no strong cluster structure (silhouette 0.12-0.16). Still, 5 segments found without
   using the target have subscription rates from 4.6% to 15.9%. Adding the segment as a feature does not improve
   prediction.

![ROC and precision-recall curves](results/figures/models_roc_pr_curves.png)

![Cumulative gains](results/figures/models_cumulative_gains.png)

![Random vs chronological split](results/figures/models_temporal_check.png)

All other figures are in [`results/figures/`](results/figures/) and are listed with every result table in
[`results/summary.md`](results/summary.md). The notebook explains each one.

## Quick start

Requirements: Python 3.11+ (developed with Python 3.14 on Windows).

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python run_experiments.py
```

The full run takes about 13 minutes on a 16-thread laptop. On first use it downloads the dataset from UCI into
`data/raw/`, then writes every figure to `results/figures/`, every table to `results/tables/`, a summary to
[`results/summary.md`](results/summary.md) and the best model to `models/`.

| Command | What it does |
| --- | --- |
| `python run_experiments.py --quick` | 3-fold CV and smaller grids, a 5-minute smoke test |
| `python run_experiments.py --only eda models` | run selected studies: `eda`, `models`, `imbalance`, `features`, `pca`, `clustering` |
| `python -m src.download` | download the dataset only |
| `python predict.py --input data/raw/bank-additional.csv --output results/predictions_sample.csv` | score customers with the saved model and rank them for calling |

**Notebook.** [`notebooks/bank_marketing_analysis.ipynb`](notebooks/bank_marketing_analysis.ipynb) walks through
the whole project in report order, with narrative and saved outputs. Open it in VS Code or Jupyter and pick the
`.venv` interpreter as the kernel. By default it displays the saved results. Set `RUN_EXPERIMENTS = True` in the
first code cell to recompute everything inside the notebook.

## Project structure

```
├── run_experiments.py         # runs every study, writes results/
├── predict.py                 # scores new customers with the saved best model
├── requirements.txt
├── data/raw/                  # dataset (UCI Bank Marketing, CC BY 4.0)
├── literature/                # downloaded reference papers (see literature/README.md)
├── submission/                # final report (PDF) and slides (PPTX)
├── notebooks/
│   └── bank_marketing_analysis.ipynb
├── src/
│   ├── config.py              # paths, random seed, feature groups
│   ├── data.py                # download, load, clean, train/test splits
│   ├── preprocessing.py       # one-hot encoding + scaling (ColumnTransformer)
│   ├── models.py              # 7 models + hyper-parameter grids
│   ├── evaluation.py          # metrics, F1-optimal threshold, cross-validation helpers
│   ├── plotting.py            # chart style (colour-blind-safe palette)
│   ├── reporting.py           # CSV export and Markdown tables
│   ├── summary.py             # builds results/summary.md
│   ├── download.py            # python -m src.download
│   └── experiments/
│       ├── eda.py             # exploratory analysis
│       ├── model_comparison.py# tuning, test evaluation, over-fitting + temporal checks
│       ├── imbalance.py       # class weights / under-sampling / SMOTE / threshold tuning
│       ├── feature_analysis.py# leakage, feature groups, mutual information, importance, selection
│       ├── pca_analysis.py    # explained variance, loadings, accuracy vs. components
│       └── clustering.py      # K-Means customer segments
├── results/
│   ├── figures/               # all charts (PNG)
│   ├── tables/                # every number behind the charts (CSV)
│   └── summary.md             # generated summary of all results
└── models/
    ├── best_model.joblib      # best pipeline (by CV ROC-AUC) + decision threshold
    └── best_model.json        # its metadata and test metrics
```

## Dataset

[UCI Machine Learning Repository - Bank Marketing (id 222)](https://archive.ics.uci.edu/dataset/222/bank+marketing),
file `bank-additional-full.csv`. License: CC BY 4.0.

* 41,188 telemarketing calls by a Portuguese bank, **May 2008 to November 2010, in chronological order**.
* 20 inputs and the target `y` ("has the client subscribed a term deposit?").
* **Client:** age, job, marital, education, default (credit in default?), housing (housing loan?), loan
  (personal loan?).
* **Contact (current campaign):** contact type, month, day of week, number of contacts in this campaign.
* **History:** days since the previous campaign's contact (`pdays`), number of previous contacts and the previous
  outcome (`poutcome`).
* **Economic context:** employment variation rate, consumer price index, consumer confidence index, Euribor
  3-month rate and number of employees.
* `duration` (call length) is only known after the call, so it is used only as a leakage benchmark.

Cleaning (`src/data.py`): the 12 exact duplicates are dropped. `pdays == 999` ("never contacted") becomes a
binary flag `prev_contacted`. Missing values, coded as `"unknown"`, are kept as their own category because they are
informative.

## Method

| Step | Choice | Why |
| --- | --- | --- |
| Split | stratified 80/20 hold-out (32,940 / 8,236 rows) | the test set is used once, for the final comparison |
| Validation | stratified 5-fold CV on the training set | hyper-parameter tuning and every experimental sweep |
| Preprocessing | one-hot encoding (10 categorical inputs) + standardisation (10 numeric) inside a `Pipeline` | encoders and scalers only ever see training folds |
| Models | Logistic Regression, KNN, Gaussian Naive Bayes, SVM (RBF kernel), Decision Tree, Random Forest, plus Gradient Boosting as a modern reference | the proposal's models plus one strong tabular baseline |
| Tuning | `GridSearchCV`, ROC-AUC; `class_weight` is a tuned hyper-parameter | ROC-AUC does not depend on the threshold |
| Threshold | maximises F1 on out-of-fold training predictions | the default of 0.5 is poor with 11% positives |
| Metrics | ROC-AUC, PR-AUC, precision, recall, F1, balanced accuracy, cumulative gains | accuracy is misleading under imbalance |
| SVM | trained on a stratified 12,000-row subsample | kernel SVMs scale about O(n²); the dataset documentation suggests a smaller sample for SVMs |
| Imbalance | none, class weights, random under-sampling, SMOTE, threshold tuning | resampling happens inside each training fold only (imbalanced-learn pipeline) |
| Generalisation | decision-tree depth curve; chronological split (train on the oldest 80%, test on the newest 20%) | over-fitting and drift over time |
| Features | leakage check, feature-group ablation, mutual information, permutation importance, LR coefficients, top-k selection | which inputs matter and which can be dropped |
| PCA | explained variance, loadings, CV ROC-AUC vs. number of components | effect of dimensionality reduction |
| Clustering | K-Means on the 7 client attributes; elbow + silhouette; segment profiles; segment as an extra feature | unsupervised customer groups |

All random seeds are fixed (`RANDOM_STATE = 42`), so every run reproduces the same numbers.

## Notes on the proposal

Points to correct or mention in the report:

* **There is no account-balance column.** The proposal lists "account balance" among the features, but
  `bank-additional-full.csv` does not contain it. It exists only in the older `bank-full.csv`, which lacks the
  economic indicators. The financial-status inputs are `default`, `housing` and `loan`.
* **Data quality.** There are 12 exact duplicate rows (dropped, leaving 41,176). Missing values are coded as
  `"unknown"` (26% of rows contain at least one), and `pdays = 999` means "never contacted before".
* **Models.** Random Forest appears in the methods answer but not in the objectives; it is included.
  Gradient Boosting was added as a modern reference point. The SVM is trained on a 12,000-row subsample for
  computational reasons.
* **Validation.** Besides the stratified random split, a chronological split was added because the file is ordered
  by date and the subscription rate changes strongly over time.

## Limitations and possible extensions

* **Drift:** use rolling-window validation, a retraining schedule, and monitoring of the input distributions.
* **Business-driven threshold:** choose the cut-off by expected profit (cost of a call against the value of a
  deposit) instead of F1.
* **Probability calibration** (Platt or isotonic) for class-weighted models, whose scores are not probabilities.
* **Mixed-type methods:** SMOTENC for oversampling, K-Prototypes for clustering.
* **Explanations:** SHAP values, since permutation importance is distorted by the collinear economic indicators.
* **Tuning:** nested cross-validation for unbiased model-selection estimates, and randomised or Bayesian search
  for larger grids.

Tested with Python 3.14.0, scikit-learn 1.9.1, pandas 3.1.1, NumPy 2.5.5, imbalanced-learn 0.14.2 and
matplotlib 3.11.2 on Windows 11.

## References

* S. Moro, P. Cortez and P. Rita. *A Data-Driven Approach to Predict the Success of Bank Telemarketing.*
  Decision Support Systems 62:22-31, 2014. doi:10.1016/j.dss.2014.03.001
* UCI Machine Learning Repository: Bank Marketing, https://archive.ics.uci.edu/dataset/222/bank+marketing
* N. V. Chawla et al. *SMOTE: Synthetic Minority Over-sampling Technique.* JAIR 16:321-357, 2002.
* scikit-learn and imbalanced-learn documentation.
