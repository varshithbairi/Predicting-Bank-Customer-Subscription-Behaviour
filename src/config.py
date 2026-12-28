"""Project-wide configuration: paths, constants and feature groups."""
from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"
MODELS_DIR = ROOT_DIR / "models"

# --------------------------------------------------------------------------- #
# Dataset (UCI Machine Learning Repository, id 222)
# --------------------------------------------------------------------------- #
DATASET_PAGE = "https://archive.ics.uci.edu/dataset/222/bank+marketing"
DATASET_URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
ARCHIVE_NAME = "bank+marketing.zip"
INNER_ARCHIVE = "bank-additional.zip"
FULL_CSV = "bank-additional-full.csv"      # 41,188 rows, May 2008 - Nov 2010
SAMPLE_CSV = "bank-additional.csv"         # 10% random sample (4,119 rows)
NAMES_FILE = "bank-additional-names.txt"   # data dictionary

# --------------------------------------------------------------------------- #
# Experiment settings
# --------------------------------------------------------------------------- #
RANDOM_STATE = 42
TEST_SIZE = 0.20     # stratified hold-out test set, touched only for final evaluation
CV_FOLDS = 5         # stratified k-fold CV on the training set (tuning + sweeps)
TARGET = "y"         # 1 = subscribed a term deposit, 0 = did not
# K-Means segments.  The silhouette score is low for every k (~0.12-0.16, weak
# natural cluster structure) and peaks at k = 2, which only splits customers by
# age.  k = 5 is used as an interpretable segmentation; change it here.
N_SEGMENTS = 5

# --------------------------------------------------------------------------- #
# Feature groups (names after cleaning: "emp.var.rate" -> "emp_var_rate", ...)
# --------------------------------------------------------------------------- #
CLIENT_FEATURES = ["age", "job", "marital", "education", "default", "housing", "loan"]
# Last contact of the current campaign (known before the call is placed)
CONTACT_FEATURES = ["contact", "month", "day_of_week", "campaign"]
# History with previous campaigns ("prev_contacted" is engineered from pdays == 999)
HISTORY_FEATURES = ["pdays", "prev_contacted", "previous", "poutcome"]
# Social and economic context indicators (Banco de Portugal)
ECONOMIC_FEATURES = ["emp_var_rate", "cons_price_idx", "cons_conf_idx", "euribor3m", "nr_employed"]
# Call duration is only known AFTER the call -> target leakage for a pre-call model.
LEAKY_FEATURES = ["duration"]

FEATURE_GROUPS = {
    "Client": CLIENT_FEATURES,
    "Contact": CONTACT_FEATURES,
    "History": HISTORY_FEATURES,
    "Economic": ECONOMIC_FEATURES,
}

# Realistic feature set used by every pre-call prediction experiment.
MODEL_FEATURES = CLIENT_FEATURES + CONTACT_FEATURES + HISTORY_FEATURES + ECONOMIC_FEATURES

CATEGORICAL_FEATURES = [
    "job", "marital", "education", "default", "housing", "loan",
    "contact", "month", "day_of_week", "poutcome",
]
NUMERIC_FEATURES = [
    "age", "campaign", "pdays", "prev_contacted", "previous",
    *ECONOMIC_FEATURES, "duration",
]


def ensure_output_dirs() -> None:
    """Create the results/ and models/ folders if they do not exist."""
    for path in (FIGURES_DIR, TABLES_DIR, MODELS_DIR):
        path.mkdir(parents=True, exist_ok=True)
