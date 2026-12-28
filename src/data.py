"""Download, load and clean the UCI Bank Marketing (bank-additional-full) dataset."""
from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from . import config


# --------------------------------------------------------------------------- #
# Download
# --------------------------------------------------------------------------- #
def download_dataset(force: bool = False) -> Path:
    """Download the UCI archive (if needed) and extract the bank-additional files.

    The official archive ``bank+marketing.zip`` contains two nested archives;
    only ``bank-additional.zip`` is used.  Three files are extracted into
    ``data/raw``: the full CSV (41,188 rows), the 10% sample CSV and the data
    dictionary.  Members are read by exact name, so nothing else in the archive
    is ever written to disk.
    """
    raw_dir = config.RAW_DATA_DIR
    raw_dir.mkdir(parents=True, exist_ok=True)
    csv_path = raw_dir / config.FULL_CSV
    if csv_path.exists() and not force:
        return csv_path

    archive = raw_dir / config.ARCHIVE_NAME
    if force or not archive.exists():
        print(f"Downloading {config.DATASET_URL} ...")
        request = urllib.request.Request(config.DATASET_URL, headers={"User-Agent": "python-urllib"})
        with urllib.request.urlopen(request, timeout=60) as response:
            archive.write_bytes(response.read())

    with zipfile.ZipFile(archive) as outer:
        inner_bytes = outer.read(config.INNER_ARCHIVE)
    with zipfile.ZipFile(io.BytesIO(inner_bytes)) as inner:
        for name in (config.FULL_CSV, config.SAMPLE_CSV, config.NAMES_FILE):
            (raw_dir / name).write_bytes(inner.read(f"bank-additional/{name}"))
    print(f"Dataset extracted to {raw_dir}")
    return csv_path


# --------------------------------------------------------------------------- #
# Load + clean
# --------------------------------------------------------------------------- #
def load_raw(path: str | Path | None = None) -> pd.DataFrame:
    """Read the semicolon-separated CSV exactly as published."""
    path = Path(path) if path is not None else download_dataset()
    return pd.read_csv(path, sep=";")


def clean(raw: pd.DataFrame, drop_duplicates: bool = True) -> pd.DataFrame:
    """Return an analysis-ready copy of the raw data.

    * column names: dots -> underscores (``emp.var.rate`` -> ``emp_var_rate``)
    * exact duplicate rows are dropped (12 in the full file)
    * ``pdays == 999`` means "never contacted before": it becomes the binary
      flag ``prev_contacted`` and the sentinel is replaced by -1 so it no longer
      dominates scaling / distance computations
    * ``"unknown"`` in categorical columns is kept as its own category (it is
      informative, e.g. ``default == "unknown"`` has a lower subscription rate)
    * target ``y``: "yes" -> 1, "no" -> 0 (only if the column is present, so the
      same function can prepare new, unlabelled customers for prediction)
    """
    df = raw.copy()
    df.columns = [c.replace(".", "_") for c in df.columns]
    if drop_duplicates:
        df = df.drop_duplicates().reset_index(drop=True)

    never_contacted = df["pdays"] == 999
    df["prev_contacted"] = (~never_contacted).astype(int)
    df["pdays"] = df["pdays"].where(~never_contacted, -1)

    if config.TARGET in df.columns:
        df[config.TARGET] = (df[config.TARGET] == "yes").astype(int)
    return df


def load_dataset(drop_duplicates: bool = True) -> pd.DataFrame:
    """Download (if needed), load and clean the full dataset."""
    return clean(load_raw(), drop_duplicates=drop_duplicates)


# --------------------------------------------------------------------------- #
# Splits
# --------------------------------------------------------------------------- #
def split_train_test(df: pd.DataFrame, test_size: float = config.TEST_SIZE,
                     random_state: int = config.RANDOM_STATE) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified random hold-out split (same split in every experiment)."""
    train, test = train_test_split(df, test_size=test_size, stratify=df[config.TARGET],
                                   random_state=random_state)
    return train.reset_index(drop=True), test.reset_index(drop=True)


def split_temporal(df: pd.DataFrame, test_size: float = config.TEST_SIZE) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chronological split: the file is ordered by date (May 2008 - Nov 2010),
    so the last ``test_size`` share of rows plays the role of "future" calls."""
    cut = int(round(len(df) * (1 - test_size)))
    return df.iloc[:cut].reset_index(drop=True), df.iloc[cut:].reset_index(drop=True)


def xy(df: pd.DataFrame, features: list[str]) -> tuple[pd.DataFrame, pd.Series]:
    """Select feature columns and the target."""
    return df[features], df[config.TARGET]
