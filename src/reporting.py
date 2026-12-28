"""Saving result tables (CSV) and rendering them as Markdown."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import config


def save_table(df: pd.DataFrame, name: str, digits: int = 4) -> Path:
    """Write ``results/tables/<name>.csv`` (floats rounded) and return the path."""
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    path = config.TABLES_DIR / f"{name}.csv"
    out = df.copy()
    floats = out.select_dtypes(include="float").columns
    out[floats] = out[floats].round(digits)
    out.to_csv(path, index=False)
    return path


def to_markdown(df: pd.DataFrame, digits: int = 3) -> str:
    """Minimal GitHub-flavoured Markdown table (no extra dependency needed)."""
    def fmt(v) -> str:
        if isinstance(v, float):
            return f"{v:.{digits}f}"
        return str(v)

    header = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "| " + " | ".join("---" for _ in df.columns) + " |"
    rows = ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, sep, *rows])
