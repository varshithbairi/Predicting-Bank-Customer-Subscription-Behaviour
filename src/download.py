"""Download the dataset on its own:  python -m src.download  [--force]"""
from __future__ import annotations

import argparse

from .data import download_dataset

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download the UCI Bank Marketing dataset into data/raw/")
    parser.add_argument("--force", action="store_true", help="re-download even if the CSV already exists")
    path = download_dataset(force=parser.parse_args().force)
    print(f"Ready: {path}")
