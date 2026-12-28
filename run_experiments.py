"""Run every experiment of the project and write results to results/.

Usage (from the project folder, with the virtual environment active):

    python run_experiments.py                 # everything (~10-15 min on a laptop)
    python run_experiments.py --quick         # smaller grids / 3-fold CV smoke test (~2-3 min)
    python run_experiments.py --only eda models
"""
from __future__ import annotations

import argparse
import time
import warnings

import matplotlib

matplotlib.use("Agg")  # write figures to files; no windows

from src import config, data  # noqa: E402
from src.experiments import (  # noqa: E402
    clustering,
    eda,
    feature_analysis,
    imbalance,
    model_comparison,
    pca_analysis,
)
from src.summary import write_summary  # noqa: E402

EXPERIMENTS = {
    "eda": eda,
    "models": model_comparison,
    "imbalance": imbalance,
    "features": feature_analysis,
    "pca": pca_analysis,
    "clustering": clustering,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", choices=list(EXPERIMENTS), help="run only these experiments")
    parser.add_argument("--quick", action="store_true", help="fast smoke test (smaller grids, 3-fold CV)")
    args = parser.parse_args()

    warnings.filterwarnings("ignore", category=FutureWarning)
    config.ensure_output_dirs()
    df = data.load_dataset()
    print(f"Loaded {len(df):,} customers, positive rate {df[config.TARGET].mean():.2%}")

    for name in args.only or list(EXPERIMENTS):
        start = time.perf_counter()
        print(f"\n=== {name} ===", flush=True)
        EXPERIMENTS[name].run(df, quick=args.quick)
        print(f"=== {name} done in {time.perf_counter() - start:.0f}s ===", flush=True)

    path = write_summary()
    print(f"\nSummary written to {path.relative_to(config.ROOT_DIR)}")


if __name__ == "__main__":
    main()
