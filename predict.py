"""Score customers with the saved best model and rank them for calling.

    python predict.py --input data/raw/bank-additional.csv --output results/predictions_sample.csv

The input must have the columns of ``bank-additional-full.csv`` (semicolon
separated by default).  ``y`` and ``duration`` are optional and ignored for
prediction - ``duration`` is only known after a call.  Customers are written
out sorted by their predicted chance of subscribing, highest first, so the
campaign can call the most promising customers first.

The model file is a pickle produced by ``run_experiments.py``; only load model
files you created yourself.
"""
from __future__ import annotations

import argparse

import joblib
import numpy as np
import pandas as pd

from src import config, data, evaluation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, help="CSV with customer records")
    parser.add_argument("--output", default="results/predictions.csv", help="where to write the ranked list")
    parser.add_argument("--model", default=str(config.MODELS_DIR / "best_model.joblib"))
    parser.add_argument("--sep", default=";", help="column separator of the input file")
    args = parser.parse_args()

    bundle = joblib.load(args.model)
    raw = pd.read_csv(args.input, sep=args.sep)
    customers = data.clean(raw, drop_duplicates=False)
    missing = sorted(set(bundle["features"]) - set(customers.columns))
    if missing:
        raise SystemExit(f"Input is missing required columns: {missing}")

    scores = evaluation.predict_scores(bundle["pipeline"], customers[bundle["features"]])
    threshold = bundle["decision_threshold"]
    out = raw.copy()
    out.insert(0, "subscription_score", np.round(scores, 4))
    out.insert(1, "predicted_subscribe", np.where(scores >= threshold, "yes", "no"))
    out = out.sort_values("subscription_score", ascending=False, kind="stable")
    out.insert(0, "call_priority", np.arange(1, len(out) + 1))
    out.to_csv(args.output, index=False)

    n_yes = int((scores >= threshold).sum())
    print(f"Model: {bundle['model_name']}  (decision threshold {threshold:.3f}, tuned for F1)")
    print(f"Scored {len(out):,} customers -> {n_yes:,} predicted to subscribe; ranked list written to {args.output}")
    if config.TARGET in customers.columns:
        y = customers[config.TARGET].to_numpy()
        metrics = evaluation.classification_metrics(y, scores, threshold)
        print("Known outcomes found - sanity check (optimistic if these customers were used for training):")
        print("  " + "  ".join(f"{k} {v:.3f}" for k, v in metrics.items()))
        top = out.head(max(1, len(out) // 5))
        reached = (top[config.TARGET] == "yes").sum() / max(1, (raw[config.TARGET] == "yes").sum())
        print(f"  calling the top 20% of the ranked list reaches {reached:.0%} of the subscribers")


if __name__ == "__main__":
    main()
