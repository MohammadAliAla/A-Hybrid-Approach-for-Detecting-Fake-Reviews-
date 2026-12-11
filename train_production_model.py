"""Run a review experiment in a fresh directory. No synthetic or mock fallback."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import sklearn

from model_training_pipeline import (
    linear_baseline, load_reviews, metrics, partition, split_summary,
)

VARIANTS = ("hybrid", "no-attention", "no-features")


def run(args):
    if args.output.exists():
        raise FileExistsError(f"Select a new output directory: {args.output}")
    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("epochs and batch size must be positive")
    if args.parsbert and not args.neural:
        raise ValueError("--parsbert requires --neural")
    data = load_reviews(args.csv, args.label_source)
    parts = partition(data, args.split_seed)
    test = parts["test"]
    y = data.labels[test]
    scope = ("Agreement with rule flags only. Deception accuracy is unknown."
             if args.label_source == "rules" else
             "Agreement with supplied adjudications. Evidence quality requires external review.")
    print(scope, flush=True)
    report = {
        "scope": scope, "label_source": args.label_source,
        "csv_sha256": hashlib.sha256(args.csv.read_bytes()).hexdigest(),
        "split_seed": args.split_seed, "model_seed": args.seed,
        "duplicates_removed": data.duplicates, "partitions": split_summary(data, parts),
        "sklearn": sklearn.__version__, "numpy": np.__version__,
        "threshold_rule": "validation positive F1, fixed majority comparator",
        "models": {},
    }
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    with (out / "split.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["source_record", "partition"])
        for name, ix in parts.items():
            writer.writerows((int(i), name) for i in data.source_rows[ix])

    def record(name, threshold, scores, **details):
        result = metrics(y, scores, threshold)
        report["models"][name] = {**result, **details}
        with (out / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["source_record", "label", "score", "prediction"])
            writer.writerows(zip(data.source_rows[test], y, scores, (scores >= threshold).astype(int)))
        print(name, json.dumps(result), flush=True)

    majority = int(data.labels[parts["train"]].mean() > .5)
    record("majority", .5, np.full(len(test), majority, dtype=float))
    linear, threshold, scores = linear_baseline(data, parts, args.seed)
    joblib.dump(linear, out / "tfidf.joblib")
    record("tfidf", threshold, scores)
    if args.neural:
        from hybrid_cnn_bilstm_model import fit_neural
        for variant in dict.fromkeys(args.neural):
            threshold, scores, info = fit_neural(data, parts, variant, args)
            record(variant, threshold, scores, **info)

    (out / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    from clean_visualizations import render
    render(out)
    return report


def main(default_models=()):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=Path("processed_comments_with_labels.csv"))
    parser.add_argument("--label-source", choices=["rules", "independent"], default="rules")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--neural", nargs="+", choices=VARIANTS, default=default_models)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--parsbert", type=Path, help="Local frozen ParsBERT directory (safetensors)")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
