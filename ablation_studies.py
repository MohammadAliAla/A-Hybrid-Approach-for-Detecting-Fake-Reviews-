"""Summarize paired ablations across model seeds with a single fixed product split."""
import argparse
import json
from pathlib import Path
from statistics import mean, stdev

from train_production_model import VARIANTS


def compare(reports):
    if len(reports) < 2 or len({r["model_seed"] for r in reports}) != len(reports):
        raise ValueError("Provide at least two distinct model seeds")
    first = reports[0]
    for report in reports:
        for field in ("partitions", "csv_sha256", "label_source", "split_seed", "threshold_rule"):
            if first[field] != report[field]:
                raise ValueError(f"Cannot compare different {field}")
        for name in VARIANTS:
            if name not in report["models"]:
                raise ValueError(f"Missing variant: {name}")
            for field in ("encoder", "batch_size", "max_epochs", "context_dim"):
                if first["models"]["hybrid"][field] != report["models"][name][field]:
                    raise ValueError(f"Cannot compare different {field}")
    print(first["scope"])
    print("Full model minus variant, paired across seeds (mean and sample SD)")
    for variant in VARIANTS[1:]:
        for metric in ("positive_f1", "average_precision", "mcc"):
            gaps = [r["models"]["hybrid"][metric] - r["models"][variant][metric]
                    for r in reports]
            print(variant, metric, f"{mean(gaps):+.4f} ± {stdev(gaps):.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    compare([json.loads((d / "report.json").read_text(encoding="utf-8"))
             for d in parser.parse_args().runs])
