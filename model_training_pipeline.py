"""Shared loading, product-disjoint splitting and evaluation for Persian reviews."""
import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, confusion_matrix, matthews_corrcoef,
    precision_recall_curve, roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline


@dataclass
class Reviews:
    texts: list[str]
    products: np.ndarray
    labels: np.ndarray
    source_rows: np.ndarray
    duplicates: int


def load_reviews(path: Path, source: str) -> Reviews:
    """One row per cleaned text. Never promote a heuristic flag to an adjudication."""
    if source not in {"rules", "independent"}:
        raise ValueError("Specify rules or independent")
    target = "is_fake" if source == "rules" else "adjudicated_label"
    required = {"cleaned_comment", "product_id", target}
    if source == "independent":
        required.add("evidence_id")
    seen = {}
    duplicates = 0
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing CSV columns: {sorted(missing)}")
        for number, row in enumerate(reader, 1):
            if None in row or any(not (row[k] or "").strip() for k in required):
                raise ValueError(f"Malformed or incomplete record {number}")
            text = " ".join(row["cleaned_comment"].split())
            product = row["product_id"].strip()
            label = row[target].strip()
            if label not in ("0", "1"):
                raise ValueError(f"Non-binary {target} in record {number}")
            if text in seen:
                if seen[text][1] != int(label):
                    raise ValueError(f"Conflicting labels for duplicate text at record {number}")
                duplicates += 1
                continue
            seen[text] = (product, int(label), number)
    if not seen:
        raise ValueError("No labeled reviews")
    products, labels, numbers = zip(*seen.values())
    return Reviews(list(seen), np.asarray(products), np.asarray(labels),
                   np.asarray(numbers), duplicates)


def partition(data: Reviews, seed: int):
    """Hold out 20% of products, then 20% of the remaining products."""
    groups = data.products
    if len(set(groups)) < 3:
        raise ValueError("Need at least three product groups")
    outer = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    pool, test = next(outer.split(groups, groups=groups))
    inner = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed + 1)
    tr, va = next(inner.split(pool, groups=groups[pool]))
    parts = {"train": pool[tr], "validation": pool[va], "test": test}
    for name, rows in parts.items():
        if len(np.unique(data.labels[rows])) != 2:
            raise ValueError(f"{name} needs both labels. Supply more labeled products.")
    return parts


def split_summary(data, parts):
    summary = {}
    for name, ix in parts.items():
        rows = data.source_rows[ix].astype("<i8")
        summary[name] = {
            "rows": len(ix), "products": len(set(data.products[ix])),
            "positives": int(data.labels[ix].sum()),
            "row_sha256": hashlib.sha256(rows.tobytes()).hexdigest(),
        }
    return summary


def select_threshold(labels, scores):
    """Maximize positive F1 on validation. Prefer higher precision on ties."""
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-15)
    best = max(range(len(thresholds)), key=lambda i: (f1[i], precision[i], thresholds[i]))
    return float(thresholds[best])


def metrics(y, scores, threshold):
    scores = np.asarray(scores)
    if scores.shape != y.shape or not np.isfinite(scores).all():
        raise ValueError("Invalid score vector")
    predicted = (scores >= threshold).astype(int)
    cm = confusion_matrix(y, predicted, labels=[0, 1])
    tn, fp, fn, tp = map(int, cm.ravel())
    return {
        "threshold": threshold, "confusion_matrix": cm.tolist(),
        "accuracy": (tp + tn) / len(y),
        "balanced_accuracy": (tp / (tp + fn) + tn / (tn + fp)) / 2,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn), "positive_f1": 2 * tp / (2 * tp + fp + fn),
        "average_precision": float(average_precision_score(y, scores)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "mcc": float(matthews_corrcoef(y, predicted)),
        "false_alerts_per_1000": 1000 * fp / len(y),
    }


def linear_baseline(data, parts, seed):
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=50000),
        LogisticRegression(class_weight="balanced", max_iter=500, random_state=seed),
    )
    train = parts["train"]
    model.fit([data.texts[i] for i in train], data.labels[train])

    def predict(name):
        return model.predict_proba([data.texts[i] for i in parts[name]])[:, 1]

    threshold = select_threshold(data.labels[parts["validation"]], predict("validation"))
    return model, threshold, predict("test")
