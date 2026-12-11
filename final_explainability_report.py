"""Audit the historical synthetic report without loading a pickle or checkpoint."""
import json
from pathlib import Path


def audit(path):
    result = json.loads(path.read_text(encoding="utf-8"))["final_results"]
    y, predictions = result["true_labels"], result["predictions"]
    cm = [[0, 0], [0, 0]]
    for label, pred, pair in zip(y, predictions, result["probabilities"], strict=True):
        if label not in (0, 1) or pred != int(pair[1] > pair[0]):
            raise ValueError("Label or prediction mismatch")
        cm[label][pred] += 1
    accuracy = (cm[0][0] + cm[1][1]) / len(y)
    if cm != result["confusion_matrix"] or abs(accuracy - result["accuracy"]) > 1e-10:
        raise ValueError("Reported metrics disagree with saved predictions")
    return cm, accuracy


if __name__ == "__main__":
    cm, acc = audit(Path(__file__).parent / "models/production/evaluation_report.json")
    print("Historical synthetic run with pre-split SMOTE. Real-world accuracy unknown.")
    print(f"Confusion matrix {cm}, accuracy {acc:.4%}")
