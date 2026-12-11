"""Render the current run's measured metrics and validation history offline."""
import argparse
from html import escape
import json
from pathlib import Path


def render(directory):
    report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
    page = [
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>Review evaluation</title>',
        '<style>body{font:16px/1.6 system-ui;max-width:1080px;margin:4% auto;padding:1rem;'
        'color:#173345}table{border-collapse:collapse}td,th{padding:.5em;border:1px solid #bbcfd1}'
        'th{background:#e2f2ee}h2{margin-top:2em}meter{width:10em}</style>',
        '<h1>Product-held-out review evaluation</h1>',
        '<p><strong>' + escape(report["scope"]) + '</strong></p>',
        '<p>Positive F1 thresholds were chosen on validation. AP means average precision.</p>',
        '<table><tr><th>Model</th><th>Accuracy</th><th>Precision</th><th>Recall</th>'
        '<th>F1</th><th>AP</th><th>ROC AUC</th><th>MCC</th><th>TN / FP / FN / TP</th></tr>',
    ]
    for name, result in report["models"].items():
        cells = []
        for key in ("accuracy", "precision", "recall", "positive_f1", "average_precision",
                    "roc_auc", "mcc"):
            value = result[key]
            cells.append("undefined" if value is None else f"{value:.4f}")
        cells.append(" / ".join(str(v) for row in result["confusion_matrix"] for v in row))
        page.append("<tr><td>" + "</td><td>".join([escape(name), *cells]) + "</td></tr>")
    page.append("</table>")
    for name, result in report["models"].items():
        if "history" not in result:
            continue
        page.append(f'<h2>{escape(name)} · selected epoch {result["best_epoch"]}</h2>')
        page.append('<table><tr><th>Epoch</th><th>Training loss</th><th>Validation AP</th></tr>')
        for epoch, row in enumerate(result["history"], 1):
            ap = row["validation_ap"]
            page.append(f'<tr><td>{epoch}</td><td>{row["train_loss"]:.5f}</td>'
                        f'<td><meter value="{ap}"></meter> {ap:.5f}</td></tr>')
        page.append("</table>")
    page.append("</html>")
    (directory / "summary.html").write_text("\n".join(page), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    render(parser.parse_args().directory)
