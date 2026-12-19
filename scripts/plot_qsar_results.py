#!/usr/bin/env python
"""Plot the stored QSAR baseline results (hold-out confusion matrix, feature importance).

Reads models/qsar_metrics.json and models/feature_importance.csv, writes docs/img/qsar_results.png.

Usage:
    python scripts/plot_qsar_results.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    metrics = json.loads((ROOT / "models" / "qsar_metrics.json").read_text())
    importance = pd.read_csv(ROOT / "models" / "feature_importance.csv").head(12)
    test = metrics["test_metrics"]

    fig, (ax_cm, ax_fi) = plt.subplots(
        1, 2, figsize=(10, 4), gridspec_kw={"width_ratios": [1, 1.4]}
    )

    matrix = [[test["tn"], test["fp"]], [test["fn"], test["tp"]]]
    ax_cm.imshow(matrix, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax_cm.text(
                j,
                i,
                matrix[i][j],
                ha="center",
                va="center",
                fontsize=16,
                color="white" if matrix[i][j] > test["n_samples"] / 4 else "black",
            )
    ax_cm.set_xticks([0, 1], ["inactive", "active"])
    ax_cm.set_yticks([0, 1], ["inactive", "active"])
    ax_cm.set_xlabel("Predicted")
    ax_cm.set_ylabel("True")
    ax_cm.set_title(f"Hold-out confusion matrix (n={test['n_samples']})")

    ax_fi.barh(importance["feature"][::-1], importance["importance"][::-1], color="#3b78b5")
    ax_fi.set_xlabel("Random Forest feature importance")
    ax_fi.set_title("Top descriptors")

    fig.tight_layout()
    out = ROOT / "docs" / "img" / "qsar_results.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
