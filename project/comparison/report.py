"""Combine quality and timing measurements and plot validation history."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    root = parser.parse_args().run_directory
    metrics = json.loads((root / "metrics.json").read_text())
    benchmark = json.loads((root / "benchmark.json").read_text())
    models = ["catboost", "minilm"]
    fig, ax = plt.subplots(figsize=(7.7, 3.8))
    hist = metrics["models"]["minilm"]["epochs"]
    ax.plot(
        [e["epoch"] for e in hist],
        [e["validation"] for e in hist],
        ".-",
        label="MiniLM-L12",
        color="#297e95",
    )
    ax.axhline(
        metrics["validation"]["catboost"]["ndcg10"],
        label="CatBoost",
        color="#566373",
        linestyle="--",
        linewidth=1.1,
    )
    ax.set(xlabel="Эпоха", ylabel="Валидационная nDCG@10", xticks=range(1, 11))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(root / "validation-epochs.png", dpi=150)
    columns = [
        "model",
        "best_epoch",
        "ndcg10",
        "mrr10",
        "precision10",
        "pairs_per_second",
        "p50_query_ms",
        "p95_query_ms",
        "device",
    ]
    with (root / "comparison.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        for k in models:
            w.writerow(
                dict(
                    model=k,
                    best_epoch=metrics["models"][k].get("best_epoch"),
                    **metrics["validation"][k],
                    **{c: benchmark["models"][k][c] for c in columns[5:]},
                )
            )


if __name__ == "__main__":
    main()
