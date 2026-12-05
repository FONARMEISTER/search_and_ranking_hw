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
    models = ["catboost", "l4", "l6", "tencent"]
    labels = dict(
        catboost="CatBoost",
        l4="MiniLM-L4",
        l6="MiniLM-L6",
        tencent="Tencent Yuanbao 0.4B",
    )
    fig, ax = plt.subplots(figsize=(7.7, 3.8))
    for k, color in zip(models[1:], ["#297e95", "#925323", "#176343"]):
        hist = metrics["models"][k]["epochs"]
        ax.plot(
            [e["epoch"] for e in hist],
            [e["validation"] for e in hist],
            ".-",
            label=labels[k],
            color=color,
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
