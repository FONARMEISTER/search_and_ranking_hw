"""Write the aligned validation/latency table from the three saved runs."""

import argparse
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]


def read(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--models", nargs="+", default=["mmarco6", "ru-modern"])
    args = parser.parse_args()
    published = read(PROJECT / "comparison/metrics.json")
    reference = published["models"]["minilm"]
    speed = read(PROJECT / "comparison/benchmark.json")

    def row(name, params, stats, zero, fitted, latency, runtime, threads):
        comparable = threads == speed["cpu_threads"] and all(
            runtime[k] == speed["runtime"][k]
            for k in ("device", "hardware", "system", "torch", "transformers", "cuda")
        )
        return dict(
            model=name,
            parameters=params,
            zero_shot_ndcg10=zero,
            best_epoch=stats["best_epoch"],
            **fitted,
            delta_vs_l12=fitted["ndcg10"] - published["validation"]["minilm"]["ndcg10"],
            pairs_per_second=latency["pairs_per_second"],
            p50_query_ms=latency["p50_query_ms"],
            p95_query_ms=latency["p95_query_ms"],
            device=runtime["device"],
            hardware=runtime["hardware"],
            timing_comparable_to_l12=comparable,
        )

    rows = [
        row(
            "MiniLM-L12",
            117641089,
            reference,
            reference["zero_shot_validation"],
            published["validation"]["minilm"],
            speed["models"]["minilm"],
            speed["runtime"],
            speed["cpu_threads"],
        )
    ]
    for name in args.models:
        report = read(args.results / name / "metrics.json")
        latency = read(args.results / name / "benchmark.json")
        for field in (
            "corpus",
            "pair_order",
            "train_query_sha256",
            "validation_query_sha256",
        ):
            if report[field] != reference[field]:
                raise ValueError(f"{name} differs from L12 on {field}")
        if any(
            latency[k] != report[k] for k in ("model", "revision", "weights_sha256")
        ):
            raise ValueError(f"{name} timing was generated with a different checkpoint")
        for field in ("query_ids", "pairs", "repeats"):
            if latency[field] != speed[field]:
                raise ValueError(f"Different timing sample or protocol: {field}")
        rows.append(
            row(
                report["model"],
                report["total_parameters"],
                report,
                report["zero_shot_ndcg10"],
                report["validation"],
                latency,
                latency["runtime"],
                latency["cpu_threads"],
            )
        )
    with (args.results / "comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
