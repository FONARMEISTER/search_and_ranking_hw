#!/usr/bin/env python3
"""Compare CatBoost with three independently fitted neural rankers."""

import argparse
import csv
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch
from catboost import CatBoostRanker


from msmarco import PROJECT, baseline, run_encoder
from tencent import run_tencent
from runtime import runtime_info
from experiment import SEED, checked_weight, digest_ids, save_weights, split_ids
from neural.solution import write_csv


def run_catboost(data, directory, submissions, retrain):
    queries, pairs, objects, ids, y = baseline.load(data)
    corpus = baseline.fingerprint(data, baseline.ENCODER)
    order = baseline.pair_order_key(pairs)
    feature_cache = PROJECT.parent / "data/project-cache" / f"{corpus}-{order}.npz"
    features, _, _ = baseline.feature_matrix(
        feature_cache,
        len(pairs),
        lambda: baseline.extract(data, queries, pairs, baseline.ENCODER, 4),
    )
    train_ids, valid_ids = split_ids(ids)
    valid = np.isin(ids, list(valid_ids))
    identity = dict(
        seed=SEED,
        corpus=corpus,
        pair_order=order,
        train_query_sha256=digest_ids(train_ids),
        validation_query_sha256=digest_ids(valid_ids),
    )
    manifest = directory / "catboost.json"
    if retrain:
        directory.mkdir(parents=True, exist_ok=True)
        model = baseline.fit(
            features[: len(y)][~valid], y[~valid], ids[~valid], len(baseline.NAMES), 4
        )
        key = save_weights(directory, ".cbm", model.save_model)
        report = dict(**identity, weights_sha256=key)
    else:
        report = json.loads(manifest.read_text())
        if any(report[k] != v for k, v in identity.items()):
            raise ValueError("CatBoost split or data mismatch")
        model = CatBoostRanker().load_model(
            checked_weight(directory, report["weights_sha256"], ".cbm")
        )
    pred = model.predict(features[: len(y)][valid], thread_count=4)
    checksum = write_csv(
        submissions / "catboost.csv",
        objects,
        model.predict(features[len(y) :], thread_count=4),
    )
    score = float(baseline.per_query(y[valid], pred, ids[valid]).mean())
    if retrain:
        report.update(validation_ndcg10=score, submission_sha256=checksum)
        baseline.write_json(manifest, report)
    elif (
        abs(score - report["validation_ndcg10"]) > 1e-8
        or checksum != report["submission_sha256"]
    ):
        raise ValueError("CatBoost replay mismatch")
    counts = dict(
        queries=dict(
            train=len(train_ids),
            validation=len(valid_ids),
            test=len({o[1] for o in objects}),
        ),
        pairs=dict(
            train=int((~valid).sum()), validation=int(valid.sum()), test=len(objects)
        ),
    )
    return (
        report,
        ids[valid],
        y[valid],
        [pairs[i][1] for i in np.flatnonzero(valid)],
        pred,
        objects,
        counts,
    )


def measures(ids, grades, documents, pred):
    if len(pred) != len(ids) or not np.isfinite(pred).all():
        raise ValueError("Invalid validation predictions")
    cuts = np.flatnonzero(ids[1:] != ids[:-1]) + 1
    reciprocal, precision = [], []
    for rows in np.split(np.arange(len(ids)), cuts):
        top = sorted(rows, key=lambda i: (-pred[i], documents[i]))[:10]
        hits = np.flatnonzero(grades[top] >= 2)
        reciprocal.append(1 / (int(hits[0]) + 1) if len(hits) else 0.0)
        precision.append(len(hits) / 10)
    return dict(
        ndcg10=float(baseline.per_query(grades, pred, ids).mean()),
        mrr10=float(np.mean(reciprocal)),
        precision10=float(np.mean(precision)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument(
        "--submission_file",
        type=Path,
        help="Also write the selected competition CSV here",
    )
    parser.add_argument("--tencent-batch-size", type=int, default=16)
    parser.add_argument(
        "--tencent-cache", type=Path, default=PROJECT.parent / "data/tencent-cache"
    )
    parser.add_argument("--cache", type=Path, default=PROJECT.parent / "data/l4-cache")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", choices=["mps", "cuda", "cpu"], default="cpu")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--strict-replay", action="store_true")
    parser.add_argument("--reference-metrics", type=Path)
    args = parser.parse_args()
    if args.train and args.strict_replay:
        parser.error("--strict-replay requires saved models")
    if min(args.batch_size, args.tencent_batch_size) < 1:
        parser.error("batch size must be positive")
    out = args.output_dir
    models = args.model_dir or (
        out / "model" if args.train else PROJECT / "comparison/model"
    )
    if args.submission_file:
        protected = [
            out / name for name in ("validation.csv", "metrics.json", "benchmark.json")
        ]
        protected += [
            out / "submissions" / (name + ".csv")
            for name in ("catboost", "l4", "l6", "tencent")
        ]
        if args.submission_file.resolve() in [
            path.resolve() for path in protected
        ] or args.submission_file.resolve().is_relative_to(models.resolve()):
            parser.error("--submission_file collides with a managed artifact")
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    if args.device == "mps":
        torch.mps.manual_seed(SEED)
    with tempfile.TemporaryDirectory(dir=out) as staging:
        staged = Path(staging)
        baseline_report, ids, y, docs, cat, objects, counts = run_catboost(
            args.data, models, staged / "submissions", args.train
        )
        reports = {"catboost": baseline_report}
        metrics = {"catboost": measures(ids, y, docs, cat)}
        candidates = ["l4", "l6", "tencent"]
        for name in candidates:
            opts = argparse.Namespace(**vars(args))
            opts.variant, opts.source, opts.model_dir, opts.output_dir = (
                name,
                None,
                models,
                staged,
            )
            if name == "tencent":
                opts.cache, opts.batch_size = (
                    args.tencent_cache,
                    args.tencent_batch_size,
                )
                report, pred = run_tencent(opts)
            else:
                report, pred = run_encoder(opts)
            for key in (
                "corpus",
                "pair_order",
                "train_query_sha256",
                "validation_query_sha256",
            ):
                if report[key] != baseline_report[key]:
                    raise ValueError(f"{name} disagrees with baseline on {key}")
            reports[name] = report
            metrics[name] = measures(ids, y, docs, pred)
        winner = max(candidates, key=lambda m: metrics[m]["ndcg10"])
        hashes = {}
        for name in metrics:
            file = staged / "submissions" / f"{name}.csv"
            with file.open(newline="") as stream:
                reader = csv.DictReader(stream)
                if reader.fieldnames != ["ObjectId", "Score"]:
                    raise ValueError("Invalid header")
                for row, obj in zip(reader, objects, strict=True):
                    if row["ObjectId"] != obj[0] or not np.isfinite(
                        float(row["Score"])
                    ):
                        raise ValueError("Invalid official test order or predictions")
            hashes[name] = hashlib.sha256(file.read_bytes()).hexdigest()
        shutil.copyfile(
            staged / "submissions" / f"{winner}.csv", staged / "submission.csv"
        )
        with (staged / "validation.csv").open("w", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=["model", "ndcg10", "mrr10", "precision10"]
            )
            writer.writeheader()
            writer.writerows(dict(model=k, **v) for k, v in metrics.items())
        cpu_runtime = runtime_info("cpu", 4)
        cpu_runtime["threads"] = cpu_runtime.pop("batch_size")
        report = dict(
            **counts,
            models=reports,
            runtime=runtime_info(args.device, args.batch_size),
            scoring_runtime=dict(
                catboost=cpu_runtime,
                l4=runtime_info(args.device, args.batch_size),
                l6=runtime_info(args.device, args.batch_size),
                tencent=runtime_info(args.device, args.tencent_batch_size),
            ),
            binary_relevance_min_grade=2,
            validation=metrics,
            selected=winner,
            submissions_sha256=hashes,
            submission_sha256=hashes[winner],
        )
        if args.strict_replay:
            recorded = json.loads(
                (args.reference_metrics or models.parent / "metrics.json").read_text()
            )
            if any(
                recorded[k] != report[k]
                for k in (
                    "scoring_runtime",
                    "validation",
                    "submissions_sha256",
                    "selected",
                )
            ):
                raise ValueError(
                    "Strict replay differs from reference metrics or submissions"
                )
        baseline.write_json(staged / "metrics.json", report)
        (out / "submissions").mkdir(exist_ok=True)
        for file in [
            *(Path("submissions") / f"{k}.csv" for k in metrics),
            Path("submission.csv"),
            Path("validation.csv"),
            Path("metrics.json"),
        ]:
            os.replace(staged / file, out / file)
    if (
        args.submission_file
        and args.submission_file.resolve() != (out / "submission.csv").resolve()
    ):
        args.submission_file.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=args.submission_file.parent, delete=False
        ) as tmp:
            tmp.write((out / "submission.csv").read_bytes())
        os.replace(tmp.name, args.submission_file)
    print("Selected", winner, "on validation", metrics[winner], flush=True)


if __name__ == "__main__":
    main()
