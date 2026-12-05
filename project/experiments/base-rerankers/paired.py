"""Reproduce the paired nDCG comparison of the selected GTE and L12 models."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from safetensors.torch import load_file

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
DATA = PROJECT.parent / "data"
sys.path.insert(0, str(HERE.parent / "compact-rerankers"))
import run
from prepare import CACHE_SCHEMA, REV, Tail


def export(model, data, work):
    torch.set_num_threads(4)
    _, pairs, _, qids, grades = run.baseline.load(data)
    training, validation = run.split_ids(qids)
    rows = np.flatnonzero(np.isin(qids, list(validation)))
    if model == "gte":
        directory = HERE / "results/gte-base"
        report = json.loads((directory / "metrics.json").read_text())
        source, local = run.read_base("gte-base", DATA / "base-rerankers")
        if source["revision"] != report["revision"]:
            raise ValueError("GTE checkpoint revision differs from training")
        _, head, _, _ = run.load_network("gte-base", local, "mps")
        keys = (
            "model",
            "revision",
            "corpus",
            "pair_order",
            "train_query_sha256",
            "validation_query_sha256",
            "schema",
            "runtime",
        )
        identity = json.dumps({k: report[k] for k in keys}, sort_keys=True)
        cache = (
            DATA
            / "base-rerankers/gte-base"
            / hashlib.sha256(identity.encode()).hexdigest()
        )
        weight_hash, mean = report["weights_sha256"], report["validation"]["ndcg10"]
    else:
        directory = PROJECT / "neural/model/independent-80-20"
        report = json.loads((directory / "minilm.json").read_text())
        head = Tail(
            run.AutoModelForSequenceClassification.from_pretrained(DATA / "mmarco-base")
        ).to("mps")
        identity = report["corpus"] + report["pair_order"] + REV + CACHE_SCHEMA + "mps"
        cache = DATA / "neural-cache" / hashlib.sha256(identity.encode()).hexdigest()
        reference = json.loads((PROJECT / "comparison/metrics.json").read_text())
        weight_hash, mean = (
            report["minilm_sha256"],
            reference["validation"]["minilm"]["ndcg10"],
        )
    if run.baseline.pair_order_key(pairs) != report["pair_order"]:
        raise ValueError("Candidate pairs differ from training")
    if run.baseline.fingerprint(data, run.baseline.ENCODER) != report["corpus"]:
        raise ValueError("Corpus files differ from training")
    if (run.digest_ids(training), run.digest_ids(validation)) != (
        report["train_query_sha256"],
        report["validation_query_sha256"],
    ):
        raise ValueError("Unexpected query split")
    head.load_state_dict(
        load_file(run.checked_weight(directory, weight_hash, ".safetensors"))
    )
    vectors = np.concatenate([np.load(p) for p in sorted(cache.glob("cls-*.npy"))])
    pred = run.scores(head, vectors, rows, "mps")
    if (
        model == "gte"
        and hashlib.sha256(pred.astype("<f4").tobytes()).hexdigest()
        != report["validation_scores_sha256"]
    ):
        raise ValueError("GTE scores differ from training")
    values = run.baseline.per_query(grades[rows], pred, qids[rows])
    np.testing.assert_allclose(values.mean(), mean, atol=1e-10, rtol=0)
    query_ids = [qids[rows][group[0]] for group in run.groups(qids[rows])]
    if len(set(query_ids)) != len(validation):
        raise ValueError("Duplicate or missing validation query")
    work.mkdir(parents=True, exist_ok=True)
    np.savez(work / f"{model}.ndcg.npz", ids=query_ids, values=values)


def combine(work):
    with np.load(work / "l12.ndcg.npz") as l12, np.load(work / "gte.ndcg.npz") as gte:
        np.testing.assert_array_equal(l12["ids"], gte["ids"])
        query_ids, left, right = l12["ids"], l12["values"], gte["values"]
    result = HERE / "results"
    with (result / "paired-ndcg.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["query_id", "l12_ndcg10", "gte_ndcg10"])
        writer.writerows(zip(query_ids, left, right, strict=True))
    delta = right - left
    rng = np.random.default_rng(run.SEED)
    distribution = np.concatenate(
        [
            delta[rng.integers(len(delta), size=(100, len(delta)))].mean(axis=1)
            for _ in range(100)
        ]
    )
    low, high = np.quantile(distribution, [0.025, 0.975])
    run.baseline.write_json(
        result / "paired-ndcg.json",
        dict(
            queries=len(delta),
            seed=run.SEED,
            resamples=len(distribution),
            mean_delta=delta.mean(),
            percentile_025=low,
            percentile_975=high,
            gte_wins=int((delta > 0).sum()),
            ties=int((delta == 0).sum()),
            l12_wins=int((delta < 0).sum()),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("l12", "gte", "combine"))
    parser.add_argument("--data", type=Path, default=DATA / "project")
    parser.add_argument("--work", type=Path, default=DATA / "base-rerankers")
    args = parser.parse_args()
    if args.step == "combine":
        combine(args.work)
    else:
        export(args.step, args.data, args.work)
