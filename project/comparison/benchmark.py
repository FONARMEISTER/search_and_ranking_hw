"""Benchmark warm fitted-model inference for the same complete validation queries."""

import argparse
import hashlib
import json
import statistics
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
from catboost import CatBoostRanker
from safetensors.torch import load_file
from transformers import AutoModelForSequenceClassification

from msmarco import PROJECT, BertTail, baseline, snapshot
from experiment import checked_weight, split_ids, SEED
from neural.solution import groups
from runtime import runtime_info
from tencent import training_pairs
from tencent_model import Ranker


def cache_directory(report, root, device, batch_size, tencent=False):
    keys = [
        "revision",
        "schema",
        "corpus",
        "pair_order",
        "train_query_sha256",
        "validation_query_sha256",
        "runtime",
    ]
    if tencent:
        keys += ["model", "rows_sha256"]
    identity = {k: report[k] for k in keys}
    identity["runtime"] = runtime_info(device, batch_size)
    return (
        root / hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    )


def cached_rows(directory, label, size, rows):
    return np.stack(
        [
            np.load(directory / f"{label}-{row // size * size:07d}.npy", mmap_mode="r")[
                row % size
            ]
            for row in rows
        ]
    )


def bert_scorer(name, model_dir, report, root, device, batch_size):
    local = PROJECT.parent / f"data/minilm-{name}-base"
    source = snapshot(local if local.is_dir() else None, name)
    full = AutoModelForSequenceClassification.from_pretrained(source).eval()
    tail = BertTail(full)
    weights = load_file(
        checked_weight(model_dir, report["weights_sha256"], ".safetensors")
    )
    # Split at the same final-attention boundary as for training. Only CLS is needed.
    import copy

    head = copy.deepcopy(tail).eval().to(device)
    head.load_state_dict(weights)
    encoder = full.bert.eval().to(device)
    encoder.pooler = None
    encoder.encoder.layer[-1].feed_forward_chunk = lambda hidden: hidden[:, :1]
    if device != "cpu":
        encoder.half()
    cache = cache_directory(report, root, device, batch_size)
    ids = np.load(cache / "tokens.npy", mmap_mode="r")
    segments = np.load(cache / "segments.npy", mmap_mode="r")

    def score(data):
        tokens, types = [
            torch.as_tensor(a, device=device, dtype=torch.long) for a in data
        ]
        cls = encoder(
            input_ids=tokens,
            token_type_ids=types,
            attention_mask=tokens.ne(full.config.pad_token_id),
        ).last_hidden_state[:, 0]
        return head(cls.half().float()).cpu().numpy()

    def reference(rows):
        vectors = cached_rows(cache, "cls", 8192, rows)
        return (
            head(torch.from_numpy(vectors).to(device, dtype=torch.float32))
            .cpu()
            .numpy()
        )

    return lambda rows: (ids[rows], segments[rows]), score, reference


def tencent_scorer(model_dir, report, root, device, indices, batch_size):
    local = PROJECT.parent / "data/tencent04-base"
    ranker = Ranker(local if local.is_dir() else None, device)
    delta = load_file(
        checked_weight(model_dir, report["weights_sha256"], ".safetensors")
    )["delta"]
    weight = (ranker.head[0].float() - ranker.head[1].float()).cpu() + delta
    device_weight = weight.to(device)
    cache = cache_directory(report, root, device, batch_size, True)
    tokens = np.load(cache / "tokens.npy", mmap_mode="r")
    pad = ranker.tokenizer.pad_token_id

    def inputs(rows):
        return [r[r != pad].tolist() for r in tokens[indices[rows]]]

    def score(rows):
        output = []
        for start in range(0, len(rows), batch_size):
            hidden = ranker.hidden(rows[start : start + batch_size]).half().float()
            output.append(hidden @ device_weight)
        return torch.cat(output).cpu().numpy()

    def reference(rows):
        return (
            torch.from_numpy(cached_rows(cache, "hidden", 1024, indices[rows])).float()
            @ weight
        ).numpy()

    return inputs, score, reference


def timed(sample, inputs, score, reference, repeats):
    batches = [inputs(rows) for rows in sample]
    deltas = []
    for rows, batch in zip(sample[:4], batches[:4], strict=True):
        observed = score(batch)
        if reference is not None:
            expected = reference(rows)
            np.testing.assert_allclose(observed, expected, rtol=0.01, atol=0.12)
            deltas.append(float(np.abs(observed - expected).max()))
    durations = []
    for _ in range(repeats):
        for rows, batch in zip(sample, batches, strict=True):
            start = perf_counter_ns()
            values = score(batch)
            elapsed = (perf_counter_ns() - start) / 1e9
            if len(values) != len(rows) or not np.isfinite(values).all():
                raise ValueError("Invalid benchmark output")
            durations.append(elapsed)
    n = sum(map(len, sample))
    return dict(
        warmup_max_abs_score_error=max(deltas, default=None),
        pairs_per_second=n * repeats / sum(durations),
        p50_query_ms=statistics.median(durations) * 1000,
        p95_query_ms=float(np.percentile(durations, 95)) * 1000,
        elapsed_seconds=sum(durations),
        query_ms_by_repeat=(
            np.array(durations).reshape(repeats, len(sample)) * 1000
        ).tolist(),
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--model-dir", type=Path, default=PROJECT / "comparison/model")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["mps", "cpu", "cuda"], default="cpu")
    parser.add_argument("--queries", type=int, default=48)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--encoder-cache", type=Path, default=PROJECT.parent / "data/l4-cache"
    )
    parser.add_argument(
        "--tencent-cache", type=Path, default=PROJECT.parent / "data/tencent-cache"
    )
    parser.add_argument("--encoder-cache-batch-size", type=int, default=128)
    parser.add_argument("--tencent-batch-size", type=int, default=16)
    args = parser.parse_args()
    if min(args.encoder_cache_batch_size, args.tencent_batch_size) < 1:
        parser.error("Batch sizes must be positive")
    torch.set_num_threads(4)
    _, pairs, objects, ids, y = baseline.load(args.data)
    fit, val = split_ids(ids)
    if not 4 <= args.queries <= len(val) or args.repeats < 1:
        parser.error("Choose at least four validation queries and one repeat")
    sampled = np.random.default_rng(SEED).choice(
        sorted(val), args.queries, replace=False
    )
    by_query = {ids[g[0]]: g for g in groups(ids)}
    sample = [by_query[q] for q in sampled]
    results = {}
    for name in ("catboost", "l4", "l6", "tencent"):
        report = json.loads((args.model_dir / f"{name}.json").read_text())
        if report["pair_order"] != baseline.pair_order_key(pairs):
            raise ValueError("Benchmark dataset order differs from training")
        reference = None
        if name == "catboost":
            model = CatBoostRanker().load_model(
                checked_weight(args.model_dir, report["weights_sha256"], ".cbm")
            )
            cache = (
                PROJECT.parent
                / "data/project-cache"
                / (report["corpus"] + "-" + report["pair_order"] + ".npz")
            )
            with np.load(cache) as f:
                features = f["X"]
            inputs, score = (
                lambda rows: features[rows],
                lambda x: model.predict(x, thread_count=4),
            )
        elif name == "tencent":
            selected = np.unique(
                np.r_[
                    training_pairs(ids, y, fit).ravel(),
                    np.flatnonzero(np.isin(ids, list(val))),
                    np.arange(len(y), len(y) + len(objects)),
                ]
            )
            if (
                hashlib.sha256(selected.astype("<i8").tobytes()).hexdigest()
                != report["rows_sha256"]
            ):
                raise ValueError("Wrong Tencent prompt order")
            index = np.full(len(pairs), -1)
            index[selected] = np.arange(len(selected))
            inputs, score, reference = tencent_scorer(
                args.model_dir,
                report,
                args.tencent_cache,
                args.device,
                index,
                args.tencent_batch_size,
            )
        else:
            inputs, score, reference = bert_scorer(
                name,
                args.model_dir,
                report,
                args.encoder_cache,
                args.device,
                args.encoder_cache_batch_size,
            )
        results[name] = timed(sample, inputs, score, reference, args.repeats)
        results[name]["device"] = "cpu" if name == "catboost" else args.device
        print(name, results[name], flush=True)
        del inputs, score, reference
    output = dict(
        protocol="Warm model-only inference; host-ready inputs to host scores, including transfers. Four untimed warmup queries per model. One query per call; Tencent uses bounded microbatches. Excludes corpus scan, passage selection, input tokenization and CatBoost feature/RuBERT extraction.",
        runtime=runtime_info(args.device, args.tencent_batch_size),
        cpu_threads=4,
        tencent_batch_size=args.tencent_batch_size,
        queries=args.queries,
        pairs=sum(map(len, sample)),
        query_ids=sampled.tolist(),
        pairs_by_query=[len(rows) for rows in sample],
        repeats=args.repeats,
        models=results,
    )
    args.output.parent.mkdir(exist_ok=True, parents=True)
    baseline.write_json(args.output, output)


if __name__ == "__main__":
    main()
