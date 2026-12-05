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

import copy
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "neural"))
from prepare import MODEL, REV, CACHE_SCHEMA, SHARD, Tail, baseline, model_args
from experiment import checked_weight, split_ids, SEED
from neural.solution import fitted_directory, groups
from runtime import runtime_info


def cached_rows(directory, label, size, rows):
    return np.stack(
        [
            np.load(directory / f"{label}-{row // size * size:07d}.npy", mmap_mode="r")[
                row % size
            ]
            for row in rows
        ]
    )


def l12_scorer(directory, report, root, device):
    local = PROJECT.parent / "data/mmarco-base"
    source = str(local) if local.is_dir() else MODEL
    full = AutoModelForSequenceClassification.from_pretrained(
        source, **model_args(source)
    ).eval()
    head = copy.deepcopy(Tail(full)).eval().to(device)
    head.load_state_dict(
        load_file(checked_weight(directory, report["minilm_sha256"], ".safetensors"))
    )
    encoder = full.roberta.to(device)
    encoder.encoder.layer[-1].feed_forward_chunk = lambda hidden: hidden[:, :1]
    if device != "cpu":
        encoder.half()
    identity = report["corpus"] + report["pair_order"] + REV + CACHE_SCHEMA + device
    cache = root / hashlib.sha256(identity.encode()).hexdigest()
    ids = np.load(cache / "tokens.npy", mmap_mode="r")

    def score(data):
        tokens = torch.as_tensor(data, device=device, dtype=torch.long)
        cls = encoder(
            input_ids=tokens, attention_mask=tokens.ne(full.config.pad_token_id)
        ).last_hidden_state[:, 0]
        return head(cls.half().float()).cpu().numpy()

    def reference(rows):
        vectors = cached_rows(cache, "cls", SHARD, rows)
        return (
            head(torch.from_numpy(vectors).to(device, dtype=torch.float32))
            .cpu()
            .numpy()
        )

    return lambda rows: ids[rows], score, reference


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
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["mps", "cpu", "cuda"], default="cpu")
    parser.add_argument("--queries", type=int, default=48)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--encoder-cache", type=Path, default=PROJECT.parent / "data/neural-cache"
    )
    args = parser.parse_args()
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
    for name in ("catboost", "minilm"):
        directory = (
            (args.model_dir or PROJECT / "comparison/model")
            if name == "catboost"
            else fitted_directory(args.model_dir)
        )
        report = json.loads((directory / f"{name}.json").read_text())
        if report["pair_order"] != baseline.pair_order_key(pairs):
            raise ValueError("Benchmark dataset order differs from training")
        reference = None
        if name == "catboost":
            model = CatBoostRanker().load_model(
                checked_weight(directory, report["weights_sha256"], ".cbm")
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
        else:
            inputs, score, reference = l12_scorer(
                directory, report, args.encoder_cache, args.device
            )
        results[name] = timed(sample, inputs, score, reference, args.repeats)
        results[name]["device"] = "cpu" if name == "catboost" else args.device
        print(name, results[name]["pairs_per_second"], "pairs/s", flush=True)
        del inputs, score, reference
    output = dict(
        protocol="Warm model-only inference; host-ready inputs to host scores, including transfers. Four untimed warmup queries per model. One query per call. Excludes corpus scan, passage selection, input tokenization and CatBoost feature/RuBERT extraction.",
        runtime=runtime_info(args.device, "one query"),
        cpu_threads=4,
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
