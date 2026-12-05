"""Fit or replay Tencent's decision readout on the official query-level split."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from msmarco import PROJECT, baseline
from prepare import WORD, atomic_npy, candidate_docs, passage
from experiment import SEED, checked_weight, digest_ids, save_weights, split_ids
from neural.solution import groups, write_csv
from runtime import runtime_info
from tencent_model import LIMIT, MODEL, REV, Ranker

SCHEMA = "v15-colon-five-newlines-160-pairwise-extremes-v1"
SHARD = 1024


def training_pairs(ids, grades, fit):
    selected = []
    for group in groups(ids):
        if ids[group[0]] not in fit:
            continue
        hi = group[grades[group].argmax()]
        lo = group[grades[group].argmin()]
        if hi == lo and len(group) > 1:
            lo = group[1]
        selected.append((hi, lo))
    return np.asarray(selected)


def prepare_tokens(data, cache, ranker, queries, pairs, selected):
    path = cache / "tokens.npy"
    pad = ranker.tokenizer.pad_token_id
    if not path.exists():
        by_doc = {}
        for i, index in enumerate(selected):
            q, doc = pairs[index]
            by_doc.setdefault(doc, []).append((i, q))
        terms = {
            q: {t[:4] for t in WORD.findall(s.lower().replace("ё", "е")) if len(t) > 1}
            for q, s in queries.items()
        }
        tokens = np.full((len(selected), LIMIT), pad, dtype=np.int32)
        for doc, _, title, body in candidate_docs(data / "vkmarco-docs.tsv", by_doc):
            for i, q in by_doc.pop(doc):
                text = " ".join(title.split()[:18]) + " — " + passage(terms[q], body)
                encoded = ranker.encode(queries[q], text)
                tokens[i, -len(encoded) :] = encoded
        if by_doc:
            raise ValueError("Missing official candidate documents")
        atomic_npy(path, tokens)
    tokens = np.load(path, mmap_mode="r")
    if tokens.shape != (len(selected), LIMIT):
        raise ValueError("Invalid cached decision prompts")
    return tokens


def activations(ranker, tokens, cache, batch_size):
    parts = []
    pad = ranker.tokenizer.pad_token_id
    for start in range(0, len(tokens), SHARD):
        block = tokens[start : start + SHARD]
        path = cache / f"hidden-{start:07d}.npy"
        if not path.exists():
            lengths = (block != pad).sum(1)
            order = np.argsort(lengths, kind="stable")
            vectors = np.empty(
                (len(block), ranker.model.config.hidden_size), dtype=np.float16
            )
            for offset in range(0, len(block), batch_size):
                indices = order[offset : offset + batch_size]
                rows = [block[i, -lengths[i] :].tolist() for i in indices]
                vectors[indices] = ranker.hidden(rows).half().cpu().numpy()
            if not np.isfinite(vectors).all():
                raise ValueError("Nonfinite Tencent representations")
            atomic_npy(path, vectors)
            if start % (SHARD * 8) == 0:
                print(
                    f"Tencent embeddings {start + len(block):,}/{len(tokens):,}",
                    flush=True,
                )
        part = np.load(path)
        if (
            part.shape != (len(block), ranker.model.config.hidden_size)
            or not np.isfinite(part).all()
        ):
            raise ValueError("Corrupt Tencent cache")
        parts.append(part)
    return np.concatenate(parts)


def fit_readout(initial, vectors, positions, extremes, y, ids, valid_rows):
    delta = torch.nn.Parameter(torch.zeros_like(initial))
    optimizer = torch.optim.AdamW([delta], lr=1e-4)
    left, right = extremes.T
    features = (
        torch.from_numpy(vectors[positions[left]]).float()
        - torch.from_numpy(vectors[positions[right]]).float()
    )
    target = torch.tensor(np.where(y[left] > y[right], 1.0, 0.5), dtype=torch.float32)
    validation = torch.from_numpy(vectors[positions[valid_rows]]).float()

    def evaluate():
        with torch.no_grad():
            pred = (validation @ (initial + delta)).numpy()
        return float(baseline.per_query(y[valid_rows], pred, ids[valid_rows]).mean())

    rng = np.random.default_rng(SEED)
    zero = evaluate()
    best, history = -np.inf, []
    for epoch in range(1, 11):
        order = rng.permutation(len(extremes))
        for start in range(0, len(order), 128):
            batch = order[start : start + 128]
            logits = features[batch] @ (initial + delta)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                logits, target[batch]
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        score = evaluate()
        history.append(
            dict(
                epoch=epoch,
                validation=score,
                queries=len(extremes),
                pairs=int(len(np.unique(extremes))),
            )
        )
        if score > best:
            best, weights = score, delta.detach().clone()
        print(f"Tencent epoch {epoch}/10 nDCG@10 {score:.6f}", flush=True)
    return weights, zero, history


def run_tencent(args):
    if args.batch_size < 1:
        raise ValueError("batch size must be positive")
    queries, pairs, objects, ids, y = baseline.load(args.data)
    fit, val = split_ids(ids)
    valid = np.flatnonzero(np.isin(ids, list(val)))
    extremes = training_pairs(ids, y, fit)
    test = np.arange(len(y), len(pairs))
    selected = np.unique(np.concatenate([extremes.ravel(), valid, test]))
    positions = np.full(len(pairs), -1, dtype=np.int64)
    positions[selected] = np.arange(len(selected))
    identity = dict(
        model=MODEL,
        revision=REV,
        schema=SCHEMA,
        corpus=baseline.fingerprint(args.data, baseline.ENCODER),
        pair_order=baseline.pair_order_key(pairs),
        train_query_sha256=digest_ids(fit),
        validation_query_sha256=digest_ids(val),
        rows_sha256=hashlib.sha256(selected.astype("<i8").tobytes()).hexdigest(),
    )
    models = args.model_dir
    manifest = models / "tencent.json"
    if not args.train:
        report = json.loads(manifest.read_text())
        if any(report[k] != v for k, v in identity.items()):
            raise ValueError("Tencent data or protocol mismatch")
    local = PROJECT.parent / "data/tencent04-base"
    ranker = Ranker(args.source or (local if local.exists() else None), args.device)
    runtime = runtime_info(args.device, args.batch_size)
    stamp = hashlib.sha256(
        json.dumps(dict(**identity, runtime=runtime), sort_keys=True).encode()
    ).hexdigest()
    directory = args.cache / stamp
    directory.mkdir(parents=True, exist_ok=True)
    print(f"Preparing {len(selected):,} Tencent pairs", flush=True)
    tokens = prepare_tokens(args.data, directory, ranker, queries, pairs, selected)
    vectors = activations(ranker, tokens, directory, args.batch_size)
    initial = ranker.head.float().diff(dim=0).neg().squeeze(0).cpu()
    torch.set_num_threads(4)
    if args.train:
        delta, zero, history = fit_readout(
            initial, vectors, positions, extremes, y, ids, valid
        )
        models.mkdir(parents=True, exist_ok=True)
        key = save_weights(
            models, ".safetensors", lambda name: save_file({"delta": delta}, name)
        )
        report = dict(
            **identity,
            runtime=runtime,
            weights_sha256=key,
            zero_shot_validation=zero,
            epochs=history,
            best_epoch=max(history, key=lambda e: e["validation"])["epoch"],
        )
    else:
        delta = load_file(
            checked_weight(models, report["weights_sha256"], ".safetensors")
        )["delta"]
    with torch.inference_mode():
        pred = (torch.from_numpy(vectors).float() @ (initial + delta)).numpy()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    atomic_npy(args.output_dir / "tencent-validation.npy", pred[positions[valid]])
    checksum = write_csv(
        args.output_dir / "submissions/tencent.csv", objects, pred[positions[test]]
    )
    score = float(
        baseline.per_query(y[valid], pred[positions[valid]], ids[valid]).mean()
    )
    if args.train:
        report.update(validation_ndcg10=score, submission_sha256=checksum)
        baseline.write_json(manifest, report)
    elif runtime == report["runtime"] and (
        checksum != report["submission_sha256"]
        or abs(score - report["validation_ndcg10"]) > 1e-8
    ):
        raise ValueError("Tencent replay differs from saved weights")
    return report, pred[positions[valid]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--cache", type=Path, default=PROJECT.parent / "data/tencent-cache"
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cpu", choices=["mps", "cpu", "cuda"])
    parser.add_argument("--train", action="store_true")
    run_tencent(parser.parse_args())
