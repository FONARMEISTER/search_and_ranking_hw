#!/usr/bin/env python3
"""Fine-tune a multilingual cross-encoder for ten epochs or replay the selected checkpoint."""

import argparse
import csv
import hashlib
import json
import os
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from prepare import CACHE_SCHEMA, MODEL, REV, baseline, prepare
from features import ENCODER, NAMES, extract

EPOCHS = 10
SEED = 2026
RATE = 2e-5
QUERY_BATCH = 32


def groups(ids):
    breaks = np.flatnonzero(ids[1:] != ids[:-1]) + 1
    return np.split(np.arange(len(ids)), breaks)


@torch.inference_mode()
def scores(head, vectors, indices, device):
    head.eval()
    result = []
    for lo in range(0, len(indices), 2048):
        batch = torch.from_numpy(vectors[indices[lo : lo + 2048]]).to(device, dtype=torch.float32)
        result.append(head(batch).cpu().numpy())
    return np.concatenate(result)


def train(vectors, head, qids, y, device):
    fit, val, _ = baseline.split_queries(qids)
    fit_groups = [g for g in groups(qids) if fit[g[0]]]
    valid_rows = np.flatnonzero(val)

    def validate():
        pred = scores(head, vectors, valid_rows, device)
        return float(baseline.per_query(y[val], pred, qids[val]).mean())

    head.to(device)
    zero_shot = validate()
    rng = np.random.default_rng(SEED)
    optimizer = torch.optim.AdamW(head.parameters(), lr=RATE, weight_decay=0.01)
    best, history, best_weights = -np.inf, [], None
    for epoch in range(1, EPOCHS + 1):
        head.train()
        order = rng.permutation(len(fit_groups))
        seen = 0
        accumulated_loss = 0.0
        for start in range(0, len(order), QUERY_BATCH):
            batch = [fit_groups[i] for i in order[start : start + QUERY_BATCH]]
            lengths = [len(g) for g in batch]
            rows = np.concatenate(batch)
            v = torch.from_numpy(vectors[rows]).to(device, dtype=torch.float32)
            grade = torch.from_numpy(y[rows]).to(device, dtype=torch.float32)
            # Normalize each query independently; only real documents contribute.
            positions = np.concatenate([np.arange(length) for length in lengths])
            qi = np.repeat(np.arange(len(batch)), lengths)
            legal = (
                torch.arange(max(lengths), device=device)[None, :]
                < torch.tensor(lengths, device=device)[:, None]
            )
            qidx = torch.as_tensor(qi, device=device)
            col = torch.as_tensor(positions, device=device)
            logits = torch.zeros(legal.shape, device=device).index_put((qidx, col), head(v))
            target = torch.zeros_like(logits).index_put((qidx, col), torch.exp2(grade) - 1)
            target = target / target.sum(dim=1, keepdim=True).clamp_min(1)
            log_prob = torch.log_softmax(logits.masked_fill(~legal, -1e4), dim=1)
            loss = -(target * log_prob).sum(dim=1).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            optimizer.step()
            seen += len(rows)
            accumulated_loss += loss.detach().item() * len(batch)
        if seen != int(fit.sum()):
            raise RuntimeError("Incomplete fit epoch")
        score = validate()
        history.append(
            dict(
                epoch=epoch,
                validation=score,
                pairs=seen,
                queries=len(fit_groups),
                loss=accumulated_loss / len(fit_groups),
            )
        )
        print(f"Epoch {epoch:2d}/{EPOCHS}: validation nDCG@10 {score:.6f}", flush=True)
        if score > best:
            best, best_weights = (
                score,
                {k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
            )
    head.load_state_dict(best_weights)
    return zero_shot, history, best_weights


def standardized(values, ids):
    order = np.argsort(ids, kind="stable")
    result = np.empty(len(values), dtype=np.float64)
    for indices in groups(ids[order]):
        rows = order[indices]
        v = values[rows].astype(np.float64)
        result[rows] = (v - v.mean()) / max(v.std(), 1e-8)
    return result


def base_scores(args, manifest, corpus_key, order_key, qids, y, expected_rows, with_evaluation):
    if (manifest["pair_order"], manifest["fingerprint"], manifest["variant"]) != (
        order_key,
        corpus_key,
        "hybrid",
    ):
        raise ValueError("The baseline checkpoint must match these competition rows")
    cached = args.baseline_cache / f"{corpus_key}-{order_key}.npz"

    def build():
        queries, pairs, *_ = baseline.load(args.data)
        return extract(args.data, queries, pairs, ENCODER, 4)

    features, _, _ = baseline.feature_matrix(cached, expected_rows, build)
    test = baseline.read_weights(args.baseline_dir, manifest).predict(
        features[len(y) :], thread_count=4
    )
    if not with_evaluation:
        return None, None, test
    fit, val, held = baseline.split_queries(qids)
    ranker = baseline.fit(features[: len(y)][fit], y[fit], qids[fit], len(NAMES), 4)
    return (
        ranker.predict(features[: len(y)][val], thread_count=4),
        ranker.predict(features[: len(y)][held], thread_count=4),
        test,
    )


def mean_score(y, pred, qids):
    return float(baseline.per_query(y, pred, qids).mean())


def write_csv(path, objects, pred, expected_sha=None):
    if len(pred) != len(objects) or not np.isfinite(pred).all():
        raise ValueError("Invalid final scores")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temporary_path = Path(tmp.name)
    try:
        with temporary_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["ObjectId", "Score"])
            writer.writerows((row[0], format(x, ".12g")) for row, x in zip(objects, pred))
        digest = hashlib.sha256(temporary_path.read_bytes()).hexdigest()
        if expected_sha is not None and digest != expected_sha:
            raise ValueError(f"Replay CSV checksum mismatch: expected {expected_sha}, got {digest}")
        os.replace(temporary_path, path)
        return digest
    finally:
        temporary_path.unlink(missing_ok=True)


def main():
    model_dir = Path(__file__).resolve().with_name("model")
    data_dir = model_dir.parents[2] / "data"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--source", help="Pinned Hugging Face model or its verified local snapshot")
    parser.add_argument("--cache", type=Path, default=data_dir / "neural-cache")
    parser.add_argument("--baseline-cache", type=Path, default=data_dir / "project-cache")
    parser.add_argument(
        "--baseline-dir", type=Path, default=Path(baseline.__file__).with_name("model")
    )
    parser.add_argument(
        "--output-dir", type=Path, help="Directory for metrics and the fitted head"
    )
    parser.add_argument("--submission_file", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"])
    parser.add_argument("--batch-size", type=int, default=128)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--train", action="store_true", help="Fine-tune a new head for ten epochs")
    mode.add_argument("--replay", action="store_true", help="Use saved weights")
    parser.add_argument("--strict-replay", action="store_true", help="Verify CSV digest before publishing")
    args = parser.parse_args()
    if args.strict_replay and args.train:
        parser.error("--strict-replay requires replay mode")
    # Earlier training commands select a new run by explicitly providing its output directory.
    implicit_replay = args.output_dir is None and not args.train
    args.replay = args.replay or args.strict_replay or implicit_replay
    args.output_dir = args.output_dir or (model_dir if args.replay else data_dir / "neural-retrain")
    if args.source is None:
        local_model = data_dir / "mmarco-base"
        args.source = str(local_model) if local_model.is_dir() else MODEL
    if args.device is None:
        args.device = "cpu"
        if implicit_replay:
            if torch.cuda.is_available():
                args.device = "cuda"
            elif torch.backends.mps.is_available():
                args.device = "mps"
    clock = perf_counter()
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    if args.device == "mps":
        torch.mps.manual_seed(SEED)
    X, head, objects, qids, y, order_key, corpus_key = prepare(
        args.data, args.cache, args.source, args.device, args.batch_size
    )
    head.to(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.output_dir / "metrics.json"
    base_manifest = json.loads((args.baseline_dir / "model.json").read_text())
    base_hash = base_manifest["weight_sha256"]
    bv, bh, bt = base_scores(
        args, base_manifest, corpus_key, order_key, qids, y, len(y) + len(objects), not args.replay
    )
    if args.replay:
        report = json.loads(metrics_path.read_text())
        if (report["rows"], report["corpus"], report["revision"]) != (order_key, corpus_key, REV):
            raise ValueError("Replay input differs from selected checkpoint")
        if report["feature_schema"] != CACHE_SCHEMA:
            raise ValueError("Neural preprocessing differs from the saved checkpoint")
        if report["baseline_sha256"] != base_hash:
            raise ValueError("The previous CatBoost weights differ from the selected blend")
        checkpoint = args.output_dir / (report["checkpoint_sha256"] + ".safetensors")
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != report["checkpoint_sha256"]:
            raise ValueError("Checkpoint checksum mismatch")
        head.load_state_dict(load_file(str(checkpoint)))
        alpha = report["neural_weight"]
    else:
        zero, history, weights = train(X, head, qids, y, args.device)
        _, val, held = baseline.split_queries(qids)
        raw_val = scores(head, X, np.flatnonzero(val), args.device)
        raw_held = scores(head, X, np.flatnonzero(held), args.device)
        nv = standardized(raw_val, qids[val])
        cbv = standardized(bv, qids[val])
        grid = {
            str(a / 10): mean_score(y[val], (a / 10) * nv + (1 - a / 10) * cbv, qids[val])
            for a in range(11)
        }
        alpha = float(max(grid, key=grid.get))
        selection = int(np.argmax([e["validation"] for e in history])) + 1
        ch = standardized(bh, qids[held])
        nh = standardized(raw_held, qids[held])

        def per(pred):
            return baseline.per_query(y[held], pred, qids[held])

        base, neural, mixed = map(per, [bh, raw_held, alpha * nh + (1 - alpha) * ch])
        diff = mixed - base
        rng = np.random.default_rng(SEED)
        ci = np.quantile(
            diff[rng.integers(len(diff), size=(3000, len(diff)))].mean(axis=1), [0.025, 0.975]
        )
        with tempfile.NamedTemporaryFile(dir=args.output_dir, delete=False) as f:
            tmp = Path(f.name)
        save_file(weights, str(tmp))
        sha = hashlib.sha256(tmp.read_bytes()).hexdigest()
        os.replace(tmp, args.output_dir / (sha + ".safetensors"))
        report = dict(
            rows=order_key,
            corpus=corpus_key,
            revision=REV,
            seed=SEED,
            device=args.device,
            baseline_sha256=base_hash,
            feature_schema=CACHE_SCHEMA,
            trainable_parameters=sum(t.numel() for t in head.parameters()),
            checkpoint_sha256=sha,
            zero_shot_validation=zero,
            epochs=history,
            best_epoch=selection,
            blend_validation=grid,
            neural_weight=alpha,
            holdout=dict(
                previous=float(base.mean()),
                neural=float(neural.mean()),
                submission=float(mixed.mean()),
                delta=float(diff.mean()),
                ci95=ci.tolist(),
            ),
        )
    test_ids = np.array([q for _, q, _ in objects])
    raw = scores(head, X, np.arange(len(y), len(X)), args.device)
    pred = alpha * standardized(raw, test_ids) + (1 - alpha) * standardized(bt, test_ids)
    expected_sha = report["submission_sha256"] if args.strict_replay else None
    digest = write_csv(args.submission_file, objects, pred, expected_sha)
    if not args.replay:
        report["submission_sha256"] = digest
        report.update(
            test_rows=len(pred),
            test_queries=len(set(test_ids)),
            seconds_from_start=perf_counter() - clock,
        )
        baseline.write_json(metrics_path, report)
    print(f"Wrote {len(pred)} scores, neural weight {alpha}", flush=True)


if __name__ == "__main__":
    main()
