#!/usr/bin/env python3
"""Fine-tune a multilingual cross-encoder for ten epochs or replay the selected checkpoint."""

import argparse
import csv
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from prepare import CACHE_SCHEMA, MODEL, REV, baseline, prepare
from experiment import SEED, checked_weight, digest_ids, save_weights, split_ids

EPOCHS = 10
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
        batch = torch.from_numpy(vectors[indices[lo : lo + 2048]]).to(
            device, dtype=torch.float32
        )
        result.append(head(batch).cpu().numpy())
    return np.concatenate(result)


def fit_epochs(vectors, head, qids, y, device, fit, epochs):
    """Update the supplied head in place and yield coverage and loss for each epoch."""
    fit_groups = [g for g in groups(qids) if fit[g[0]]]
    head.to(device)
    rng = np.random.default_rng(SEED)
    optimizer = torch.optim.AdamW(head.parameters(), lr=RATE, weight_decay=0.01)
    for epoch in range(1, epochs + 1):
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
            logits = torch.zeros(legal.shape, device=device).index_put(
                (qidx, col), head(v)
            )
            target = torch.zeros_like(logits).index_put(
                (qidx, col), torch.exp2(grade) - 1
            )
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
        yield dict(
            epoch=epoch,
            pairs=seen,
            queries=len(fit_groups),
            loss=accumulated_loss / len(fit_groups),
        )


def train(vectors, head, qids, y, device, *, partitions=None, epochs=EPOCHS):
    if partitions is None:
        training_ids, _ = split_ids(qids)
        fit = np.isin(qids, list(training_ids))
        val = ~fit
    else:
        fit, val = partitions
    valid_rows = np.flatnonzero(val)

    def validate():
        pred = scores(head, vectors, valid_rows, device)
        return float(baseline.per_query(y[val], pred, qids[val]).mean())

    head.to(device)
    zero_shot = validate()
    best, history, best_weights = -np.inf, [], None
    for stats in fit_epochs(vectors, head, qids, y, device, fit, epochs):
        score = validate()
        history.append(dict(**stats, validation=score))
        print(
            f"Epoch {stats['epoch']:2d}/{epochs}: validation nDCG@10 {score:.6f}",
            flush=True,
        )
        if score > best:
            best, best_weights = (
                score,
                {k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
            )
    head.load_state_dict(best_weights)
    return zero_shot, history, best_weights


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
            writer.writerows(
                (row[0], format(x, ".12g")) for row, x in zip(objects, pred)
            )
        digest = hashlib.sha256(temporary_path.read_bytes()).hexdigest()
        if expected_sha is not None and digest != expected_sha:
            raise ValueError(
                f"Replay CSV checksum mismatch: expected {expected_sha}, got {digest}"
            )
        os.replace(temporary_path, path)
        return digest
    finally:
        temporary_path.unlink(missing_ok=True)


def main():
    project = Path(__file__).resolve().parents[1]
    local_data = project.parent / "data"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--source", help="Pinned model or verified local snapshot")
    parser.add_argument("--cache", type=Path, default=local_data / "neural-cache")
    parser.add_argument(
        "--output-dir", type=Path, help="Model directory to read or train into"
    )
    parser.add_argument("--submission_file", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"])
    parser.add_argument("--batch-size", type=int, default=128)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--train", action="store_true")
    mode.add_argument("--replay", action="store_true")
    parser.add_argument("--strict-replay", action="store_true")
    args = parser.parse_args()
    if args.train and args.strict_replay:
        parser.error("--strict-replay requires replay mode")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.device is None:
        args.device = (
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )
    run_l12(args)


def fitted_directory(directory=None):
    project = Path(__file__).resolve().parents[1]
    if directory is None or (
        directory.resolve() == (project / "comparison/model").resolve()
        and not (directory / "minilm.json").exists()
    ):
        return project / "neural/model/independent-80-20"
    return directory


def run_l12(args, *, with_validation=False):
    project = Path(__file__).resolve().parents[1]
    local_data = project.parent / "data"
    local_model = local_data / "mmarco-base"
    source = args.source or (str(local_model) if local_model.is_dir() else MODEL)
    directory = (
        (args.output_dir or local_data / "minilm-80-20")
        if args.train
        else fitted_directory(args.output_dir)
    )
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    if args.device == "mps":
        torch.mps.manual_seed(SEED)
    vectors, head, objects, ids, y, order, corpus = prepare(
        args.data, args.cache, source, args.device, args.batch_size
    )
    train_ids, valid_ids = split_ids(ids)
    fit = np.isin(ids, list(train_ids))
    head.to(args.device)
    identity = dict(
        pair_order=order,
        corpus=corpus,
        minilm_revision=REV,
        feature_schema=CACHE_SCHEMA,
        train_query_sha256=digest_ids(train_ids),
        validation_query_sha256=digest_ids(valid_ids),
    )
    manifest = directory / "minilm.json"
    if args.train:
        directory.mkdir(parents=True, exist_ok=True)
        zero, history, weights = train(
            vectors, head, ids, y, args.device, partitions=(fit, ~fit)
        )
        key = save_weights(
            directory, ".safetensors", lambda path: save_file(weights, path)
        )
        report = dict(
            **identity,
            epochs=history,
            zero_shot_validation=zero,
            minilm_sha256=key,
            best_epoch=max(history, key=lambda e: e["validation"])["epoch"],
        )
    else:
        source_manifest = (
            manifest if manifest.is_file() else directory / "first_stage.json"
        )
        report = json.loads(source_manifest.read_text())
        if any(report[k] != v for k, v in identity.items()):
            raise ValueError(
                "MiniLM checkpoint does not match these queries or competition files"
            )
        head.load_state_dict(
            load_file(
                checked_weight(directory, report["minilm_sha256"], ".safetensors")
            )
        )
    raw = scores(head, vectors, np.arange(len(vectors)), args.device)
    digest = write_csv(
        args.submission_file,
        objects,
        raw[len(y) :],
        report["minilm_csv_sha256"] if args.strict_replay else None,
    )
    if args.train:
        report["minilm_csv_sha256"] = digest
        baseline.write_json(manifest, report)
    print(f"Wrote {len(objects)} scores from MiniLM-L12", flush=True)
    if with_validation:
        return report, raw[: len(y)][~fit]


if __name__ == "__main__":
    main()
