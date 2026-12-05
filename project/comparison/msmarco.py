"""Fit or replay an MS MARCO MS MARCO cross-encoder on all VK MARCO candidates."""

import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file, save_file
from transformers import AutoModelForSequenceClassification

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "neural"))
from prepare import SHARD, atomic_npy, baseline, encode_inputs
from neural.solution import scores, train, write_csv
from experiment import SEED, checked_weight, digest_ids, save_weights, split_ids
from runtime import runtime_info


REVISIONS = {
    "l4": "777b2f369bc1c2f850df8bd367ed1654bda4497b",
    "l6": "233902d25c440f23af6f7d6e94d2946bac0bee0a",
}

FILES = {
    "config.json": "0349c3fb99c7c59d75529c12932e7663bf1d27ca4d8ee0a5202410466deba657",
    "model.safetensors": "3db1c98132b54901976d6da56fa711756c7780a6263d5db8f336232584f5fe58",
    "special_tokens_map.json": "3c3507f36dff57bce437223db3b3081d1e2b52ec3e56ee55438193ecb2c94dd6",
    "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    "tokenizer_config.json": "a5c2e5a7b1a29a0702cd28c08a399b5ecc110c263009d17f7e3b415f25905fd8",
    "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
}


class BertTail(torch.nn.Module):
    def __init__(self, full):
        super().__init__()
        last = full.bert.encoder.layer[-1]
        self.intermediate = last.intermediate
        self.output = last.output
        self.pooler = full.bert.pooler
        self.dropout = full.dropout
        self.classifier = full.classifier

    def forward(self, cls):
        cls = self.output(self.intermediate(cls), cls)
        pooled = self.pooler(cls.unsqueeze(1))
        return self.classifier(self.dropout(pooled)).flatten()


def snapshot(source, variant):
    files = FILES.copy()
    if variant == "l6":
        files.update(
            {
                "config.json": "380e02c93f431831be65d99a4e7e5f67c133985bf2e77d9d4eba46847190bacc",
                "model.safetensors": "821d1aa69520101d6e0737f78a042ae25b19e5cb9160701909d10434f4aeb0ae",
            }
        )
    source = source or Path(
        snapshot_download(
            f"cross-encoder/ms-marco-MiniLM-{variant.upper()}-v2",
            revision=REVISIONS[variant],
            allow_patterns=list(files),
        )
    )
    for name, expected in files.items():
        with (source / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"{name} differs from pinned {variant} revision")
    return source


def prepare_encoder(
    variant, data, cache, source, device, batch_size, queries, pairs, identity
):
    source = snapshot(source, variant)
    stamp = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    directory = cache / stamp
    directory.mkdir(parents=True, exist_ok=True)
    ids_path, types_path = directory / "tokens.npy", directory / "segments.npy"
    # L4 and L6 share all four verified tokenizer assets and identical input packing.
    if variant == "l6" and not ids_path.exists():
        l4_identity = dict(
            identity,
            revision=REVISIONS["l4"],
            schema=identity["schema"].replace("l6-", "l4-", 1),
        )
        other = (
            cache
            / hashlib.sha256(
                json.dumps(l4_identity, sort_keys=True).encode()
            ).hexdigest()
        )
        if (other / "tokens.npy").exists() and (other / "segments.npy").exists():
            for path in (types_path, ids_path):
                if not path.exists():
                    path.hardlink_to(other / path.name)
    if not ids_path.exists() or not types_path.exists():
        print(f"Tokenizing all {len(pairs):,} VK MARCO pairs", flush=True)
        encode_inputs(data, pairs, queries, str(source), ids_path, type_path=types_path)
    ids = np.load(ids_path, mmap_mode="r")
    segments = np.load(types_path, mmap_mode="r")
    if ids.shape != (len(pairs), 96) or segments.shape != ids.shape:
        raise ValueError("Invalid cached BERT inputs")
    full = AutoModelForSequenceClassification.from_pretrained(
        source, local_files_only=True
    ).eval()
    tail = BertTail(full).eval()
    initial = copy.deepcopy(tail)
    full.to(device)
    if device != "cpu":
        full.half()
    captured = []

    def capture(_, args):
        if args[0].ndim == 3:
            captured.append(args[0][:, 0, :].detach())

    hook = tail.intermediate.register_forward_pre_hook(capture)
    blocks = []
    with torch.inference_mode():
        for start in range(0, len(pairs), SHARD):
            end = min(start + SHARD, len(pairs))
            path = directory / f"cls-{start:07d}.npy"
            if not path.exists():
                block = []
                for lo in range(start, end, batch_size):
                    hi = min(lo + batch_size, end)
                    tokens = torch.from_numpy(ids[lo:hi].copy()).to(
                        device, dtype=torch.long
                    )
                    types = torch.from_numpy(segments[lo:hi].copy()).to(
                        device, dtype=torch.long
                    )
                    out = full(
                        input_ids=tokens,
                        token_type_ids=types,
                        attention_mask=tokens.ne(full.config.pad_token_id),
                    ).logits.flatten()
                    cls = captured.pop()
                    if lo == start:
                        torch.testing.assert_close(
                            tail(cls), out, rtol=0.008, atol=0.025
                        )
                    block.append(cls.to(device="cpu", dtype=torch.float16).numpy())
                matrix = np.concatenate(block)
                if not np.isfinite(matrix).all():
                    raise ValueError("Nonfinite MiniLM features")
                atomic_npy(path, matrix)
                if start % (SHARD * 8) == 0 or end == len(pairs):
                    print(f"{variant} encoder {end:,}/{len(pairs):,}", flush=True)
            block = np.load(path, allow_pickle=False)
            if block.shape != (end - start, 384) or not np.isfinite(block).all():
                raise ValueError("Invalid MiniLM feature shard")
            blocks.append(block)
    hook.remove()
    return np.concatenate(blocks), initial


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--variant", choices=REVISIONS, required=True)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--cache", type=Path, default=PROJECT.parent / "data/l4-cache")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=["mps", "cuda", "cpu"], default="cpu")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--train", action="store_true")
    args = parser.parse_args()
    run_encoder(args)


def run_encoder(args):
    variant = args.variant
    model = f"cross-encoder/ms-marco-MiniLM-{variant.upper()}-v2"
    if args.batch_size < 1:
        raise ValueError("batch size must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    models = args.model_dir or (
        args.output_dir / "model" if args.train else PROJECT / "comparison/model"
    )
    local = PROJECT.parent / f"data/minilm-{variant}-base"
    source = args.source or (local if local.exists() else None)
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    if args.device == "mps":
        torch.mps.manual_seed(SEED)
    queries, pairs, objects, ids, y = baseline.load(args.data)
    fit, val = split_ids(ids)
    valid = np.isin(ids, list(val))
    identity = dict(
        revision=REVISIONS[variant],
        schema=f"{variant}-post-attention-cls-96-token-segments-v1",
        corpus=baseline.fingerprint(args.data, baseline.ENCODER),
        pair_order=baseline.pair_order_key(pairs),
        train_query_sha256=digest_ids(fit),
        validation_query_sha256=digest_ids(val),
    )
    runtime = runtime_info(args.device, args.batch_size)
    manifest = models / f"{variant}.json"
    if not args.train:
        report = json.loads(manifest.read_text())
        if any(report[k] != v for k, v in identity.items()):
            raise ValueError("MiniLM checkpoint/split mismatch")
    vectors, head = prepare_encoder(
        variant,
        args.data,
        args.cache,
        source,
        args.device,
        args.batch_size,
        queries,
        pairs,
        {**identity, "runtime": runtime},
    )
    head.to(args.device)
    if args.train:
        zero, history, weights = train(
            vectors, head, ids, y, args.device, partitions=(~valid, valid)
        )
        models.mkdir(parents=True, exist_ok=True)
        key = save_weights(
            models, ".safetensors", lambda path: save_file(weights, path)
        )
        report = dict(
            **identity,
            model=model,
            runtime=runtime,
            weights_sha256=key,
            zero_shot_validation=zero,
            epochs=history,
            best_epoch=max(history, key=lambda e: e["validation"])["epoch"],
            trainable_parameters=sum(p.numel() for p in head.parameters()),
        )
    else:
        head.load_state_dict(
            load_file(checked_weight(models, report["weights_sha256"], ".safetensors"))
        )
    raw = scores(head, vectors, np.arange(len(pairs)), args.device)
    atomic_npy(args.output_dir / f"{variant}-validation.npy", raw[: len(y)][valid])
    checksum = write_csv(
        args.output_dir / f"submissions/{variant}.csv", objects, raw[len(y) :]
    )
    score = float(baseline.per_query(y[valid], raw[: len(y)][valid], ids[valid]).mean())
    if args.train:
        report.update(validation_ndcg10=score, submission_sha256=checksum)
        baseline.write_json(manifest, report)
    elif runtime == report["runtime"] and (
        checksum != report["submission_sha256"]
        or abs(score - report["validation_ndcg10"]) > 1e-8
    ):
        raise ValueError("MiniLM replay differs from saved weights")
    print(
        f"{variant} validation nDCG@10 {score:.8f}; wrote {len(objects)} test scores",
        flush=True,
    )
    return report, raw[: len(y)][valid]


if __name__ == "__main__":
    main()
