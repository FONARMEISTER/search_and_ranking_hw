"""Fit, replay or time pretrained ranking checkpoints on the labelled VK MARCO lists."""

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
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    PreTrainedTokenizerFast,
)

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path[:0] = [str(PROJECT / "comparison"), str(PROJECT / "neural"), str(PROJECT)]
from comparison.solution import measures
from comparison.benchmark import timed
from experiment import SEED, checked_weight, digest_ids, save_weights, split_ids
from neural.solution import EPOCHS, fit_epochs, groups, scores, train, write_csv
from prepare import (
    CACHE_SCHEMA,
    MAX_LENGTH,
    SHARD,
    Tail,
    atomic_npy,
    baseline,
    encode_inputs,
)
from runtime import runtime_info


BASE_MODELS = ("bge-base", "gte-base")


def experiment_dir(name):
    return HERE.parent / "base-rerankers" if name in BASE_MODELS else HERE


class GteTail(torch.nn.Module):
    """Native post-attention FFN, pooler and single-logit classifier."""

    def __init__(self, full):
        super().__init__()
        last = full.gte.layers[-1]
        self.mlp = last.mlp
        self.dropout = last.post_mlp_dropout
        self.norm = last.post_mlp_layernorm
        self.pooler = full.gte.pooler
        self.head_dropout = full.dropout
        self.classifier = full.classifier

    def forward(self, cls):
        cls = self.norm(cls + self.dropout(self.mlp(cls)))
        pooled = self.pooler(cls.unsqueeze(1))
        return self.classifier(self.head_dropout(pooled)).flatten()


class ModernTail(torch.nn.Module):
    def __init__(self, full):
        super().__init__()
        last = full.model.layers[-1]
        self.mlp_norm, self.mlp = last.mlp_norm, last.mlp
        self.norm, self.head, self.drop, self.classifier = (
            full.model.final_norm,
            full.head,
            full.drop,
            full.classifier,
        )

    def forward(self, cls):
        cls = self.norm(cls + self.mlp(self.mlp_norm(cls)))
        return self.classifier(self.drop(self.head(cls))).flatten()


def read_base(name, work):
    manifest = json.loads(
        (experiment_dir(name) / "sources" / f"{name}.json").read_text()
    )
    local = work / name / "base"
    if not local.is_dir():
        local = Path(
            snapshot_download(
                manifest["model"],
                revision=manifest["revision"],
                allow_patterns=list(manifest["files"]),
            )
        )
    for file, digest in manifest["files"].items():
        with (local / file).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Incorrect pinned {name} file: {file}")
    return manifest, local


def load_network(name, local, device):
    kwargs = {"reference_compile": False} if name == "ru-modern" else {}
    network, loading = AutoModelForSequenceClassification.from_pretrained(
        local,
        local_files_only=True,
        trust_remote_code=False,
        weights_only=True,
        use_safetensors=(name != "mmarco6"),
        attn_implementation="sdpa",
        output_loading_info=True,
        **kwargs,
    )
    # Older XLM-R releases stored a deterministic position-id buffer.
    extras = set(loading["unexpected_keys"]) - {"roberta.embeddings.position_ids"}
    if extras or any(
        loading.get(k)
        for k in ("missing_keys", "mismatched_keys", "error_msgs", "conversion_errors")
    ):
        raise ValueError(f"Incomplete pretrained model: {loading}")
    if name == "gte-base":
        tail = GteTail(network)
        boundary = network.gte.layers[-1].mlp
    elif name == "ru-modern":
        if network.config.classifier_pooling != "cls":
            raise ValueError("This split requires CLS pooling")
        tail = ModernTail(network)
        boundary = network.model.layers[-1].mlp_norm
    else:
        tail = Tail(network)
        boundary = network.roberta.encoder.layer[-1].intermediate
    head = copy.deepcopy(tail).to(device=device, dtype=torch.float32)
    network.eval().to(device)
    if device != "cpu":
        network.half()
    else:
        network.float()
    return network, head, tail, boundary


def backbone(network, ids, device):
    tokens = torch.as_tensor(ids, device=device, dtype=torch.long)
    return network(
        input_ids=tokens, attention_mask=tokens.ne(network.config.pad_token_id)
    ).logits.flatten()


@torch.inference_mode()
def frozen_cls(network, tail, boundary, ids, directory, device, batch_size):
    captured = []

    def capture(_, args):
        if args[0].ndim == 3:
            captured.append(args[0][:, 0])

    hook = boundary.register_forward_pre_hook(capture)
    parts = []
    try:
        for start in range(0, len(ids), SHARD):
            chunk = ids[start : start + SHARD]
            path = directory / f"cls-{start:07d}.npy"
            if not path.exists():
                block = []
                for lo in range(0, len(chunk), batch_size):
                    logits = backbone(
                        network, chunk[lo : lo + batch_size].copy(), device
                    )
                    cls = captured.pop()
                    if lo == 0:
                        torch.testing.assert_close(
                            tail(cls), logits, rtol=0.01, atol=0.035
                        )
                    block.append(cls.half().cpu().numpy())
                matrix = np.concatenate(block)
                if not np.isfinite(matrix).all():
                    raise ValueError("Nonfinite frozen activations")
                atomic_npy(path, matrix)
            matrix = np.load(path)
            if (
                matrix.shape != (len(chunk), network.config.hidden_size)
                or not np.isfinite(matrix).all()
            ):
                raise ValueError(f"Invalid cached shard {path}")
            parts.append(matrix)
    finally:
        hook.remove()
    return np.concatenate(parts)


class AtDecisionLayer(Exception):
    """Eager inference can return after final attention and evaluate the fitted CLS tail."""


@torch.inference_mode()
def benchmark(network, boundary, head, ids, vectors, qids, validation, device):
    sampled = np.random.default_rng(SEED).choice(sorted(validation), 48, replace=False)
    by_query = {qids[g[0]]: g for g in groups(qids)}
    sample = [by_query[q] for q in sampled]

    def finish(_, args):
        raise AtDecisionLayer(args[0][:, 0])

    def score(batch):
        try:
            backbone(network, batch, device)
        except AtDecisionLayer as result:
            return head(result.args[0].half().float()).cpu().numpy()
        raise RuntimeError("Missing classifier boundary")

    def reference(rows):
        return (
            head(torch.from_numpy(vectors[rows]).to(device, dtype=torch.float32))
            .cpu()
            .numpy()
        )

    head.eval()
    handle = boundary.register_forward_pre_hook(finish)
    try:
        stats = timed(sample, lambda rows: ids[rows], score, reference, 3)
    finally:
        handle.remove()
    return dict(
        **stats,
        device=device,
        queries=48,
        pairs=sum(map(len, sample)),
        repeats=3,
        query_ids=sampled.tolist(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument(
        "--model", choices=["mmarco6", "ru-modern", *BASE_MODELS], required=True
    )
    parser.add_argument(
        "--mode",
        choices=["train", "replay", "benchmark", "submit", "fit-full", "submit-full"],
        required=True,
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--epochs", type=int, help="Validation training epochs (train mode only)"
    )
    parser.add_argument(
        "--selection-report",
        type=Path,
        help="Split metrics.json for fit-full (default: output model directory, then published report)",
    )
    parser.add_argument("--work", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    if args.epochs is not None and (args.mode != "train" or args.epochs < 1):
        parser.error("--epochs requires train mode and a positive integer")
    if args.selection_report is not None and args.mode != "fit-full":
        parser.error("--selection-report is only used with fit-full")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    name = args.model
    experiment = experiment_dir(name)
    args.output = args.output or experiment / "results"
    args.work = args.work or PROJECT.parent / "data" / experiment.name
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    if args.device == "mps":
        torch.mps.manual_seed(SEED)
    source, local = read_base(name, args.work)
    queries, all_pairs, objects, qids, y = baseline.load(args.data)
    corpus = baseline.fingerprint(args.data, baseline.ENCODER)
    order = baseline.pair_order_key(all_pairs)
    submit = args.mode in ("submit", "submit-full")
    full_fit = args.mode in ("fit-full", "submit-full")
    pairs = all_pairs[len(y) :] if submit else all_pairs[: len(y)]
    training, validation = split_ids(qids)
    fit = np.isin(qids, list(training))
    valid = ~fit
    identity = dict(
        model=source["model"],
        revision=source["revision"],
        corpus=corpus,
        pair_order=order,
        train_query_sha256=digest_ids(training),
        validation_query_sha256=digest_ids(validation),
        schema=CACHE_SCHEMA,
    )
    incumbent = json.loads(
        (PROJECT / "neural/model/independent-80-20/minilm.json").read_text()
    )
    for k in ("corpus", "pair_order", "train_query_sha256", "validation_query_sha256"):
        if incumbent[k] != identity[k]:
            raise ValueError(f"Inputs differ from MiniLM-L12: {k}")
    runtime = runtime_info(args.device, args.batch_size)
    stamp = hashlib.sha256(
        json.dumps(dict(**identity, runtime=runtime), sort_keys=True).encode()
    ).hexdigest()
    directory = args.work / name / stamp
    if submit:
        directory = directory / "competition-test"
    directory.mkdir(parents=True, exist_ok=True)
    ids_path = directory / "tokens.npy"
    if not ids_path.exists():
        tokenizer_class = (
            AutoTokenizer if name == "gte-base" else PreTrainedTokenizerFast
        )
        tokenizer = tokenizer_class.from_pretrained(local, local_files_only=True)
        encode_inputs(
            args.data, pairs, queries, str(local), ids_path, tokenizer=tokenizer
        )
    ids = np.load(ids_path, mmap_mode="r")
    if ids.shape != (len(pairs), MAX_LENGTH):
        raise ValueError("Invalid cached tokens")
    network, head, tail, boundary = load_network(name, local, args.device)
    vectors = frozen_cls(
        network, tail, boundary, ids, directory, args.device, args.batch_size
    )
    output = args.output / name
    if full_fit:
        output = output / "full-fit"
    output.mkdir(parents=True, exist_ok=True)
    if args.mode == "fit-full":
        selection_path = args.selection_report
        if selection_path is None:
            selection_path = args.output / name / "metrics.json"
            if not selection_path.is_file():
                selection_path = experiment / "results" / name / "metrics.json"
        source_bytes = selection_path.read_bytes()
        selection = json.loads(source_bytes)
        if any(selection[k] != v for k, v in identity.items()):
            raise ValueError("Epoch-selection run belongs to different data/model")
        epochs = selection["best_epoch"]
        if (
            epochs < 1
            or epochs
            != max(selection["epochs"], key=lambda e: e["validation"])["epoch"]
        ):
            raise ValueError("Invalid selected epoch")
    if full_fit:
        # The frozen feature cache is shared, but fit metadata describes the actual training set.
        identity = dict(
            model=source["model"],
            revision=source["revision"],
            corpus=corpus,
            pair_order=order,
            schema=CACHE_SCHEMA,
            fit_scope="all-labelled",
            train_query_sha256=digest_ids(training | validation),
        )
    report_file = output / "metrics.json"
    if args.mode == "fit-full":
        history = list(
            fit_epochs(
                vectors, head, qids, y, args.device, np.ones(len(y), dtype=bool), epochs
            )
        )
        if not all(np.isfinite(e["loss"]) for e in history):
            raise ValueError("Nonfinite full-fit training loss")
        weights = {k: v.detach().cpu() for k, v in head.state_dict().items()}
        digest = save_weights(
            output, ".safetensors", lambda path: save_file(weights, path)
        )
        baseline.write_json(
            report_file,
            dict(
                **identity,
                runtime=runtime,
                seed=SEED,
                weights_sha256=digest,
                total_parameters=sum(p.numel() for p in network.parameters()),
                trainable_parameters=sum(p.numel() for p in head.parameters()),
                fixed_epochs=epochs,
                epoch_selection_report_sha256=hashlib.sha256(source_bytes).hexdigest(),
                train_queries=len(training | validation),
                train_pairs=len(y),
                epochs=history,
            ),
        )
        return
    if args.mode == "train":
        zero, history, weights = train(
            vectors,
            head,
            qids,
            y,
            args.device,
            partitions=(fit, valid),
            epochs=args.epochs or EPOCHS,
        )
        digest = save_weights(
            output, ".safetensors", lambda path: save_file(weights, path)
        )
        report = dict(
            **identity,
            runtime=runtime,
            total_parameters=sum(p.numel() for p in network.parameters()),
            trainable_parameters=sum(p.numel() for p in head.parameters()),
            epochs=history,
            best_epoch=max(history, key=lambda e: e["validation"])["epoch"],
            weights_sha256=digest,
            zero_shot_ndcg10=zero,
            queries=dict(train=len(training), validation=len(validation)),
            pairs=dict(train=int(fit.sum()), validation=int(valid.sum())),
        )
    else:
        report = json.loads(report_file.read_text())
        if any(report[k] != v for k, v in identity.items()):
            raise ValueError("Saved fit belongs to different data/model")
        head.load_state_dict(
            load_file(checked_weight(output, report["weights_sha256"], ".safetensors"))
        )
    if submit:
        pred = scores(head, vectors, np.arange(len(objects)), args.device)
        digest = write_csv(output / "submission.csv", objects, pred)
        baseline.write_json(
            output / "submission.json",
            dict(
                model=source["model"],
                revision=source["revision"],
                weights_sha256=report["weights_sha256"],
                sha256=digest,
                objects=len(objects),
                queries=len({q for q, _ in pairs}),
            ),
        )
        return
    if args.mode == "benchmark":
        timing = benchmark(
            network, boundary, head, ids, vectors, qids, validation, args.device
        )
        baseline.write_json(
            output / "benchmark.json",
            dict(
                **timing,
                runtime=runtime,
                weights_sha256=report["weights_sha256"],
                model=report["model"],
                revision=report["revision"],
                cpu_threads=torch.get_num_threads(),
            ),
        )
        return
    rows = np.flatnonzero(valid)
    pred = scores(head, vectors, rows, args.device)
    measured = measures(qids[valid], y[valid], [pairs[i][1] for i in rows], pred)
    checksum = hashlib.sha256(pred.astype("<f4").tobytes()).hexdigest()
    if args.mode == "train":
        if abs(measured["ndcg10"] - max(e["validation"] for e in history)) > 1e-8:
            raise ValueError("Wrong validation checkpoint")
        report.update(validation=measured, validation_scores_sha256=checksum)
        baseline.write_json(report_file, report)
    elif report["runtime"] == runtime and (
        report["validation"] != measured
        or report["validation_scores_sha256"] != checksum
    ):
        raise ValueError("Replay validation scores differ")
    print(name, args.mode, measured, flush=True)


if __name__ == "__main__":
    main()
