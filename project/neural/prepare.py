"""Build ordered cross-encoder inputs and reusable frozen activations."""

import hashlib
import os
import re
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baseline import solution as baseline
from features import ENCODER, candidate_docs

MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
REV = "1427fd652930e4ba29e8149678df786c240d8825"
OFFICIAL_FILES = {
    "model.safetensors": "5daeca2481a76b5976a2bdc32f0a78532b6716da4f8cd3ff59460ef8d2f359b4",
    "config.json": "cc2cfe51aa3fd759d21d21acf5dfd6994aa67a3c9210636d22e143699d336c77",
    "tokenizer.json": "62c24cdc13d4c9952d63718d6c9fa4c287974249e16b7ade6d5a85e7bbb75626",
    "tokenizer_config.json": "e7fbfbfa6347b4e414c1cee50d142e2c2f9a895dad68b068ae83a8b564c3837e",
    "special_tokens_map.json": "378eb3bf733eb16e65792d7e3fda5b8a4631387ca04d2015199c4d4f22ae554d",
    "sentencepiece.bpe.model": "cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865",
}
CACHE_SCHEMA = "mmarco-passage-prefix4-window48-stride24-96tok-post-attention-cls-v1"
MAX_LENGTH = 96
SHARD = 8192
WORD = re.compile(r"\w+", re.UNICODE)


def model_args(source):
    return {"revision": REV} if source == MODEL else {}


def passage(query_terms, body):
    words = WORD.findall(body)
    tokens = [w.lower().replace("ё", "е")[:4] for w in words]
    best = (-1, -1)
    start = 0
    for i in range(0, len(tokens), 24):
        matches = [t for t in tokens[i : i + 48] if t in query_terms]
        score = (len(set(matches)), len(matches))
        if score > best:
            best, start = score, i
    return " ".join(words[start : start + 48])


class Tail(nn.Module):
    """The pretrained final position-wise FFN and original ranking head."""

    def __init__(self, full):
        super().__init__()
        layer = full.roberta.encoder.layer[-1]
        self.intermediate = layer.intermediate
        self.output = layer.output
        self.classifier = full.classifier

    def forward(self, cls):
        cls = self.output(self.intermediate(cls), cls)
        return self.classifier(cls.unsqueeze(1)).flatten()


def atomic_npy(path, array):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        np.save(f, array, allow_pickle=False)
    os.replace(f.name, path)


def encode_inputs(data, pairs, queries, source, path, *, type_path=None, tokenizer=None):
    tok = tokenizer if tokenizer is not None else AutoTokenizer.from_pretrained(source, **model_args(source))
    by_doc = defaultdict(list)
    for i, (q, d) in enumerate(pairs):
        by_doc[d].append((i, q))
    terms = {
        q: {w[:4] for w in WORD.findall(t.lower().replace("ё", "е")) if len(w) > 1}
        for q, t in queries.items()
    }
    texts = {q: " ".join(t.split()[:20])[:180] for q, t in queries.items()}
    ids = np.full((len(pairs), MAX_LENGTH), tok.pad_token_id, dtype=np.int32)
    segments = np.zeros_like(ids, dtype=np.uint8) if type_path is not None else None
    rows, qs, ds = [], [], []

    def flush():
        encoded = tok(
            qs,
            ds,
            padding="max_length",
            truncation="longest_first",
            max_length=MAX_LENGTH,
            return_attention_mask=False,
            return_token_type_ids=segments is not None,
        )
        ids[rows] = encoded["input_ids"]
        if segments is not None:
            segments[rows] = encoded["token_type_ids"]
        rows.clear()
        qs.clear()
        ds.clear()

    for doc, _, title, body in candidate_docs(data / "vkmarco-docs.tsv", by_doc):
        for i, q in by_doc.pop(doc):
            rows.append(i)
            qs.append(texts[q])
            ds.append(" ".join(title.split()[:18]) + " — " + passage(terms[q], body))
        if len(rows) >= 512:
            flush()
    if rows:
        flush()
    if by_doc:
        raise ValueError(f"{len(by_doc)} candidate documents missing")
    if segments is not None:
        atomic_npy(type_path, segments)
    atomic_npy(path, ids)


def prepare(data, cache, source, device, batch_size):
    queries, pairs, objects, qids, y = baseline.load(data)
    corpus_key = baseline.fingerprint(data, ENCODER)
    order_key = baseline.pair_order_key(pairs)
    digest = hashlib.sha256((corpus_key + order_key + REV + CACHE_SCHEMA).encode())
    if source != MODEL:
        for name, expected in OFFICIAL_FILES.items():
            with (Path(source) / name).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError(f"{name} differs from pinned Hugging Face revision")
    digest.update(device.encode())
    cache = cache / digest.hexdigest()
    cache.mkdir(parents=True, exist_ok=True)
    inputs = cache / "tokens.npy"
    if not inputs.exists():
        print("Selecting passages and tokenizing all candidate pairs", flush=True)
        encode_inputs(data, pairs, queries, source, inputs)
    ids = np.load(inputs, mmap_mode="r")
    vectors = []
    dev = torch.device(device)
    n = len(pairs)
    shards = [cache / f"cls-{s:07d}.npy" for s in range(0, n, SHARD)]
    if not all(p.is_file() for p in shards):
        full = (
            AutoModelForSequenceClassification.from_pretrained(source, **model_args(source))
            .eval()
            .to(dev)
        )
        tail = Tail(full)
        if device in ("mps", "cuda"):
            full.half()
        last = full.roberta.encoder.layer[-1]
        captured = []

        def capture(_, args):
            if args[0].ndim == 3:
                captured.append(args[0][:, 0, :].detach())

        hook = last.intermediate.register_forward_pre_hook(capture)
        start = perf_counter()
        with torch.inference_mode():
            for s, path in zip(range(0, n, SHARD), shards):
                if path.exists():
                    continue
                out = []
                for lo in range(s, min(s + SHARD, n), batch_size):
                    batch = (
                        torch.from_numpy(np.array(ids[lo : min(lo + batch_size, s + SHARD, n)]))
                        .long()
                        .to(dev)
                    )
                    logits = full(input_ids=batch, attention_mask=batch.ne(1)).logits.flatten()
                    cls = captured.pop(0)
                    if lo == s:
                        # The hook captures sequence tensors only, not the 2-D tail input.
                        check = tail(cls)
                        captured.clear()
                        if not torch.allclose(logits, check, rtol=0.008, atol=0.025):
                            raise ValueError("Split-model logits disagree with full cross-encoder")
                    out.append(cls.to(dtype=torch.float16, device="cpu").numpy())
                matrix = np.concatenate(out)
                if not np.isfinite(matrix).all():
                    raise ValueError("Invalid activations")
                atomic_npy(path, matrix)
                print(
                    f"Frozen encoder {min(n, s + SHARD)}/{n} pairs, {perf_counter() - start:.0f}s",
                    flush=True,
                )
        hook.remove()
    for path in shards:
        vectors.append(np.load(path, allow_pickle=False))
    X = np.concatenate(vectors)
    if X.shape != (n, 384) or not np.isfinite(X).all():
        raise ValueError("Invalid feature cache")
    # Start optimization from the published fp32 head, also on a warm cache.
    original = AutoModelForSequenceClassification.from_pretrained(source, **model_args(source))
    return X, Tail(original), objects, qids, y, order_key, corpus_key
