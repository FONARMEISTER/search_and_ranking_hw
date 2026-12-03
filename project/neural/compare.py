"""Measure the contribution of fine-tuning itself on the fixed control queries."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neural.solution import scores
from prepare import MODEL, REV, CACHE_SCHEMA, baseline, prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--source", default=MODEL)
    parser.add_argument("--device", default="cpu", choices=["mps", "cuda", "cpu"])
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    X, head, _, ids, y, key, corpus = prepare(args.data, args.cache, args.source, args.device, 128)
    manifest = json.loads((args.run / "metrics.json").read_text())
    if (key, corpus, REV, CACHE_SCHEMA) != (
        manifest["rows"],
        manifest["corpus"],
        manifest["revision"],
        manifest["feature_schema"],
    ):
        raise ValueError("Checkpoint and feature contract do not match")
    _, _, held = baseline.split_queries(ids)
    rows = np.flatnonzero(held)
    head.to(args.device)

    def evaluate():
        return baseline.per_query(y[held], scores(head, X, rows, args.device), ids[held])

    original = evaluate()
    key = manifest["checkpoint_sha256"]
    path = args.run / (key + ".safetensors")
    if hashlib.sha256(path.read_bytes()).hexdigest() != key:
        raise ValueError("Checkpoint checksum mismatch")
    head.load_state_dict(load_file(str(path)))
    tuned = evaluate()
    if not np.isclose(tuned.mean(), manifest["holdout"]["neural"], atol=1e-6, rtol=0):
        raise ValueError("The selected neural model does not reproduce the control score")
    delta = tuned - original
    rng = np.random.default_rng(2026)
    boots = delta[rng.integers(len(delta), size=(3000, len(delta)))].mean(axis=1)
    baseline.write_json(
        args.run / "tuning_effect.json",
        dict(
            checkpoint_sha256=key,
            queries=len(delta),
            pretrained=float(original.mean()),
            tuned=float(tuned.mean()),
            delta=float(delta.mean()),
            ci95=np.quantile(boots, [0.025, 0.975]).tolist(),
            wins=int((delta > 1e-12).sum()),
            ties=int((abs(delta) <= 1e-12).sum()),
            losses=int((delta < -1e-12).sum()),
        ),
    )


if __name__ == "__main__":
    main()
