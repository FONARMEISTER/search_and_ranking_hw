"""Shared query split and content-addressed checkpoint helpers for the 80/20 comparison."""

import hashlib
import math
import os
import tempfile
from pathlib import Path

import numpy as np

SEED = 2026


def split_ids(ids):
    unique = np.unique(ids)
    shuffled = np.random.default_rng(SEED).permutation(unique)
    boundary = math.ceil(len(unique) / 5)
    validation = set(shuffled[:boundary])
    training = set(shuffled[boundary:])
    return training, validation


def digest_ids(ids):
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()


def save_weights(directory, suffix, save):
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as f:
        path = Path(f.name)
    try:
        save(str(path))
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        os.replace(path, directory / (digest + suffix))
        return digest
    finally:
        path.unlink(missing_ok=True)


def checked_weight(directory, digest, suffix):
    path = directory / (digest + suffix)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Checkpoint mismatch: {path}")
    return str(path)
