#!/usr/bin/env python3
"""Train or replay a VK MARCO reranker and write ObjectId,Score."""
import argparse
import csv
import hashlib
import json
import os
import resource
import sys
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
from catboost import CatBoostRanker, Pool

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import features
from experiment import checked_weight, digest_ids, split_ids
from features import BASE, BM_PARAMS, ENCODER, NAMES, PASSAGE, REVISION, extract, hw2, hw2_path

SEED = 2026
VARIANTS = {"lexical": len(BASE), "passage": len(BASE + PASSAGE), "hybrid": len(NAMES)}
FILES = ("vkmarco-doctrain-queries.tsv", "vkmarco-doceval-queries.tsv",
         "vkmarco-doctrain-qrels.tsv", "objects.csv", "vkmarco-docs.tsv")


def load(data):
    train, test = (hw2.read_queries(data / f) for f in FILES[:2])
    labels = hw2.read_qrels(data / FILES[2])
    objects = hw2.read_objects(data / FILES[3])
    if set(train) & set(test) or labels.keys() - train.keys():
        raise ValueError("Overlapping train/test IDs or missing training query")
    if not objects or any(q not in test for _, q, _ in objects):
        raise ValueError("Empty objects or unknown test query")
    pairs = [(q, d) for q in sorted(labels) for d in sorted(labels[q])]
    y = np.array([labels[q][d] for q, d in pairs], dtype=int)
    qids = np.array([q for q, _ in pairs])
    pairs += [(q, d) for _, q, d in objects]
    queries = train | test
    sample = data / "sample_submission.csv"
    if sample.exists():
        with sample.open(encoding="utf-8-sig", newline="") as f:
            sr = list(csv.DictReader(f))
        if len(sr) != len(objects) or {r["ObjectId"] for r in sr} != {o[0] for o in objects}:
            raise ValueError("Sample ObjectIds disagree with objects.csv")
    return queries, pairs, objects, qids, y


def fingerprint(data, encoder):
    h = hashlib.sha256()
    for path in [*(data / f for f in FILES), Path(features.__file__), hw2_path]:
        with path.open("rb") as f:
            h.update(hashlib.file_digest(f, "sha256").digest())
    h.update(REVISION.encode())
    if encoder != ENCODER:
        for name in ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
                     "special_tokens_map.json", "vocab.txt"):
            with (Path(encoder) / name).open("rb") as f:
                h.update(hashlib.file_digest(f, "sha256").digest())
    return h.hexdigest()


def pair_order_key(pairs):
    digest = hashlib.sha256()
    for qid, doc in pairs:
        digest.update((qid + "\t" + doc + "\n").encode())
    return digest.hexdigest()


def write_json(path, value):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
        json.dump(value, tmp, indent=2, ensure_ascii=False)
        tmp.write("\n")
    os.replace(tmp.name, path)


def publish_weights(directory, temporary_path):
    with temporary_path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    filename = f"ranker-{digest}.cbm"
    os.replace(temporary_path, directory / filename)
    return digest


def read_weights(directory, info):
    if info["variant"] == "bm25f":
        return None
    expected = info["weight_sha256"]
    path = directory / f"ranker-{expected}.cbm"
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError("Checkpoint checksum does not match model.json")
    return CatBoostRanker().load_model(path)


def split_queries(ids):
    unique = sorted(set(ids), key=lambda q: (hashlib.sha256(f"{SEED}/{q}".encode()).digest(), q))
    if len(unique) < 10:
        raise ValueError("Need at least ten labelled queries for the three-way split")
    n = max(1, round(0.15 * len(unique)))
    return [np.isin(ids, group) for group in (unique[2*n:], unique[n:2*n], unique[:n])]


def per_query(y, scores, groups):
    cuts = np.r_[0, np.flatnonzero(groups[:-1] != groups[1:]) + 1, len(groups)]
    return np.array([hw2.ndcg(y[a:b], scores[a:b], gain="exponential")
                     for a, b in zip(cuts[:-1], cuts[1:])])


def fit(X, y, groups, width, threads):
    pool = Pool(X[:, :width], y, group_id=groups.tolist(), feature_names=NAMES[:width],
                thread_count=threads)
    model = CatBoostRanker(iterations=350, depth=6, learning_rate=.055,
                           loss_function="YetiRank", random_seed=SEED, thread_count=threads,
                           allow_writing_files=False, verbose=False)
    return model.fit(pool)


def experiment(X, y, groups, threads, report):
    train, tune, hold = split_queries(groups)
    def outcomes(mask, scores):
        return per_query(y[mask], scores, groups[mask])
    tune_bm = [outcomes(tune, X[tune, j]).mean() for j in range(len(BM_PARAMS))]
    bm = int(np.argmax(tune_bm))
    tuning = {"bm25f": float(tune_bm[bm])}
    held = {"bm25f": outcomes(hold, X[hold, bm])}
    for variant, width in VARIANTS.items():
        ranker = fit(X[train], y[train], groups[train], width, threads)
        tuning[variant] = float(outcomes(tune, ranker.predict(X[tune, :width], thread_count=threads)).mean())
        held[variant] = outcomes(hold, ranker.predict(X[hold, :width], thread_count=threads))
    selected = max(tuning, key=tuning.get)
    paired = {}
    rng = np.random.default_rng(SEED)
    sample = rng.integers(len(held["bm25f"]), size=(3000, len(held["bm25f"])))
    for name, scores in held.items():
        delta = scores - held["bm25f"]
        paired[name] = {"ndcg": float(scores.mean()), "delta": float(delta.mean()),
                        "ci95": np.quantile(delta[sample].mean(axis=1), [.025, .975]).tolist(),
                        "wins_ties_losses": [int((delta > 1e-12).sum()),
                                             int((abs(delta) <= 1e-12).sum()),
                                             int((delta < -1e-12).sum())]}
    report.update(selected=selected, tune=tuning, holdout=paired,
                  bm25f_params=dict(zip(("k1", "title_weight"), BM_PARAMS[bm])),
                  split_queries=[len(set(groups[m])) for m in (train, tune, hold)],
                  split_pairs=[int(m.sum()) for m in (train, tune, hold)])
    model = None if selected == "bm25f" else fit(X, y, groups, VARIANTS[selected], threads)
    return selected, bm, model


def feature_matrix(cached, expected_rows, build):
    """Read or atomically publish the same feature cache for either ranker."""
    hit = cached is not None and cached.is_file()
    if hit:
        with np.load(cached, allow_pickle=False) as stored:
            X, n = stored["X"], int(stored["documents"])
    else:
        print(f"Extracting {expected_rows:,} pairs", flush=True)
        X, n = build()
    if X.shape != (expected_rows, len(NAMES)) or not np.isfinite(X).all():
        raise ValueError("Invalid feature matrix")
    if cached is not None and not hit:
        cached.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=cached.parent, delete=False) as tmp:
            temporary_path = Path(tmp.name)
        try:
            with temporary_path.open("wb") as stream:
                np.savez(stream, X=X, documents=n)
            os.replace(temporary_path, cached)
        finally:
            temporary_path.unlink(missing_ok=True)
    return X, n, hit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--submission_file", type=Path, default=Path("submission.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("run"))
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--model-dir", type=Path, help="Replay a trained model on the identical dataset")
    parser.add_argument("--encoder", default=ENCODER)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--legacy-experiment", action="store_true", help="Reproduce the archived ablations and all-label refit")
    args = parser.parse_args()
    start = perf_counter()
    queries, pairs, objects, qids, y = load(args.data)
    key = fingerprint(args.data, args.encoder)
    row_key = pair_order_key(pairs)
    cached = args.cache_dir / f"{key}-{row_key}.npz" if args.cache_dir else None
    X, n, cache_hit = feature_matrix(
        cached, len(pairs), lambda: extract(args.data, queries, pairs, args.encoder, args.threads)
    )
    if args.model_dir:
        joint_manifest = args.model_dir / "catboost.json"
        if not joint_manifest.exists():
            joint_manifest = args.model_dir / "first_stage.json"
        if joint_manifest.exists():
            info = json.loads(joint_manifest.read_text())
            fit_ids, valid_ids = split_ids(qids)
            expected = dict(corpus=key, pair_order=row_key, train_query_sha256=digest_ids(fit_ids),
                            validation_query_sha256=digest_ids(valid_ids))
            if any(info[k] != value for k, value in expected.items()):
                raise ValueError("CatBoost checkpoint does not match these queries or competition files")
            selected, bm = "hybrid", 0
            digest = info.get("weights_sha256") or info["catboost_sha256"]
            model = CatBoostRanker().load_model(checked_weight(args.model_dir, digest, ".cbm"))
        else:
            info = json.loads((args.model_dir / "model.json").read_text())
            if info["fingerprint"] != key or info["pair_order"] != row_key:
                raise ValueError("Data, encoder or feature implementation differs from training")
            selected, bm = info["variant"], info["bm_column"]
            model = read_weights(args.model_dir, info)
    else:
        report = {"fingerprint": key, "documents": n, "labelled_pairs": len(y),
                  "test_pairs": len(objects), "test_queries": len({q for _, q, _ in objects}),
                  "feature_seconds": round(perf_counter()-start, 2), "threads": args.threads,
                  "encoder_revision": REVISION, "seed": SEED, "cache_hit": cache_hit}
        print("Fitting and evaluating rankers", flush=True)
        if args.legacy_experiment:
            selected, bm, model = experiment(X[:len(y)], y, qids, args.threads, report)
        else:
            fit_ids, valid_ids = split_ids(qids)
            fit_mask = np.isin(qids, list(fit_ids))
            selected, bm = "hybrid", 0
            model = fit(X[:len(y)][fit_mask],y[fit_mask],qids[fit_mask],len(NAMES),args.threads)
            pred = model.predict(X[:len(y)][~fit_mask], thread_count=args.threads)
            report.update(train_queries=len(fit_ids), validation_queries=len(valid_ids),
                          validation_ndcg10=float(per_query(y[~fit_mask],pred,qids[~fit_mask]).mean()))
        args.output_dir.mkdir(parents=True, exist_ok=True)
        info = {"variant": selected, "bm_column": bm, "fingerprint": key, "pair_order": row_key}
        if model is not None:
            with tempfile.NamedTemporaryFile(dir=args.output_dir, suffix=".cbm", delete=False) as tmp:
                temporary_path = Path(tmp.name)
            model.save_model(temporary_path)
            info["weight_sha256"] = publish_weights(args.output_dir, temporary_path)
    scores = (X[len(y):, bm] if model is None else
              model.predict(X[len(y):, :VARIANTS[selected]], thread_count=args.threads))
    if len(scores) != len(objects) or not np.isfinite(scores).all():
        raise ValueError("Invalid submission scores")
    args.submission_file.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", delete=False,
                                     dir=args.submission_file.parent) as tmp:
        writer = csv.writer(tmp)
        writer.writerow(["ObjectId", "Score"])
        writer.writerows((row[0], format(score, ".12g")) for row, score in zip(objects, scores))
    os.replace(tmp.name, args.submission_file)
    if not args.model_dir:
        report["elapsed_seconds"] = round(perf_counter() - start, 2)
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        report["peak_rss_mib"] = round(rss / (1024**2 if sys.platform == "darwin" else 1024), 1)
        report["checkpoint"] = info
        write_json(args.output_dir / "metrics.json", report)
        write_json(args.output_dir / "model.json", info)
    print(f"{selected}: wrote {len(scores):,} scores to {args.submission_file}", flush=True)


if __name__ == "__main__":
    main()
