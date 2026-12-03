"""Reproduce the held-out query example, length breakdown and uncertainty plot."""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from features import ENCODER, candidate_docs, hw2
from baseline.solution import VARIANTS, fingerprint, fit, load, pair_order_key, per_query, split_queries, write_json

EXAMPLE = "25860"  # A held-out recipe query containing a spelling variation.


def plot(metrics, path):
    keys = ["lexical", "passage", "hybrid"]
    names = ["CatBoost по текстовым признакам", "CatBoost с окнами текста", "CatBoost с окнами и RuBERT"]
    fig, ax = plt.subplots(figsize=(8.8, 3.2), layout="constrained")
    ax.axvline(0, color="#6a7f8e", linewidth=1)
    for i, key in enumerate(keys):
        result = metrics["holdout"][key]
        lo, hi = result["ci95"]
        color = "#007c79" if key == metrics["selected"] else "#355a79"
        ax.plot([lo, hi], [i, i], color=color, lw=2.7, solid_capstyle="round")
        ax.plot(result["delta"], i, "o", color=color, markersize=8)
    ax.set_yticks(range(3), names)
    ax.set_ylim(2.6, -.6)
    ax.set_xlabel("Разница nDCG@10 относительно BM25F")
    ax.set_title("Прирост на контрольных запросах и парный 95%-й интервал", loc="left")
    ax.grid(axis="x", alpha=.13)
    for spine in ("top", "left", "right"):
        ax.spines[spine].set_visible(False)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--run", type=Path, default=Path("model"))
    parser.add_argument("--figure", type=Path, default=Path("figures/ablation.png"))
    parser.add_argument("--encoder", default=ENCODER)
    args = parser.parse_args()
    m = json.loads((args.run / "metrics.json").read_text())
    key = fingerprint(args.data, args.encoder)
    if key != m["fingerprint"]:
        raise ValueError("Metrics and dataset do not match")
    queries, pairs, _, qids, y = load(args.data)
    row_key = pair_order_key(pairs)
    info = json.loads((args.run / "model.json").read_text())
    if m.get("checkpoint") != info or info["pair_order"] != row_key:
        raise ValueError("Metrics, checkpoint and candidate order must come from the same run")
    with np.load(args.cache_dir / f"{key}-{row_key}.npz", allow_pickle=False) as cache:
        X = cache["X"][:len(y)]
    train, _, held = split_queries(qids)
    base = X[held, info["bm_column"]]
    variant = m["selected"]
    if variant == "bm25f":
        predicted = base
    else:
        width = VARIANTS[variant]
        model = fit(X[train], y[train], qids[train], width, m["threads"])
        predicted = model.predict(X[held, :width], thread_count=m["threads"])
    ids, grades = qids[held], y[held]
    a, b = [per_query(grades, scores, ids) for scores in (base, predicted)]
    for scores, name in [(a, "bm25f"), (b, variant)]:
        if not np.isclose(scores.mean(), m["holdout"][name]["ndcg"], rtol=0, atol=1e-10):
            raise ValueError("Holdout replication does not match the saved experiment")
    distinct = ids[np.r_[True, ids[1:] != ids[:-1]]]
    lengths = np.array([len(hw2.tokenize(queries[q])) for q in distinct])
    groups = {}
    for group, mask in [("1–2", lengths <= 2), ("3–5", (lengths >= 3) & (lengths <= 5)),
                        ("6+", lengths >= 6)]:
        if mask.any():
            groups[group] = dict(queries=int(mask.sum()), bm25f=float(a[mask].mean()),
                                 selected=float(b[mask].mean()), delta=float((b[mask]-a[mask]).mean()))
    analysis = {"variant": variant, "query_length": groups}
    if EXAMPLE in distinct:
        take = ids == EXAMPLE
        docs = [pairs[i][1] for i in np.flatnonzero(qids == EXAMPLE)]
        titles = {d: t for d, _, t, _ in candidate_docs(args.data / "vkmarco-docs.tsv", set(docs))}
        sample = {"query_id": EXAMPLE, "text": queries[EXAMPLE], "candidates": len(docs)}
        for name, scores in [("bm25f", base[take]), ("selected", predicted[take])]:
            top = int(np.argmax(scores))
            sample[name] = {"doc": docs[top], "title": titles[docs[top]], "grade": int(grades[take][top]),
                            "ndcg": hw2.ndcg(grades[take], scores, gain="exponential")}
        analysis["example"] = sample
    write_json(args.run / "analysis.json", analysis)
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    plot(m, args.figure)


if __name__ == "__main__":
    main()
