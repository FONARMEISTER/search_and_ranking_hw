"""Streaming feature extraction for the VK MARCO candidate lists."""
import importlib.util
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import unquote, urlsplit

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

# Reuse the course implementation of Russian tokenization, data I/O and nDCG.
hw2_path = Path(__file__).resolve().parents[1] / "homeworks/hw2-text-ranking/solution.py"
spec = importlib.util.spec_from_file_location("course_hw2", hw2_path)
hw2 = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = hw2
spec.loader.exec_module(hw2)

ENCODER = "cointegrated/rubert-tiny2"
REVISION = "e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae"
BM_PARAMS = [(k, w) for k in (0.8, 2.0) for w in (2, 8)]
BASE = [f"bm25f_k{k}_w{w}" for k, w in BM_PARAMS] + [
    "title_coverage", "body_coverage", "url_coverage", "title_exact", "title_bigrams",
    "body_bigrams", "title_tf", "body_tf", "query_length", "title_length",
    "body_length", "url_depth", "url_length", "is_homepage", "first_hit",
]
PASSAGE = ["best_coverage", "best_density", "early_coverage"]
NEURAL = ["title_cosine"]
NAMES = BASE + PASSAGE + NEURAL


def candidate_docs(path, docs):
    """Skip unneeded web pages before decoding their long bodies."""
    with path.open("rb") as source:
        for line in source:
            ident, sep, rest = line.partition(b"\t")
            doc = ident.decode("utf-8-sig")
            if doc in docs:
                fields = rest.rstrip(b"\r\n").split(b"\t", 2)
                if not sep or len(fields) != 3:
                    raise ValueError(f"Malformed document {doc}")
                url, title, body = (s.decode("utf-8") for s in fields)
                yield doc, url, title, body[:24000]


class TitleEncoder:
    def __init__(self, source):
        kw = {"revision": REVISION} if source == ENCODER else {}
        self.tokenizer = AutoTokenizer.from_pretrained(source, **kw)
        self.model = AutoModel.from_pretrained(source, **kw).eval()

    @torch.inference_mode()
    def encode(self, texts):
        vectors = []
        for start in range(0, len(texts), 64):
            batch = self.tokenizer(texts[start:start + 64], padding=True, truncation=True,
                                   max_length=48, return_tensors="pt")
            cls = self.model(**batch).last_hidden_state[:, 0]
            vectors.append(torch.nn.functional.normalize(cls, dim=1).numpy())
        return np.concatenate(vectors)


def bigram_fraction(query, text):
    pairs = set(zip(query, query[1:]))
    if not pairs:
        return 0.
    return len(pairs.intersection(zip(text, text[1:]))) / len(pairs)


def lexical(query, title, body, url, stats, avg):
    words = list(dict.fromkeys(query))
    weights = [stats.get(word, 0.) for word in words]
    norm = sum(weights) or 1.
    title_tf, body_tf = Counter(title), Counter(body)
    lt, lb = len(title), len(body)
    t = [title_tf[w] / (0.7 + 0.3 * lt / avg[0]) for w in words]
    b = [body_tf[w] / (0.4 + 0.6 * lb / avg[1]) for w in words]
    bm = [sum(idf * (k + 1) * (w * ft + fb) / (k + w * ft + fb)
              for ft, fb, idf in zip(t, b, weights)) for k, w in BM_PARAMS]
    def coverage(seen):
        return sum(weight for term, weight in zip(words, weights) if term in seen) / norm

    query_set = set(words)
    positions = [pos for pos, term in enumerate(body) if term in query_set]
    best, density, early = 0., 0., 0.
    # Each hit belongs to at most two overlapping windows of 64 tokens.
    windows = defaultdict(Counter)
    for pos in positions:
        for window in (pos // 32, pos // 32 - 1):
            if window >= 0:
                windows[window][body[pos]] += 1
    for window, counts in windows.items():
        cov = coverage(counts)
        best = max(best, cov)
        density = max(density, cov * math.log1p(sum(counts.values())))
        if window == 0:
            early = cov
    try:
        path = urlsplit(url).path
    except ValueError:
        path = url
    title_string = " " + " ".join(title) + " "
    phrase = bool(query) and (" " + " ".join(query) + " ") in title_string
    return bm + [coverage(title_tf), coverage(body_tf), coverage(set(hw2.tokenize(unquote(url)))),
                 phrase, bigram_fraction(query, title), bigram_fraction(query, body),
                 sum(title_tf[w] for w in words), sum(body_tf[w] for w in words),
                 len(query), lt, lb, path.count("/"), len(url), path in ("", "/"),
                 1 / (1 + positions[0]) if positions else 0., best, density, early]


def extract(data, queries, pairs, encoder_source, threads):
    docs = defaultdict(list)
    for row, (qid, doc) in enumerate(pairs):
        docs[doc].append((row, qid))
    tokens = {qid: hw2.tokenize(text) for qid, text in queries.items()}
    terms = set(word for query in tokens.values() for word in query)
    path = data / "vkmarco-docs.tsv"
    seen, df = set(), Counter()
    title_sum = body_sum = 0
    for doc, _, title, body in candidate_docs(path, docs):
        if doc in seen:
            raise ValueError(f"Duplicate document {doc}")
        seen.add(doc)
        tt, bt = hw2.tokenize(title), hw2.tokenize(body)
        df.update(terms.intersection(set(tt).union(bt)))
        title_sum += len(tt)
        body_sum += len(bt)
    if len(seen) != len(docs):
        raise ValueError(f"Missing candidate documents, e.g. {next(d for d in docs if d not in seen)}")
    n = len(seen)
    avg = (max(1., title_sum/n), max(1., body_sum/n))
    stats = {w: math.log1p((n - df[w] + .5)/(df[w] + .5)) for w in terms}
    torch.set_num_threads(threads)
    encoder = TitleEncoder(encoder_source)
    keys = list(queries)
    query_vec = dict(zip(keys, encoder.encode([queries[q] for q in keys])))
    X = np.empty((len(pairs), len(NAMES)), dtype=np.float32)

    def flush(titles):
        vectors = encoder.encode([title for _, title in titles])
        for (doc, _), v in zip(titles, vectors):
            for row, qid in docs[doc]:
                X[row, -1] = query_vec[qid] @ v

    titles = []
    for doc, url, title, body in candidate_docs(path, docs):
        tt, bt = hw2.tokenize(title), hw2.tokenize(body)
        for row, qid in docs[doc]:
            X[row, :-1] = lexical(tokens[qid], tt, bt, url, stats, avg)
        titles.append((doc, title))
        if len(titles) == 512:
            flush(titles)
            titles.clear()
    if titles:
        flush(titles)
    if not np.isfinite(X).all():
        raise ValueError("Non-finite features")
    return X, n
