"""BM25 keyword baseline for roadmap checkpoint 1 (CPU, cached COCO pairs).

Run with the project venv (duckdb + numpy):
    .venv\\Scripts\\python.exe tools\\roadmap_bm25_baseline.py

Reconstructs exactly the same fresh 2,000-group confirmation gallery as
text-jepa-roadmap-checkpoint1.ipynb, tokenizes the 9,997 captions, and scores
each caption against every other caption (self excluded) with Okapi BM25.
The query is the caption itself (symmetric lexical baseline). Metrics are
macro-averaged per image group, matching the neural retrieval protocol.
"""
from __future__ import annotations

import json
import math
import re
import time
from collections import Counter
from pathlib import Path

import duckdb
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PARQUET = ROOT / "data" / "coco-captions-pair-train.parquet"
OUT = ROOT / "artifacts" / "roadmap-checkpoint1" / "extracted"
TOKEN_RE = re.compile(r"[a-z0-9]+")


def normalize_caption(s: str) -> str:
    return " ".join(str(s).split())


def extract_caption_groups(ds):
    raw1, raw2 = ds["caption1"], ds["caption2"]
    if len(raw1) != len(raw2):
        raise ValueError("caption1 and caption2 lengths differ")
    c1 = [normalize_caption(s) for s in raw1]
    c2 = [normalize_caption(s) for s in raw2]
    groups = []
    start = 0
    while start < len(c1):
        first = c1[start]
        block = [first]
        link = c2[start]
        pos = start + 1
        while link != first:
            if pos >= len(c1) or c1[pos] != link:
                raise ValueError(f"Broken caption cycle at row {pos}")
            block.append(link)
            link = c2[pos]
            pos += 1
            if len(block) > 64:
                raise ValueError("Caption cycle too long")
        groups.append(block)
        start = pos
    return groups


def make_splits(n, seed=42):
    perm = np.random.default_rng(seed).permutation(n)
    ntr, nv = int(.90 * n), int(.05 * n)
    out = {"train": perm[:ntr].astype(np.int64), "val": perm[ntr:ntr + nv].astype(np.int64),
           "test": perm[ntr + nv:].astype(np.int64)}
    assert len(np.intersect1d(out["train"], out["val"])) == 0
    assert len(np.intersect1d(out["train"], out["test"])) == 0
    assert len(np.intersect1d(out["val"], out["test"])) == 0
    return out


def choose(ids, n, seed, exclude=None, sort=True):
    arr = np.asarray(ids, dtype=np.int64)
    if exclude is not None:
        arr = np.setdiff1d(arr, np.asarray(exclude, dtype=np.int64))
    if n > len(arr):
        raise ValueError(f"Requested {n} from {len(arr)} available")
    out = np.random.default_rng(seed).choice(arr, size=n, replace=False)
    return np.sort(out).astype(np.int64) if sort else out.astype(np.int64)


def caption_pool(ids, groups):
    texts, labels = [], []
    for pos, g in enumerate(np.asarray(ids, dtype=np.int64)):
        b = groups[int(g)]
        texts.extend(b)
        labels.extend([pos] * len(b))
    return texts, np.asarray(labels, dtype=np.int64)


def tokenize(s: str):
    return TOKEN_RE.findall(s.lower())


def make_bm25(tokenized_docs, k1=1.5, b=0.75):
    n_docs = len(tokenized_docs)
    doc_len = np.asarray([len(t) for t in tokenized_docs], dtype=np.float64)
    avgdl = float(doc_len.mean())
    postings = {}
    df = Counter()
    for i, tokens in enumerate(tokenized_docs):
        tf = Counter(tokens)
        for term, f in tf.items():
            postings.setdefault(term, [[], []])
            postings[term][0].append(i)
            postings[term][1].append(f)
        for term in tf:
            df[term] += 1
    for term in postings:
        ids = np.asarray(postings[term][0], dtype=np.int32)
        freq = np.asarray(postings[term][1], dtype=np.float64)
        idf = math.log(1 + (n_docs - df[term] + .5) / (df[term] + .5))
        contrib = idf * (freq * (k1 + 1)) / (freq + k1 * (1 - b + b * doc_len[ids] / avgdl))
        postings[term] = (ids, contrib.astype(np.float32))
    return postings, df


def bm25_metrics(tokenized_docs, labels, k1=1.5, b=0.75):
    n = len(tokenized_docs)
    labels = np.asarray(labels)
    postings, _ = make_bm25(tokenized_docs, k1, b)
    uniq, inv = np.unique(labels, return_inverse=True)
    counts = np.bincount(inv).astype(np.float64)
    hits1 = np.zeros(n)
    hits5 = np.zeros(n)
    rrs = np.zeros(n)
    mrr200 = np.zeros(n)
    pool100 = np.zeros(n)
    pool200 = np.zeros(n)
    for qi, tokens in enumerate(tokenized_docs):
        q = tokenize_from_tokens(tokens)
        scores = np.zeros(n, dtype=np.float32)
        for term in q:
            p = postings.get(term)
            if p is not None:
                scores[p[0]] += p[1]
        scores[qi] = -np.inf
        # Full stable descending sort gives ascending row-ID tie-breaks everywhere,
        # including the top-5 and top-200 boundaries. (The earlier argpartition top-5
        # helper did not resolve cutoff ties and its "mrr" was truncated at rank 5.)
        order = np.argsort(-scores, kind="stable")
        rel = labels[order] == labels[qi]
        hits1[qi] = rel[0]
        hits5[qi] = rel[:5].any()
        pool100[qi] = rel[:100].any()
        pool200[qi] = rel[:200].any()
        first_rel = np.flatnonzero(rel)
        if len(first_rel):
            rank = int(first_rel[0]) + 1
            rrs[qi] = 1.0 / rank
            mrr200[qi] = 1.0 / rank if rank <= 200 else 0.0
    def macro(v):
        return float((np.bincount(inv, weights=v, minlength=len(uniq)) / counts).mean())
    return {"r@1": macro(hits1), "r@5": macro(hits5), "mrr": macro(rrs),
            "mrr@200": macro(mrr200), "pool_hit@100": macro(pool100), "pool_hit@200": macro(pool200),
            "n_images": int(len(uniq)), "n_queries": int(n),
            "tokenizer": "lowercase regex [a-z0-9]+", "k1": k1, "b": b,
            "ranking": "full stable argsort; descending score, ascending caption row ID tie-break"}


def tokenize_from_tokens(tokens):
    # tokens are already tokenized; a query uses its caption's term multiset
    return tokens


def main():
    t_all = time.time()
    con = duckdb.connect()
    rows = con.execute(f"SELECT caption1, caption2 FROM read_parquet('{PARQUET.as_posix()}')").fetchnumpy()
    all_groups = extract_caption_groups(rows)
    assert len(all_groups) == 82_796
    groups = [g for g in all_groups if len(g) >= 2]
    assert len(groups) == 82_790
    splits = make_splits(len(groups), 42)
    old_val = choose(splits["val"], 512, 44)
    old_test = choose(splits["test"], 2_000, 45)
    fresh_val = choose(splits["val"], 2_000, 707, exclude=old_val)
    fresh_test = choose(splits["test"], 2_000, 808, exclude=old_test)
    texts, labels = caption_pool(fresh_test, groups)
    assert len(texts) == 9_997, len(texts)
    assert fresh_test.shape == (2_000,)
    assert len(np.intersect1d(old_test, fresh_test)) == 0
    tokenized = [tokenize(x) for x in texts]
    print(f"BM25 on fresh confirmation: {len(texts)} captions, {len(fresh_test)} groups, avg tokens {np.mean([len(t) for t in tokenized]):.2f}", flush=True)
    t0 = time.time()
    res = bm25_metrics(tokenized, labels)
    res["elapsed_seconds"] = time.time() - t0
    res["total_script_seconds"] = time.time() - t_all
    print(json.dumps(res, indent=2))
    # Merge the BM25 row into the copied Colab metrics record and rewrite the summary/zip separately.
    metrics_path = OUT / "metrics.json"
    m = json.loads(metrics_path.read_text(encoding="utf-8"))
    m.setdefault("benchmark", {})["BM25 (Okapi, k1=1.5, b=0.75)"] = {
        "metrics": res, "embed_seconds": None, "embedding_dim": None,
        "params": "lexical (no neural encoder)", "instruction": "none (symmetric query caption)",
        "where_run": "local CPU with cached COCO parquet; same fresh confirmation groups/captions as Colab",
        "elapsed_seconds": res["elapsed_seconds"],
    }
    metrics_path.write_text(json.dumps(m, indent=2), encoding="utf-8")
    (OUT / "bm25_metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Wrote BM25 into {metrics_path}")


if __name__ == "__main__":
    main()
