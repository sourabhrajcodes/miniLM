"""Qwen3-Embedding-0.6B FP32 CPU, batch-one probe against a small real index.

This is a separate order-of-magnitude probe requested after the 5,000-doc CPU
index build timed out. It does not mix with the MiniLM CPU table. It uses actual
fresh-validation captions: 128 documents (first 128 timing docs) and up to 1,000
distinct timing queries, measuring batch-one calls only. No GPU is used.
"""
from pathlib import Path
import json, os, time, sys

THREADS = int(os.environ.get("QWEN_CPU_THREADS", "4"))
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = str(THREADS)
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel
from datasets import load_dataset

torch.set_num_threads(THREADS)
try: torch.set_num_interop_threads(1)
except Exception: pass

OUT = Path("/kaggle/working")
MODEL_NAME = "Qwen/Qwen3-Embedding-0.6B"
MODEL_REV = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
MAX_LENGTH = 128

# Reconstruct the exact fresh-validation pool from checkpoint 1. The previous
# Kaggle working directory was cleared when the session restarted, so the probe
# must not depend on those temporary files.
def normalize_caption(s): return " ".join(str(s).split())
def extract_caption_groups(ds):
    c1 = [normalize_caption(s) for s in ds["caption1"]]; c2 = [normalize_caption(s) for s in ds["caption2"]]
    groups=[]; start=0
    while start < len(c1):
        first=c1[start]; block=[first]; link=c2[start]; pos=start+1
        while link != first:
            if pos >= len(c1) or c1[pos] != link: raise ValueError("Broken caption cycle")
            block.append(link); link=c2[pos]; pos+=1
        groups.append(block); start=pos
    return groups
def choose(ids,n,seed,exclude=None,sort=True):
    arr=np.asarray(ids,dtype=np.int64)
    if exclude is not None: arr=np.setdiff1d(arr,np.asarray(exclude,dtype=np.int64))
    out=np.random.default_rng(seed).choice(arr,size=n,replace=False)
    return np.sort(out).astype(np.int64) if sort else out.astype(np.int64)
def make_splits(n,seed=42):
    perm=np.random.default_rng(seed).permutation(n); ntr=int(.9*n); nv=int(.05*n)
    return {"train":perm[:ntr].astype(np.int64),"val":perm[ntr:ntr+nv].astype(np.int64),"test":perm[ntr+nv:].astype(np.int64)}
def caption_pool(ids,groups):
    texts=[]
    for pos,g in enumerate(np.asarray(ids,dtype=np.int64)): texts.extend(groups[int(g)])
    return texts

ds=load_dataset("sentence-transformers/coco-captions",name="pair",split="train",revision="bd2601822b9af9a41656d678ffbd5c80d81e276a")
groups=[g for g in extract_caption_groups(ds) if len(g)>=2]
splits=make_splits(len(groups),42)
old_val=choose(splits["val"],512,44)
fresh_val=choose(splits["val"],2000,707,exclude=old_val)
val_texts=caption_pool(fresh_val,groups)
assert len(val_texts)==9997
perm=np.random.default_rng(1729).permutation(len(val_texts))
docs_all=[val_texts[int(i)] for i in perm[:5000]]
docs=docs_all[:128]
all_queries=[val_texts[int(i)] for i in perm[5000:6000]]
assert len(all_queries) == 1000

t_load = time.time()
tok = AutoTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REV)
tok.padding_side = "left"
model = AutoModel.from_pretrained(MODEL_NAME, revision=MODEL_REV).to("cpu").eval()
load_seconds = time.time() - t_load
print("Qwen loaded on CPU in %.1f s (threads=%d)" % (load_seconds, THREADS), flush=True)


def encode(texts):
    t = tok(texts, padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
    with torch.inference_mode():
        h = model(input_ids=t["input_ids"], attention_mask=t["attention_mask"]).last_hidden_state
        mask = t["attention_mask"]
        seq = mask.sum(dim=1) - 1
        # left padding => last non-padding token index is seq (also last column)
        pooled = h[torch.arange(h.shape[0]), seq]
        z = F.normalize(pooled.float(), p=2, dim=-1)
    return z.numpy()


# A small real index. Build time is recorded separately and excluded from query latency.
t0 = time.perf_counter(); chunks = []
for i in range(0, len(docs), 8):
    z = encode(docs[i:i + 8]); chunks.append(z)
    if i % 32 == 0:
        print("index build docs", i + len(docs[i:i + 8]), "/", len(docs), "elapsed", round(time.perf_counter() - t0, 1), "s", flush=True)
doc_mat = np.concatenate(chunks, axis=0).astype(np.float32)
doc_mat /= np.maximum(np.linalg.norm(doc_mat, axis=1, keepdims=True), 1e-12)
index_seconds = time.perf_counter() - t0
print("small index built", doc_mat.shape, "in", round(index_seconds, 1), "s", flush=True)


def timed_call(text):
    t0 = time.perf_counter()
    z = encode([text])
    scores = z @ doc_mat.T
    top = np.argsort(-scores, axis=1, kind="stable")[:, :5]
    ids = top.tolist()
    return (time.perf_counter() - t0) * 1000.0, ids


# Warm up 20 batch-one calls, then aim for 1,000 measured distinct-query calls.
for i in range(20):
    timed_call(all_queries[i % len(all_queries)])
lat = []
measured = 0
t_warm_done = time.perf_counter()
for i in range(1000):
    ms, ids = timed_call(all_queries[i])
    lat.append(ms); measured += 1
    if (i + 1) % 25 == 0:
        print("query", i + 1, "latency_ms", round(ms, 1), "elapsed", round(time.perf_counter() - t_warm_done, 1), "s", flush=True)
        # Stop early only if it is clearly impractical; minimum 200 for a meaningful p95.
        if (i + 1) >= 200 and (time.perf_counter() - t_warm_done) > 300.0:
            print("STOP EARLY: >300 s for", i + 1, "measured batch-one calls", flush=True)
            break

a = np.asarray(lat, dtype=np.float64)
res = {"config": "qwen3-embedding-0.6b_fp32_cpu_batch1_probe", "threads": THREADS, "gpu_used": False,
       "load_seconds": load_seconds, "index_docs": len(docs), "index_seconds": index_seconds,
       "warmup_calls": 20, "measured_calls": measured, "distinct_queries": measured,
       "p50_ms": float(np.percentile(a, 50)), "p95_ms": float(np.percentile(a, 95)), "p99_ms": float(np.percentile(a, 99)),
       "mean_ms": float(a.mean()), "min_ms": float(a.min()), "max_ms": float(a.max()),
       "throughput_qps": float(measured / (a.sum() / 1000.0)),
       "scope": "batch-one only, small 128-document real index; not comparable to 5,000-doc MiniLM table without noting index difference",
       "cost": "index build time excluded from query latency; search over 128 docs included; sampling stopped at 1000 or after >300s with >=200 measured"}
(OUT / "qwen_cpu_batch1_probe.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
print(json.dumps(res, indent=2))
print("wrote", OUT / "qwen_cpu_batch1_probe.json")
