"""CPU fallback benchmark worker for Checkpoint 3.

Each config runs in its own process so peak RSS belongs to that serving process,
not to the training/reproduction notebook. It reads prepared public COCO text
files (no private data), loads one encoder, warms up, and records 1,000 measured
query instances for each batch size 1, 8, and 32.

Config names:
  pretrained_minilm_fp32, finetuned_minilm_fp32, onnx_minilm_fp32,
  onnx_minilm_int8, qwen1024_fp32
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import resource
import sys
import time
from pathlib import Path

P = argparse.ArgumentParser()
P.add_argument("--config", required=True, choices=["pretrained_minilm_fp32", "finetuned_minilm_fp32", "onnx_minilm_fp32", "onnx_minilm_int8", "qwen1024_fp32"])
P.add_argument("--workdir", required=True)
P.add_argument("--outdir", required=True)
P.add_argument("--threads", type=int, default=4)
P.add_argument("--quality", action="store_true")
A = P.parse_args()

# Must be set before importing NumPy/torch/ORT for CPU thread control.
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = str(A.threads)
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["KMP_BLOCKTIME"] = "0"
os.environ.setdefault("KMP_AFFINITY", "granularity=fine,compact,1,0")

import numpy as np

WORK = Path(A.workdir); OUT = Path(A.outdir); OUT.mkdir(parents=True, exist_ok=True)
CFG = json.loads((WORK / "cpu_worker_config.json").read_text(encoding="utf-8"))
DOCS = json.loads((WORK / "cpu_docs.json").read_text(encoding="utf-8"))
QUERIES = json.loads((WORK / "cpu_queries.json").read_text(encoding="utf-8"))
TEST_TEXTS = json.loads((WORK / "cpu_test_texts.json").read_text(encoding="utf-8")) if A.quality else None
TEST_LABELS = np.load(WORK / "cpu_test_labels.npy") if A.quality else None
assert len(DOCS) == 5000 and len(QUERIES) == 1000
MODEL_NAME = CFG["model_name"]; MODEL_REV = CFG["model_revision"]
QWEN_NAME = CFG["qwen_name"]; QWEN_REV = CFG["qwen_revision"]
MAX_LENGTH = CFG["max_length"]
THREADS = A.threads


def log(msg):
    print(f"[{A.config}] {msg}", flush=True)


def peak_rss_bytes():
    # Linux ru_maxrss is KiB.
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024


def retrieval_metrics(emb, labels, chunk=256):
    emb = np.asarray(emb, dtype=np.float32)
    emb = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
    labels = np.asarray(labels)
    n = len(labels); r1 = 0.0; r5 = 0.0; mrr = 0.0
    group_sums = {}
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        sims = emb[s:e] @ emb.T
        sims[np.arange(e - s), np.arange(s, e)] = -np.inf
        order = np.argsort(-sims, axis=1, kind="stable")
        rel = labels[order] == labels[s:e, None]
        first = np.where(rel, np.arange(n)[None, :], n).min(axis=1)
        for row in range(e - s):
            g = int(labels[s + row]); d = group_sums.setdefault(g, [0.0, 0.0, 0.0, 0])
            d[0] += float(first[row] == 0); d[1] += float(first[row] < 5); d[2] += float(1.0 / (first[row] + 1)); d[3] += 1
    n_groups = len(group_sums)
    for v in group_sums.values():
        r1 += v[0] / v[3]; r5 += v[1] / v[3]; mrr += v[2] / v[3]
    return {"r@1": r1 / n_groups, "r@5": r5 / n_groups, "mrr": mrr / n_groups, "n_images": n_groups, "n_queries": int(n)}


class Encoder:
    def __init__(self, config):
        self.config = config
        self.kind = None
        if config == "qwen1024_fp32":
            import torch
            from transformers import AutoTokenizer, AutoModel
            import torch.nn.functional as F
            torch.set_num_threads(THREADS); torch.set_num_interop_threads(1)
            self.tok = AutoTokenizer.from_pretrained(QWEN_NAME, revision=QWEN_REV)
            self.tok.padding_side = "left"
            self.model = AutoModel.from_pretrained(QWEN_NAME, revision=QWEN_REV).to("cpu").eval()
            self.torch = torch; self.F = F; self.kind = "qwen_torch"
        elif config in ("pretrained_minilm_fp32", "finetuned_minilm_fp32"):
            import torch
            from torch import nn
            import torch.nn.functional as F
            from transformers import AutoTokenizer, AutoModel
            torch.set_num_threads(THREADS); torch.set_num_interop_threads(1)
            self.tok = AutoTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REV)
            backbone = AutoModel.from_pretrained(MODEL_NAME, revision=MODEL_REV).to("cpu").eval()
            # Mean-pool + L2-normalize exactly as the checkpoint wrapper.
            class TextEncoder(nn.Module):
                def __init__(self, bb):
                    super().__init__(); self.backbone = bb
                def forward(self, input_ids, attention_mask):
                    o = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
                    mask = attention_mask.unsqueeze(-1).float()
                    h = (o.last_hidden_state.float() * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
                    return F.normalize(h, p=2, dim=-1)
            self.model = TextEncoder(backbone).eval()
            if config == "finetuned_minilm_fp32":
                state_path = WORK / "minilm_seed42_encoder_state.pt"
                sd = torch.load(state_path, map_location="cpu", weights_only=True)
                self.model.load_state_dict(sd)
            self.torch = torch; self.F = F; self.kind = "minilm_torch"
        elif config in ("onnx_minilm_fp32", "onnx_minilm_int8"):
            import torch  # only used for Thread settings/no-op; keep tokenizer identical
            from transformers import AutoTokenizer
            import onnxruntime as ort
            torch.set_num_threads(THREADS); torch.set_num_interop_threads(1)
            try:
                torch.set_num_interop_threads(1)
            except Exception:
                pass
            self.tok = AutoTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REV)
            so = ort.SessionOptions()
            so.intra_op_num_threads = THREADS; so.inter_op_num_threads = 1
            so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            path = WORK / ("minilm_seed42_encoder_int8.onnx" if config == "onnx_minilm_int8" else "minilm_seed42_encoder.onnx")
            self.session = ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])
            self.ort = ort; self.kind = "minilm_onnx"
        else:
            raise ValueError(config)

    def encode(self, texts):
        if self.kind == "minilm_torch":
            tok = self.tok(texts, padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
            with self.torch.inference_mode():
                z = self.model(input_ids=tok["input_ids"], attention_mask=tok["attention_mask"])
            return z.float().numpy()
        if self.kind == "qwen_torch":
            tok = self.tok(texts, padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
            with self.torch.inference_mode():
                h = self.model(input_ids=tok["input_ids"], attention_mask=tok["attention_mask"]).last_hidden_state
                mask = tok["attention_mask"]
                left = bool((mask[:, -1].sum() == mask.shape[0]).item())
                if left:
                    pooled = h[:, -1]
                else:
                    seq = mask.sum(dim=1) - 1
                    pooled = h[self.torch.arange(h.shape[0]), seq]
                z = self.F.normalize(pooled.float(), p=2, dim=-1)
            return z.numpy()
        if self.kind == "minilm_onnx":
            tok = self.tok(texts, padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="np")
            out = self.session.run(None, {"input_ids": tok["input_ids"].astype(np.int64), "attention_mask": tok["attention_mask"].astype(np.int64)})[0]
            z = np.asarray(out, dtype=np.float32)
            z = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
            return z
        raise RuntimeError(self.kind)


t_load = time.time(); enc = Encoder(A.config); load_seconds = time.time() - t_load
log(f"loaded model in {load_seconds:.1f}s; peak RSS {peak_rss_bytes()/2**30:.3f} GiB")

# Build the host index for this config. Then probe embeddings for parity checks.
t0 = time.time(); doc_chunks = []
for s in range(0, len(DOCS), 32):
    doc_chunks.append(enc.encode(DOCS[s:s + 32]).astype(np.float32))
DOC_EMB = np.ascontiguousarray(np.concatenate(doc_chunks, axis=0))
DOC_EMB /= np.maximum(np.linalg.norm(DOC_EMB, axis=1, keepdims=True), 1e-12)
index_seconds = time.time() - t0
probe_texts = DOCS[:64]
probe = np.asarray(enc.encode(probe_texts), dtype=np.float32)
np.save(OUT / f"cpu_probe_{A.config}.npy", probe)
log(f"built index {DOC_EMB.shape} in {index_seconds:.1f}s | peak RSS {peak_rss_bytes()/2**30:.3f} GiB")

QUALITY = None
if A.quality:
    t0 = time.time(); chunks = []
    for s in range(0, len(TEST_TEXTS), 32):
        chunks.append(enc.encode(TEST_TEXTS[s:s + 32]).astype(np.float32))
    emb = np.concatenate(chunks, axis=0)
    QUALITY = retrieval_metrics(emb, TEST_LABELS)
    QUALITY["encode_seconds"] = time.time() - t0
    log(f"quality fresh test: R@1 {QUALITY['r@1']:.6f} R@5 {QUALITY['r@5']:.6f} MRR {QUALITY['mrr']:.6f}")


def timed_query(texts):
    t0 = time.perf_counter()
    z = enc.encode(texts).astype(np.float32)
    scores = z @ DOC_EMB.T
    order = np.argsort(-scores, axis=1, kind="stable")[:, :5].astype(np.int32)
    ids = order.tolist()
    t1 = time.perf_counter()
    return ids, (t1 - t0) * 1000.0


rows = []
summary_batches = []
for bs in (1, 8, 32):
    # Warm up 20 batches of this size after the model and index are loaded.
    for wi in range(20):
        chunk = [QUERIES[(wi * bs + j) % len(QUERIES)] for j in range(bs)]
        timed_query(chunk)
    chunks = [QUERIES[i:i + bs] for i in range(0, len(QUERIES), bs)]
    latencies = []
    texts_s = 0
    for ci, chunk in enumerate(chunks):
        ids, ms = timed_query(chunk)
        latencies.append(ms); texts_s += len(chunk)
        rows.append({"config": A.config, "batch_size": bs, "call_index": ci, "n_texts": len(chunk), "latency_ms": ms})
        if ci % 100 == 0 or ci == len(chunks) - 1:
            log(f"bs={bs} call {ci+1}/{len(chunks)}; last {ms:.2f} ms; peak RSS {peak_rss_bytes()/2**30:.3f} GiB")
    a = np.asarray(latencies, dtype=np.float64)
    p50, p95, p99 = np.percentile(a, [50, 95, 99]).tolist()
    summary_batches.append({"batch_size": bs, "measurement_calls": int(len(a)), "measured_query_instances": int(texts_s),
                             "batch_p50_ms": float(p50), "batch_p95_ms": float(p95), "batch_p99_ms": float(p99),
                             "mean_call_ms": float(a.mean()), "throughput_queries_per_s": float(texts_s / (a.sum() / 1000.0)),
                             "warmup_batches": 20, "total_query_instances_all_including_warmup": int(texts_s + 20 * bs)})
    log(f"batch {bs}: calls {len(a)} texts {texts_s} p50 {p50:.2f} p95 {p95:.2f} p99 {p99:.2f} throughput {texts_s/(a.sum()/1000):.1f} q/s")

with (OUT / f"cpu_timing_{A.config}.csv").open("w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=["config", "batch_size", "call_index", "n_texts", "latency_ms"]); w.writeheader(); w.writerows(rows)

result = {"config": A.config, "threads": THREADS, "load_seconds": float(load_seconds), "index_build_seconds": float(index_seconds),
          "peak_rss_gib": peak_rss_bytes() / 2**30, "quality": QUALITY, "batches": summary_batches,
          "embedding_dim": int(DOC_EMB.shape[1]), "docs": len(DOCS), "queries": len(QUERIES),
          "hostname": os.uname().nodename, "python": sys.version.split()[0]}
(OUT / f"cpu_result_{A.config}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
log("wrote result")
