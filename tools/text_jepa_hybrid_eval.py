# %% [markdown]
# # Fixed BM25 + dense RRF shortlist evaluation on the fresh COCO confirmation gallery
#
# **Status: descriptive only.** The 2,000-group / 9,997-caption fresh confirmation gallery from checkpoint 1 has already been examined. This notebook does not create a new confirmatory test, does not tune fusion constants or thresholds, and does not train new variants beyond the deterministic checkpoint-1 replays it verifies.
#
# **How to run:** upload this percent-format source as a Colab notebook, select a Tesla T4 GPU, and Run all. It replays the three 1,000-step MiniLM seeds, embeds the gallery once with Qwen, writes the artifacts under `/content/text-jepa-hybrid-eval-results`, and auto-downloads the results zip at the end.
#
# **Research question.** With the ranker frozen, does equal-weight reciprocal rank fusion (RRF) of BM25 top-100 and dense top-100 improve the top-5 shortlist over each dense parent on the fresh COCO confirmation gallery, without material R@1 or MRR@200 loss?
#
# **Frozen protocol.**
# - Gallery, splits, normalization and caption grouping exactly match checkpoint 1: `fresh_test` seed 808 after excluding the historical seed-45 test groups gives 2,000 image groups and 9,997 captions. Content checksums are verified below.
# - Dense parents: deterministic replays of contrastive seeds 42, 123 and 456 (the same 40,000 selected training groups and the same 1,000-step recipe) and Qwen3-Embedding-0.6B native 1,024-d at the pinned revision `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`. Pretrained MiniLM is an additional reference.
# - Qwen is loaded once; all 9,997 captions are embedded symmetrically with no instruction, left padding and last-token pooling. MiniLM uses mean pooling over the attention mask and max_length 64, exactly as in checkpoint 1.
# - BM25 uses the lowercase regex `[a-z0-9]+` with k1=1.5 and b=0.75. For each query caption, exclude its own row ID before taking top-100 candidates from BM25 and from each dense parent. Exact cosine is the FP32 dot product of L2-normalized embeddings.
# - Fusion uses `retrieval-sprint/kit/rrf.py::fuse` semantics: equal weights, reciprocal-rank contribution `1/(60 + rank)`, at most 100 unique IDs per arm. Ties in the fused score are broken deterministically by ascending caption row ID. *This file cannot import the kit on Colab, so the fused function is reproduced verbatim below and unit-checked against the kit's own fixture.*
# - Metrics are macro-averaged over the 2,000 image groups. Relevance is a different caption with the same image-group label. Report R@1, R@5, full MRR, MRR@200 and candidate-pool hit rate. Hybrid MRR@200 scores zero when no positive occurs in the fused union; compare it with dense top-200 MRR. For hybrid, full MRR equals MRR@200 because the fused union has at most 200 candidates.
# - Uncertainty: 10,000 paired image-group bootstrap resamples, seed 1729, 2.5th/97.5th percentiles of hybrid minus dense parent. For MiniLM, the gate statistic is the seed-averaged paired per-image delta (average the three paired deltas per image first); Qwen is evaluated separately.
# - Pre-frozen COCO shortlist quality gates, never tuned: R@5 gain ≥ 0.50 pp with bootstrap lower bound > 0; R@1 degradation ≤ 0.20 pp; MRR@200 loss ≤ 0.002. The full shortlist gate also includes ≤ 10 ms extra p95 latency, which is **not measured here**; no full gate pass is declared from quality alone.
#
# A successful quality-only gate is descriptive evidence, not a promotion decision. Failed arms are reference-only.

# %%
import importlib.util
import subprocess
import sys

for _pkg in ("transformers", "datasets"):
    if importlib.util.find_spec(_pkg) is None:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", _pkg])

import copy
import gc
import hashlib
import json
import math
import os
import platform
import random
import re
import time
import zipfile
from collections import Counter
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from datasets import load_dataset
from transformers import AutoModel, AutoTokenizer
import transformers
import datasets

try:
    from IPython.display import display, Image, Markdown
except ImportError:
    def display(x): print(x)
    Image = None
    Markdown = None

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEVICE.type != "cuda":
    raise RuntimeError("A Colab CUDA runtime is required. The frozen MiniLM replay and Qwen embedding path need a GPU; select a T4 runtime.")
GPU_NAME = torch.cuda.get_device_name(0)
if "T4" not in GPU_NAME:
    print(f"WARNING: the frozen replay checks were established on a Tesla T4; this runtime reports {GPU_NAME}. "
          "The notebook will still verify every replayed fresh R@1 against its saved value within 5e-6 and abort on a mismatch.")

BASE_DIR = Path("/content") if Path("/content").is_dir() else Path.cwd()
OUT_DIR = BASE_DIR / "text-jepa-hybrid-eval-results"
OUT_DIR.mkdir(parents=True, exist_ok=True)
RUN_START = time.time()
RUNTIME = {}


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass


seed_all(42)
ENV_INFO = {
    "python": sys.version.split()[0],
    "torch": torch.__version__,
    "transformers": transformers.__version__,
    "datasets": datasets.__version__,
    "numpy": np.__version__,
    "pandas": pd.__version__,
    "platform": platform.platform(),
    "gpu": GPU_NAME,
    "is_tesla_t4": bool("T4" in GPU_NAME),
    "cuda": torch.version.cuda,
    "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2),
}
print("Environment:", json.dumps(ENV_INFO, indent=2))
print("Output directory:", OUT_DIR)

# %% [markdown]
# ## Frozen configuration and saved checkpoint-1 reference values
#
# Every constant below is an input copied from the frozen protocol and saved checkpoint-1 artifacts. No value is selected from the hybrid outcomes.

# %%
CFG = {
    "experiment": "fixed_equal_weight_rrf_bm25_top100_dense_top100_fresh_coco_confirmation",
    "profile": "descriptive_hybrid_shortlist_eval",
    "descriptive_only": True,
    "new_confirmatory_test": False,
    "fusion_or_threshold_tuned_on_confirmation": False,
    "new_variants_trained": False,
    # Data and exact checkpoint-1 gallery selection
    "dataset_name": "sentence-transformers/coco-captions",
    "dataset_config": "pair",
    "dataset_split": "train",
    "dataset_revision": "bd2601822b9af9a41656d678ffbd5c80d81e276a",
    "split_seed": 42,
    "train_groups": 40000,
    "train_select_seed": 43,
    "old_val_groups": 512,
    "old_val_seed": 44,
    "old_test_groups": 2000,
    "old_test_seed": 45,
    "val_images": 2000,
    "test_images": 2000,
    "fresh_val_seed": 707,
    "fresh_test_seed": 808,
    # Frozen contrastive-only MiniLM recipe; replayed, not retuned
    "seeds": [42, 123, 456],
    "batch_groups": 128,
    "total_steps": 1000,
    "top_layers": 2,
    "encoder_lr": 3e-6,
    "weight_decay": 0.01,
    "warmup_fraction": 0.10,
    "grad_clip": 1.0,
    "tau": 0.05,
    "max_length": 64,
    "model_name": "sentence-transformers/all-MiniLM-L6-v2",
    "model_revision": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    "minilm_eval_batch_size": 128,
    # Symmetric Qwen reference, loaded once
    "qwen_name": "Qwen/Qwen3-Embedding-0.6B",
    "qwen_revision": "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
    "qwen_batch_size": 32,
    "qwen_max_length": 64,
    "qwen_embedding_dim": 1024,
    "qwen_pooling": "last non-padding token",
    "qwen_padding_side": "left",
    "qwen_instruction": None,
    "qwen_dtype": "float16",
    # Retrieval and fixed fusion
    "bm25_token_regex": "[a-z0-9]+",
    "bm25_k1": 1.5,
    "bm25_b": 0.75,
    "bm25_top_k": 100,
    "dense_top_k": 100,
    "candidate_report_depth": 200,
    "dense_score": "exact cosine: FP32 dot product of L2-normalized embeddings",
    "dense_tie_break": "stable descending cosine, ascending integer caption row ID",
    "bm25_tie_break": "descending BM25 score, ascending integer caption row ID",
    "rrf_k": 60,
    "rrf_equal_weights": True,
    "rrf_tie_break": "ascending integer caption row ID",
    "rrf_self_mask": "query's caption row ID excluded before top-100 selection in each arm",
    # Paired image-group bootstrap
    "bootstrap_resamples": 10000,
    "bootstrap_seed": 1729,
    "bootstrap_ci": [2.5, 97.5],
    "bootstrap_unit": "image group (paired)",
    # Pre-frozen COCO shortlist gates; never tuned here
    "gate_r5_gain_pp_min": 0.50,
    "gate_r5_ci_low_pp_strictly_gt": 0.0,
    "gate_r1_degradation_pp_max": 0.20,
    "gate_mrr200_loss_max": 0.002,
    "gate_latency_extra_p95_ms_max": 10.0,
    "latency_gate_assessed_here": False,
    "replay_r1_tolerance": 5e-6,
    "saved_metrics_source": "artifacts/roadmap-checkpoint1/extracted/metrics.json",
}

# Exact saved fresh-confirmation metrics used only as replay/reference checks.
SAVED_CHECKPOINT1 = {
    "source": "artifacts/roadmap-checkpoint1/extracted/metrics.json",
    "gallery": {"fresh_test_groups": 2000, "fresh_test_captions": 9997},
    "baseline_test": {"r@1": 0.4606916666666667, "r@5": 0.686775, "mrr": 0.5659410915096571},
    "seed_test": {
        "42": {"r@1": 0.4700749999999999, "r@5": 0.6988916666666668, "mrr": 0.5760762610970517},
        "123": {"r@1": 0.470275, "r@5": 0.6994083333333333, "mrr": 0.5760392692551759},
        "456": {"r@1": 0.4703583333333333, "r@5": 0.7000916666666667, "mrr": 0.5762384107822819},
    },
    "qwen_native_1024d": {"r@1": 0.47619166666666674, "r@5": 0.6966083333333334, "mrr": 0.5786031167651934},
    "bm25_legacy_reference_only": {
        "r@1": 0.3165, "r@5": 0.5333666666666668, "mrr_top5_truncated": 0.3958870833333333,
        "note": "Legacy helper used argpartition top-5 ties without a full ranking and stored reciprocal rank over top-5 only under 'mrr'. Not used as a hybrid replay target.",
    },
}

# SHA-256 checksums of the deterministic selection and fresh-test content.
# Integer arrays: little-endian int64 bytes; texts: UTF-8 joined with '\n'.
EXPECTED_DATA_SHA256 = {
    "selected_train_groups_lt_i8": "b414a6e4e5ed1a353e23f408d89d5537e446b47c7c4531ea21fcfdcce35b00db",
    "fresh_val_groups_lt_i8": "2f1a8131f0fa9e73df318ba5b252a6743e3cb15c0601007eb1999b080a1c460d",
    "fresh_test_groups_lt_i8": "9c404ed31c0c102fcfa01f7338c93ce613904da54719203a2b1ad8d094b5f636",
    "fresh_test_texts_utf8_lf": "76ad63e83012c6c0f092a0f2947657139cc6919c5c781fcf08a41d53c310a0a6",
    "fresh_test_labels_lt_i8": "1a50214227cc6c566db96d29014f1c7c9d4f7f051efdb1b182f2ce796afa9380",
}

assert CFG["seeds"] == [42, 123, 456]
assert CFG["rrf_k"] == 60 and CFG["rrf_equal_weights"] is True  # kit fuse hard-codes k=60 and equal weights
assert CFG["bm25_k1"] == 1.5 and CFG["bm25_b"] == 0.75
assert CFG["bm25_top_k"] == 100 and CFG["dense_top_k"] == 100 and CFG["candidate_report_depth"] == 200
assert CFG["bootstrap_resamples"] == 10000 and CFG["bootstrap_seed"] == 1729
assert CFG["gate_r5_gain_pp_min"] == 0.50 and CFG["gate_r1_degradation_pp_max"] == 0.20
assert CFG["gate_mrr200_loss_max"] == 0.002 and CFG["gate_latency_extra_p95_ms_max"] == 10.0
assert CFG["qwen_revision"] == "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"

# %% [markdown]
# ## Reconstruct the exact fresh confirmation gallery
#
# These data helpers are copied from checkpoint 1 and the local BM25 baseline. The checks below fail loudly if the split, group selection, caption order or caption grouping differs from the saved experiment.

# %%
def normalize_caption(s):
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
    out = {
        "train": perm[:ntr].astype(np.int64),
        "val": perm[ntr:ntr + nv].astype(np.int64),
        "test": perm[ntr + nv:].astype(np.int64),
    }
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


t_data = time.time()
ds = load_dataset(CFG["dataset_name"], name=CFG["dataset_config"], split=CFG["dataset_split"], revision=CFG["dataset_revision"])
all_groups = extract_caption_groups(ds)
if len(ds) != 414010 or len(all_groups) != 82796:
    raise ValueError("Unexpected dataset size or caption-cycle count")
cycle_counts = dict(sorted(Counter(map(len, all_groups)).items()))
if cycle_counts != {1: 6, 2: 7, 3: 8, 4: 92, 5: 82500, 6: 183}:
    raise ValueError(f"Unexpected caption-cycle lengths: {cycle_counts}")
groups = [g for g in all_groups if len(g) >= 2]
if len(groups) != 82790:
    raise ValueError("Unexpected number of eligible caption groups")
del all_groups, ds
gc.collect()

splits = make_splits(len(groups), CFG["split_seed"])
selected_train = choose(splits["train"], CFG["train_groups"], CFG["train_select_seed"], sort=False)
old_val = choose(splits["val"], CFG["old_val_groups"], CFG["old_val_seed"])
old_test = choose(splits["test"], CFG["old_test_groups"], CFG["old_test_seed"])
fresh_val = choose(splits["val"], CFG["val_images"], CFG["fresh_val_seed"], exclude=old_val)
fresh_test = choose(splits["test"], CFG["test_images"], CFG["fresh_test_seed"], exclude=old_test)
for a, b in ((old_val, fresh_val), (old_test, fresh_test), (selected_train, fresh_val), (selected_train, fresh_test)):
    if len(np.intersect1d(a, b)) != 0:
        raise ValueError("Split overlap detected")
if len(np.intersect1d(fresh_val, fresh_test)) != 0:
    raise ValueError("Fresh validation/test overlap detected")
if sorted(len(splits[k]) for k in ("train", "val", "test")) != [4139, 4140, 74511]:
    raise ValueError("Unexpected original split sizes")

val_texts, _ = caption_pool(fresh_val, groups)
test_texts, test_labels = caption_pool(fresh_test, groups)
if len(fresh_test) != 2000 or len(test_texts) != 9997:
    raise ValueError("Fresh confirmation gallery shape does not match checkpoint 1")
if len(fresh_val) != 2000 or len(val_texts) != 9997:
    raise ValueError("Fresh validation gallery shape does not match checkpoint 1")


def sha256_i64(a):
    return hashlib.sha256(np.asarray(a, dtype="<i8").tobytes()).hexdigest()


def sha256_text(xs):
    return hashlib.sha256("\n".join(xs).encode("utf-8")).hexdigest()


DATA_SHA256 = {
    "selected_train_groups_lt_i8": sha256_i64(selected_train),
    "fresh_val_groups_lt_i8": sha256_i64(fresh_val),
    "fresh_test_groups_lt_i8": sha256_i64(fresh_test),
    "fresh_test_texts_utf8_lf": sha256_text(test_texts),
    "fresh_test_labels_lt_i8": sha256_i64(test_labels),
}
if DATA_SHA256 != EXPECTED_DATA_SHA256:
    raise ValueError("Reconstructed gallery checksum mismatch: " + json.dumps({"expected": EXPECTED_DATA_SHA256, "observed": DATA_SHA256}, indent=2))

GROUP_IDS, GROUP_INV = np.unique(test_labels, return_inverse=True)
GROUP_COUNTS = np.bincount(GROUP_INV).astype(np.int64)
if len(GROUP_IDS) != 2000 or not np.array_equal(GROUP_IDS, np.arange(2000)) or int(GROUP_COUNTS.sum()) != 9997:
    raise ValueError("Unexpected fresh-test group structure")
group_size_hist = dict(sorted({str(int(k)): int(v) for k, v in zip(*np.unique(GROUP_COUNTS, return_counts=True))}.items(), key=lambda kv: int(kv[0])))
if group_size_hist != {"2": 1, "3": 1, "4": 2, "5": 1992, "6": 4}:
    raise ValueError(f"Unexpected fresh-test group-size histogram: {group_size_hist}")

DATA_STATS = {
    "caption_cycles_found": 82796,
    "eligible_groups": 82790,
    "cycle_length_distribution": {str(k): int(v) for k, v in cycle_counts.items()},
    "splits": {k: int(len(v)) for k, v in splits.items()},
    "selected_train_groups": int(len(selected_train)),
    "old_val_groups_excluded": int(len(old_val)),
    "old_test_groups_excluded": int(len(old_test)),
    "fresh_val_groups": int(len(fresh_val)),
    "fresh_test_groups": int(len(fresh_test)),
    "fresh_val_captions": int(len(val_texts)),
    "fresh_test_captions": int(len(test_texts)),
    "fresh_test_group_size_histogram": group_size_hist,
    "checksums_sha256": DATA_SHA256,
}
del val_texts
RUNTIME["data_load_seconds"] = float(time.time() - t_data)
print(json.dumps(DATA_STATS, indent=2))
print("Exact checkpoint-1 fresh confirmation gallery reconstructed; all content checksums match.")

# %% [markdown]
# ## Shared metric, bootstrap, dense-ranking, RRF and registration utilities
#
# Ranking rules fixed here: dense uses exact FP32 cosine on L2-normalized embeddings, stable descending order with ascending caption row-ID ties and self set to `-inf` before any top-k selection. BM25 uses the frozen analyzer and score-descending / row-ID-ascending ties. Hybrid MRR@200 and dense MRR@200 are like-for-like top-200 shortlist metrics; dense full MRR is kept separately.

# %%
PQ_METRIC_KEYS = ("r1", "r5", "mrr_full", "mrr200", "pool_hit", "pool_hit100", "pool_size")
COMPARISON_METRIC_MAP = {"r@1": "r1", "r@5": "r5", "mrr@200": "mrr200"}
COMPARISON_METRICS = ("r@1", "r@5", "mrr@200")
PER_QUERY = {}
SYSTEM_META = {}
GROUP_METRICS = {}
SYSTEM_ORDER = []


def group_means(values, labels):
    values = np.asarray(values, dtype=np.float64)
    labels = np.asarray(labels)
    if len(values) != len(labels):
        raise ValueError("values and labels must have the same length")
    uniq, inv = np.unique(labels, return_inverse=True)
    counts = np.bincount(inv).astype(np.float64)
    return np.bincount(inv, weights=values, minlength=len(uniq)) / counts


def macro_mean(values, labels):
    return float(group_means(values, labels).mean())


def summarize_per_query(pq, labels):
    return {
        "r@1": macro_mean(pq["r1"], labels),
        "r@5": macro_mean(pq["r5"], labels),
        "mrr_full": macro_mean(pq["mrr_full"], labels),
        "mrr@200": macro_mean(pq["mrr200"], labels),
        "candidate_pool_hit_rate": macro_mean(pq["pool_hit"], labels),
        "ranked_pool_hit@100": macro_mean(pq["pool_hit100"], labels),
        "pool_size_mean": macro_mean(pq["pool_size"], labels),
    }


def bootstrap_indices(n_groups, n_boot, seed):
    rng = np.random.default_rng(int(seed))
    return rng.integers(0, int(n_groups), size=(int(n_boot), int(n_groups)), dtype=np.int32)


def delta_with_ci(hybrid_group, dense_group, boot_idx):
    """Paired image-group bootstrap for hybrid minus dense parent, in raw proportion units."""
    out = {}
    for name in COMPARISON_METRICS:
        pk = COMPARISON_METRIC_MAP[name]
        delta = np.asarray(hybrid_group[pk], dtype=np.float64) - np.asarray(dense_group[pk], dtype=np.float64)
        draws = delta[boot_idx].mean(axis=1)
        out[name] = {
            "hybrid_minus_dense": float(delta.mean()),
            "ci_low": float(np.percentile(draws, CFG["bootstrap_ci"][0])),
            "ci_high": float(np.percentile(draws, CFG["bootstrap_ci"][1])),
            "n_groups": int(delta.size),
        }
    return out


def gate_from_delta(delta_record):
    """Apply the pre-frozen quality thresholds. Negative change means hybrid is worse."""
    d = delta_record
    eps = 1e-12
    r5_gain_pp = d["r@5"]["hybrid_minus_dense"] * 100.0
    r5_ci_low_pp = d["r@5"]["ci_low"] * 100.0
    r1_change_pp = d["r@1"]["hybrid_minus_dense"] * 100.0
    r1_degradation_pp = -r1_change_pp
    mrr200_change = d["mrr@200"]["hybrid_minus_dense"]
    mrr200_loss = -mrr200_change
    criteria = {
        "r5_point_gain_at_least_0_50pp": bool(r5_gain_pp >= CFG["gate_r5_gain_pp_min"] - eps),
        "r5_paired_ci_low_above_zero": bool(r5_ci_low_pp > CFG["gate_r5_ci_low_pp_strictly_gt"]),
        "r1_point_degradation_at_most_0_20pp": bool(r1_degradation_pp <= CFG["gate_r1_degradation_pp_max"] + eps),
        "mrr200_point_loss_at_most_0_002": bool(mrr200_loss <= CFG["gate_mrr200_loss_max"] + eps),
    }
    return {
        "sign_convention": "delta = hybrid - dense parent; positive R@5 is a gain, negative R@1 is a loss, positive MRR@200 loss is a degradation",
        "observed": {
            "r5_gain_pp": float(r5_gain_pp),
            "r5_ci_low_pp": float(r5_ci_low_pp),
            "r1_change_pp": float(r1_change_pp),
            "r1_degradation_pp": float(r1_degradation_pp),
            "mrr200_change": float(mrr200_change),
            "mrr200_loss": float(mrr200_loss),
        },
        "criteria": criteria,
        "quality_gate_pass": bool(all(criteria.values())),
        "latency_criterion_assessed": False,
    }


@torch.no_grad()
def dense_eval(embeddings, labels, query_chunk=256, topk=200):
    """Exact cosine ranking of all non-self caption rows, matching checkpoint 1.

    The diagonal is set to -inf before the stable descending argsort, so the
    query's own row is excluded before any top-k choice. Ties go to the lower
    caption row ID. Returns per-query metrics, the sorted top-k row IDs and
    the zero-based full-rank position of the first relevant caption.
    """
    if topk != 200:
        raise ValueError("This notebook's frozen candidate reporting depth is 200")
    if not torch.is_tensor(embeddings):
        embeddings = torch.as_tensor(embeddings)
    emb = F.normalize(embeddings.detach().float().cpu(), dim=1)
    if not bool(torch.isfinite(emb).all()):
        raise ValueError("non-finite embeddings")
    labels_np = np.asarray(labels)
    labels_t = torch.as_tensor(labels_np, dtype=torch.long)
    M = int(emb.shape[0])
    if M != len(labels_np) or M <= topk:
        raise ValueError("bad retrieval shapes")
    top_ids = torch.empty((M, topk), dtype=torch.long)
    first_pos = torch.empty(M, dtype=torch.long)
    pos = torch.arange(M)
    row_slots = torch.arange(query_chunk)
    for s in range(0, M, query_chunk):
        e = min(s + query_chunk, M)
        n = e - s
        sims = emb[s:e] @ emb.T
        sims[row_slots[:n], torch.arange(s, e)] = -float("inf")
        order = torch.argsort(sims, dim=1, descending=True, stable=True)
        top_ids[s:e] = order[:, :topk]
        rel = (labels_t[order] == labels_t[s:e, None]) & (order != torch.arange(s, e)[:, None])
        first_pos[s:e] = torch.where(rel, pos[None, :], torch.full((1, M), M, dtype=torch.long)).min(dim=1).values
    ranks = first_pos.numpy().astype(np.int64)
    top_np = top_ids.numpy().astype(np.int32)
    if (top_np == np.arange(M, dtype=np.int32)[:, None]).any():
        raise AssertionError("self leaked into dense top-k")
    if (ranks >= M - 1).any():
        raise AssertionError("every query must have at least one positive group sibling")
    rel_top = labels_np[top_np] == labels_np[:, None]
    first_in_top = np.where(rel_top.any(axis=1), rel_top.argmax(axis=1) + 1, 0).astype(np.int64)
    if not np.array_equal(first_in_top, np.where(ranks < topk, ranks + 1, 0)):
        raise AssertionError("top-k ranking and full ranking disagree")
    rank_one_based = ranks.astype(np.float64) + 1.0
    per_query = {
        "r1": (ranks == 0).astype(np.float64),
        "r5": (ranks < 5).astype(np.float64),
        "mrr_full": (1.0 / rank_one_based).astype(np.float64),
        "mrr200": np.where(ranks < 200, 1.0 / rank_one_based, 0.0).astype(np.float64),
        "pool_hit": rel_top.any(axis=1).astype(np.float64),
        "pool_hit100": rel_top[:, :100].any(axis=1).astype(np.float64),
        "pool_size": np.full(M, float(topk), dtype=np.float64),
    }
    return {"per_query": per_query, "top_ids": top_np, "ranks": ranks}


def deterministic_topk(scores, k):
    """Top-k indices under (-score, ascending doc_id); -inf entries are ignored.

    Unlike a bare argpartition slice, ties at the cutoff are resolved globally
    by ascending row ID, so the result is a prefix of the full ranking.
    """
    scores = np.asarray(scores)
    finite_count = int(np.isfinite(scores).sum())
    kk = min(int(k), finite_count)
    if kk <= 0:
        return np.empty(0, dtype=np.int64)
    if kk == scores.size:
        idx = np.arange(scores.size, dtype=np.int64)
    else:
        part = np.argpartition(-scores, kk - 1)[:kk]
        cutoff = scores[part].min()
        gt = np.flatnonzero(scores > cutoff)
        eq = np.flatnonzero(scores == cutoff)
        need = kk - len(gt)
        idx = np.concatenate([gt, eq[:need]]) if need > 0 else gt
    idx = idx.astype(np.int64)
    order = np.lexsort((idx, -scores[idx]))
    return idx[order]


def fuse(dense, lexical, self_id=None):
    """Equal-weight RRF, verbatim logic of retrieval-sprint/kit/rrf.py::fuse.

    Each arm contributes 1/(60 + rank) for its unique non-self IDs, stopping
    after 100 seen IDs. The returned order is by descending score and then
    ascending doc ID (the reference's deterministic tie rule).
    """
    scores = {}
    for ranking in (dense, lexical):
        seen = set()
        for doc in ranking:
            if doc == self_id or doc in seen:
                continue
            seen.add(doc)
            scores[doc] = scores.get(doc, 0.0) + 1 / (60 + len(seen))
            if len(seen) == 100:
                break
    return sorted(scores, key=lambda doc: (-scores[doc], doc))


# Local checks mirror the kit's own unit fixture plus the integer doc-ID tie rule.
assert fuse(["q", "a", "b", "b"], ["q", "c", "b"], "q") == ["b", "a", "c"]
assert len(fuse([str(i) for i in range(150)], [])) == 100
assert fuse([10, 3], [3, 10], 99) == [3, 10]
assert fuse([1, 2], [1, 2], 1) == [2]


def evaluate_hybrid(dense_top100, lexical_top100, labels):
    """Fuse the two fixed top-100 arms per query and compute shortlist metrics."""
    dense_top100 = np.asarray(dense_top100)
    lexical_top100 = np.asarray(lexical_top100)
    labels_np = np.asarray(labels)
    M = len(labels_np)
    if dense_top100.shape != (M, 100) or lexical_top100.shape != (M, 100):
        raise ValueError("each arm must supply exactly top-100 caption row IDs per query")
    own = np.arange(M, dtype=np.int64)[:, None]
    if (dense_top100 == own).any():
        raise AssertionError("dense top-100 contains a query's own row ID")
    if (lexical_top100 == own).any():
        raise AssertionError("lexical top-100 contains a query's own row ID")
    r1 = np.zeros(M, dtype=np.float64)
    r5 = np.zeros(M, dtype=np.float64)
    mrr200 = np.zeros(M, dtype=np.float64)
    pool_hit = np.zeros(M, dtype=np.float64)
    pool_hit100 = np.zeros(M, dtype=np.float64)
    pool_size = np.zeros(M, dtype=np.float64)
    for qi in range(M):
        dense_ids = dense_top100[qi].tolist()
        lexical_ids = lexical_top100[qi].tolist()
        if len(set(dense_ids)) != 100 or len(set(lexical_ids)) != 100:
            raise AssertionError("an arm contained duplicate candidate IDs")
        fused = fuse(dense_ids, lexical_ids, qi)
        if not fused or len(fused) > 200 or qi in fused:
            raise AssertionError("bad fused candidate list")
        arr = np.asarray(fused, dtype=np.int64)
        rel = labels_np[arr] == labels_np[qi]
        pool_size[qi] = float(len(fused))
        if rel.any():
            rank = int(rel.argmax()) + 1
            r1[qi] = 1.0 if rank == 1 else 0.0
            r5[qi] = 1.0 if rank <= 5 else 0.0
            mrr200[qi] = 1.0 / rank if rank <= 200 else 0.0
            pool_hit[qi] = 1.0
            pool_hit100[qi] = 1.0 if rank <= 100 else 0.0
    return {
        "r1": r1, "r5": r5,
        "mrr_full": mrr200.copy(),  # fused union is at most 200 candidates
        "mrr200": mrr200,
        "pool_hit": pool_hit, "pool_hit100": pool_hit100, "pool_size": pool_size,
    }


def register_system(key, meta, per_query):
    if key in PER_QUERY:
        raise KeyError(f"duplicate system key: {key}")
    for k in PQ_METRIC_KEYS:
        if k not in per_query:
            raise KeyError(f"missing per-query metric {k} for {key}")
        if len(per_query[k]) != len(test_labels):
            raise ValueError(f"bad per-query length for {key}/{k}")
    meta = dict(meta)
    meta["id"] = key
    PER_QUERY[key] = per_query
    SYSTEM_META[key] = meta
    GROUP_METRICS[key] = {k: group_means(per_query[k], test_labels) for k in PQ_METRIC_KEYS}
    SYSTEM_ORDER.append(key)
    return key


def average_group_metrics(keys):
    return {k: np.mean([GROUP_METRICS[key][k] for key in keys], axis=0) for k in PQ_METRIC_KEYS}


def add_hybrid_system(key, parent_key, dense_top_ids, display_name, family, role="primary"):
    t0 = time.time()
    pq = evaluate_hybrid(dense_top_ids[:, :100].astype(np.int32), LEXICAL_TOP100, test_labels)
    meta = {
        "display_name": display_name, "family": family, "kind": "hybrid", "role": role,
        "dense_parent": parent_key, "lexical_arm": "bm25",
        "candidate_pool_definition": "fused union of dense top-100 and BM25 top-100 (at most 200 candidates)",
        "rrf_k": 60, "rrf_weights": [1.0, 1.0], "rrf_tie_break": CFG["rrf_tie_break"],
    }
    register_system(key, meta, pq)
    m = summarize_per_query(pq, test_labels)
    print(f"  {key}: R@1 {m['r@1']:.4f} | R@5 {m['r@5']:.4f} | MRR@200 {m['mrr@200']:.4f} | "
          f"pool hit {m['candidate_pool_hit_rate']:.4f} | mean union {m['pool_size_mean']:.1f} | {time.time()-t0:.1f}s", flush=True)
    return float(time.time() - t0)


def system_record(key):
    p = PER_QUERY[key]
    out = dict(SYSTEM_META[key])
    out["metrics"] = summarize_per_query(p, test_labels)
    out["pool_size_stats"] = {
        "min": int(p["pool_size"].min()), "max": int(p["pool_size"].max()),
        "mean": float(p["pool_size"].mean()),
    }
    out["n_queries"] = int(len(p["r1"]))
    out["n_image_groups"] = int(len(np.unique(test_labels)))
    return out


def check_against_saved(saved, observed_metrics):
    obs = float(observed_metrics["r@1"])
    exp = float(saved["r@1"])
    return {
        "saved_r1": exp, "observed_r1": obs, "abs_delta_r1": float(abs(obs - exp)),
        "within_5e-6": bool(abs(obs - exp) <= CFG["replay_r1_tolerance"]),
        "saved_r5": float(saved["r@5"]), "observed_r5": float(observed_metrics["r@5"]),
        "abs_delta_r5": float(abs(float(observed_metrics["r@5"]) - float(saved["r@5"]))),
        "saved_mrr_full": float(saved["mrr"]), "observed_mrr_full": float(observed_metrics["mrr_full"]),
        "abs_delta_mrr_full": float(abs(float(observed_metrics["mrr_full"]) - float(saved["mrr"]))),
    }


# %% [markdown]
# ## BM25 top-100 candidates and lexical baseline
#
# `make_bm25` reproduces the existing baseline's analyzer and scoring exactly: lowercase `[a-z0-9]+` tokens, k1=1.5, b=0.75, float32 postings contributions. Ranking is made fully deterministic here by resolving all ties (including at the top-100 cutoff) in ascending caption row-ID order. The legacy saved BM25 helper used an argpartition top-5 slice whose cutoff ties were not globally ordered and named a top-5-truncated reciprocal-rank quantity `mrr`; this notebook reports proper deterministic BM25 full MRR and MRR@200 and does not use those legacy scalars as a replay target.

# %%
TOKEN_RE = re.compile(CFG["bm25_token_regex"])


def tokenize(s):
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
    return postings, df, avgdl


t_bm25 = time.time()
tokenized_test = [tokenize(x) for x in test_texts]
postings, term_df, avgdl = make_bm25(tokenized_test, CFG["bm25_k1"], CFG["bm25_b"])
query_postings = [[postings[t] for t in tok if t in postings] for tok in tokenized_test]

M = len(test_texts)
LEXICAL_TOP100 = np.empty((M, 100), dtype=np.int32)
bm25_pq = {
    "r1": np.zeros(M, dtype=np.float64), "r5": np.zeros(M, dtype=np.float64),
    "mrr_full": np.zeros(M, dtype=np.float64), "mrr200": np.zeros(M, dtype=np.float64),
    "pool_hit": np.zeros(M, dtype=np.float64), "pool_hit100": np.zeros(M, dtype=np.float64),
    "pool_size": np.full(M, 200.0, dtype=np.float64),
}
for qi in range(M):
    scores = np.zeros(M, dtype=np.float32)
    for ids, contrib in query_postings[qi]:
        scores[ids] += contrib
    scores[qi] = -np.inf
    top200 = deterministic_topk(scores, 200)
    if len(top200) != 200 or int(top200[0]) == qi:
        raise AssertionError("BM25 top-200 construction failed")
    LEXICAL_TOP100[qi] = top200[:100].astype(np.int32)
    rel_top = test_labels[top200] == test_labels[qi]
    first_top = int(rel_top.argmax()) + 1 if rel_top.any() else 0
    # First relevant caption in the full BM25 ranking under (score desc, row ID asc).
    relmask = test_labels == test_labels[qi]
    relmask[qi] = False
    rel_idx = np.flatnonzero(relmask)
    rel_scores = scores[rel_idx]
    best_score = rel_scores.max()
    best_doc = int(rel_idx[rel_scores == best_score].min())
    rank_full = 1 + int((scores > best_score).sum()) + int((scores[:best_doc] == best_score).sum())
    if first_top != (rank_full if rank_full <= 200 else 0):
        raise AssertionError("BM25 top-200 and full ranking disagree")
    bm25_pq["r1"][qi] = 1.0 if rank_full == 1 else 0.0
    bm25_pq["r5"][qi] = 1.0 if rank_full <= 5 else 0.0
    bm25_pq["mrr_full"][qi] = 1.0 / rank_full
    bm25_pq["mrr200"][qi] = 1.0 / rank_full if rank_full <= 200 else 0.0
    bm25_pq["pool_hit"][qi] = 1.0 if rel_top.any() else 0.0
    bm25_pq["pool_hit100"][qi] = 1.0 if rel_top[:100].any() else 0.0

register_system("bm25", {
    "display_name": "BM25 Okapi (k1=1.5, b=0.75)",
    "family": "bm25", "kind": "sparse_baseline", "role": "lexical_baseline",
    "candidate_pool_definition": "BM25 top-200; deterministic score-descending, caption-row-ID-ascending ranking",
}, bm25_pq)
RUNTIME["bm25_seconds"] = float(time.time() - t_bm25)
_bm25_sum = summarize_per_query(bm25_pq, test_labels)
print("BM25 baseline:", json.dumps(_bm25_sum, indent=2), flush=True)
print("Lexical top-100 candidates stored for RRF; self excluded before cutoff on every query.")

# %% [markdown]
# ## Frozen MiniLM recipe: deterministic replay of all three seeds
#
# The model class, loss, optimizer, schedule, stream, precision path and evaluation are copied from checkpoint 1. Only the in-training validation callbacks are omitted: they do not update weights or consume training RNG, and this notebook evaluates the final state on the fresh confirmation gallery. For each seed the hard check is `|replayed fresh R@1 − saved fresh R@1| <= 5e-6`; a mismatch aborts instead of producing unverified hybrid numbers.

# %%
def mean_pool(h, mask):
    mask = mask.unsqueeze(-1).float()
    return (h.float() * mask).sum(1) / mask.sum(1).clamp(min=1e-9)


class TextEncoder(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

    def forward(self, input_ids, attention_mask):
        o = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        return F.normalize(mean_pool(o.last_hidden_state, attention_mask), p=2, dim=-1)


def freeze_to_top(encoder, k):
    for p in encoder.backbone.parameters():
        p.requires_grad_(False)
    for layer in encoder.backbone.encoder.layer[-k:]:
        for p in layer.parameters():
            p.requires_grad_(True)
    n = sum(p.numel() for p in encoder.parameters() if p.requires_grad)
    if n <= 0:
        raise ValueError("no trainable parameters")
    return n


def info_nce(z_a, z_b, tau):
    B = z_a.size(0)
    zall = torch.cat([z_a, z_b], 0).float()
    logits = zall @ zall.T / tau
    logits = logits.masked_fill(torch.eye(2 * B, dtype=torch.bool, device=z_a.device), -float("inf"))
    labels = torch.cat([torch.arange(B, 2 * B, device=z_a.device), torch.arange(0, B, device=z_a.device)])
    return F.cross_entropy(logits, labels)


def group_stream(selected_ids, total_steps, batch_groups, seed):
    rng = np.random.default_rng(seed)
    sel = np.asarray(selected_ids, dtype=np.int64)
    for _ in range(total_steps):
        gs = sel[rng.choice(len(sel), size=batch_groups, replace=False)]
        anchors, targets = [], []
        for g in gs:
            block = groups[int(g)]
            i, j = rng.choice(len(block), size=2, replace=False)
            anchors.append(block[int(i)])
            targets.append(block[int(j)])
        yield anchors, targets


def embed_minilm(encoder, tokenizer, texts, batch_size=128, max_length=64):
    was = encoder.training
    encoder.eval()
    out = []
    try:
        with torch.no_grad():
            for s in range(0, len(texts), batch_size):
                tok = tokenizer(texts[s:s + batch_size], padding=True, truncation=True,
                                max_length=max_length, return_tensors="pt")
                z = encoder(tok["input_ids"].to(DEVICE), tok["attention_mask"].to(DEVICE))
                out.append(z.detach().float().cpu())
    finally:
        encoder.train(was)
    return torch.cat(out, 0)


def train_replay(seed, base_backbone):
    """One deterministic replay of the frozen checkpoint-1 contrastive-only seed."""
    seed_all(seed)
    online = TextEncoder(copy.deepcopy(base_backbone)).to(DEVICE)
    n_trainable = freeze_to_top(online, CFG["top_layers"])
    seed_all(seed)
    opt = torch.optim.AdamW(
        [p for p in online.parameters() if p.requires_grad],
        lr=CFG["encoder_lr"], weight_decay=CFG["weight_decay"],
    )
    total = CFG["total_steps"]
    warmup = max(1, round(CFG["warmup_fraction"] * total))

    def lr_lambda(s):
        if s < warmup:
            return (s + 1) / warmup
        p = (s - warmup) / max(1, total - warmup)
        return .5 * (1 + math.cos(math.pi * p))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    stream = group_stream(selected_train, total, CFG["batch_groups"], seed + 101)
    t0 = time.time()
    last_loss = None
    for step, (ta_txt, tb_txt) in enumerate(stream, 1):
        online.train()
        ta = tokenizer(ta_txt, padding=True, truncation=True, max_length=CFG["max_length"], return_tensors="pt")
        tb = tokenizer(tb_txt, padding=True, truncation=True, max_length=CFG["max_length"], return_tensors="pt")
        ids_a, mask_a = ta["input_ids"].to(DEVICE), ta["attention_mask"].to(DEVICE)
        ids_b, mask_b = tb["input_ids"].to(DEVICE), tb["attention_mask"].to(DEVICE)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            za = online(ids_a, mask_a)
            zb = online(ids_b, mask_b)
            loss = info_nce(za, zb, CFG["tau"])
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_([p for p in online.parameters() if p.requires_grad], CFG["grad_clip"])
        scaler.step(opt)
        scaler.update()
        sched.step()
        last_loss = float(loss.detach().item())
        if step % 100 == 0 or step == total:
            print(f"[seed {seed} replay] {step}/{total} NCE {last_loss:.4f} | {time.time()-t0:.1f}s", flush=True)
    return {"encoder": online, "n_trainable": int(n_trainable), "replay_seconds": float(time.time() - t0),
            "final_nce_loss": float(last_loss)}


REPRODUCTION = {
    "r1_tolerance_absolute": CFG["replay_r1_tolerance"],
    "hard_requirement": "All three contrastive seeds must reproduce saved fresh confirmation R@1 within 5e-6 before hybrid results are used.",
    "seed_replays": {},
    "reference_checks": {"informational_only": True, "results": {}},
}

tokenizer = AutoTokenizer.from_pretrained(CFG["model_name"], revision=CFG["model_revision"])
base_backbone = AutoModel.from_pretrained(CFG["model_name"], revision=CFG["model_revision"]).to(DEVICE).eval()

t0 = time.time()
baseline_encoder = TextEncoder(base_backbone).to(DEVICE)
base_emb = embed_minilm(baseline_encoder, tokenizer, test_texts, batch_size=CFG["minilm_eval_batch_size"], max_length=CFG["max_length"])
RUNTIME["minilm_pretrained_embed_seconds"] = float(time.time() - t0)
t0 = time.time()
base_dense = dense_eval(base_emb, test_labels)
RUNTIME["minilm_pretrained_dense_eval_seconds"] = float(time.time() - t0)
base_metrics = summarize_per_query(base_dense["per_query"], test_labels)
register_system("minilm_pretrained", {
    "display_name": "MiniLM-L6-v2 pretrained (dense)", "family": "minilm_pretrained",
    "kind": "dense_parent", "role": "reference_only", "seed": None,
    "candidate_pool_definition": "dense top-200 (exact cosine, self excluded before top-k)",
}, base_dense["per_query"])
REPRODUCTION["reference_checks"]["results"]["minilm_pretrained"] = check_against_saved(SAVED_CHECKPOINT1["baseline_test"], base_metrics)
print(f"MiniLM pretrained fresh: R@1 {base_metrics['r@1']:.7f} (saved {SAVED_CHECKPOINT1['baseline_test']['r@1']:.7f}) | "
      f"R@5 {base_metrics['r@5']:.4f} | MRR@200 {base_metrics['mrr@200']:.4f}", flush=True)
RUNTIME["rrf_minilm_pretrained_seconds"] = add_hybrid_system(
    "rrf_minilm_pretrained", "minilm_pretrained", base_dense["top_ids"],
    "BM25 + MiniLM pretrained RRF", "minilm_pretrained", role="reference_only",
)

for seed in CFG["seeds"]:
    print("=" * 70 + f" SEED {seed} " + "=" * 70, flush=True)
    run = train_replay(seed, base_backbone)
    online = run["encoder"]
    t0 = time.time()
    emb = embed_minilm(online, tokenizer, test_texts, batch_size=CFG["minilm_eval_batch_size"], max_length=CFG["max_length"])
    embed_seconds = float(time.time() - t0)
    t0 = time.time()
    dense = dense_eval(emb, test_labels)
    dense_eval_seconds = float(time.time() - t0)
    dense_metrics = summarize_per_query(dense["per_query"], test_labels)
    replay = check_against_saved(SAVED_CHECKPOINT1["seed_test"][str(seed)], dense_metrics)
    replay.update({
        "replay_seconds": float(run["replay_seconds"]), "embed_seconds": embed_seconds,
        "dense_eval_seconds": dense_eval_seconds, "trainable_parameters": int(run["n_trainable"]),
        "final_nce_loss": float(run["final_nce_loss"]),
    })
    REPRODUCTION["seed_replays"][str(seed)] = replay
    print(f"[seed {seed}] fresh R@1 {replay['observed_r1']:.7f} vs saved {replay['saved_r1']:.7f} | "
          f"|delta| {replay['abs_delta_r1']:.3e} | within 5e-6: {replay['within_5e-6']} | "
          f"R@5 {dense_metrics['r@5']:.4f} | MRR@200 {dense_metrics['mrr@200']:.4f}", flush=True)
    if not replay["within_5e-6"]:
        raise RuntimeError(
            f"Deterministic replay verification FAILED for seed {seed}: observed fresh R@1 {replay['observed_r1']:.9f} "
            f"vs saved {replay['saved_r1']:.9f} (|delta| {replay['abs_delta_r1']:.3e} > {CFG['replay_r1_tolerance']:.1e}). "
            "Use a Colab Tesla T4 runtime with the environment recorded in ENV_INFO; no hybrid result is reported from an unverified replay."
        )
    register_system(f"minilm_seed{seed}", {
        "display_name": f"MiniLM contrastive seed {seed} (dense)", "family": "minilm",
        "kind": "dense_parent", "role": "primary", "seed": int(seed),
        "candidate_pool_definition": "dense top-200 (exact cosine, self excluded before top-k)",
    }, dense["per_query"])
    REPRODUCTION["seed_replays"][str(seed)]["rrf_seconds"] = add_hybrid_system(
        f"rrf_minilm_seed{seed}", f"minilm_seed{seed}", dense["top_ids"],
        f"BM25 + MiniLM seed {seed} RRF", "minilm", role="primary",
    )
    del online, emb, dense, run
    gc.collect()
    torch.cuda.empty_cache()

if not all(v["within_5e-6"] for v in REPRODUCTION["seed_replays"].values()):
    raise RuntimeError("Not all three seed replays passed the frozen R@1 tolerance.")
print("All three contrastive seed replays matched saved fresh R@1 within 5e-6.", flush=True)
del base_backbone, tokenizer, baseline_encoder, base_emb, base_dense
gc.collect()
torch.cuda.empty_cache()

# %% [markdown]
# ## Qwen3-Embedding-0.6B native 1,024-d: load once, symmetric no-instruction embeddings
#
# The pinned Qwen revision is loaded once and used for the same 9,997 captions on both sides of retrieval (query and candidate are the same caption row). Padding is left, pooling is the last non-padding token, vectors are L2-normalized in FP32, and max_length is 64 to match checkpoint 1. No instruction is prepended. The saved native Qwen R@1 is reported as an informational reference check; the gate uses the observed dense and hybrid metrics.

# %%
def last_token_pool(h, attention_mask):
    left_padding = bool((attention_mask[:, -1].sum() == attention_mask.shape[0]).item())
    if left_padding:
        return h[:, -1]
    seq = attention_mask.sum(dim=1) - 1
    return h[torch.arange(h.shape[0], device=h.device), seq]


t_load = time.time()
qwen_tok = AutoTokenizer.from_pretrained(CFG["qwen_name"], revision=CFG["qwen_revision"])
qwen_tok.padding_side = "left"
if qwen_tok.padding_side != "left":
    raise ValueError("Qwen tokenizer padding side was not set to left")
try:
    qwen_model = AutoModel.from_pretrained(CFG["qwen_name"], revision=CFG["qwen_revision"], dtype=torch.float16).to(DEVICE).eval()
except TypeError:
    qwen_model = AutoModel.from_pretrained(CFG["qwen_name"], revision=CFG["qwen_revision"], torch_dtype=torch.float16).to(DEVICE).eval()
RUNTIME["qwen_load_seconds"] = float(time.time() - t_load)


@torch.no_grad()
def embed_qwen(texts, batch_size=32, max_length=64):
    out = []
    for s in range(0, len(texts), batch_size):
        tok = qwen_tok(texts[s:s + batch_size], padding=True, truncation=True,
                       max_length=max_length, return_tensors="pt").to(DEVICE)
        h = qwen_model(input_ids=tok["input_ids"], attention_mask=tok["attention_mask"]).last_hidden_state
        e = last_token_pool(h, tok["attention_mask"])
        out.append(F.normalize(e.float(), p=2, dim=-1).cpu())
    return torch.cat(out, 0)


t0 = time.time()
qemb = embed_qwen(test_texts, batch_size=CFG["qwen_batch_size"], max_length=CFG["qwen_max_length"])
RUNTIME["qwen_embed_seconds"] = float(time.time() - t0)
if tuple(qemb.shape) != (9997, CFG["qwen_embedding_dim"]):
    raise ValueError(f"Unexpected Qwen embedding shape: {tuple(qemb.shape)}")
t0 = time.time()
q_dense = dense_eval(qemb, test_labels)
RUNTIME["qwen_dense_eval_seconds"] = float(time.time() - t0)
q_metrics = summarize_per_query(q_dense["per_query"], test_labels)
register_system("qwen_native_1024d", {
    "display_name": "Qwen3-Embedding-0.6B native 1024-d (dense)", "family": "qwen_native_1024d",
    "kind": "dense_parent", "role": "primary", "seed": None,
    "qwen_revision": CFG["qwen_revision"], "embedding_dim": 1024,
    "candidate_pool_definition": "dense top-200 (exact cosine, self excluded before top-k)",
}, q_dense["per_query"])
REPRODUCTION["reference_checks"]["results"]["qwen_native_1024d"] = check_against_saved(
    SAVED_CHECKPOINT1["qwen_native_1024d"], q_metrics
)
print(f"Qwen native 1024-d fresh: R@1 {q_metrics['r@1']:.7f} (saved {SAVED_CHECKPOINT1['qwen_native_1024d']['r@1']:.7f}) | "
      f"R@5 {q_metrics['r@5']:.4f} | MRR@200 {q_metrics['mrr@200']:.4f} | embed {RUNTIME['qwen_embed_seconds']:.1f}s", flush=True)
RUNTIME["rrf_qwen_native_1024d_seconds"] = add_hybrid_system(
    "rrf_qwen_native_1024d", "qwen_native_1024d", q_dense["top_ids"],
    "BM25 + Qwen3-Embedding-0.6B native 1024-d RRF", "qwen_native_1024d", role="primary",
)
del qwen_model, qwen_tok, qemb, q_dense
gc.collect()
torch.cuda.empty_cache()

# %% [markdown]
# ## Paired image-group bootstrap and pre-frozen quality gates
#
# A single `(10000, 2000)` index matrix is drawn with `numpy.random.default_rng(1729).integers(0, 2000, ...)`. Each image group is resampled as a unit; the same resample is used for every metric and comparison. The MiniLM family gate uses the seed-averaged per-image paired delta: average the three per-seed hybrid-minus-dense deltas within each image first, then bootstrap those 2,000 averaged deltas. Per-seed rows are diagnostics; Qwen is gated separately. All thresholds are the pre-frozen constants in `CFG` and are never selected from these outcomes.

# %%
BOOT_IDX = bootstrap_indices(len(GROUP_IDS), CFG["bootstrap_resamples"], CFG["bootstrap_seed"])
if BOOT_IDX.shape != (10000, 2000) or BOOT_IDX.min() < 0 or BOOT_IDX.max() >= 2000:
    raise ValueError("unexpected bootstrap index matrix")
t_boot = time.time()

MINILM_DENSE_KEYS = [f"minilm_seed{s}" for s in CFG["seeds"]]
MINILM_HYBRID_KEYS = [f"rrf_minilm_seed{s}" for s in CFG["seeds"]]
MINILM_DENSE_AVG_GROUP = average_group_metrics(MINILM_DENSE_KEYS)
MINILM_HYBRID_AVG_GROUP = average_group_metrics(MINILM_HYBRID_KEYS)

COMPARISON_SPECS = [
    {"key": "minilm_seed42", "label": "MiniLM seed 42", "scope": "per_seed_diagnostic",
     "family": "minilm", "hybrid": "rrf_minilm_seed42", "dense_parent": "minilm_seed42"},
    {"key": "minilm_seed123", "label": "MiniLM seed 123", "scope": "per_seed_diagnostic",
     "family": "minilm", "hybrid": "rrf_minilm_seed123", "dense_parent": "minilm_seed123"},
    {"key": "minilm_seed456", "label": "MiniLM seed 456", "scope": "per_seed_diagnostic",
     "family": "minilm", "hybrid": "rrf_minilm_seed456", "dense_parent": "minilm_seed456"},
    {"key": "minilm_seed_average", "label": "MiniLM seed average (42/123/456)", "scope": "primary_family_gate",
     "family": "minilm", "hybrid": "minilm_seed_average_hybrid", "dense_parent": "minilm_seed_average_dense",
     "constituent_hybrids": MINILM_HYBRID_KEYS, "constituent_dense_parents": MINILM_DENSE_KEYS,
     "delta_definition": "mean over seeds 42,123,456 of the per-image hybrid-minus-dense delta; the seed-averaged per-image delta is then bootstrapped"},
    {"key": "qwen_native_1024d", "label": "Qwen3-Embedding-0.6B native 1024-d", "scope": "primary_family_gate",
     "family": "qwen_native_1024d", "hybrid": "rrf_qwen_native_1024d", "dense_parent": "qwen_native_1024d"},
    {"key": "minilm_pretrained_reference", "label": "MiniLM pretrained (reference)", "scope": "reference_only",
     "family": "minilm_pretrained", "hybrid": "rrf_minilm_pretrained", "dense_parent": "minilm_pretrained"},
]

COMPARISONS = {}
for spec in COMPARISON_SPECS:
    if spec["key"] == "minilm_seed_average":
        hybrid_group, dense_group = MINILM_HYBRID_AVG_GROUP, MINILM_DENSE_AVG_GROUP
    else:
        hybrid_group = GROUP_METRICS[spec["hybrid"]]
        dense_group = GROUP_METRICS[spec["dense_parent"]]
    delta_record = delta_with_ci(hybrid_group, dense_group, BOOT_IDX)
    COMPARISONS[spec["key"]] = {**spec, "delta": delta_record, "gate": gate_from_delta(delta_record)}
    d5, d1, dm = delta_record["r@5"], delta_record["r@1"], delta_record["mrr@200"]
    print(f"{spec['label']}: dR@5 {d5['hybrid_minus_dense']*100:+.3f} pp "
          f"[{d5['ci_low']*100:+.3f}, {d5['ci_high']*100:+.3f}] | "
          f"dR@1 {d1['hybrid_minus_dense']*100:+.3f} pp [{d1['ci_low']*100:+.3f}, {d1['ci_high']*100:+.3f}] | "
          f"dMRR@200 {dm['hybrid_minus_dense']:+.4f} [{dm['ci_low']:+.4f}, {dm['ci_high']:+.4f}] | "
          f"quality-only gate {COMPARISONS[spec['key']]['gate']['quality_gate_pass']}", flush=True)
RUNTIME["bootstrap_seconds"] = float(time.time() - t_boot)

GATE_DEFINITION = {
    "source": "retrieval-sprint/kit/README.md lines 36-38 and pre-frozen shortlist gates; never tuned on confirmation",
    "descriptive_only": True,
    "r5_gain_pp_min": CFG["gate_r5_gain_pp_min"],
    "r5_ci_low_pp_strictly_gt": CFG["gate_r5_ci_low_pp_strictly_gt"],
    "r1_degradation_pp_max": CFG["gate_r1_degradation_pp_max"],
    "mrr200_loss_max": CFG["gate_mrr200_loss_max"],
    "latency_extra_p95_ms_max": CFG["gate_latency_extra_p95_ms_max"],
    "quality_criteria": [
        "R@5 point gain >= 0.50 pp (hybrid minus dense parent)",
        "paired 95% bootstrap lower bound for the R@5 gain > 0",
        "R@1 point degradation <= 0.20 pp, i.e. hybrid R@1 minus dense R@1 >= -0.20 pp",
        "MRR@200 point loss <= 0.002, i.e. hybrid MRR@200 minus dense parent MRR@200 >= -0.002",
    ],
    "sign_convention": "delta = hybrid - dense parent. Positive R@5 is a gain; R@1 degradation and MRR@200 loss are the negatives of their deltas.",
    "latency_criterion_assessed_here": False,
    "latency_note": "The full shortlist gate includes at most 10 ms extra p95 within the total budget. Latency is not measured in this notebook, so no full shortlist gate pass is declared.",
    "minilm_gate_statistic": "seed-averaged paired per-image delta over seeds 42,123,456 (average the three paired deltas per image first)",
    "qwen_gate_statistic": "paired hybrid-minus-dense delta for Qwen3-Embedding-0.6B native 1024-d",
}
FAMILY_GATES = {
    "minilm": {
        "comparison_key": "minilm_seed_average", "scope": "primary_family_gate",
        "definition": "average the three paired per-image deltas for seeds 42,123,456 first, then bootstrap and apply the pre-frozen quality thresholds",
        "quality_gate_pass": COMPARISONS["minilm_seed_average"]["gate"]["quality_gate_pass"],
        "latency_criterion_assessed": False, "full_shortlist_gate_pass": None,
    },
    "qwen_native_1024d": {
        "comparison_key": "qwen_native_1024d", "scope": "primary_family_gate",
        "definition": "paired hybrid-minus-dense delta for Qwen3-Embedding-0.6B native 1024-d; bootstrap and apply the pre-frozen quality thresholds",
        "quality_gate_pass": COMPARISONS["qwen_native_1024d"]["gate"]["quality_gate_pass"],
        "latency_criterion_assessed": False, "full_shortlist_gate_pass": None,
    },
}
print("Bootstrap seconds:", round(RUNTIME["bootstrap_seconds"], 2), flush=True)
print("Family quality-only gates:", json.dumps({k: v["quality_gate_pass"] for k, v in FAMILY_GATES.items()}, indent=2), flush=True)

# %% [markdown]
# ## Limitations
#
# - **Descriptive, not confirmatory.** The 2,000-group confirmation gallery has already been examined in checkpoint 1. This fixed shortlist experiment cannot establish a new confirmatory result, and no threshold or fusion constant was tuned on it.
# - **COCO text retrieval is not the video-editor benchmark.** Relevance here is a different caption of the same image. These symmetric caption-retrieval numbers are not human-judged video-editor relevance; domain promotion needs locked, independent, human-judged data and the kit's domain gates.
# - **Model scope.** Qwen3-Embedding-0.6B is the native 1,024-d model evaluated symmetrically with no query instruction at max_length 64; instructed or differently truncated retrieval can differ. Only three MiniLM seeds and one pinned Qwen checkpoint are evaluated. Pretrained MiniLM and its hybrid are reference systems, not primary dense parents.
# - **Uncertainty scope.** The 95% intervals come only from 10,000 paired image-group bootstrap resamples (seed 1729). They describe image-group sampling variability for these fixed models, not all training, model or benchmark uncertainty. Per-seed diagnostics are not the MiniLM family gate; that gate uses the seed-averaged paired per-image delta.
# - **Latency is not measured.** The pre-frozen full shortlist gate also requires at most 10 ms extra p95 within the total latency budget. That criterion remains untested here, so quality-only outcomes never count as a full shortlist gate pass.
# - **Replay sensitivity.** Deterministic replay depends on the GPU and library versions. The notebook aborts unless all three saved fresh R@1 values reproduce within 5e-6; results belong only to the runtime recorded in the artifacts.
# - **Metric and tie scope.** The hybrid ranks only its fused union of at most 200 candidates, so its full MRR equals MRR@200 by construction; comparisons use dense top-200 MRR, with dense full MRR reported separately. Candidate-pool hit rate uses the fused union for hybrid and own top-200 for dense or BM25. Ties are resolved by ascending caption row ID. The legacy BM25 helper's top-5 `argpartition` tie behavior and top-5-truncated `mrr` field differ from the deterministic BM25 full-MRR recomputation here, so legacy BM25 scalars are not used as a replay target.
# - **No new variants.** No new model, hard-negative variant or fusion setting is trained or selected. Only the three frozen MiniLM replays and one frozen Qwen embedding pass run; arms that fail a quality gate are reference-only.
#
# ## Artifacts, JSON results, summary, zip and automatic download

# %%
RUNTIME["total_seconds_before_artifacts"] = float(time.time() - RUN_START)

config_record = copy.deepcopy(CFG)
config_record["data"] = DATA_STATS
config_record["environment"] = ENV_INFO
config_record["gate_definition"] = GATE_DEFINITION
config_record["saved_checkpoint1_reference"] = SAVED_CHECKPOINT1
(OUT_DIR / "config.json").write_text(json.dumps(config_record, indent=2), encoding="utf-8")

METRIC_DEFINITIONS = {
    "r@1": "macro over image groups of the per-query indicator that the first ranked caption is a different caption of the same image; dense/BM25 rank all 9,996 non-self rows, hybrid ranks its fused union (at most 200 candidates)",
    "r@5": "macro over image groups of whether any of the first five ranked captions is a different caption of the same image; dense/BM25 rank all non-self rows, hybrid ranks its fused union",
    "mrr_full": "macro over image groups of reciprocal rank of the first relevant caption in the system's full ranking; for hybrid this equals MRR@200 because the union has at most 200 candidates",
    "mrr@200": "reciprocal rank if the first relevant caption is at rank <= 200 else 0, macro over image groups; hybrid scores 0 if no positive is in the fused union; the dense parent uses its top-200 truncated ranking",
    "candidate_pool_hit_rate": "macro over image groups of the per-query indicator that at least one relevant caption is in the candidate pool: fused union for hybrid, top-200 of the system for dense or BM25",
    "ranked_pool_hit@100": "same hit indicator within the first 100 positions of the system's own ranking (for dense/BM25 this is top-100 recall; for hybrid it is the top-100 prefix of the fused ranking, not the whole candidate union)",
    "pool_size_mean": "macro mean of candidate-pool size: 200 for dense/BM25, fused-union length for hybrid",
}
METRICS_NOTE = [
    "Descriptive only: the fresh confirmation gallery was already examined in checkpoint 1; this is a fixed shortlist experiment, not a new confirmatory test.",
    "Primary MiniLM gate statistic: seed-averaged paired per-image delta over seeds 42,123,456 (average the three paired deltas per image first). Per-seed rows are diagnostics. Qwen is gated separately.",
    "Latency is not measured in this notebook. quality_gate_pass covers only the three pre-frozen quality criteria; no full shortlist gate pass is declared.",
    "BM25 is recomputed with deterministic descending-score, ascending-row-ID ties. The legacy BM25 helper's top-5-truncated MRR and its argpartition cutoff tie behavior are not used as a replay target, so legacy and current BM25 scalar values are not identical.",
    "RRF is the retrieval-sprint/kit/rrf.py reference logic applied to integer caption row-ID lists with equal weights and k=60; ties are broken by ascending row ID.",
    "Only the three frozen MiniLM seeds are replayed; Qwen is loaded once and embedded symmetrically without instruction. No new model or fusion constant is trained or selected here.",
]

SYSTEM_RECORDS = {key: system_record(key) for key in SYSTEM_ORDER}
metrics_record = {
    "status": CFG["profile"],
    "descriptive_only": True,
    "gallery_status": "fresh confirmation gallery from checkpoint 1; already examined before this hybrid run",
    "n_image_groups": int(len(GROUP_IDS)),
    "n_queries": int(len(test_labels)),
    "metric_definitions": METRIC_DEFINITIONS,
    "reproduction": REPRODUCTION,
    "systems": SYSTEM_RECORDS,
    "runtime_seconds": RUNTIME,
    "environment": ENV_INFO,
    "notes": METRICS_NOTE,
}
(OUT_DIR / "metrics.json").write_text(json.dumps(metrics_record, indent=2), encoding="utf-8")

# Per-query raw metrics (arrays are saved separately so the JSON stays readable).
npz_payload = {
    "group_labels": test_labels.astype(np.int16),
    "query_row_id": np.arange(len(test_labels), dtype=np.int32),
    "system_order": np.asarray(SYSTEM_ORDER),
}
for key in SYSTEM_ORDER:
    for m in PQ_METRIC_KEYS:
        npz_payload[f"{key}__{m}"] = PER_QUERY[key][m].astype(np.float32)
np.savez_compressed(OUT_DIR / "per_query_metrics.npz", **npz_payload)
with np.load(OUT_DIR / "per_query_metrics.npz", allow_pickle=False) as _z:
    if _z["query_row_id"].shape != (9997,) or len(_z["system_order"]) != len(SYSTEM_ORDER):
        raise AssertionError("per_query_metrics.npz failed its reload check")

# Per-image metrics (the paired bootstrap unit) in a plain CSV.
group_frame = {"image_group": GROUP_IDS.astype(np.int64), "n_captions": GROUP_COUNTS.astype(np.int64)}
for key in SYSTEM_ORDER:
    for m in PQ_METRIC_KEYS:
        group_frame[f"{key}__{m}"] = GROUP_METRICS[key][m]
pd.DataFrame(group_frame).to_csv(OUT_DIR / "per_group_metrics.csv", index=False)

ARTIFACT_NAMES = [
    "config.json", "metrics.json", "hybrid_results.json", "summary.md",
    "per_group_metrics.csv", "per_query_metrics.npz", "shortlist_comparison.png",
]
ZIP_NAME = "text-jepa-hybrid-eval-results.zip"
hybrid_record = {
    "status": CFG["profile"],
    "descriptive_only": True,
    "new_confirmatory_test": False,
    "experiment": CFG["experiment"],
    "data": {"n_image_groups": int(len(GROUP_IDS)), "n_queries": int(len(test_labels)),
             "checksums_sha256": DATA_SHA256},
    "system_metrics": {key: SYSTEM_RECORDS[key]["metrics"] for key in SYSTEM_ORDER},
    "bootstrap": {
        "unit": CFG["bootstrap_unit"], "resamples": CFG["bootstrap_resamples"],
        "seed": CFG["bootstrap_seed"], "ci_percentiles": CFG["bootstrap_ci"],
        "method": "paired image-group resampling with one shared integer index matrix; numpy.percentile default linear interpolation",
        "index_matrix_shape": [int(x) for x in BOOT_IDX.shape], "index_matrix_dtype": str(BOOT_IDX.dtype),
    },
    "gate_definition": GATE_DEFINITION,
    "comparisons": COMPARISONS,
    "family_gates": FAMILY_GATES,
    "primary_family_gate_keys": ["minilm_seed_average", "qwen_native_1024d"],
    "latency_gate": {
        "assessed": False, "criterion": "extra p95 latency <= 10 ms within the total budget",
        "reason": "quality-only COCO evaluation; latency is not measured in this notebook",
    },
    "full_shortlist_gate_pass": None,
    "full_shortlist_gate_status": "not_assessed_latency_missing",
    "full_shortlist_gate_note": "No full shortlist gate pass is declared: the pre-frozen latency criterion is not assessed here. quality_gate_pass covers only the three pre-frozen quality criteria.",
    "notes": METRICS_NOTE,
    "artifacts": ARTIFACT_NAMES + [ZIP_NAME],
}
(OUT_DIR / "hybrid_results.json").write_text(json.dumps(hybrid_record, indent=2), encoding="utf-8")

# %% [markdown]
# ## Compact summary for reading

# %%
def fmt_pp_ci(entry):
    return f"{entry['hybrid_minus_dense']*100:+.3f} pp [{entry['ci_low']*100:+.3f}, {entry['ci_high']*100:+.3f}]"


def fmt_mrr_ci(entry):
    return f"{entry['hybrid_minus_dense']:+.4f} [{entry['ci_low']:+.4f}, {entry['ci_high']:+.4f}]"


lines = [
    "# Fixed BM25 + dense RRF shortlist evaluation — descriptive results on the examined COCO confirmation gallery", "",
    "> **Descriptive only — not confirmatory.** The 2,000-group / 9,997-caption fresh confirmation gallery was already examined in checkpoint 1. "
    "Fusion constants and thresholds were frozen before this run and were not tuned. No new model variation was trained. "
    "The latency criterion of the full shortlist gate is not measured here.", "",
    "## Frozen protocol", "",
    "- **Gallery:** exact checkpoint-1 fresh confirmation set (`fresh_test`, seed 808 after excluding historical seed-45 test groups): 2,000 image groups, 9,997 captions. Selection/content SHA-256 checks passed. "
    "Relevance is a different caption of the same image; macro averages are over the 2,000 image groups.",
    "- **BM25:** lowercase regex `[a-z0-9]+`, k1=1.5, b=0.75; ranking ties resolved by ascending caption row ID. "
    "The legacy saved BM25 scalar row used different top-5 tie handling and a top-5-truncated field named `mrr`; it is not a replay target and is not directly comparable to the recomputed BM25 full MRR here.",
    "- **Dense parents:** deterministic replays of contrastive seeds 42, 123 and 456 on the same 40,000 selected training groups with the same 1,000-step recipe; and Qwen3-Embedding-0.6B native 1,024-d at pinned revision `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`. Pretrained MiniLM is an extra reference. "
    "MiniLM uses masked mean pooling and max_length 64; Qwen is loaded once and all 9,997 captions are embedded symmetrically with no instruction, left padding and last-token pooling at max_length 64.",
    "- **Candidates:** for every query caption, its own row ID is excluded before top-k. Each dense arm takes top-100 by exact FP32 cosine on L2-normalized embeddings (stable descending order, ascending row ID for ties). BM25 takes its deterministic top-100. Dense full ranking is over the 9,996 non-self captions; dense MRR@200 uses the top-200 truncation. "
    "Hybrid uses only its fused union (at most 200 candidates), so a missing positive gives reciprocal rank 0; its full MRR equals MRR@200.",
    "- **RRF:** `rrf.fuse(dense_ids, lexical_ids, self_id)` reference semantics, equal weights, contribution `1/(60 + rank)`, at most 100 unique IDs per arm, capped union of 200. Ties in fused score go to the ascending caption row ID. No fusion constant or threshold was tuned.",
    "- **Bootstrap:** 10,000 paired image-group resamples, seed 1729, shared index matrix, 2.5th/97.5th percentile intervals for hybrid minus dense parent. For MiniLM the family gate first averages the three paired per-image deltas within each image, then bootstraps those 2,000 seed-averaged deltas; per-seed rows are diagnostics. Qwen is separate.",
    f"- **Pre-frozen quality gates:** R@5 gain ≥ {CFG['gate_r5_gain_pp_min']:.2f} pp with paired 95% CI lower bound > 0; R@1 degradation ≤ {CFG['gate_r1_degradation_pp_max']:.2f} pp; MRR@200 loss ≤ {CFG['gate_mrr200_loss_max']:.3f}. "
    "The full shortlist gate also requires ≤ 10 ms extra p95, which is **not assessed here**; quality-only gate results therefore do not establish a full gate pass.", "",
    "## Raw per-system metrics", "",
    "Proportions, macro over 2,000 image groups. `Pool hit` is candidate-pool hit rate: fused union for hybrid arms, own top-200 for dense parents and BM25. "
    "`ranked_pool_hit@100` (in the JSON/CSV) is hit rate within the first 100 positions of the system's own ranking. For hybrid, `MRR (full)` equals `MRR@200` because the fused union has at most 200 candidates.", "",
    "| System | R@1 | R@5 | MRR@200 | MRR (full) | Pool hit | Mean pool size |",
    "|---|---:|---:|---:|---:|---:|---:|",
]
for key in SYSTEM_ORDER:
    rec = SYSTEM_RECORDS[key]
    m = rec["metrics"]
    lines.append(f"| {rec['display_name']} | {m['r@1']:.4f} | {m['r@5']:.4f} | {m['mrr@200']:.4f} | "
                 f"{m['mrr_full']:.4f} | {m['candidate_pool_hit_rate']:.4f} | {m['pool_size_mean']:.1f} |")

lines += ["", "## Paired comparisons and pre-frozen quality gates", "",
          "All deltas are **hybrid minus its dense parent**. R@1 and R@5 deltas are in percentage points (pp); MRR@200 deltas are raw. "
          "Brackets are 95% percentile intervals from 10,000 paired image-group bootstrap resamples (seed 1729). Negative R@1/MRR deltas mean the hybrid is worse.", "",
          "| Comparison | Scope | ΔR@5 pp (95% CI) | ΔR@1 pp (95% CI) | ΔMRR@200 (95% CI) | Quality-only gate |",
          "|---|---|---:|---:|---:|---|"]
for spec in COMPARISON_SPECS:
    rec = COMPARISONS[spec["key"]]
    d = rec["delta"]
    status = "PASS" if rec["gate"]["quality_gate_pass"] else "FAIL"
    lines.append(f"| {spec['label']} | {spec['scope'].replace('_', ' ')} | {fmt_pp_ci(d['r@5'])} | "
                 f"{fmt_pp_ci(d['r@1'])} | {fmt_mrr_ci(d['mrr@200'])} | {status} |")
lines += ["", "Quality-only gate criteria (all four must hold): "
          f"ΔR@5 point ≥ {CFG['gate_r5_gain_pp_min']:.2f} pp; ΔR@5 95% CI lower bound > 0; R@1 degradation ≤ {CFG['gate_r1_degradation_pp_max']:.2f} pp; "
          f"MRR@200 loss ≤ {CFG['gate_mrr200_loss_max']:.3f}. The latency criterion (extra p95 ≤ 10 ms) is not measured here, so **no full shortlist gate pass is declared**.", ""]
for key in ("minilm_seed_average", "qwen_native_1024d"):
    rec = COMPARISONS[key]
    g = rec["gate"]
    lines.append(f"- **{rec['label']} — primary family gate:** quality-only gate **{'PASS' if g['quality_gate_pass'] else 'FAIL'}** "
                 f"(ΔR@5 {g['observed']['r5_gain_pp']:+.3f} pp, CI low {g['observed']['r5_ci_low_pp']:+.3f} pp; "
                 f"R@1 degradation {g['observed']['r1_degradation_pp']:+.3f} pp; MRR@200 loss {g['observed']['mrr200_loss']:+.4f}).")
lines += ["- These are descriptive, previously examined-gallery results. An arm that fails the quality-only gate is reference-only; even a pass is not a full gate pass without the latency criterion and locks on independent human-judged domain data.", ""]

lines += ["## Deterministic replay checks", "",
          "| Seed | Saved fresh R@1 | Replayed fresh R@1 | Absolute delta | Within 5e-6 |",
          "|---|---:|---:|---:|---|"]
for seed in CFG["seeds"]:
    r = REPRODUCTION["seed_replays"][str(seed)]
    lines.append(f"| {seed} | {r['saved_r1']:.7f} | {r['observed_r1']:.7f} | {r['abs_delta_r1']:.2e} | {'PASS' if r['within_5e-6'] else 'FAIL'} |")
max_r5_delta = max(REPRODUCTION["seed_replays"][str(s)]["abs_delta_r5"] for s in CFG["seeds"])
max_mrr_delta = max(REPRODUCTION["seed_replays"][str(s)]["abs_delta_mrr_full"] for s in CFG["seeds"])
lines += ["", f"All three seed-replay R@1 checks are hard requirements and passed within {CFG['replay_r1_tolerance']:.1e}. "
          f"Replayed R@5 and full MRR max absolute deltas vs saved: R@5 {max_r5_delta:.2e}, full MRR {max_mrr_delta:.2e}."]
if max_r5_delta <= CFG["replay_r1_tolerance"] and max_mrr_delta <= CFG["replay_r1_tolerance"]:
    lines.append("The auxiliary R@5 and full-MRR replay deltas are also within the frozen 5e-6 tolerance.")
else:
    lines.append("The auxiliary R@5/full-MRR deltas exceed the frozen tolerance; the hard replay gate is fresh R@1, which passed. Interpret auxiliary metric reproduction with that caveat.")
for key, nice in (("minilm_pretrained", "MiniLM pretrained"), ("qwen_native_1024d", "Qwen3-Embedding-0.6B native 1024-d")):
    r = REPRODUCTION["reference_checks"]["results"].get(key)
    if r is not None:
        lines.append(f"- Informational reference check, {nice}: replayed R@1 {r['observed_r1']:.7f} vs saved {r['saved_r1']:.7f}; "
                     f"|delta| = {r['abs_delta_r1']:.2e} ({'within' if r['within_5e-6'] else 'outside'} 5e-6).")
lines += ["", "## Limitations", "",
          "- **Descriptive, not confirmatory.** The gallery has been examined and this is a fixed shortlist experiment on it. It cannot establish a new confirmatory claim, and no threshold or fusion constant was tuned here.",
          "- **COCO caption retrieval, not a video-editor benchmark.** Relevance is a different caption of the same image. These symmetric caption-retrieval numbers are not human-judged video-editor relevance; domain promotion requires locked, independent, human-judged data and the kit's domain gates.",
          "- **Model scope.** Qwen is the native 1,024-d model evaluated symmetrically with no query instruction at max_length 64; instructed or differently truncated retrieval can differ. Only three MiniLM seeds and one pinned Qwen checkpoint are evaluated. Pretrained MiniLM is a reference, not a primary dense parent.",
          "- **Uncertainty scope.** The 95% intervals come only from 10,000 paired image-group bootstrap resamples (seed 1729). They describe image-group sampling variability for these fixed models, not all training, model, or benchmark uncertainty; they are descriptive intervals.",
          "- **Latency not measured.** This notebook evaluates retrieval quality only. The pre-frozen full shortlist gate also requires at most 10 ms extra p95 within the total latency budget; that criterion (and a production latency budget) remains untested, so no full shortlist gate pass is claimed.",
          "- **Replay sensitivity.** Deterministic replay is sensitive to GPU and library versions. The notebook aborts unless all three saved fresh R@1 values reproduce within 5e-6; results belong only to the runtime recorded in `environment`/`config.json`.",
          "- **Metric scope.** Hybrid ranking covers only the fused union of at most 200 candidates. For hybrid, full MRR equals MRR@200 by construction; like-for-like comparisons therefore use dense top-200 MRR, while dense full MRR is reported separately. Candidate-pool hit rate uses the fused union for hybrid and own top-200 for dense/BM25; see metric definitions in `metrics.json`.",
          "- **Tie handling and legacy BM25.** Ties are resolved by ascending caption row ID, fixed before this run. The legacy BM25 helper's top-5 argpartition ties and its top-5-truncated `mrr` field differ, so legacy BM25 reference rows are not identical to the properly recomputed deterministic BM25 metrics here.",
          "- **No new variants.** No new model, hard-negative variant, or fusion setting is trained or selected. Only the three frozen MiniLM replays and one frozen Qwen embedding pass are run; failed arms are reference-only.", "",
          "## Files", "",
          f"- `{OUT_DIR}/config.json` — frozen inputs, data checksums, environment, gate definition, saved checkpoint-1 reference values.",
          f"- `{OUT_DIR}/metrics.json` — raw per-system metrics, reproduction checks, per-query/per-group metadata, runtime.",
          f"- `{OUT_DIR}/hybrid_results.json` — paired deltas, bootstrap intervals, per-comparison gates, family gates, latency status.",
          f"- `{OUT_DIR}/per_query_metrics.npz` — raw per-query metric arrays for every system plus query row IDs and group labels.",
          f"- `{OUT_DIR}/per_group_metrics.csv` — per-image metrics for every system (the paired bootstrap unit).",
          f"- `{OUT_DIR}/shortlist_comparison.png` — visual summary of primary systems and R@5 paired deltas.",
          f"- `{OUT_DIR}/{ZIP_NAME}` — zip of the artifacts above.", ""]
summary_text = "\n".join(lines).rstrip() + "\n"
(OUT_DIR / "summary.md").write_text(summary_text, encoding="utf-8")

# %% [markdown]
# ## Comparison figure and delivery

# %%
minilm_dense_m = {m: float(np.mean([SYSTEM_RECORDS[k]["metrics"][m] for k in MINILM_DENSE_KEYS])) for m in ("r@1", "r@5", "mrr@200")}
minilm_hybrid_m = {m: float(np.mean([SYSTEM_RECORDS[k]["metrics"][m] for k in MINILM_HYBRID_KEYS])) for m in ("r@1", "r@5", "mrr@200")}
q_dense_m = SYSTEM_RECORDS["qwen_native_1024d"]["metrics"]
q_hybrid_m = SYSTEM_RECORDS["rrf_qwen_native_1024d"]["metrics"]
bar_specs = [
    ("MiniLM seed-avg dense", minilm_dense_m, "#6b7280"),
    ("MiniLM seed-avg hybrid", minilm_hybrid_m, "#2563eb"),
    ("Qwen dense", q_dense_m, "#9ca3af"),
    ("Qwen hybrid", q_hybrid_m, "#dc2626"),
]
fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.9))
metric_keys = ["r@1", "r@5", "mrr@200"]
x = np.arange(len(metric_keys))
width = 0.2
for i, (label, m, color) in enumerate(bar_specs):
    vals = [float(m[k]) for k in metric_keys]
    bars = axes[0].bar(x + (i - 1.5) * width, vals, width, label=label, color=color)
    for b, v in zip(bars, vals):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, rotation=90)
axes[0].set_xticks(x, ["R@1", "R@5", "MRR@200"])
axes[0].set_ylim(0, min(1.05, max(float(np.max([v for _, m, _ in bar_specs for v in [m[k] for k in metric_keys]])) + 0.16, 0.2)))
axes[0].set_ylabel("Macro over 2,000 image groups")
axes[0].set_title("Primary dense parents vs fixed BM25+RRF hybrids")
axes[0].legend(fontsize=7.5, loc="upper left", ncol=2)
axes[0].grid(axis="y", alpha=0.3)

delta_keys = ["minilm_seed42", "minilm_seed123", "minilm_seed456", "minilm_seed_average", "qwen_native_1024d"]
delta_labels = [COMPARISONS[k]["label"].replace("MiniLM ", "MiniLM\n").replace(" (42/123/456)", "\n(seed avg)") for k in delta_keys]
ys = np.arange(len(delta_keys))
for yi, k in enumerate(delta_keys):
    e = COMPARISONS[k]["delta"]["r@5"]
    v = e["hybrid_minus_dense"] * 100.0
    lo, hi = e["ci_low"] * 100.0, e["ci_high"] * 100.0
    color = "#2563eb" if k.startswith("minilm") else "#dc2626"
    axes[1].errorbar([v], [yi], xerr=[[max(0.0, v - lo)], [max(0.0, hi - v)]], fmt="o", color=color, capsize=3)
    axes[1].text(v + 0.04, yi, f"{v:+.2f}", va="center", fontsize=8)
axes[1].axvline(0.0, color="black", linestyle=":", linewidth=1, label="no change")
axes[1].axvline(0.50, color="#b45309", linestyle="--", linewidth=1, label="frozen R@5 gain gate (+0.50 pp)")
axes[1].set_yticks(ys, delta_labels, fontsize=8)
axes[1].invert_yaxis()
axes[1].set_xlabel("Hybrid minus dense parent, R@5 (percentage points) with 95% paired bootstrap CI")
axes[1].set_title("R@5 paired delta and interval")
axes[1].legend(fontsize=7.5, loc="lower right")
axes[1].grid(axis="x", alpha=0.3)
fig.suptitle("Descriptive COCO confirmation-gallery shortlist evaluation — thresholds not tuned")
fig.tight_layout()
plot_path = OUT_DIR / "shortlist_comparison.png"
fig.savefig(plot_path, dpi=150, bbox_inches="tight")
plt.close(fig)
if Image is not None:
    display(Image(filename=str(plot_path)))

files_to_zip = [OUT_DIR / n for n in ARTIFACT_NAMES]
zip_path = OUT_DIR / ZIP_NAME
if not all(p.is_file() for p in files_to_zip):
    raise FileNotFoundError("one or more hybrid evaluation artifacts were not written")
with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for p in files_to_zip:
        zf.write(p, arcname=p.name)
with zipfile.ZipFile(zip_path) as zf:
    if set(zf.namelist()) != {p.name for p in files_to_zip}:
        raise AssertionError("zip contents do not match the artifact manifest")

print("\n" + "=" * 78 + "\n" + summary_text + "=" * 78)
for p in [*files_to_zip, zip_path]:
    print(f"  {p}  ({p.stat().st_size:,} bytes)")
try:
    from google.colab import files as colab_files
    colab_files.download(str(zip_path))
except Exception:
    print("Automatic browser download unavailable; retrieve the zip from the Colab file browser.")
if Markdown is not None:
    display(Markdown(summary_text))
print("TOTAL SECONDS", round(time.time() - RUN_START, 1))
