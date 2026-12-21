# %% [markdown]
# # text-jepa-mini follow-up — does JEPA add value beyond contrastive supervision?
#
# **What we learned in the first experiment.** JEPA-only fine-tuning of MiniLM (positive-view cosine prediction + an EMA target + a std barrier) scored *below* the untouched pretrained encoder on held-out same-image caption retrieval, at both one and three epochs. ChatGPT's diagnosis ranked **objective mismatch with retrieval** and **destructive fine-tuning of a strong encoder** as the leading explanations, and recommended a retrieval-aligned contrastive control before spending more compute on JEPA.
#
# **This follow-up asks a sharper question:** when caption supervision is directly aligned with retrieval, does adding a JEPA predictive auxiliary loss help — or is contrastive learning alone enough?
#
# **Three models are compared on exactly the same held-out test images:**
# 1. **Pretrained baseline** — untouched MiniLM.
# 2. **Contrastive-only** — MiniLM fine-tuned with symmetric InfoNCE on dynamic two-caption samples from distinct images.
# 3. **Contrastive + JEPA auxiliary** — the same contrastive objective on the same batches, plus `λ = 0.1` times a positive-view cosine prediction loss using a small predictor and an EMA target encoder. Primary comparison uses each arm's **online encoder**; the hybrid's EMA target is reported separately.
#
# **What is held more conservative.** Both fine-tuned arms train only the **top 2 transformer layers** at encoder LR `3e-6` (the predictor uses `3e-4`). Caption pairs are freshly sampled each step: 128 distinct image groups × 2 distinct captions per group = 256 captions in a 1000-step budget. The two arms see identical batches and encoder initialization.
#
# **Scope and limitations.** This is a follow-up, not a replacement of the original JEPA-only record. It is still a small, single-seed text-only experiment. MiniLM was already trained with contrastive learning on a large corpus that includes COCO captions, so even a gain over its weights would not show that a text-only model learned vision from scratch.

# %% [markdown]
# ## Setup and configuration
#
# Run on a Colab T4 GPU. The delivered setting is `QUICK_RUN = False` (main: 1,000 steps per arm). Use `QUICK_RUN = True` only for a tiny code-path check.

# %%
import importlib.util
import subprocess
import sys

for _package in ("transformers", "datasets"):
    if importlib.util.find_spec(_package) is None:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", _package])

import os
import gc
import json
import math
import random
import time
import copy
import platform
import contextlib
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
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

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

QUICK_RUN = False  # True = tiny smoke check; False = main follow-up


def build_profile(quick_run: bool) -> Dict[str, Any]:
    cfg: Dict[str, Any] = dict(
        profile="smoke" if quick_run else "main",
        seed=42,
        top_layers=2,
        encoder_lr=3e-6,
        predictor_lr=3e-4,
        weight_decay=0.01,
        warmup_fraction=0.10,
        grad_clip=1.0,
        tau=0.05,
        jepa_weight=0.10,
        ema_start=0.99,
        ema_end=0.999,
        max_length=64,
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
        dataset_name="sentence-transformers/coco-captions",
        dataset_revision="bd2601822b9af9a41656d678ffbd5c80d81e276a",
    )
    if quick_run:
        cfg.update(train_groups=512, batch_groups=16, total_steps=12, val_images=64, test_images=64,
                   eval_steps=[0, 4, 8, 12])
    else:
        cfg.update(train_groups=40_000, batch_groups=128, total_steps=1_000, val_images=512, test_images=2_000,
                   eval_steps=[0, 25, 50, 100, 200, 500, 1_000])
    return cfg


CONFIG = build_profile(QUICK_RUN)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if CONFIG["profile"] == "main" and DEVICE.type != "cuda":
    raise RuntimeError("The main follow-up needs a CUDA GPU. In Colab choose Runtime > Change runtime type > T4 GPU.")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass


seed_everything(CONFIG["seed"])
RUN_START = time.time()

BASE_DIR = Path("/content") if Path("/content").is_dir() else Path.cwd()
OUT_DIR = BASE_DIR / "text-jepa-followup-results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ENV_INFO = {
    "python": sys.version.split()[0],
    "torch": torch.__version__,
    "transformers": transformers.__version__,
    "datasets": datasets.__version__,
    "numpy": np.__version__,
    "pandas": pd.__version__,
    "platform": platform.platform(),
    "device": str(DEVICE),
    "cuda": torch.version.cuda,
    "gpu": torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else None,
    "gpu_vram_gb": (round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)
                    if DEVICE.type == "cuda" else None),
}

print("Python:", ENV_INFO["python"])
print("PyTorch:", ENV_INFO["torch"], "| transformers:", ENV_INFO["transformers"], "| datasets:", ENV_INFO["datasets"])
print("Device:", DEVICE, "| GPU:", ENV_INFO["gpu"], "| VRAM GB:", ENV_INFO["gpu_vram_gb"])
print("Mode:", CONFIG["profile"].upper(), "| QUICK_RUN =", QUICK_RUN)
print(json.dumps(CONFIG, indent=2))

# %% [markdown]
# ## Data: same image-disjoint benchmark as the original experiment
#
# We reconstruct caption cycles from consecutive rows (the pinned data has 82,796 cycles of lengths 1–6, not fixed five-row blocks), exclude the six singleton cycles, and reuse the same seeded group split. The 2,000 test groups and 512 validation groups are therefore exactly the same groups as in the original notebook, making the pretrained baseline directly comparable.

# %%
def normalize_caption(s: str) -> str:
    return " ".join(str(s).split())


def extract_caption_groups(ds) -> List[List[str]]:
    raw1 = ds["caption1"]
    raw2 = ds["caption2"]
    if len(raw1) != len(raw2):
        raise ValueError(f"caption1 has {len(raw1)} rows but caption2 has {len(raw2)}")
    n_rows = len(raw1)
    if n_rows == 0:
        raise ValueError("Expected a non-empty dataset")
    c1 = [normalize_caption(s) for s in raw1]
    c2 = [normalize_caption(s) for s in raw2]
    if any(len(s) == 0 for s in c1) or any(len(s) == 0 for s in c2):
        raise ValueError("Empty caption after whitespace normalization")
    groups: List[List[str]] = []
    start = 0
    while start < n_rows:
        first = c1[start]
        block = [first]
        link = c2[start]
        pos = start + 1
        while link != first:
            if pos >= n_rows:
                raise ValueError(f"Caption cycle starting at row {start} does not close before EOF")
            if c1[pos] != link:
                raise ValueError(
                    f"Caption cycle broken at row {pos}: caption1={c1[pos]!r}, previous caption2 points to {link!r}"
                )
            block.append(link)
            link = c2[pos]
            pos += 1
            if len(block) > 64:
                raise ValueError("Caption cycle exceeds 64 rows")
        groups.append(block)
        start = pos
    return groups


def split_groups(groups, seed: int = 42) -> Dict[str, np.ndarray]:
    n = len(groups)
    if n < 20:
        raise ValueError("Need at least 20 groups")
    perm = np.random.default_rng(seed).permutation(n)
    n_train = int(0.90 * n)
    n_val = int(0.05 * n)
    out = {
        "train": perm[:n_train].astype(np.int64),
        "val": perm[n_train:n_train + n_val].astype(np.int64),
        "test": perm[n_train + n_val:].astype(np.int64),
    }
    assert len(out["train"]) + len(out["val"]) + len(out["test"]) == n
    assert len(np.intersect1d(out["train"], out["val"])) == 0
    assert len(np.intersect1d(out["train"], out["test"])) == 0
    assert len(np.intersect1d(out["val"], out["test"])) == 0
    return out


def select_training_groups(train_ids, limit: int | None, seed: int) -> np.ndarray:
    arr = np.asarray(train_ids, dtype=np.int64)
    if limit is None:
        return arr.copy()
    if not (0 < limit <= len(arr)):
        raise ValueError(f"Training-group limit {limit} is outside 1..{len(arr)}")
    return np.random.default_rng(seed).choice(arr, size=limit, replace=False).astype(np.int64)


def select_eval_groups(ids, count: int, seed: int) -> np.ndarray:
    arr = np.asarray(ids, dtype=np.int64)
    if not (0 < count <= len(arr)):
        raise ValueError(f"Requested {count} evaluation images, but split has {len(arr)}")
    return np.sort(np.random.default_rng(seed).choice(arr, size=count, replace=False)).astype(np.int64)


def caption_pool(selected_ids, groups):
    texts: List[str] = []
    labels: List[int] = []
    for pos, g in enumerate(np.asarray(selected_ids, dtype=np.int64)):
        block = groups[int(g)]
        texts.extend(block)
        labels.extend([pos] * len(block))
    return texts, np.asarray(labels, dtype=np.int64)


def run_data_unit_tests() -> None:
    base_groups = [
        ["alpha one", "beta two", "gamma three", "delta four", "epsilon five"],
        ["one cat", "two cats", "three cats"],
        ["single caption"],
    ]
    valid = {
        "caption1": [c for g in base_groups for c in g],
        "caption2": [g[(j + 1) % len(g)] + (" " if j == len(g) - 1 else "")
                     for g in base_groups for j in range(len(g))],
    }
    assert extract_caption_groups(valid) == base_groups
    broken = dict(valid)
    broken["caption2"] = list(valid["caption2"])
    broken["caption2"][2] = "this breaks the cycle"
    try:
        extract_caption_groups(broken)
        raise AssertionError("cycle break was not rejected")
    except ValueError:
        pass
    short = {"caption1": valid["caption1"][1:], "caption2": valid["caption2"][1:]}
    try:
        extract_caption_groups(short)
        raise AssertionError("cycle missing its first caption was not rejected")
    except ValueError:
        pass
    print("PASS data-helper unit tests")


run_data_unit_tests()

_data_start = time.time()
ds = load_dataset(CONFIG["dataset_name"], name="pair", split="train", revision=CONFIG["dataset_revision"])
all_groups = extract_caption_groups(ds)
if len(ds) != 414_010 or len(all_groups) != 82_796:
    raise ValueError(f"Dataset structure changed: rows={len(ds)}, cycles={len(all_groups)}")
cycle_length_counts = dict(sorted(Counter(len(g) for g in all_groups).items()))
if cycle_length_counts != {1: 6, 2: 7, 3: 8, 4: 92, 5: 82_500, 6: 183}:
    raise ValueError(f"Unexpected caption-cycle length distribution: {cycle_length_counts}")
groups = [g for g in all_groups if len(g) >= 2]
assert len(groups) == 82_790
del all_groups, ds
gc.collect()

splits = split_groups(groups, seed=CONFIG["seed"])
selected_train = select_training_groups(splits["train"], CONFIG["train_groups"], CONFIG["seed"] + 1)
selected_val = select_eval_groups(splits["val"], CONFIG["val_images"], CONFIG["seed"] + 2)
selected_test = select_eval_groups(splits["test"], CONFIG["test_images"], CONFIG["seed"] + 3)
for a, b in ((splits["train"], splits["val"]), (splits["train"], splits["test"]), (splits["val"], splits["test"])):
    assert len(np.intersect1d(a, b)) == 0
assert len(np.intersect1d(selected_train, selected_val)) == len(np.intersect1d(selected_train, selected_test)) == 0
assert len(np.intersect1d(selected_val, selected_test)) == 0

val_texts, val_labels = caption_pool(selected_val, groups)
test_texts, test_labels = caption_pool(selected_test, groups)
DATA_STATS = {
    "rows": 414_010,
    "caption_cycles_found": 82_796,
    "caption_cycle_length_distribution": {str(k): int(v) for k, v in cycle_length_counts.items()},
    "eligible_image_groups": len(groups),
    "excluded_singleton_groups": 6,
    "split_groups": {k: int(len(v)) for k, v in splits.items()},
    "selected_train_groups": int(len(selected_train)),
    "validation_images": int(len(selected_val)),
    "test_images": int(len(selected_test)),
    "validation_captions": int(len(val_texts)),
    "test_captions": int(len(test_texts)),
    "load_seconds": round(time.time() - _data_start, 2),
}
print(json.dumps(DATA_STATS, indent=2))
print("PASS data invariants: same eligible groups and split seeds as the original experiment")

# %% [markdown]
# ## Evaluation: identical retrieval protocol
#
# Each caption in an evaluation subset queries all other captions in that subset. Other captions from the same image are relevant (`L - 1` when that image has `L` captions). Metrics are macro-averaged over image groups and compared with paired image-group bootstrap intervals (1,000 resamples).
#
# We additionally compute **retrieval geometry diagnostics** on the fixed test set: mean best-positive cosine, mean same-image cosine, mean random-negative cosine, hardest-negative cosine, retrieval margin (best positive minus hardest negative), positive-margin fraction, effective rank, top-10 singular-energy share, and mean pairwise cosine. These separate changes in raw encoder geometry from predictor-only gains.

# %%
def random_expected_metrics(group_sizes) -> Dict[str, float]:
    sizes = np.asarray(group_sizes, dtype=np.int64)
    if sizes.ndim != 1 or len(sizes) < 1 or np.any(sizes < 1):
        raise ValueError("group_sizes must be positive integers")
    total = int(sizes.sum())
    denom = total - 1
    k = min(5, denom)
    r1_by_group = (sizes - 1.0) / denom
    r5_by_group = np.array([1.0 - math.comb(total - int(L), k) / math.comb(denom, k) for L in sizes])
    return {"r@1": float(r1_by_group.mean()), "r@5": float(r5_by_group.mean())}


@torch.no_grad()
def retrieval_metrics(embeddings: torch.Tensor, group_labels, query_chunk: int = 512) -> Dict[str, Any]:
    if not torch.is_tensor(embeddings):
        embeddings = torch.as_tensor(embeddings)
    emb = F.normalize(embeddings.detach().float().cpu(), dim=1)
    labels = torch.as_tensor(np.asarray(group_labels), dtype=torch.long)
    M = emb.shape[0]
    if M != len(labels) or M < 2:
        raise ValueError("Bad evaluation shapes")
    k = min(5, M - 1)
    r1 = torch.empty(M, dtype=torch.float32)
    r5 = torch.empty(M, dtype=torch.float32)
    mrr = torch.empty(M, dtype=torch.float32)
    positions = torch.arange(M)
    for start in range(0, M, query_chunk):
        end = min(start + query_chunk, M)
        sims = emb[start:end] @ emb.T
        rows = torch.arange(end - start)
        sims[rows, torch.arange(start, end)] = -float("inf")
        order = torch.argsort(sims, dim=1, descending=True, stable=True)
        rel = (labels[order] == labels[start:end, None]) & (order != positions[start:end, None])
        first = torch.where(rel, positions[None, :], torch.full((1, M), M, dtype=torch.long)).min(dim=1).values
        mrr[start:end] = torch.where(first < M, 1.0 / (first.float() + 1.0), torch.zeros_like(first, dtype=torch.float32))
        r1[start:end] = rel[:, 0].float()
        r5[start:end] = rel[:, :k].any(dim=1).float()
    uniq, inv = np.unique(labels.numpy(), return_inverse=True)
    counts = np.bincount(inv).astype(np.float64)
    def per_group(v):
        return np.bincount(inv, weights=v.numpy().astype(np.float64), minlength=len(uniq)) / counts
    r1g, r5g, mrrg = per_group(r1), per_group(r5), per_group(mrr)
    chance = random_expected_metrics(counts)
    return {
        "r@1": float(r1g.mean()), "r@5": float(r5g.mean()), "mrr": float(mrrg.mean()),
        "random_r@1": float(chance["r@1"]), "random_r@5": float(chance["r@5"]),
        "n_images": int(len(uniq)), "n_queries": int(M),
        "r@1_per_group": r1g, "r@5_per_group": r5g, "mrr_per_group": mrrg,
        "_per_query": {"r@1": r1.numpy(), "r@5": r5.numpy(), "mrr": mrr.numpy()},
    }


def retrieval_bruteforce(emb, labels):
    E = np.asarray(emb, dtype=np.float64)
    E = E / np.linalg.norm(E, axis=1, keepdims=True)
    labels = np.asarray(labels)
    M = len(labels)
    r1, r5, mrr = [], [], []
    for q in range(M):
        cand = sorted(((float(E[q] @ E[j]), j) for j in range(M) if j != q), key=lambda t: (-t[0], t[1]))
        rel = [labels[j] == labels[q] for _, j in cand]
        r1.append(float(rel[0]))
        r5.append(float(any(rel[:5])))
        mrr.append(1.0 / (rel.index(True) + 1) if any(rel) else 0.0)
    return np.asarray(r1), np.asarray(r5), np.asarray(mrr)


def paired_group_bootstrap(a_metrics, b_metrics, n_boot: int = 1000, seed: int = 42):
    n = len(a_metrics["r@1_per_group"])
    if n == 0 or n != len(b_metrics["r@1_per_group"]):
        raise ValueError("Bootstrap inputs must have the same non-empty group count")
    idx = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))
    out = {}
    for metric in ("r@1", "r@5", "mrr"):
        a = np.asarray(a_metrics[f"{metric}_per_group"], dtype=np.float64)
        b = np.asarray(b_metrics[f"{metric}_per_group"], dtype=np.float64)
        d = a[idx].mean(axis=1) - b[idx].mean(axis=1)
        lo, hi = np.percentile(d, [2.5, 97.5])
        out[metric] = {"diff": float(a.mean() - b.mean()), "ci_low": float(lo), "ci_high": float(hi)}
    return out


def format_metrics_table(results):
    return pd.DataFrame([
        {"Model": name, "R@1": m["r@1"], "R@5": m["r@5"], "MRR": m["mrr"],
         "Test images": m["n_images"], "Queries": m["n_queries"]}
        for name, m in results.items()
    ])


def run_eval_unit_tests() -> None:
    rng = np.random.default_rng(0)
    lab = np.repeat(np.arange(4), 5)
    E = torch.tensor(rng.normal(size=(20, 8)), dtype=torch.float32)
    E[7] = E[2]; E[13] = E[2]
    a, b = retrieval_metrics(E, lab, 512), retrieval_metrics(E, lab, 2)
    br = retrieval_bruteforce(E.numpy(), lab)
    for i, metric in enumerate(("r@1", "r@5", "mrr")):
        assert np.allclose(a["_per_query"][metric], br[i], atol=1e-6)
        assert np.allclose(a["_per_query"][metric], b["_per_query"][metric], atol=1e-6)
        assert abs(a[metric] - a[f"{metric}_per_group"].mean()) < 1e-9
    Eo = torch.eye(8)[torch.tensor(np.repeat(np.arange(4), 5))] + torch.tensor(rng.normal(scale=1e-3, size=(20, 8)))
    o = retrieval_metrics(Eo, lab)
    assert o["r@1"] == o["r@5"] == o["mrr"] == 1.0
    Es = torch.zeros(3, 4); Es[0, 0] = 1; Es[2, 0] = 1; Es[1, 1] = 1
    s = retrieval_metrics(Es, [0, 0, 1])
    assert s["_per_query"]["r@1"][0] == 0 and abs(s["_per_query"]["mrr"][0] - 0.5) < 1e-6
    assert s["_per_query"]["mrr"][2] == 0.0
    c4 = random_expected_metrics([5, 5, 5, 5])
    assert abs(c4["r@1"] - 4 / 19) < 1e-12
    assert abs(c4["r@5"] - (1 - math.comb(15, 5) / math.comb(19, 5))) < 1e-12
    z0 = {f"{k}_per_group": np.zeros(50) for k in ("r@1", "r@5", "mrr")}
    z1 = {f"{k}_per_group": np.full(50, 0.1) for k in ("r@1", "r@5", "mrr")}
    r0, r1 = paired_group_bootstrap(z0, z0), paired_group_bootstrap(z1, z0)
    assert all(v["diff"] == 0 and v["ci_low"] == 0 and v["ci_high"] == 0 for v in r0.values())
    assert all(abs(v["diff"] - .1) < 1e-9 and abs(v["ci_low"] - .1) < 1e-9 and abs(v["ci_high"] - .1) < 1e-9 for v in r1.values())
    print("PASS evaluation unit tests: brute force/ties/chunking/self-exclusion/chance/bootstrap")


run_eval_unit_tests()

# %% [markdown]
# ## Encoder, predictor, EMA, and trainable-layer selection

# %%
def mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).float()
    return (last_hidden_state.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)


class TextEncoder(nn.Module):
    def __init__(self, backbone: nn.Module):
        super().__init__()
        self.backbone = backbone

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        return F.normalize(mean_pool(out.last_hidden_state, attention_mask), p=2, dim=-1)


class Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(384, 768), nn.GELU(), nn.Linear(768, 384))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x).float(), p=2, dim=-1)


def configure_top_layers(encoder: TextEncoder, top_layers: int) -> int:
    """Freeze embeddings and all lower layers; unfreeze only the top N BERT layers."""
    for p in encoder.backbone.parameters():
        p.requires_grad_(False)
    layers = encoder.backbone.encoder.layer
    for layer in layers[-int(top_layers):]:
        for p in layer.parameters():
            p.requires_grad_(True)
    n = sum(p.numel() for p in encoder.parameters() if p.requires_grad)
    if n == 0:
        raise RuntimeError("No trainable parameters after top-layer selection")
    return n


def ema_momentum(step: int, total_steps: int, start: float = 0.99, end: float = 0.999) -> float:
    frac = min(max(step / max(total_steps, 1), 0.0), 1.0)
    return float(end - (end - start) * 0.5 * (1.0 + math.cos(math.pi * frac)))


@torch.no_grad()
def update_ema(online: nn.Module, target: nn.Module, momentum: float) -> None:
    for tp, op in zip(target.parameters(), online.parameters()):
        tp.data.mul_(momentum).add_(op.data, alpha=1.0 - momentum)


@torch.no_grad()
def collapse_stats(z: torch.Tensor) -> Dict[str, float]:
    z_f = z.detach().float()
    std_mean = z_f.std(dim=0, unbiased=False).mean().item()
    S = torch.linalg.svdvals(z_f)
    probs = S ** 2 / (S ** 2).sum().clamp(min=1e-12)
    entropy = -(probs * probs.clamp(min=1e-12).log()).sum()
    z_norm = F.normalize(z_f, p=2, dim=-1)
    gram = z_norm @ z_norm.T
    B = gram.size(0)
    mean_cos = gram[~torch.eye(B, dtype=torch.bool, device=z.device)].mean().item() if B > 1 else 0.0
    return {"std_mean": float(std_mean), "effective_rank": float(math.exp(entropy.item())),
            "mean_pairwise_cos": float(mean_cos)}


def info_nce_loss(z_a: torch.Tensor, z_b: torch.Tensor, tau: float = 0.05) -> torch.Tensor:
    """Symmetric in-batch InfoNCE over 2B embeddings; positives are (i, i+B)."""
    B = z_a.size(0)
    z_all = torch.cat([z_a, z_b], dim=0).float()
    logits = (z_all @ z_all.T) / tau
    logits = logits.masked_fill(torch.eye(2 * B, dtype=torch.bool, device=z_a.device), -float("inf"))
    labels = torch.cat([torch.arange(B, 2 * B, device=z_a.device), torch.arange(0, B, device=z_a.device)])
    return F.cross_entropy(logits, labels)


def embed_texts(encoder, tokenizer, texts, batch_size=128, max_length=64, device=None):
    device = DEVICE if device is None else device
    was_training = encoder.training
    encoder.eval()
    outs = []
    try:
        with torch.no_grad():
            for start in range(0, len(texts), batch_size):
                tok = tokenizer(texts[start:start + batch_size], padding=True, truncation=True,
                                max_length=max_length, return_tensors="pt")
                z = encoder(input_ids=tok["input_ids"].to(device), attention_mask=tok["attention_mask"].to(device))
                outs.append(z.detach().float().cpu())
    finally:
        encoder.train(was_training)
    return torch.cat(outs, 0) if outs else torch.empty(0, 384)


def evaluate_encoder(encoder, tokenizer, texts, labels, device=None, batch_size=128):
    device = DEVICE if device is None else device
    emb = embed_texts(encoder, tokenizer, texts, batch_size=batch_size, max_length=CONFIG["max_length"], device=device)
    return retrieval_metrics(emb, labels)


@torch.no_grad()
def retrieval_geometry(embeddings, group_labels, query_chunk: int = 512) -> Dict[str, float]:
    """Direct geometry diagnostics: positive/negative cosines, margins, effective rank."""
    if not torch.is_tensor(embeddings):
        embeddings = torch.as_tensor(embeddings)
    emb = F.normalize(embeddings.detach().float().cpu(), dim=1)
    labels = torch.as_tensor(np.asarray(group_labels), dtype=torch.long)
    M = emb.size(0)
    pos_best = torch.empty(M); neg_best = torch.empty(M)
    same_sum = 0.0; same_count = 0; neg_sum = 0.0; neg_count = 0
    for start in range(0, M, query_chunk):
        end = min(start + query_chunk, M)
        sims = emb[start:end] @ emb.T
        rows = torch.arange(end - start)
        diag = torch.arange(start, end)
        same = labels[start:end, None] == labels[None, :]
        same[rows, diag] = False
        sims[rows, diag] = -float("inf")
        pos_best[start:end] = sims.masked_fill(~same, -float("inf")).max(1).values
        neg_best[start:end] = sims.masked_fill(same, -float("inf")).max(1).values
        same_sum += float(torch.where(same, sims, torch.zeros_like(sims)).sum())
        same_count += int(same.sum())
        neg_mask = (~same) & (sims != -float("inf"))
        neg_mask[rows, diag] = False
        neg_sum += float(torch.where(neg_mask, sims, torch.zeros_like(sims)).sum())
        neg_count += int(neg_mask.sum())
    margins = pos_best - neg_best
    X = emb.numpy().astype(np.float64)
    s = np.linalg.svd(X, full_matrices=False, compute_uv=False)
    energy = s ** 2
    share = energy / energy.sum()
    eff_rank = float(np.exp(-(share * np.log(np.clip(share, 1e-12, None))).sum()))
    top10 = float(np.sort(share)[-10:].sum())
    row_sum = emb.sum(0)
    mean_pairwise = float(((row_sum @ row_sum) - M) / (M * (M - 1)))
    margin_hit = (margins > 0).numpy().astype(np.float64)
    uniq, inv = np.unique(labels.numpy(), return_inverse=True)
    count_g = np.bincount(inv).astype(np.float64)
    macro_positive_margin = float((np.bincount(inv, weights=margin_hit) / count_g).mean())
    return {
        "mean_best_positive_cos": float(pos_best.mean()),
        "mean_same_image_cos": float(same_sum / same_count),
        "mean_random_negative_cos": float(neg_sum / neg_count),
        "mean_hardest_negative_cos": float(neg_best.mean()),
        "mean_margin": float(margins.mean()),
        "positive_margin_fraction": macro_positive_margin,
        "mean_pairwise_cos": mean_pairwise,
        "effective_rank": eff_rank,
        "top10_energy_share": top10,
    }


def evaluate_full(encoder, tokenizer, texts, labels, device=None, batch_size=128):
    device = DEVICE if device is None else device
    emb = embed_texts(encoder, tokenizer, texts, batch_size=batch_size, max_length=CONFIG["max_length"], device=device)
    return retrieval_metrics(emb, labels), retrieval_geometry(emb, labels)


def eval_callback(encoder, texts, labels):
    return evaluate_encoder(encoder, tokenizer, texts, labels, device=DEVICE, batch_size=128)


# %% [markdown]
# ## Dynamic group sampling and the two matched training arms
#
# For every optimizer step we sample `batch_groups` distinct training images without replacement within the batch, then sample **two distinct captions** from each image. This yields `2 × batch_groups` captions and covers caption pairs beyond the original fixed cycle edges.
#
# - **Contrastive-only:** symmetric InfoNCE over all 256 captions in the batch; each caption's partner is its only positive and the other 254 captions are negatives (`τ = 0.05`).
# - **Contrastive + JEPA:** the same InfoNCE loss plus `0.1 × mean(2 − 2·cos(predictor(z_a), z_b_EMA))` using an EMA target encoder and a 590k-parameter MLP predictor. The predictor is discarded at evaluation. Primary evaluation uses the online encoder for both arms; the hybrid's EMA target is reported separately.
#
# Both arms use identical sampled caption pairs, initialization, trainable top-2 layers, encoder LR `3e-6`, predictor LR `3e-4`, warmup/cosine schedule over the same 1,000 steps, and AdamW weight decay `0.01`.

# %%
def make_group_stream(selected_ids, groups, batch_groups: int, total_steps: int, seed: int):
    """Yield lists of anchor/target captions; two distinct captions per distinct group."""
    selected_ids = np.asarray(selected_ids, dtype=np.int64)
    rng = np.random.default_rng(seed)
    for _ in range(total_steps):
        positions = rng.choice(len(selected_ids), size=batch_groups, replace=False)
        anchors, targets = [], []
        for g in selected_ids[positions]:
            block = groups[int(g)]
            i, j = rng.choice(len(block), size=2, replace=False)
            anchors.append(block[int(i)])
            targets.append(block[int(j)])
        yield anchors, targets


def tokenize_batch(texts, tokenizer, max_length, device):
    tok = tokenizer(texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
    return tok["input_ids"].to(device), tok["attention_mask"].to(device)


def train_followup(arm: str, use_jepa: bool, config: Dict[str, Any], base_backbone: nn.Module, tokenizer,
                    groups, selected_train, val_texts, val_labels, device, eval_fn) -> Dict[str, Any]:
    seed = int(config["seed"])
    seed_everything(seed)
    online = TextEncoder(copy.deepcopy(base_backbone)).to(device)
    trainable = configure_top_layers(online, int(config["top_layers"]))
    print(f"[{arm}] trainable encoder parameters: {trainable:,} / {sum(p.numel() for p in online.parameters()):,}")
    target = None
    predictor = None
    if use_jepa:
        target = copy.deepcopy(online).to(device)
        target.requires_grad_(False)
        target.eval()
        predictor = Predictor().to(device)

    # Re-seed after model construction so both arms see the same dropout stream.
    seed_everything(seed)
    params = [{"params": [p for p in online.parameters() if p.requires_grad], "lr": config["encoder_lr"]}]
    if predictor is not None:
        params.append({"params": list(predictor.parameters()), "lr": config["predictor_lr"]})
    optimizer = torch.optim.AdamW(params, weight_decay=config["weight_decay"])
    total_steps = int(config["total_steps"])
    warmup_steps = max(1, round(config["warmup_fraction"] * total_steps))

    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    use_amp = device.type == "cuda"
    scaler = None
    if use_amp:
        try:
            scaler = torch.amp.GradScaler("cuda", enabled=True)
        except (TypeError, AttributeError):
            scaler = torch.cuda.amp.GradScaler(enabled=True)

    stream = make_group_stream(selected_train, groups, int(config["batch_groups"]), total_steps, seed + 101)
    eval_steps = sorted(set(int(x) for x in config["eval_steps"] if 0 <= int(x) <= total_steps))
    if 0 not in eval_steps:
        eval_steps.insert(0, 0)
    if total_steps not in eval_steps:
        eval_steps.append(total_steps)
    history: List[Dict[str, Any]] = []
    validation: List[Dict[str, Any]] = []
    start_time = time.time()
    print_every = max(1, total_steps // 10)

    with torch.no_grad():
        m0 = eval_fn(online, val_texts, val_labels)
    validation.append({"step": 0, "metrics": m0})
    print(f"[{arm}] validation step 0: R@1={m0['r@1']:.4f} R@5={m0['r@5']:.4f} MRR={m0['mrr']:.4f}")

    for step, (a_texts, b_texts) in enumerate(stream, start=1):
        online.train()
        if predictor is not None:
            predictor.train()
        if target is not None:
            target.eval()
        a_ids, a_mask = tokenize_batch(a_texts, tokenizer, config["max_length"], device)
        b_ids, b_mask = tokenize_batch(b_texts, tokenizer, config["max_length"], device)
        optimizer.zero_grad(set_to_none=True)
        amp_ctx = torch.autocast(device_type="cuda", dtype=torch.float16) if use_amp else contextlib.nullcontext()
        with amp_ctx:
            z_a = online(a_ids, a_mask)
            z_b = online(b_ids, b_mask)
            nce_loss = info_nce_loss(z_a, z_b, tau=float(config["tau"]))
            if use_jepa:
                with torch.no_grad():
                    z_target = target(b_ids, b_mask)
                pred = predictor(z_a)
                jepa_loss = (2.0 - 2.0 * F.cosine_similarity(pred.float(), z_target.float(), dim=-1)).mean()
                loss = nce_loss + float(config["jepa_weight"]) * jepa_loss
            else:
                jepa_loss = torch.tensor(0.0, device=device)
                loss = nce_loss

        lr_now = float(optimizer.param_groups[0]["lr"])
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(
                [p for p in online.parameters() if p.requires_grad] + (list(predictor.parameters()) if predictor else []),
                config["grad_clip"],
            )
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                [p for p in online.parameters() if p.requires_grad] + (list(predictor.parameters()) if predictor else []),
                config["grad_clip"],
            )
            optimizer.step()
        scheduler.step()
        mom = 0.0
        if use_jepa:
            mom = ema_momentum(step, total_steps, config["ema_start"], config["ema_end"])
            update_ema(online, target, mom)
        stats = collapse_stats(torch.cat([z_a.detach(), z_b.detach()], dim=0))
        history.append({
            "step": step, "nce_loss": float(nce_loss.detach().item()),
            "jepa_loss": float(jepa_loss.detach().item()), "loss": float(loss.detach().item()),
            "std_mean": stats["std_mean"], "effective_rank": stats["effective_rank"],
            "mean_pairwise_cos": stats["mean_pairwise_cos"],
            "grad_norm": float(grad_norm.item() if hasattr(grad_norm, "item") else grad_norm),
            "lr": lr_now, "ema_momentum": float(mom),
        })
        if step % print_every == 0 or step == total_steps:
            elapsed = time.time() - start_time
            eta = elapsed / step * (total_steps - step)
            print(f"[{arm}] step {step}/{total_steps} | NCE {history[-1]['nce_loss']:.4f} | "
                  f"JEPA {history[-1]['jepa_loss']:.4f} | loss {history[-1]['loss']:.4f} | "
                  f"std {stats['std_mean']:.4f} | erank {stats['effective_rank']:.1f} | {elapsed:.0f}s elapsed, ~{eta:.0f}s left")
        if step in eval_steps:
            mv = eval_fn(online, val_texts, val_labels)
            validation.append({"step": step, "metrics": mv})
            print(f"[{arm}] validation step {step}: R@1={mv['r@1']:.4f} R@5={mv['r@5']:.4f} MRR={mv['mrr']:.4f}")
            online.train()

    return {
        "arm": arm, "online_encoder": online, "target_encoder": target, "predictor": predictor,
        "history": history, "validation": validation, "runtime_seconds": float(time.time() - start_time),
        "steps": int(total_steps), "trainable_encoder_params": int(trainable),
    }


def run_contrastive_self_test(base_backbone, tokenizer, device, config):
    enc = TextEncoder(copy.deepcopy(base_backbone)).to(device)
    trainable = configure_top_layers(enc, 2)
    n_total = sum(p.numel() for p in enc.parameters())
    assert 0 < trainable < n_total
    for name, p in enc.backbone.named_parameters():
        should = any(name.startswith(f"encoder.layer.{i}.") for i in (enc.backbone.config.num_hidden_layers - 2, enc.backbone.config.num_hidden_layers - 1))
        assert bool(p.requires_grad) == should, name
    tok = tokenizer(["a dog runs", "a dog is running", "a red car"], padding=True, return_tensors="pt")
    with torch.no_grad():
        z = enc(tok["input_ids"].to(device), tok["attention_mask"].to(device))
    assert z.shape == (3, 384) and torch.allclose(z.norm(dim=-1), torch.ones(3, device=device), atol=1e-5)
    z_a = F.normalize(torch.randn(8, 384, device=device), dim=-1)
    z_b = z_a.clone()
    loss_same = info_nce_loss(z_a, z_b, 0.05)
    assert torch.isfinite(loss_same)
    z_rand = F.normalize(torch.randn(8, 384, device=device), dim=-1)
    loss_rand = info_nce_loss(z_a, z_rand, 0.05)
    assert loss_same < loss_rand
    print(f"PASS contrastive self-test: trainable={trainable:,}/{n_total:,}; NCE(same)={loss_same.item():.3f} < NCE(random)={loss_rand.item():.3f}")


# %% [markdown]
# ## Load the pretrained encoder, run self-tests, and evaluate the baseline

# %%
tokenizer = AutoTokenizer.from_pretrained(CONFIG["model_name"], revision=CONFIG["model_revision"])
base_backbone = AutoModel.from_pretrained(CONFIG["model_name"], revision=CONFIG["model_revision"]).to(DEVICE)
base_backbone.eval()
print(f"Pretrained encoder parameters: {sum(p.numel() for p in base_backbone.parameters()):,}")
run_contrastive_self_test(base_backbone, tokenizer, DEVICE, CONFIG)

baseline_encoder = TextEncoder(base_backbone).to(DEVICE)
baseline_val_metrics = eval_callback(baseline_encoder, val_texts, val_labels)
baseline_test_metrics, baseline_geometry = evaluate_full(baseline_encoder, tokenizer, test_texts, test_labels)
print(f"Pretrained baseline test: R@1={baseline_test_metrics['r@1']:.4f} R@5={baseline_test_metrics['r@5']:.4f} MRR={baseline_test_metrics['mrr']:.4f}")
print("Test random chance:", random_expected_metrics(np.bincount(test_labels)))
print("Baseline geometry:", json.dumps(baseline_geometry, indent=2))

# %% [markdown]
# ## Run the two matched fine-tuning arms
#
# Both arms see the same dynamic 128-group × 2-caption batches for 1,000 steps. The first arm is the contrastive-only control. The second adds the JEPA auxiliary loss. In smoke mode all numbers are only a code-path validation.

# %%
print("=" * 78)
print(f"Follow-up: {CONFIG['profile'].upper()} | {CONFIG['total_steps']} steps/arm | {CONFIG['batch_groups']} groups x 2 captions/step")
print("=" * 78)

contrastive_run = train_followup(
    "contrastive-only", False, CONFIG, base_backbone, tokenizer, groups, selected_train,
    val_texts, val_labels, DEVICE, eval_callback,
)
contrastive_test_metrics, contrastive_geometry = evaluate_full(
    contrastive_run["online_encoder"], tokenizer, test_texts, test_labels
)
contrastive_history = contrastive_run["history"]
contrastive_validation = contrastive_run["validation"]
contrastive_runtime = contrastive_run["runtime_seconds"]
print(f"Contrastive-only test: R@1={contrastive_test_metrics['r@1']:.4f} R@5={contrastive_test_metrics['r@5']:.4f} "
      f"MRR={contrastive_test_metrics['mrr']:.4f} | {contrastive_runtime:.1f}s")
del contrastive_run
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

hybrid_run = train_followup(
    "contrastive+jepa", True, CONFIG, base_backbone, tokenizer, groups, selected_train,
    val_texts, val_labels, DEVICE, eval_callback,
)
hybrid_test_metrics, hybrid_geometry = evaluate_full(
    hybrid_run["online_encoder"], tokenizer, test_texts, test_labels
)
hybrid_ema_test_metrics, hybrid_ema_geometry = evaluate_full(
    hybrid_run["target_encoder"], tokenizer, test_texts, test_labels
)
hybrid_history = hybrid_run["history"]
hybrid_validation = hybrid_run["validation"]
hybrid_runtime = hybrid_run["runtime_seconds"]
print(f"Contrastive+JEPA online test: R@1={hybrid_test_metrics['r@1']:.4f} R@5={hybrid_test_metrics['r@5']:.4f} "
      f"MRR={hybrid_test_metrics['mrr']:.4f} | {hybrid_runtime:.1f}s")
print(f"Contrastive+JEPA EMA test:    R@1={hybrid_ema_test_metrics['r@1']:.4f} R@5={hybrid_ema_test_metrics['r@5']:.4f} "
      f"MRR={hybrid_ema_test_metrics['mrr']:.4f}")
del hybrid_run
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

# %% [markdown]
# ## Results, bootstrap comparisons, and retrieval geometry

# %%
MODEL_RESULTS = {
    "Pretrained baseline": baseline_test_metrics,
    "Contrastive-only": contrastive_test_metrics,
    "Contrastive + JEPA (online)": hybrid_test_metrics,
    "Contrastive + JEPA (EMA target)": hybrid_ema_test_metrics,
}
GEOMETRIES = {
    "Pretrained baseline": baseline_geometry,
    "Contrastive-only": contrastive_geometry,
    "Contrastive + JEPA (online)": hybrid_geometry,
    "Contrastive + JEPA (EMA target)": hybrid_ema_geometry,
}
results_df = format_metrics_table(MODEL_RESULTS)
print(results_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

boot_c_vs_b = paired_group_bootstrap(contrastive_test_metrics, baseline_test_metrics, n_boot=1000, seed=42)
boot_h_vs_c = paired_group_bootstrap(hybrid_test_metrics, contrastive_test_metrics, n_boot=1000, seed=42)
boot_he_vs_c = paired_group_bootstrap(hybrid_ema_test_metrics, contrastive_test_metrics, n_boot=1000, seed=42)
boots = {"contrastive_minus_baseline": boot_c_vs_b, "hybrid_online_minus_contrastive": boot_h_vs_c,
         "hybrid_ema_minus_contrastive": boot_he_vs_c}

def print_boot(title, boot):
    print("\n" + title)
    for m in ("r@1", "r@5", "mrr"):
        v = boot[m]
        print(f"  {m.upper():>3}: {v['diff']*100:+.2f} pp | 95% CI [{v['ci_low']*100:+.2f}, {v['ci_high']*100:+.2f}] pp")

print_boot("Contrastive-only minus pretrained baseline:", boot_c_vs_b)
print_boot("Contrastive+JEPA online minus contrastive-only:", boot_h_vs_c)
print_boot("Contrastive+JEPA EMA target minus contrastive-only:", boot_he_vs_c)

geo_rows = []
for name, g in GEOMETRIES.items():
    geo_rows.append({"Model": name, **g})
geo_df = pd.DataFrame(geo_rows)
print("\nRetrieval geometry on the fixed test set:")
print(geo_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

# %% [markdown]
# ## Validation curves and training diagnostics

# %%
def _smooth(values, window):
    return pd.Series(values).rolling(window=max(1, window), min_periods=1).mean().to_numpy()

validation_rows = []
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
for ax, metric, title in zip(axes, ("r@1", "r@5"), ("Validation R@1", "Validation R@5")):
    for label, records, color in (("Contrastive-only", contrastive_validation, "#2563eb"),
                                  ("Contrastive + JEPA (online)", hybrid_validation, "#dc2626")):
        xs = [r["step"] for r in records]
        ys = [r["metrics"][metric] for r in records]
        ax.plot(xs, ys, marker="o", label=label, color=color, linewidth=2)
    ax.axhline(baseline_val_metrics[metric], color="#6b7280", linestyle="--", label="Pretrained baseline")
    ax.set_xlabel("Optimizer step")
    ax.set_ylabel(metric.upper())
    ax.set_title(f"{title} — fixed 512-image validation set")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
fig.suptitle(f"Follow-up validation curves — {CONFIG['profile']} profile")
fig.tight_layout()
validation_plot_path = OUT_DIR / "validation_curves.png"
fig.savefig(validation_plot_path, dpi=150, bbox_inches="tight")
plt.close(fig)

training_rows = []
for label, hist in (("Contrastive-only", contrastive_history), ("Contrastive+JEPA", hybrid_history)):
    for rec in hist:
        training_rows.append({"run": label, **rec})
train_df = pd.DataFrame(training_rows)
fig, axes = plt.subplots(1, 4, figsize=(19, 4.4))
for ax, col, title in zip(axes, ("nce_loss", "std_mean", "effective_rank", "mean_pairwise_cos"),
                          ("InfoNCE loss", "Mean per-dim std", "Effective rank", "Mean pairwise cosine")):
    for run, color in (("Contrastive-only", "#2563eb"), ("Contrastive+JEPA", "#dc2626")):
        sub = train_df[train_df["run"] == run].sort_values("step")
        w = max(1, min(51, len(sub) // 8 or 1))
        ax.plot(sub["step"], sub[col], alpha=0.2, color=color)
        ax.plot(sub["step"], _smooth(sub[col].to_numpy(), w), color=color, label=run, linewidth=1.8)
    ax.set_title(title)
    ax.set_xlabel("Step")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
fig.suptitle(f"Follow-up training diagnostics — {CONFIG['profile']} profile")
fig.tight_layout()
diagnostics_plot_path = OUT_DIR / "training_diagnostics.png"
fig.savefig(diagnostics_plot_path, dpi=150, bbox_inches="tight")
plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(14, 4.3))
short_names = ["Pretrained\nbaseline", "Contrastive\nonly", "Contrastive\n+ JEPA"]
colors = ["#6b7280", "#2563eb", "#dc2626"]
for ax, metric in zip(axes, ("r@1", "r@5", "mrr")):
    vals = [MODEL_RESULTS[n][metric] for n in ("Pretrained baseline", "Contrastive-only", "Contrastive + JEPA (online)")]
    bars = ax.bar(short_names, vals, color=colors)
    ax.set_title(metric.upper())
    ax.set_ylim(0.0, min(1.18, max(0.10, max(vals) * 1.15 + 0.02)))
    ax.grid(axis="y", alpha=0.3)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + ax.get_ylim()[1] * 0.02,
                f"{val:.3f}", ha="center", va="bottom", fontsize=9)
fig.suptitle(f"Follow-up held-out test retrieval — {baseline_test_metrics['n_images']} images / {baseline_test_metrics['n_queries']} captions")
fig.tight_layout()
comparison_plot_path = OUT_DIR / "retrieval_comparison.png"
fig.savefig(comparison_plot_path, dpi=150, bbox_inches="tight")
plt.close(fig)

for p in (validation_plot_path, diagnostics_plot_path, comparison_plot_path):
    print("Saved plot:", p)
    if Image is not None:
        display(Image(filename=str(p)))

# %% [markdown]
# ## Summary and saved artifacts

# %%
def _scalar(x):
    return {k: (float(v) if isinstance(v, (float, np.floating)) else int(v) if isinstance(v, (int, np.integer)) else v)
            for k, v in x.items() if not isinstance(v, (np.ndarray, dict)) and not k.startswith("_")}

def _fmt_pp(x): return f"{x * 100:+.2f} pp"
def _ci(entry): return f"{_fmt_pp(entry['diff'])} (95% CI {_fmt_pp(entry['ci_low'])} to {_fmt_pp(entry['ci_high'])})"
def _effect(entry):
    if entry["ci_low"] > 0: return "improved"
    if entry["ci_high"] < 0: return "worsened"
    return "no clear difference"

def _outcome_line(label, boot):
    return (f"{label}: R@1 {_ci(boot['r@1'])} → {_effect(boot['r@1'])}; "
            f"R@5 {_ci(boot['r@5'])} → {_effect(boot['r@5'])}; MRR {_ci(boot['mrr'])} → {_effect(boot['mrr'])}.")

training_log_path = OUT_DIR / "training_log.csv"
train_df.to_csv(training_log_path, index=False)
config_record = json.loads(json.dumps(CONFIG))
config_record["data"] = DATA_STATS
config_record["environment"] = ENV_INFO
config_record["jepa_weight"] = float(CONFIG["jepa_weight"])
(OUT_DIR / "config.json").write_text(json.dumps(config_record, indent=2), encoding="utf-8")

metrics_record = {
    "profile": CONFIG["profile"], "quick_run": bool(CONFIG["profile"] == "smoke"), "data": DATA_STATS,
    "test": {k: _scalar(v) for k, v in MODEL_RESULTS.items()},
    "geometry": GEOMETRIES,
    "bootstrap": boots,
    "baseline_validation": _scalar(baseline_val_metrics),
    "validation_history": {
        "contrastive-only": [{"step": int(r["step"]), "metrics": _scalar(r["metrics"])} for r in contrastive_validation],
        "contrastive+jepa": [{"step": int(r["step"]), "metrics": _scalar(r["metrics"])} for r in hybrid_validation],
    },
    "runtime_seconds": {"contrastive_only": float(contrastive_runtime), "contrastive_jepa": float(hybrid_runtime),
                        "total_notebook_so_far": float(time.time() - RUN_START)},
}
(OUT_DIR / "metrics.json").write_text(json.dumps(metrics_record, indent=2), encoding="utf-8")

lines = []
if CONFIG["profile"] == "smoke":
    lines += ["> **SMOKE ONLY — NOT A SCIENTIFIC RESULT.** This tiny run checks the code path.", ""]
lines += [
    "# text-jepa follow-up — contrastive-only vs contrastive + JEPA auxiliary",
    "",
    "## Question",
    "When caption supervision is aligned with retrieval using InfoNCE, does adding a JEPA positive-view predictive auxiliary loss improve MiniLM over a matched contrastive-only fine-tune?",
    "",
    "## Setup",
    f"- Same variable-length caption cycles and group split as the original experiment: 82,796 cycles → 82,790 eligible groups (six singletons excluded); 74,511 / 4,139 / 4,140 train/val/test groups.",
    f"- Training: {CONFIG['total_steps']} steps per arm; each step samples {CONFIG['batch_groups']} distinct image groups and 2 distinct captions per group ({2*CONFIG['batch_groups']} captions; {2*CONFIG['batch_groups']-1} candidates per anchor, 1 positive and {2*CONFIG['batch_groups']-2} negatives).",
    f"- Conservative fine-tuning: top {CONFIG['top_layers']} transformer layers trainable, lower layers and embeddings frozen; encoder LR {CONFIG['encoder_lr']:.0e}; predictor LR {CONFIG['predictor_lr']:.0e}; weight decay {CONFIG['weight_decay']}; warmup {CONFIG['warmup_fraction']*100:.0f}% then cosine decay; grad clip {CONFIG['grad_clip']}; FP16 autocast on CUDA.",
    f"- Contrastive: symmetric InfoNCE over {2*CONFIG['batch_groups']} captions, temperature τ={CONFIG['tau']}. Hybrid adds λ={CONFIG['jepa_weight']} times cosine prediction of the paired caption's EMA-target embedding through a 384→768→384 MLP predictor; EMA momentum {CONFIG['ema_start']}→{CONFIG['ema_end']}.",
    f"- Evaluation: {baseline_test_metrics['n_images']:,} fixed held-out test images, {baseline_test_metrics['n_queries']:,} captions, same protocol as the original notebook: macro-over-image R@1, R@5, MRR, paired 1,000-resample group bootstrap.",
    "- Primary comparisons use the online encoder for all trained arms; the hybrid's EMA target is reported separately.",
    "",
    "## Held-out test results",
    "",
    "| Model | R@1 | R@5 | MRR |",
    "|---|---:|---:|---:|",
]
for _, row in results_df.iterrows():
    lines.append(f"| {row['Model']} | {row['R@1']:.4f} | {row['R@5']:.4f} | {row['MRR']:.4f} |")
lines += ["", "### Paired group-bootstrap comparisons", "",
          "- " + _outcome_line("Contrastive-only minus pretrained baseline", boot_c_vs_b),
          "- " + _outcome_line("Contrastive+JEPA online minus contrastive-only", boot_h_vs_c),
          "- " + _outcome_line("Contrastive+JEPA EMA target minus contrastive-only", boot_he_vs_c),
          "", "### Retrieval geometry", ""]
for name, g in GEOMETRIES.items():
    lines.append(f"- {name}: best-positive cos {g['mean_best_positive_cos']:.4f}, hardest-negative cos {g['mean_hardest_negative_cos']:.4f}, margin {g['mean_margin']:+.4f}, positive-margin fraction {g['positive_margin_fraction']:.4f}, mean pairwise cos {g['mean_pairwise_cos']:.4f}, effective rank {g['effective_rank']:.2f}, top-10 energy share {g['top10_energy_share']:.4f}.")
lines += ["", "## Plain-language reading", ""]
c_eff = _effect(boot_c_vs_b["r@1"]); h_eff = _effect(boot_h_vs_c["r@1"]); he_eff = _effect(boot_he_vs_c["r@1"])
lines.append(f"Against the pretrained baseline, contrastive-only fine-tuning {c_eff} R@1 ({_ci(boot_c_vs_b['r@1'])}); its R@5 change was {_effect(boot_c_vs_b['r@5'])} and MRR change {_effect(boot_c_vs_b['mrr'])}.")
lines.append(f"Against contrastive-only, the contrastive+JEPA online encoder {h_eff} R@1 ({_ci(boot_h_vs_c['r@1'])}); its R@5 change was {_effect(boot_h_vs_c['r@5'])} and MRR change {_effect(boot_h_vs_c['mrr'])}.")
lines.append(f"Using the EMA target for the hybrid instead, it {he_eff} R@1 vs contrastive-only ({_ci(boot_he_vs_c['r@1'])}).")
lines.append("The geometry table above shows whether raw encoder cosines and margins moved in the same direction as retrieval; consult those numbers before attributing any gain to the predictor.")
lines += ["", "## Limits",
          "- One training seed and one 1,000-step budget; these are screening results, not a multi-seed claim.",
          "- Both fine-tuned arms freeze embeddings and the lower four layers; results do not generalize to full-model fine-tuning.",
          "- MiniLM was pretrained contrastively on a large mixture that explicitly includes COCO captions (828,395 training tuples listed in its model card); exact overlap with our test captions is unverified. Even a gain over its weights is a gain over a COCO-exposed strong baseline, not evidence that text alone learns vision.",
          "- This follow-up tests JEPA as an auxiliary to a retrieval-aligned InfoNCE loss. The original JEPA-only experiment remains a separate negative result; it is not superseded by this hybrid test.",
          "- The dynamic batch sampler samples groups with replacement across steps and caps pairs at 2 captions per group; it does not yet use the multi-positive contrastive or frozen-anchor variants recommended as later steps.",
          "- No hyperparameter tuning on the test set; intervals are conditional on this run and fixed gallery and do not include training-seed variance.",
          "", "## Files",
          "- `config.json`, `metrics.json`, `training_log.csv`, `validation_curves.png`, `training_diagnostics.png`, `retrieval_comparison.png`, `summary.md`, `text-jepa-followup-results.zip`"]
summary_text = "\n".join(lines).rstrip() + "\n"
summary_path = OUT_DIR / "summary.md"
summary_path.write_text(summary_text, encoding="utf-8")

artifacts_to_zip = [OUT_DIR / "config.json", OUT_DIR / "metrics.json", training_log_path,
                    validation_plot_path, diagnostics_plot_path, comparison_plot_path, summary_path]
zip_path = OUT_DIR / "text-jepa-followup-results.zip"
with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for path in artifacts_to_zip:
        zf.write(path, arcname=path.name)
with zipfile.ZipFile(zip_path, "r") as zf:
    assert set(zf.namelist()) == {p.name for p in artifacts_to_zip}

print("\n" + "=" * 78)
print(summary_text)
print("=" * 78)
print("Artifacts written:")
for p in [*artifacts_to_zip, zip_path]:
    print(f"  {p}  ({p.stat().st_size:,} bytes)")
print("All follow-up artifact checks passed.")
try:
    from google.colab import files as colab_files
    colab_files.download(str(zip_path))
except Exception as _download_exc:
    print("Automatic browser download is unavailable here. Download the zip from the Colab file browser:", zip_path)
if Markdown is not None:
    display(Markdown(summary_text))

# %% [markdown]
# ## How to read this follow-up and what comes next
#
# **If contrastive-only beats the baseline:** retrieval-aligned caption supervision is genuinely useful on this benchmark, even for a strong encoder.
#
# **If contrastive+JEPA beats contrastive-only:** the predictive auxiliary loss adds information beyond in-batch negatives. The EMA-target result is the more conservative read, because it is the representation the predictor was trained to predict.
#
# **If contrastive+JEPA matches contrastive-only:** the JEPA auxiliary adds no demonstrated value here — a clean negative result for the auxiliary-loss hypothesis.
#
# **If contrastive+JEPA is worse:** adding the predictive term conflicts with retrieval geometry even when contrastive supervision is present.
#
# Principled next steps after this screen: run three seeds of the best two arms; try the multi-positive group-sampling variant (up to four captions per image); add the frozen-pretrained-teacher anchor; and, because MiniLM already saw COCO captions in pretraining, repeat the key comparison on an encoder without known COCO caption fine-tuning. Select every change using validation only and keep this fixed test set locked.
