# %% [markdown]
# # text-jepa-mini — can a text JEPA learn better caption representations?
#
# **Research question.** If we train a small text encoder to predict the representation of one caption from another caption of the *same image*, does it retrieve same-image captions better than its pretrained weights on unseen images? And does that gain disappear when the paired captions come from *different* images?
#
# This is a **text-only** experiment. No images or vision encoders are used. It is a small test of the JEPA training mechanism, not a replication of the paper's cross-modal results.
#
# **Three models are compared on the same held-out test images:**
#
# 1. **Pretrained baseline** — the original MiniLM encoder, untouched.
# 2. **Good-view JEPA** — MiniLM fine-tuned to predict one caption's target-encoder representation from another caption of the same image.
# 3. **Mismatched-pair JEPA** — the same recipe, but each caption is paired with a caption from a different image.
#
# **How to run.** In Colab choose *Runtime → Change runtime type → T4 GPU*, then *Run all*. The delivered setting is `QUICK_RUN = False` (the main experiment). For a short pipeline check, set `QUICK_RUN = True`; smoke metrics are never scientific results.

# %% [markdown]
# ## Setup and configuration
#
# The notebook installs only what is missing. Revisions are pinned for the dataset and the pretrained model. `QUICK_RUN` selects the profile: the smoke profile uses 256 training images for one epoch as a quick end-to-end check; the main profile uses 40,000 training images for 3 epochs (4,686 optimizer steps per arm), 512 validation images, and 2,000 test images.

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
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
from datasets import load_dataset
from transformers import AutoModel, AutoTokenizer
import transformers
import datasets

try:
    from IPython.display import display, Image, Markdown
except ImportError:  # static checks outside IPython
    def display(x): print(x)
    Image = None
    Markdown = None

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# ---- experiment switch ----
QUICK_RUN = False  # True = tiny smoke test; False = main experiment


def build_profile(quick_run: bool) -> Dict[str, Any]:
    cfg: Dict[str, Any] = dict(
        profile="smoke" if quick_run else "main",
        seed=42,
        **{"epochs": 1},
        max_length=64,
        encoder_lr=2e-5,
        predictor_lr=1e-3,
        weight_decay=0.01,
        warmup_fraction=0.10,
        grad_clip=1.0,
        ema_start=0.99,
        ema_end=0.999,
        std_coef=1.0,
        bad_pair_seed=202,
        hidden_size=384,
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
        dataset_name="sentence-transformers/coco-captions",
        dataset_revision="bd2601822b9af9a41656d678ffbd5c80d81e276a",
    )
    if quick_run:
        cfg.update(train_groups=256, val_images=32, test_images=64,
                   batch_size=32, eval_fractions=(0.5, 1.0), epochs=1)
    else:
        cfg.update(train_groups=40_000, val_images=512, test_images=2_000,
                   batch_size=128, eval_fractions=(0.25, 0.50, 0.75, 1.00), epochs=3)
    return cfg


CONFIG = build_profile(QUICK_RUN)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if CONFIG["profile"] == "main" and DEVICE.type != "cuda":
    raise RuntimeError(
        "The main profile needs a CUDA GPU. In Colab choose Runtime > Change runtime "
        "type > T4 GPU, then Runtime > Restart session. Use QUICK_RUN = True for a tiny CPU smoke check."
    )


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
OUT_DIR = BASE_DIR / "text-jepa-mini-results"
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
print("PyTorch:", ENV_INFO["torch"], "| transformers:", ENV_INFO["transformers"],
      "| datasets:", ENV_INFO["datasets"])
print("Device:", DEVICE, "| GPU:", ENV_INFO["gpu"], "| VRAM GB:", ENV_INFO["gpu_vram_gb"])
print("Mode:", CONFIG["profile"].upper(), "| QUICK_RUN =", QUICK_RUN)
print(json.dumps(CONFIG, indent=2))

# %% [markdown]
# ## Data: caption cycles per image, split by image
#
# The dataset has two caption columns and no image ID. Consecutive rows for one image form a cycle: row `j`'s `caption2` equals row `j+1`'s `caption1`, and the last row of the image wraps back to its first caption. The dataset card talks about five captions, but validating the pinned revision shows that this is only the common case: 82,796 cycles contain **82,500 groups of five, 183 of six, 92 of four, 8 of three, 7 of two, and 6 of one**. We validate every cycle rather than assuming a fixed block size, drop the six singleton groups (they have no second view), and keep the remaining **82,790 image groups**.
#
# Splitting **rows** would leak the same image into train and test. We therefore split **whole image groups** into 90% train / 5% validation / 5% test. A training pair is one edge of an image's caption cycle; the number of pairs per group is its cycle length. The mismatched control takes the same multiset of target captions and shifts them by a random offset larger than the longest cycle, so no anchor is paired with a caption from its own image.

# %%
def normalize_caption(s: str) -> str:
    """Collapse whitespace and strip, as some raw captions have trailing spaces."""
    return " ".join(str(s).split())


def extract_caption_groups(ds) -> List[List[str]]:
    """Validate every caption cycle and return normalized captions per image.

    Consecutive rows form cycles: caption2 at row j must equal caption1 at
    row j+1, and the final caption2 must return to the cycle's first caption1.
    Cycle length is discovered from the data (in practice 1 to 6), not fixed.
    """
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
                    f"Caption cycle broken at row {pos}: caption1={c1[pos]!r}, "
                    f"but the previous caption2 points to {link!r}"
                )
            block.append(link)
            link = c2[pos]
            pos += 1
            if len(block) > 64:
                raise ValueError(f"Caption cycle starting at row {start} exceeds 64 rows")
        groups.append(block)
        start = pos
    return groups


def split_groups(groups, seed: int = 42) -> Dict[str, np.ndarray]:
    """Deterministic 90/5/5 split over whole image-group indices."""
    n = len(groups)
    if n < 20:
        raise ValueError("Need at least 20 groups to make non-empty 90/5/5 splits")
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
    chosen = np.random.default_rng(seed).choice(arr, size=count, replace=False)
    return np.sort(chosen).astype(np.int64)


def make_good_pairs(selected_ids, groups):
    """One pair per cycle edge; anchor and target share an image."""
    selected_ids = np.asarray(selected_ids, dtype=np.int64)
    anchors: List[str] = []
    targets: List[str] = []
    gids: List[int] = []
    for g in selected_ids:
        block = groups[int(g)]
        for j in range(len(block)):
            anchors.append(block[j])
            targets.append(block[(j + 1) % len(block)])
            gids.append(int(g))
    anchor_gids = np.asarray(gids, dtype=np.int64)
    return anchors, targets, anchor_gids, anchor_gids.copy()


def make_bad_pairs(selected_ids, groups, seed: int = 202):
    """Mismatched control with the exact same target multiset as good pairs.

    Targets are laid out by group. A random circular shift larger than the
    longest cycle maps every anchor to a target from a different image while
    using each target caption exactly once.
    """
    selected_ids = np.asarray(selected_ids, dtype=np.int64)
    anchors: List[str] = []
    base_targets: List[str] = []
    gids: List[int] = []
    max_len = 0
    for g in selected_ids:
        block = groups[int(g)]
        max_len = max(max_len, len(block))
        for j in range(len(block)):
            anchors.append(block[j])
            base_targets.append(block[(j + 1) % len(block)])
            gids.append(int(g))
    m = len(anchors)
    if m <= 2 * max_len + 1:
        raise ValueError("Too few selected captions to construct a mismatched shift")
    rng = np.random.default_rng(seed)
    shift = int(rng.integers(max_len + 1, m - max_len))
    order = (np.arange(m) + shift) % m
    targets = [base_targets[int(i)] for i in order]
    anchor_gids = np.asarray(gids, dtype=np.int64)
    original_target_gids = anchor_gids.copy()
    target_gids = original_target_gids[order]
    assert len(anchors) == len(targets) == m
    assert not np.any(anchor_gids == target_gids)
    assert np.array_equal(np.sort(target_gids), np.sort(original_target_gids))
    return anchors, targets, anchor_gids, target_gids


def caption_pool(selected_ids, groups):
    """Return flattened captions and labels 0..N-1, repeated by each group's caption count."""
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

    # Removing the first caption of a multi-caption cycle must be rejected.
    short = {"caption1": valid["caption1"][1:], "caption2": valid["caption2"][1:]}
    try:
        extract_caption_groups(short)
        raise AssertionError("a cycle missing its first caption was not rejected")
    except ValueError:
        pass

    sp = split_groups(np.arange(100), seed=42)
    assert [len(sp[k]) for k in ("train", "val", "test")] == [90, 5, 5]
    combined = np.concatenate([sp[k] for k in ("train", "val", "test")])
    assert len(combined) == 100 and len(np.unique(combined)) == 100
    assert len(np.intersect1d(sp["train"], sp["val"])) == 0
    assert len(np.intersect1d(sp["train"], sp["test"])) == 0
    assert len(np.intersect1d(sp["val"], sp["test"])) == 0
    pool_texts, pool_labels = caption_pool(np.array([0, 1, 2]), base_groups)
    assert len(pool_texts) == 9 and pool_labels.tolist() == [0] * 5 + [1] * 3 + [2]
    print("PASS data helpers: variable-length cycle validation, normalization, group-disjoint split")


run_data_unit_tests()

# ---- load the real dataset (pinned revision) ----
_data_start = time.time()
ds = load_dataset(CONFIG["dataset_name"], name="pair", split="train", revision=CONFIG["dataset_revision"])
all_groups = extract_caption_groups(ds)
if len(ds) != 414_010 or len(all_groups) != 82_796:
    raise ValueError(f"Dataset structure changed: rows={len(ds)}, cycles={len(all_groups)}")
cycle_length_counts = dict(sorted(Counter(len(g) for g in all_groups).items()))
if cycle_length_counts != {1: 6, 2: 7, 3: 8, 4: 92, 5: 82_500, 6: 183}:
    raise ValueError(f"Unexpected caption-cycle length distribution: {cycle_length_counts}")
# Six images have only one caption, so they have no distinct second view and
# cannot serve as retrieval queries with a positive candidate. Exclude them.
groups = [g for g in all_groups if len(g) >= 2]
excluded_singleton_groups = len(all_groups) - len(groups)
duplicate_text_groups = sum(1 for g in groups if len(set(g)) < len(g))
assert len(groups) == 82_790 and excluded_singleton_groups == 6
del all_groups, ds
gc.collect()

splits = split_groups(groups, seed=CONFIG["seed"])
selected_train = select_training_groups(splits["train"], CONFIG["train_groups"], CONFIG["seed"] + 1)
selected_val = select_eval_groups(splits["val"], CONFIG["val_images"], CONFIG["seed"] + 2)
selected_test = select_eval_groups(splits["test"], CONFIG["test_images"], CONFIG["seed"] + 3)

for a, b in ((splits["train"], splits["val"]), (splits["train"], splits["test"]),
             (splits["val"], splits["test"])):
    assert len(np.intersect1d(a, b)) == 0
assert len(np.intersect1d(selected_train, selected_val)) == 0
assert len(np.intersect1d(selected_train, selected_test)) == 0
assert len(np.intersect1d(selected_val, selected_test)) == 0

good_anchors, good_targets, good_anchor_gids, good_target_gids = make_good_pairs(selected_train, groups)
bad_anchors, bad_targets, bad_anchor_gids, bad_target_gids = make_bad_pairs(
    selected_train, groups, seed=CONFIG["bad_pair_seed"]
)
expected_train_pairs = sum(len(groups[int(g)]) for g in selected_train)
assert len(good_anchors) == len(good_targets) == len(bad_anchors) == len(bad_targets) == expected_train_pairs
assert np.array_equal(good_anchor_gids, good_target_gids)
assert np.array_equal(bad_anchor_gids, good_anchor_gids)
assert not np.any(bad_anchor_gids == bad_target_gids)
assert np.array_equal(np.sort(bad_target_gids), np.sort(good_target_gids))

val_texts, val_labels = caption_pool(selected_val, groups)
test_texts, test_labels = caption_pool(selected_test, groups)
val_group_sizes = np.array([len(groups[int(g)]) for g in selected_val], dtype=np.int64)
test_group_sizes = np.array([len(groups[int(g)]) for g in selected_test], dtype=np.int64)
expected_val_labels = np.concatenate(
    [np.full(int(n), pos, dtype=np.int64) for pos, n in enumerate(val_group_sizes)]
)
expected_test_labels = np.concatenate(
    [np.full(int(n), pos, dtype=np.int64) for pos, n in enumerate(test_group_sizes)]
)
assert len(val_texts) == int(val_group_sizes.sum())
assert len(test_texts) == int(test_group_sizes.sum())
assert np.array_equal(val_labels, expected_val_labels)
assert np.array_equal(test_labels, expected_test_labels)

STEPS_PER_EPOCH = len(good_anchors) // CONFIG["batch_size"]
assert STEPS_PER_EPOCH == len(bad_anchors) // CONFIG["batch_size"]
PLANNED_STEPS = STEPS_PER_EPOCH * CONFIG["epochs"]
DATA_STATS = {
    "rows": 414_010,
    "caption_cycles_found": 82_796,
    "caption_cycle_length_distribution": {str(k): int(v) for k, v in cycle_length_counts.items()},
    "eligible_image_groups": len(groups),
    "excluded_singleton_groups": int(excluded_singleton_groups),
    "groups_with_duplicate_caption_text": int(duplicate_text_groups),
    "split_groups": {k: int(len(v)) for k, v in splits.items()},
    "selected_train_groups": int(len(selected_train)),
    "train_pairs": int(len(good_anchors)),
    "validation_images": int(len(selected_val)),
    "test_images": int(len(selected_test)),
    "validation_captions": int(len(val_texts)),
    "test_captions": int(len(test_texts)),
    "epochs": int(CONFIG["epochs"]),
    "steps_per_epoch": int(STEPS_PER_EPOCH),
    "planned_steps": int(PLANNED_STEPS),
    "dropped_pairs_per_epoch": int(len(good_anchors) - STEPS_PER_EPOCH * CONFIG["batch_size"]),
    "load_seconds": round(time.time() - _data_start, 2),
}
print(json.dumps(DATA_STATS, indent=2))
print("Example good pair:")
print("  anchor:", good_anchors[0])
print("  target:", good_targets[0])
print("Example mismatched pair:")
print("  anchor:", bad_anchors[0])
print("  target:", bad_targets[0])
print("  anchor group:", int(bad_anchor_gids[0]), "| target group:", int(bad_target_gids[0]))
print("PASS real-data invariants: group splits are disjoint; good pairs share groups; 0 bad pairs share a group")

# %% [markdown]
# ## Evaluation: held-out same-image caption retrieval
#
# Every caption in an evaluation subset is a query against **all other captions in that same subset**. The other captions belonging to the query's image are relevant — four alternatives when the image has five captions, or `L - 1` when its cycle has length `L`. Embeddings are L2-normalized and ranked by cosine similarity. We report:
#
# - **R@1** — a same-image caption is ranked first.
# - **R@5** — a same-image caption is in the top five.
# - **MRR** — reciprocal rank of the first same-image caption.
#
# Ranking is computed in query chunks so the full test similarity matrix is never built at once. Ties are resolved deterministically by lower corpus index. We average each image's captions within that image, then average images equally (**macro** over image groups); the paired bootstrap below resamples those same groups. For an image with `L` captions among `M` total candidates, exact uniform-random retrieval chance at `k = min(5, M - 1)` is `R@1 = (L - 1) / (M - 1)` and `R@5 = 1 - C(M - L, k) / C(M - 1, k)`. We report those chances averaged over the images in the evaluation subset.
#
# The pretrained baseline and both trained arms are scored on the **same fixed** test captions. Paired group-bootstrap intervals resample image groups, not individual captions.

# %%
def random_expected_metrics(group_sizes) -> Dict[str, float]:
    """Exact chance under uniform random ranking, macro-averaged over groups."""
    sizes = np.asarray(group_sizes, dtype=np.int64)
    if sizes.ndim != 1 or len(sizes) < 1 or np.any(sizes < 1):
        raise ValueError("group_sizes must be a non-empty 1-D array of positive integers")
    total = int(sizes.sum())
    denom = total - 1
    k = min(5, denom)
    r1_by_group = (sizes - 1.0) / denom
    r5_by_group = np.array(
        [1.0 - math.comb(total - int(L), k) / math.comb(denom, k) for L in sizes],
        dtype=np.float64,
    )
    return {"r@1": float(r1_by_group.mean()), "r@5": float(r5_by_group.mean())}


@torch.no_grad()
def retrieval_metrics(embeddings: torch.Tensor, group_labels, query_chunk: int = 512) -> Dict[str, Any]:
    """Chunked caption retrieval metrics with per-group arrays for bootstrapping."""
    if not torch.is_tensor(embeddings):
        embeddings = torch.as_tensor(embeddings)
    emb = F.normalize(embeddings.detach().float().cpu(), dim=1)
    labels = torch.as_tensor(np.asarray(group_labels), dtype=torch.long, device="cpu")
    M = emb.shape[0]
    if M != len(labels) or M < 2:
        raise ValueError(f"Bad evaluation shapes: embeddings={tuple(emb.shape)}, labels={len(labels)}")
    if query_chunk < 1:
        raise ValueError("query_chunk must be positive")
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
        # A query cannot be relevant to itself, including when it is the only
        # caption in its group (which the real evaluation never uses, but the
        # self-exclusion unit test exercises).
        rel = (labels[order] == labels[start:end, None]) & (order != positions[start:end, None])
        first = torch.where(rel, positions[None, :], torch.full((1, M), M, dtype=torch.long)).min(dim=1).values
        mrr[start:end] = torch.where(first < M, 1.0 / (first.float() + 1.0), torch.zeros_like(first, dtype=torch.float32))
        r1[start:end] = rel[:, 0].float()
        r5[start:end] = rel[:, :k].any(dim=1).float()

    uniq, inv_np = np.unique(labels.numpy(), return_inverse=True)
    counts = np.bincount(inv_np).astype(np.float64)
    def per_group(v: torch.Tensor) -> np.ndarray:
        sums = np.bincount(inv_np, weights=v.numpy().astype(np.float64), minlength=len(uniq))
        return sums / counts

    r1_group = per_group(r1)
    r5_group = per_group(r5)
    mrr_group = per_group(mrr)
    chance = random_expected_metrics(counts)
    return {
        "r@1": float(r1_group.mean()), "r@5": float(r5_group.mean()), "mrr": float(mrr_group.mean()),
        "random_r@1": float(chance["r@1"]), "random_r@5": float(chance["r@5"]),
        "n_images": int(len(uniq)), "n_queries": int(M),
        "r@1_per_group": r1_group, "r@5_per_group": r5_group,
        "mrr_per_group": mrr_group,
        "_per_query": {"r@1": r1.numpy(), "r@5": r5.numpy(), "mrr": mrr.numpy()},
    }


def retrieval_bruteforce(emb, labels) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Slow NumPy reference for unit tests: descending cosine, ties to lower index."""
    E = np.asarray(emb, dtype=np.float64)
    E = E / np.linalg.norm(E, axis=1, keepdims=True)
    labels = np.asarray(labels)
    M = len(labels)
    r1, r5, mrr = [], [], []
    for q in range(M):
        cand = sorted(((float(E[q] @ E[j]), j) for j in range(M) if j != q),
                      key=lambda t: (-t[0], t[1]))
        rel = [labels[j] == labels[q] for _, j in cand]
        r1.append(float(rel[0]))
        r5.append(float(any(rel[:5])))
        mrr.append(1.0 / (rel.index(True) + 1) if any(rel) else 0.0)
    return np.asarray(r1), np.asarray(r5), np.asarray(mrr)


def paired_group_bootstrap(a_metrics: Dict[str, Any], b_metrics: Dict[str, Any],
                           n_boot: int = 1000, seed: int = 42) -> Dict[str, Dict[str, float]]:
    """Paired group bootstrap for mean(a) - mean(b); percentile 95% intervals."""
    n = len(a_metrics["r@1_per_group"])
    if n == 0 or n != len(b_metrics["r@1_per_group"]):
        raise ValueError("Bootstrap inputs must have the same non-empty number of groups")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    out: Dict[str, Dict[str, float]] = {}
    for metric in ("r@1", "r@5", "mrr"):
        a = np.asarray(a_metrics[f"{metric}_per_group"], dtype=np.float64)
        b = np.asarray(b_metrics[f"{metric}_per_group"], dtype=np.float64)
        delta = a[idx].mean(axis=1) - b[idx].mean(axis=1)
        lo, hi = np.percentile(delta, [2.5, 97.5])
        out[metric] = {
            "diff": float(a.mean() - b.mean()),
            "ci_low": float(lo),
            "ci_high": float(hi),
        }
    return out


def format_metrics_table(results: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for name, m in results.items():
        rows.append({
            "Model": name,
            "R@1": m["r@1"],
            "R@5": m["r@5"],
            "MRR": m["mrr"],
            "Test images": m["n_images"],
            "Queries": m["n_queries"],
        })
    return pd.DataFrame(rows)


def run_eval_unit_tests() -> None:
    rng = np.random.default_rng(0)
    lab = np.repeat(np.arange(4), 5)
    E = torch.tensor(rng.normal(size=(20, 8)), dtype=torch.float32)
    E[7] = E[2]
    E[13] = E[2]  # cross-group duplicate captions exercise deterministic tie handling
    a = retrieval_metrics(E, lab, 512)
    b = retrieval_metrics(E, lab, 2)
    br = retrieval_bruteforce(E.numpy(), lab)
    for i, metric in enumerate(("r@1", "r@5", "mrr")):
        assert np.allclose(a["_per_query"][metric], br[i], atol=1e-6), metric
        assert np.allclose(a["_per_query"][metric], b["_per_query"][metric], atol=1e-6), metric
        assert abs(a[metric] - a[f"{metric}_per_group"].mean()) < 1e-9, metric
    print("PASS retrieval == brute force (including ties); chunk-invariant; group mean == overall")

    Eo = torch.eye(8)[torch.tensor(np.repeat(np.arange(4), 5))] + torch.tensor(
        rng.normal(scale=1e-3, size=(20, 8))
    )
    o = retrieval_metrics(Eo, lab)
    assert o["r@1"] == 1.0 and o["r@5"] == 1.0 and o["mrr"] == 1.0
    print("PASS orthogonal clusters -> R@1 = R@5 = MRR = 1")

    Es = torch.zeros(3, 4)
    Es[0, 0] = 1.0
    Es[2, 0] = 1.0
    Es[1, 1] = 1.0
    s = retrieval_metrics(Es, [0, 0, 1])
    assert s["_per_query"]["r@1"][0] == 0.0 and abs(s["_per_query"]["mrr"][0] - 0.5) < 1e-6
    assert s["_per_query"]["mrr"][2] == 0.0
    print("PASS self-similarity excluded; no relevant candidate -> MRR = 0")

    chance4 = random_expected_metrics([5, 5, 5, 5])
    assert abs(chance4["r@1"] - 4 / 19) < 1e-12
    assert abs(chance4["r@5"] - (1 - math.comb(15, 5) / math.comb(19, 5))) < 1e-12
    chance_main = random_expected_metrics([5] * 2_000)
    assert abs(chance_main["r@1"] - 4 / 9_999) < 1e-12
    assert abs(chance_main["r@5"] - (1 - math.comb(9_995, 5) / math.comb(9_999, 5))) < 1e-12
    chance_var = random_expected_metrics([2, 3])
    assert abs(chance_var["r@1"] - 0.375) < 1e-12 and abs(chance_var["r@5"] - 1.0) < 1e-12
    print(f"PASS exact random chance: N=4 R@5={chance4['r@5']:.4f}; N=2000 R@1={chance_main['r@1']:.6f} R@5={chance_main['r@5']:.6f}")

    z0 = {f"{k}_per_group": np.zeros(50) for k in ("r@1", "r@5", "mrr")}
    z1 = {f"{k}_per_group": np.full(50, 0.1) for k in ("r@1", "r@5", "mrr")}
    r0 = paired_group_bootstrap(z0, z0)
    r1 = paired_group_bootstrap(z1, z0)
    assert all(v["diff"] == 0.0 and v["ci_low"] == 0.0 and v["ci_high"] == 0.0 for v in r0.values())
    assert all(abs(v["diff"] - 0.1) < 1e-9 and abs(v["ci_low"] - 0.1) < 1e-9 and abs(v["ci_high"] - 0.1) < 1e-9
               for v in r1.values())
    print("PASS paired group bootstrap: identical -> 0; constant +0.1 -> [0.1, 0.1]")


run_eval_unit_tests()

# %% [markdown]
# ## Model: online encoder, predictor, EMA target, and JEPA loss
#
# - **Online encoder** — MiniLM (6 layers, hidden size 384, ~22.7M parameters) with attention-mask mean pooling and L2 normalization. It is the only encoder receiving gradients.
# - **Predictor** — a small MLP `384 → 768 → GELU → 384`, normalized before the loss. It is discarded at evaluation.
# - **Target encoder** — an EMA copy of the online encoder. It has no gradients and stays in evaluation mode. It is the encoder used for validation and final test retrieval.
# - **Loss** — cosine prediction error between the predictor's output and the target view, plus a light **differentiable** standard-deviation barrier on the online embeddings. The barrier is a simple heuristic, not the paper's full LeJEPA regularizer.
# - **Good-view pairs** are the cycle edges of each selected image (one per caption). The mismatched control keeps the same anchors and the same multiset of target captions, but shifts targets so none comes from the anchor's image.

# %%
def mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).float()
    summed = (last_hidden_state.float() * mask).sum(dim=1)
    denom = mask.sum(dim=1).clamp(min=1e-9)
    return summed / denom


class TextEncoder(nn.Module):
    def __init__(self, backbone: nn.Module):
        super().__init__()
        self.backbone = backbone

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        pooled = mean_pool(outputs.last_hidden_state, attention_mask)
        return F.normalize(pooled.float(), p=2, dim=-1)


class Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(384, 768),
            nn.GELU(),
            nn.Linear(768, 384),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x).float(), p=2, dim=-1)

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def ema_momentum(step: int, total_steps: int, start: float = 0.99, end: float = 0.999) -> float:
    if total_steps <= 0:
        return float(end)
    frac = min(max(step / total_steps, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * frac))
    return float(end - (end - start) * cosine)


@torch.no_grad()
def update_ema(online: nn.Module, target: nn.Module, momentum: float) -> None:
    for tp, op in zip(target.parameters(), online.parameters()):
        tp.data.mul_(momentum).add_(op.data, alpha=1.0 - momentum)


def jepa_loss(z_online: torch.Tensor, z_target: torch.Tensor, predictor: Predictor,
              std_floor: float | None = None, std_coef: float = 1.0) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    if std_floor is None:
        std_floor = 0.5 / math.sqrt(384)
    z_on = z_online.float()
    z_tg = z_target.detach().float()
    p = predictor(z_on)
    pred_loss = (2.0 - 2.0 * F.cosine_similarity(p, z_tg, dim=-1)).mean()
    std_per_dim = z_on.std(dim=0, unbiased=False)       # keep gradient: this is a regularizer
    penalty = std_coef * F.relu(std_floor - std_per_dim).mean()
    total = pred_loss + penalty
    parts = {
        "pred_loss": pred_loss.detach(),
        "std_penalty": penalty.detach(),
        "std_mean": std_per_dim.detach().mean(),
    }
    return total, parts


@torch.no_grad()
def collapse_stats(z: torch.Tensor) -> Dict[str, float]:
    z_f = z.detach().float()
    std_mean = z_f.std(dim=0, unbiased=False).mean().item()
    S = torch.linalg.svdvals(z_f)
    s_sq = S ** 2
    probs = s_sq / s_sq.sum().clamp(min=1e-12)
    entropy = -(probs * probs.clamp(min=1e-12).log()).sum()
    effective_rank = math.exp(entropy.item())
    z_norm = F.normalize(z_f, p=2, dim=-1)
    cos_mat = z_norm @ z_norm.T
    B = cos_mat.size(0)
    if B > 1:
        off_diag = ~torch.eye(B, dtype=torch.bool, device=z.device)
        mean_offdiag_cos = cos_mat[off_diag].mean().item()
    else:
        mean_offdiag_cos = 0.0
    return {"std_mean": float(std_mean), "effective_rank": float(effective_rank),
            "mean_offdiag_cos": float(mean_offdiag_cos)}


def make_fresh_encoder(config: Dict[str, Any], device: torch.device) -> TextEncoder:
    backbone = AutoModel.from_pretrained(config["model_name"], revision=config["model_revision"])
    return TextEncoder(backbone).to(device)


# %% [markdown]
# ## Training loop
#
# Both arms use exactly the same budget and settings: AdamW (encoder LR `2e-5`, predictor LR `1e-3`, weight decay `0.01`), 10% linear warmup followed by cosine decay, global gradient-norm clipping at `1.0`, batch size from the profile, the configured number of epochs (1 in smoke, 3 in main), and EMA momentum scheduled from `0.99` to `0.999` over all optimizer steps. The seeded DataLoader reshuffles every epoch.
#
# For each batch we randomly swap the roles of the two views, encode one with the online encoder and the other with the no-grad target encoder, predict the target embedding through the MLP, and optimize the JEPA loss. FP16 autocast and gradient scaling are used only on CUDA. Validation records are produced at step 0 and at the configured fractions; the final test always uses the last EMA target state.

# %%
class PairDataset(Dataset):
    def __init__(self, anchors: List[str], targets: List[str]):
        if len(anchors) != len(targets):
            raise ValueError("anchors and targets must have equal length")
        self.anchors = anchors
        self.targets = targets

    def __len__(self) -> int:
        return len(self.anchors)

    def __getitem__(self, idx: int) -> Tuple[str, str]:
        return self.anchors[idx], self.targets[idx]


def make_jepa_loader(anchors: List[str], targets: List[str], tokenizer, batch_size: int,
                     seed: int, max_length: int = 64, shuffle: bool = True) -> DataLoader:
    dataset = PairDataset(anchors, targets)

    def collate_fn(batch: List[Tuple[str, str]]) -> Dict[str, torch.Tensor]:
        a_texts = [x[0] for x in batch]
        b_texts = [x[1] for x in batch]
        a = tokenizer(a_texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        b = tokenizer(b_texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        return {
            "a_input_ids": a["input_ids"], "a_attention_mask": a["attention_mask"],
            "b_input_ids": b["input_ids"], "b_attention_mask": b["attention_mask"],
        }

    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn,
        drop_last=len(dataset) >= batch_size, generator=generator,
    )


def train_jepa(arm: str, config: Dict[str, Any], base_backbone: nn.Module, tokenizer,
               anchors: List[str], targets: List[str], val_texts: List[str], val_labels,
               device: torch.device, encoder_eval_fn) -> Dict[str, Any]:
    seed = int(config["seed"])
    seed_everything(seed)

    online = TextEncoder(copy.deepcopy(base_backbone)).to(device)
    target = copy.deepcopy(online).to(device)
    target.requires_grad_(False)
    target.eval()
    predictor = Predictor().to(device)

    use_amp = device.type == "cuda"
    scaler = None
    if use_amp:
        try:
            scaler = torch.amp.GradScaler("cuda", enabled=True)
        except (TypeError, AttributeError):
            scaler = torch.cuda.amp.GradScaler(enabled=True)

    loader = make_jepa_loader(
        anchors, targets, tokenizer, batch_size=int(config["batch_size"]),
        seed=seed, max_length=int(config["max_length"]), shuffle=True,
    )
    epochs = int(config["epochs"])
    if epochs < 1:
        raise ValueError("epochs must be at least 1")
    steps_per_epoch = len(loader)
    if steps_per_epoch == 0:
        raise ValueError("Training loader is empty; increase training groups or lower batch size")
    total_steps = steps_per_epoch * epochs

    enc_params = [p for p in online.parameters() if p.requires_grad]
    pred_params = [p for p in predictor.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        [
            {"params": enc_params, "lr": config["encoder_lr"]},
            {"params": pred_params, "lr": config["predictor_lr"]},
        ],
        weight_decay=config["weight_decay"],
    )

    warmup_steps = max(1, round(config["warmup_fraction"] * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    eval_at: Dict[int, float] = {
        min(total_steps, max(1, round(float(f) * total_steps))): float(f)
        for f in config["eval_fractions"]
    }

    history: List[Dict[str, Any]] = []
    validation: List[Dict[str, Any]] = []
    print_every = max(1, total_steps // 10)
    rng_swap = np.random.RandomState(seed + 7)
    start_time = time.time()

    # Initial validation: the EMA target is an exact copy of the pretrained encoder.
    with torch.no_grad():
        metrics0 = encoder_eval_fn(target, val_texts, val_labels)
    validation.append({"step": 0, "fraction": 0.0, "metrics": metrics0})
    print(f"[{arm}] validation step 0: R@1={metrics0['r@1']:.4f} R@5={metrics0['r@5']:.4f} MRR={metrics0['mrr']:.4f}")

    def _epoch_batches():
        # Re-iterating the loader draws a fresh deterministic shuffle from the
        # existing seeded generator, so every epoch sees a new batch order.
        for ep in range(epochs):
            for batch in loader:
                yield ep, batch

    completed = 0
    for epoch, batch in _epoch_batches():
        online.train()
        predictor.train()
        target.eval()

        a_ids = batch["a_input_ids"].to(device, non_blocking=True)
        a_mask = batch["a_attention_mask"].to(device, non_blocking=True)
        b_ids = batch["b_input_ids"].to(device, non_blocking=True)
        b_mask = batch["b_attention_mask"].to(device, non_blocking=True)
        if rng_swap.rand() < 0.5:
            online_ids, online_mask, target_ids, target_mask = a_ids, a_mask, b_ids, b_mask
        else:
            online_ids, online_mask, target_ids, target_mask = b_ids, b_mask, a_ids, a_mask

        optimizer.zero_grad(set_to_none=True)
        amp_ctx = (torch.autocast(device_type="cuda", dtype=torch.float16)
                   if use_amp else contextlib.nullcontext())
        with amp_ctx:
            z_online = online(input_ids=online_ids, attention_mask=online_mask)
            with torch.no_grad():
                z_target = target(input_ids=target_ids, attention_mask=target_mask)
            loss, parts = jepa_loss(z_online, z_target, predictor, std_coef=config["std_coef"])

        lr_now = float(optimizer.param_groups[0]["lr"])
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(enc_params + pred_params, config["grad_clip"])
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(enc_params + pred_params, config["grad_clip"])
            optimizer.step()
        scheduler.step()

        completed += 1
        mom = ema_momentum(completed, total_steps, config["ema_start"], config["ema_end"])
        update_ema(online, target, mom)

        stats = collapse_stats(z_online.detach())
        history.append({
            "step": completed,
            "epoch": epoch + 1,
            "loss": float(loss.detach().item()),
            "pred_loss": float(parts["pred_loss"].item()),
            "std_penalty": float(parts["std_penalty"].item()),
            "std_mean": float(stats["std_mean"]),
            "effective_rank": float(stats["effective_rank"]),
            "mean_offdiag_cos": float(stats["mean_offdiag_cos"]),
            "grad_norm": float(grad_norm.item() if hasattr(grad_norm, "item") else grad_norm),
            "lr": lr_now,
            "ema_momentum": float(mom),
        })

        if completed % print_every == 0 or completed == total_steps:
            elapsed = time.time() - start_time
            eta = elapsed / completed * (total_steps - completed)
            print(f"[{arm} e{epoch + 1}/{epochs}] step {completed}/{total_steps} | loss {history[-1]['loss']:.4f} | "
                  f"std {stats['std_mean']:.4f} | eff_rank {stats['effective_rank']:.1f} | "
                  f"{elapsed:.0f}s elapsed, ~{eta:.0f}s left")

        if completed in eval_at:
            with torch.no_grad():
                mv = encoder_eval_fn(target, val_texts, val_labels)
            validation.append({"step": completed, "fraction": eval_at[completed], "metrics": mv})
            print(f"[{arm}] validation step {completed}/{total_steps}: "
                  f"R@1={mv['r@1']:.4f} R@5={mv['r@5']:.4f} MRR={mv['mrr']:.4f}")
            online.train()

    runtime_seconds = time.time() - start_time
    return {
        "arm": arm,
        "target_encoder": target,
        "online_encoder": online,
        "predictor": predictor,
        "history": history,
        "validation": validation,
        "runtime_seconds": float(runtime_seconds),
        "steps": int(total_steps),
        "epochs": int(epochs),
        "steps_per_epoch": int(steps_per_epoch),
        "total_params": int(sum(p.numel() for p in online.parameters()) + predictor.count_params()),
        "online_params": int(sum(p.numel() for p in online.parameters())),
    }


def run_core_self_tests(base_backbone: nn.Module, tokenizer, device: torch.device, config: Dict[str, Any]) -> None:
    torch.manual_seed(config["seed"])
    np.random.seed(config["seed"])
    enc = TextEncoder(copy.deepcopy(base_backbone)).to(device)
    pred = Predictor().to(device)
    target = copy.deepcopy(enc).to(device)
    target.requires_grad_(False)
    target.eval()

    n_params = sum(p.numel() for p in enc.parameters())
    assert 22_600_000 < n_params < 22_800_000, f"Unexpected encoder parameter count: {n_params}"

    toks = tokenizer(["hello world", "test sentence"], padding=True, truncation=True,
                     max_length=config["max_length"], return_tensors="pt")
    ids = toks["input_ids"].to(device)
    mask = toks["attention_mask"].to(device)
    with torch.no_grad():
        z = enc(ids, mask)
    assert z.shape == (2, 384) and torch.isfinite(z).all()
    assert torch.allclose(z.norm(dim=-1), torch.ones(2, device=device), atol=1e-5)
    with torch.no_grad():
        p_out = pred(z)
    assert p_out.shape == (2, 384)
    assert torch.allclose(p_out.norm(dim=-1), torch.ones(2, device=device), atol=1e-5)

    # Mean pooling should match a hand-computed masked average and tolerate one active token.
    hidden = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [100.0, 100.0]],
                           [[5.0, 6.0], [200.0, 200.0], [300.0, 300.0]]], device=device)
    m = torch.tensor([[1, 1, 0], [1, 0, 0]], device=device)
    pooled = mean_pool(hidden, m)
    expected = torch.tensor([[2.0, 3.0], [5.0, 6.0]], device=device)
    assert torch.allclose(pooled, expected, atol=1e-6)
    single = mean_pool(torch.randn(1, 3, 8, device=device), torch.tensor([[0, 0, 1]], device=device))
    assert torch.isfinite(single).all()

    # The online encoder and predictor should receive gradients; the target must not.
    enc.train()
    pred.train()
    z_on = enc(ids, mask)
    with torch.no_grad():
        z_tg = target(ids, mask)
    loss, _ = jepa_loss(z_on, z_tg, pred)
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in enc.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in pred.parameters())
    assert all(p.grad is None for p in target.parameters())

    # EMA endpoints: m=1 leaves the target unchanged; m=0 copies the online encoder.
    old_target = [p.detach().clone() for p in target.parameters()]
    update_ema(enc, target, 1.0)
    for tp, old in zip(target.parameters(), old_target):
        assert torch.allclose(tp, old, atol=1e-6)
    update_ema(enc, target, 0.0)
    for tp, op in zip(target.parameters(), enc.parameters()):
        assert torch.allclose(tp, op, atol=1e-6)
    assert abs(ema_momentum(0, 1562, config["ema_start"], config["ema_end"]) - config["ema_start"]) < 1e-12
    assert abs(ema_momentum(1562, 1562, config["ema_start"], config["ema_end"]) - config["ema_end"]) < 1e-12

    # If the predictor's output already equals the target, only the prediction term must vanish.
    z_ids = F.normalize(torch.randn(4, 384, device=device), dim=-1)
    p_ids = pred(z_ids).detach()
    _, parts_same = jepa_loss(z_ids, p_ids, pred)
    assert parts_same["pred_loss"].item() < 1e-5

    stats = collapse_stats(z_ids)
    assert all(math.isfinite(v) for v in stats.values())
    assert stats["std_mean"] > 0 and stats["effective_rank"] > 1.0
    print(f"PASS core self-tests: encoder params={n_params:,}; shapes, pooling, gradients, EMA, loss, collapse stats")
    print("CORE SELF-TESTS PASSED")


# %% [markdown]
# ## Pretrained encoder, core self-tests, and baseline evaluation
#
# The baseline is the untouched pretrained MiniLM encoder with exactly the same tokenizer, mean pooling, normalization, and retrieval code as the trained models. Its test score is computed before any training.

# %%
tokenizer = AutoTokenizer.from_pretrained(CONFIG["model_name"], revision=CONFIG["model_revision"])
base_backbone = AutoModel.from_pretrained(CONFIG["model_name"], revision=CONFIG["model_revision"]).to(DEVICE)
base_backbone.eval()
print(f"Pretrained encoder trainable parameters: {sum(p.numel() for p in base_backbone.parameters()):,}")

run_core_self_tests(base_backbone, tokenizer, DEVICE, CONFIG)


def embed_texts(encoder: TextEncoder, tokenizer, texts: List[str], batch_size: int = 128,
                max_length: int = 64, device: torch.device | None = None) -> torch.Tensor:
    """Return float32 CPU embeddings, restoring the encoder's previous train/eval mode."""
    if device is None:
        device = DEVICE
    was_training = encoder.training
    encoder.eval()
    outs = []
    try:
        with torch.no_grad():
            for start in range(0, len(texts), batch_size):
                tok = tokenizer(texts[start:start + batch_size], padding=True, truncation=True,
                                max_length=max_length, return_tensors="pt")
                ids = tok["input_ids"].to(device)
                attention_mask = tok["attention_mask"].to(device)
                z = encoder(input_ids=ids, attention_mask=attention_mask)
                outs.append(z.detach().float().cpu())
    finally:
        encoder.train(was_training)
    return torch.cat(outs, dim=0) if outs else torch.empty(0, 384)


def evaluate_encoder(encoder: TextEncoder, tokenizer, texts: List[str], labels,
                     device: torch.device | None = None, batch_size: int = 128) -> Dict[str, Any]:
    if device is None:
        device = DEVICE
    emb = embed_texts(encoder, tokenizer, texts, batch_size=batch_size,
                      max_length=CONFIG["max_length"], device=device)
    return retrieval_metrics(emb, labels, query_chunk=512)


def eval_callback(encoder: TextEncoder, texts: List[str], labels) -> Dict[str, Any]:
    return evaluate_encoder(encoder, tokenizer, texts, labels, device=DEVICE, batch_size=CONFIG["batch_size"])


print("Evaluating the pretrained baseline...")
_baseline_start = time.time()
baseline_encoder = TextEncoder(base_backbone).to(DEVICE)
baseline_val_metrics = eval_callback(baseline_encoder, val_texts, val_labels)
baseline_test_metrics = eval_callback(baseline_encoder, test_texts, test_labels)
baseline_eval_seconds = time.time() - _baseline_start
print(f"Pretrained baseline (validation): R@1={baseline_val_metrics['r@1']:.4f} "
      f"R@5={baseline_val_metrics['r@5']:.4f} MRR={baseline_val_metrics['mrr']:.4f}")
print(f"Pretrained baseline (test):       R@1={baseline_test_metrics['r@1']:.4f} "
      f"R@5={baseline_test_metrics['r@5']:.4f} MRR={baseline_test_metrics['mrr']:.4f}")
print("Exact random chance (test images):", random_expected_metrics(test_group_sizes))
print(f"Baseline evaluation seconds: {baseline_eval_seconds:.1f}")

# %% [markdown]
# ## Run both training arms
#
# This is the only expensive section. The good-view arm runs first, is evaluated once on the fixed test set with its final EMA target encoder, and is then released before the mismatched-pair arm starts. Both arms start from a fresh deep copy of the same pretrained backbone and the same seeds. In smoke mode the printed numbers are only a code-path check.

# %%
print("=" * 78)
print(f"Training arms: {CONFIG['profile'].upper()} profile | {CONFIG['epochs']} epoch(s) x "
      f"{STEPS_PER_EPOCH} steps = {PLANNED_STEPS} optimizer steps per arm")
print("=" * 78)

good_run = train_jepa(
    "good", CONFIG, base_backbone, tokenizer, good_anchors, good_targets,
    val_texts, val_labels, DEVICE, eval_callback,
)
good_test_metrics = eval_callback(good_run["target_encoder"], test_texts, test_labels)
good_history = good_run["history"]
good_validation = good_run["validation"]
good_runtime = good_run["runtime_seconds"]
print(f"Good-view JEPA test: R@1={good_test_metrics['r@1']:.4f} R@5={good_test_metrics['r@5']:.4f} "
      f"MRR={good_test_metrics['mrr']:.4f} | runtime={good_runtime:.1f}s")
del good_run
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

bad_run = train_jepa(
    "mismatched", CONFIG, base_backbone, tokenizer, bad_anchors, bad_targets,
    val_texts, val_labels, DEVICE, eval_callback,
)
bad_test_metrics = eval_callback(bad_run["target_encoder"], test_texts, test_labels)
bad_history = bad_run["history"]
bad_validation = bad_run["validation"]
bad_runtime = bad_run["runtime_seconds"]
print(f"Mismatched-pair JEPA test: R@1={bad_test_metrics['r@1']:.4f} R@5={bad_test_metrics['r@5']:.4f} "
      f"MRR={bad_test_metrics['mrr']:.4f} | runtime={bad_runtime:.1f}s")
del bad_run
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

# %% [markdown]
# ## Held-out test results and paired uncertainty
#
# The table below is the primary result. Differences are in **percentage points** (pp) with 95% percentile intervals from 1,000 paired resamples of whole image groups. A CI that excludes zero indicates a clear difference at this resampling level; it is not a claim about all possible datasets or seeds.

# %%
MODEL_RESULTS: Dict[str, Dict[str, Any]] = {
    "Pretrained baseline": baseline_test_metrics,
    "Good-view JEPA": good_test_metrics,
    "Mismatched-pair JEPA": bad_test_metrics,
}
results_df = format_metrics_table(MODEL_RESULTS)
print(results_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
chance_test = random_expected_metrics(test_group_sizes)
print(f"\nExact random-retrieval chance on {good_test_metrics['n_images']} test images "
      f"({good_test_metrics['n_queries']} captions): R@1={chance_test['r@1']:.6f}, R@5={chance_test['r@5']:.6f}")

boot_vs_baseline = paired_group_bootstrap(good_test_metrics, baseline_test_metrics, n_boot=1000, seed=42)
boot_vs_mismatch = paired_group_bootstrap(good_test_metrics, bad_test_metrics, n_boot=1000, seed=42)


def print_bootstrap(title: str, boot: Dict[str, Dict[str, float]]) -> None:
    print("\n" + title)
    for metric in ("r@1", "r@5", "mrr"):
        v = boot[metric]
        print(f"  {metric.upper():>3}: {v['diff']*100:+.2f} pp | 95% CI [{v['ci_low']*100:+.2f}, {v['ci_high']*100:+.2f}] pp")


print_bootstrap("Good-view JEPA minus pretrained baseline (percentage points):", boot_vs_baseline)
print_bootstrap("Good-view JEPA minus mismatched-pair JEPA (percentage points):", boot_vs_mismatch)

if CONFIG["profile"] == "smoke":
    print("\nSMOKE ONLY — these numbers validate the pipeline and are not scientific results.")

# %% [markdown]
# ## Plots
#
# - Validation R@1/R@5 over training for both arms, with the pretrained baseline as a horizontal reference.
# - Training diagnostics: loss, mean per-dimension embedding standard deviation, effective rank, and mean pairwise cosine.
# - Final held-out retrieval comparison.
#
# Effective rank is `exp(entropy)` of the normalized squared singular values of a batch of online embeddings. It is bounded by batch size and 384; a collapse toward 1 would be a warning sign.

# %%
def _smooth(values: np.ndarray, window: int) -> np.ndarray:
    return pd.Series(values).rolling(window=max(1, window), min_periods=1).mean().to_numpy()


training_rows: List[Dict[str, Any]] = []
for run_label, hist in (("Good-view", good_history), ("Mismatched", bad_history)):
    for rec in hist:
        training_rows.append({"run": run_label, **rec})

# 1) Validation curves
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
for ax, metric, ylabel in zip(axes, ("r@1", "r@5"), ("Validation R@1", "Validation R@5")):
    for run_label, validation_records, color in (
        ("Good-view JEPA", good_validation, "#2563eb"),
        ("Mismatched-pair JEPA", bad_validation, "#dc2626"),
    ):
        xs = [r["fraction"] for r in validation_records]
        ys = [r["metrics"][metric] for r in validation_records]
        ax.plot(xs, ys, marker="o", linewidth=2, label=run_label, color=color)
    ax.axhline(baseline_val_metrics[metric], color="#6b7280", linestyle="--", linewidth=1.3,
               label="Pretrained baseline")
    ax.set_xlabel("Training progress (fraction of optimizer steps)")
    ax.set_ylabel(ylabel)
    ax.set_title(ylabel)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
fig.suptitle(f"Validation retrieval — {CONFIG['profile']} profile" + (" (SMOKE ONLY)" if CONFIG["profile"] == "smoke" else ""))
fig.tight_layout()
validation_plot_path = OUT_DIR / "validation_curves.png"
fig.savefig(validation_plot_path, dpi=150, bbox_inches="tight")
plt.close(fig)

# 2) Training diagnostics
train_df = pd.DataFrame(training_rows)
smooth_window = max(1, min(51, len(good_history) // 8 or 1))
fig, axes = plt.subplots(1, 4, figsize=(19, 4.4))
for ax, column, title in zip(axes, ("loss", "std_mean", "effective_rank", "mean_offdiag_cos"),
                             ("Total JEPA loss", "Mean per-dim std", "Effective rank", "Mean pairwise cosine")):
    for run_label, color in (("Good-view", "#2563eb"), ("Mismatched", "#dc2626")):
        sub = train_df[train_df["run"] == run_label].sort_values("step")
        ax.plot(sub["step"], sub[column], alpha=0.18, color=color)
        ax.plot(sub["step"], _smooth(sub[column].to_numpy(), smooth_window), color=color, label=run_label, linewidth=1.8)
    ax.set_title(title)
    ax.set_xlabel("Step")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
fig.suptitle(f"Training diagnostics — {CONFIG['profile']} profile" + (" (SMOKE ONLY)" if CONFIG["profile"] == "smoke" else ""))
fig.tight_layout()
diagnostics_plot_path = OUT_DIR / "training_diagnostics.png"
fig.savefig(diagnostics_plot_path, dpi=150, bbox_inches="tight")
plt.close(fig)

# 3) Final test comparison
fig, axes = plt.subplots(1, 3, figsize=(14, 4.3))
short_names = ["Pretrained\nbaseline", "Good-view\nJEPA", "Mismatched\npair JEPA"]
colors = ["#6b7280", "#2563eb", "#dc2626"]
for ax, metric in zip(axes, ("r@1", "r@5", "mrr")):
    vals = [MODEL_RESULTS[name][metric] for name in MODEL_RESULTS]
    bars = ax.bar(short_names, vals, color=colors)
    ax.set_title(metric.upper())
    # Leave headroom above the tallest bar so value labels never collide with
    # the subplot title (R@5 can be close to 1.0).
    ax.set_ylim(0.0, min(1.18, max(0.10, max(vals) * 1.15 + 0.02)))
    ax.grid(axis="y", alpha=0.3)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + ax.get_ylim()[1] * 0.02,
                f"{val:.3f}", ha="center", va="bottom", fontsize=9)
fig.suptitle(f"Held-out test retrieval — {good_test_metrics['n_images']} images / {good_test_metrics['n_queries']} captions"
             + (" (SMOKE ONLY)" if CONFIG["profile"] == "smoke" else ""))
fig.tight_layout()
comparison_plot_path = OUT_DIR / "retrieval_comparison.png"
fig.savefig(comparison_plot_path, dpi=150, bbox_inches="tight")
plt.close(fig)

for _plot_path in (validation_plot_path, diagnostics_plot_path, comparison_plot_path):
    print("Saved plot:", _plot_path)
    if Image is not None:
        display(Image(filename=str(_plot_path)))

# %% [markdown]
# ## Summary, saved artifacts, and download
#
# The saved summary is generated from the numbers above — no score is hard-coded. The artifact folder contains the resolved configuration, metrics, training log, three plots, the summary, and a zip archive.

# %%
def _scalar_metrics(m: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in m.items():
        if k.startswith("_") or isinstance(v, np.ndarray):
            continue
        if isinstance(v, (np.floating, float)):
            out[k] = float(v)
        elif isinstance(v, (np.integer, int)):
            out[k] = int(v)
    return out


def _fmt_pp(x: float) -> str:
    return f"{x * 100:+.2f} pp"


def _ci_text(entry: Dict[str, float]) -> str:
    return f"{_fmt_pp(entry['diff'])} (95% CI {_fmt_pp(entry['ci_low'])} to {_fmt_pp(entry['ci_high'])})"


def _effect_word(entry: Dict[str, float]) -> str:
    if entry["ci_low"] > 0:
        return "improved"
    if entry["ci_high"] < 0:
        return "decreased"
    return "no clear change"


def _eval_phrase(boot: Dict[str, Dict[str, float]]) -> str:
    r1 = _effect_word(boot["r@1"])
    r5 = _effect_word(boot["r@5"])
    mrr = _effect_word(boot["mrr"])
    return f"R@1 {r1}, R@5 {r5}, MRR {mrr}"


# Save the step-wise training log used for the plots.
training_log_df = pd.DataFrame(training_rows)
training_log_path = OUT_DIR / "training_log.csv"
training_log_df.to_csv(training_log_path, index=False)

# Config and environment record.
config_record = json.loads(json.dumps(CONFIG))
config_record["data"] = DATA_STATS
config_record["environment"] = ENV_INFO
config_record["output_dir"] = str(OUT_DIR)
config_path = OUT_DIR / "config.json"
config_path.write_text(json.dumps(config_record, indent=2), encoding="utf-8")

# Machine-readable metrics.
def validation_payload(records):
    return [{"step": int(r["step"]), "fraction": float(r["fraction"]),
             "metrics": _scalar_metrics(r["metrics"])} for r in records]

metrics_record = {
    "profile": CONFIG["profile"],
    "quick_run": bool(CONFIG["profile"] == "smoke"),
    "data": DATA_STATS,
    "test": {name: _scalar_metrics(m) for name, m in MODEL_RESULTS.items()},
    "random_chance": {k: float(v) for k, v in chance_test.items()},
    "bootstrap": {
        "good_minus_baseline": boot_vs_baseline,
        "good_minus_mismatched": boot_vs_mismatch,
    },
    "baseline_validation": _scalar_metrics(baseline_val_metrics),
    "validation_history": {
        "good": validation_payload(good_validation),
        "mismatched": validation_payload(bad_validation),
    },
    "runtime_seconds": {
        "baseline_eval": float(baseline_eval_seconds),
        "good_train": float(good_runtime),
        "mismatched_train": float(bad_runtime),
        "total_notebook_so_far": float(time.time() - RUN_START),
    },
    "collapsed_metrics_note": "std_mean/effective_rank/mean_offdiag_cos are training-batch diagnostics, not test metrics.",
}
metrics_path = OUT_DIR / "metrics.json"
metrics_path.write_text(json.dumps(metrics_record, indent=2), encoding="utf-8")

# Plain-language, data-driven summary.
lines: List[str] = []
if CONFIG["profile"] == "smoke":
    lines += ["> **SMOKE ONLY — NOT A SCIENTIFIC RESULT.** This run used tiny subsets to check the code path.", ""]
lines += [
    "# text-jepa-mini — result summary",
    "",
    "## Question",
    "Does training MiniLM as a text JEPA on same-image caption pairs improve held-out same-image caption retrieval over the pretrained encoder, and does the gain disappear with mismatched pairs?",
    "",
    "## Setup",
    f"- Dataset: `{CONFIG['dataset_name']}` (pair config, pinned revision), {DATA_STATS['rows']:,} rows / {DATA_STATS['caption_cycles_found']:,} caption cycles (mostly five captions) -> {DATA_STATS['eligible_image_groups']:,} eligible image groups; six singleton groups excluded.",
    f"- Split: {DATA_STATS['split_groups']['train']:,} train / {DATA_STATS['split_groups']['val']:,} validation / {DATA_STATS['split_groups']['test']:,} test groups. No image group crosses splits.",
    f"- Selected training images: {DATA_STATS['selected_train_groups']:,} -> {DATA_STATS['train_pairs']:,} caption pairs per arm; {CONFIG['epochs']} epoch(s) x {STEPS_PER_EPOCH} steps = {PLANNED_STEPS} optimizer steps, batch size {CONFIG['batch_size']}.",
    f"- Evaluation: {good_test_metrics['n_images']:,} held-out test images -> {good_test_metrics['n_queries']:,} captions as queries and candidates; L−1 relevant alternatives per query (L = that image's caption count); macro average over image groups.",
    f"- Encoder: `{CONFIG['model_name']}` at revision `{CONFIG['model_revision'][:12]}…`, 384-d mean-pooled embeddings; predictor 384→768→384; EMA target 0.99→0.999.",
    f"- Training used tensor-core-friendly FP16 autocast/gradient scaling only on CUDA; primary metrics use the final EMA target encoder.",
    "",
    "## Held-out test results",
    "",
    "| Model | R@1 | R@5 | MRR |",
    "|---|---:|---:|---:|",
]
for _, row in results_df.iterrows():
    lines.append(f"| {row['Model']} | {row['R@1']:.4f} | {row['R@5']:.4f} | {row['MRR']:.4f} |")
lines += [
    "",
    f"Exact random-retrieval chance for {good_test_metrics['n_images']:,} images: R@1 = {chance_test['r@1']:.6f}, R@5 = {chance_test['r@5']:.6f}. MRR has no closed-form chance shown here.",
    "",
    "## Good-view JEPA minus pretrained baseline",
    "",
    f"- R@1: {_ci_text(boot_vs_baseline['r@1'])} — {_effect_word(boot_vs_baseline['r@1'])}.",
    f"- R@5: {_ci_text(boot_vs_baseline['r@5'])} — {_effect_word(boot_vs_baseline['r@5'])}.",
    f"- MRR: {_ci_text(boot_vs_baseline['mrr'])} — {_effect_word(boot_vs_baseline['mrr'])}.",
    "",
    "## Good-view JEPA minus mismatched-pair JEPA",
    "",
    f"- R@1: {_ci_text(boot_vs_mismatch['r@1'])} — {_effect_word(boot_vs_mismatch['r@1'])}.",
    f"- R@5: {_ci_text(boot_vs_mismatch['r@5'])} — {_effect_word(boot_vs_mismatch['r@5'])}.",
    f"- MRR: {_ci_text(boot_vs_mismatch['mrr'])} — {_effect_word(boot_vs_mismatch['mrr'])}.",
    "",
    "## Plain-language reading",
    "",
]
base_phrase = _eval_phrase(boot_vs_baseline)
match_phrase = _eval_phrase(boot_vs_mismatch)
lines.append(
    f"Relative to the pretrained encoder, the good-view arm showed: {base_phrase} (group-bootstrap 95% intervals). "
    f"Relative to the mismatched-pair control, the good-view arm showed: {match_phrase}."
)
if boot_vs_baseline["r@1"]["ci_low"] > 0 and boot_vs_baseline["r@5"]["ci_low"] > 0:
    lines.append("In this run, same-image JEPA training improved both R@1 and R@5 over the strong pretrained baseline at the 95% bootstrap level.")
elif boot_vs_baseline["r@1"]["ci_high"] < 0 and boot_vs_baseline["r@5"]["ci_high"] < 0:
    lines.append("In this run, same-image JEPA training scored worse than the pretrained baseline on both R@1 and R@5. This is a valid, informative negative result for this setup.")
else:
    lines.append("In this run, the effect on the pretrained baseline is mixed or not clearly distinguishable from zero. The interval estimates above are the result; there is no guaranteed win.")
if boot_vs_mismatch["r@1"]["ci_low"] > 0 or boot_vs_mismatch["r@5"]["ci_low"] > 0:
    lines.append("The good-view arm also separated positively from the mismatched-pair control on at least one ranking metric, consistent with pairing quality mattering.")
elif boot_vs_mismatch["r@1"]["ci_high"] < 0 or boot_vs_mismatch["r@5"]["ci_high"] < 0:
    lines.append("The good-view arm scored below the mismatched-pair control on at least one ranking metric; in this run, same-scene pairing did not produce a clearer gain than mismatched pairing.")
else:
    lines.append("The good-view arm did not clearly separate from the mismatched-pair control on R@1 or R@5; treat any baseline gain as insufficient evidence that same-scene pairing specifically caused it.")

lines += [
    "",
    "## Training diagnostics",
    f"- Good-view final batch: mean per-dim std {good_history[-1]['std_mean']:.4f}, effective rank {good_history[-1]['effective_rank']:.2f}, mean pairwise cosine {good_history[-1]['mean_offdiag_cos']:.4f}.",
    f"- Mismatched final batch: mean per-dim std {bad_history[-1]['std_mean']:.4f}, effective rank {bad_history[-1]['effective_rank']:.2f}, mean pairwise cosine {bad_history[-1]['mean_offdiag_cos']:.4f}.",
    f"- Runtime: baseline eval {baseline_eval_seconds:.1f}s; good-view training {good_runtime:.1f}s; mismatched training {bad_runtime:.1f}s.",
    "",
    "## Limits",
    "- Text-only mechanism test: no images, no vision encoder, no cross-modal alignment claim, and not a replication of the cited paper.",
    "- MiniLM is already pretrained on large text corpora; this measures additional JEPA training over those weights, not learning a world model from scratch.",
    "- COCO captions are human-written from images and are weak positives (not strict paraphrases); they carry image-grounded information.",
    "- The mismatched-pair control uses random unrelated captions from the same dataset; it is not the paper's related-chunk 'bad views'.",
    "- One seed, one fixed architecture, and a 40,000-image subset in the main profile; intervals are group-bootstrap intervals conditional on this run and do not include training-seed variance.",
    "- The anti-collapse barrier is a simple differentiable standard-deviation hinge, not the full LeJEPA/SIGReg method.",
    "- No hyperparameter tuning on the test set. A null or negative result is reported as-is.",
    "",
    "## Files",
    "- `config.json`, `metrics.json`, `training_log.csv`, `validation_curves.png`, `training_diagnostics.png`, `retrieval_comparison.png`, `summary.md`, `text-jepa-mini-results.zip`",
]
if CONFIG["profile"] == "smoke":
    lines.insert(2, "")
summary_text = "\n".join(lines).rstrip() + "\n"
summary_path = OUT_DIR / "summary.md"
summary_path.write_text(summary_text, encoding="utf-8")

# Zip the seven content artifacts (the zip cannot contain itself).
artifacts_to_zip = [config_path, metrics_path, training_log_path, validation_plot_path,
                    diagnostics_plot_path, comparison_plot_path, summary_path]
zip_path = OUT_DIR / "text-jepa-mini-results.zip"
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
print("All artifact checks passed.")
try:
    from google.colab import files as colab_files
    colab_files.download(str(zip_path))
except Exception as _download_exc:
    print("Automatic browser download is unavailable here. Download the zip from the Colab file browser:", zip_path)
if Markdown is not None:
    display(Markdown(summary_text))

# %% [markdown]
# ## How to read this result, and what to try next
#
# **A positive result** would be good-view JEPA above the pretrained baseline on held-out R@1/R@5 with a group-bootstrap interval above zero, plus a positive separation from the mismatched-pair control. The control matters: if both training arms help equally, the gain may reflect extra domain adaptation rather than same-scene pairing.
#
# **A null or negative result** is still useful. It could mean the pretrained encoder is already strong, the learning-rate/regularization settings do not suit retrieval fine-tuning, the barrier/EMA settings are not ideal, or this training budget is too small or too large. The notebook deliberately keeps the fixed test set untouched by tuning; the honest test result stands.
#
# **Principled next steps** (each would be a new experiment with its own validation decisions): run multiple seeds and report variance; use the full training split; try another encoder LR or epoch count chosen on validation only; compare a simple variance/covariance or LeJEPA-style regularizer; add a frozen-encoder linear probe; and only later, separately, consider a cross-modal alignment evaluation. Do not change the test protocol to manufacture a win.
#
# **Scope reminder.** This is a text-only training-mechanism test. COCO captions are grounded in images because people wrote them while looking at images, and MiniLM is pretrained. It does not show that pure next-token prediction or pure language is equivalent to vision, nor that the paper's full claims were replicated.
