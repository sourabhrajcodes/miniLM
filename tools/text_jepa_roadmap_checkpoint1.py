# %% [markdown]
# # Roadmap checkpoint 1 for text-jepa-mini — reproducibility, fresh confirmation set, and Qwen benchmark
#
# This notebook executes the first validation milestones from ChatGPT's production roadmap:

# **Research question.** Does the contrastive-only gain replicate across three independent seeds on a fresh unused confirmation gallery, and how does the resulting MiniLM compare with Qwen3-Embedding-0.6B and BGE-small on the same retrieval benchmark?
#
# 1. **Three independent seeds** of the successful contrastive-only configuration (seeds 42, 123, 456; 1,000 steps each, top two MiniLM layers, JEPA disabled).
# 2. A **fresh confirmation set**: 2,000 test groups and 2,000 validation groups that were *never used* in the earlier development decisions. We first exclude the exact historical validation/test subsets (seeds 44/45) from their splits, then sample from what remains.
# 3. A **same-gallery benchmark against Qwen3-Embedding-0.6B** (native 1,024-d and its supported 384-d truncated/renormalized representation) and BGE-small-en-v1.5.
# 4. Automated **go/no-go gates** from the roadmap:
#    - all three seeds beat pretrained MiniLM on fresh R@1;
#    - mean R@1 improvement ≥ 1.0 pp;
#    - across-seed R@1 standard deviation < 0.5 pp.
#
# Everything is text-only on the same fixed caption-retrieval protocol. This is a COCO-domain benchmark, not the final human-judged video-editor benchmark from the roadmap. Qwen is evaluated symmetrically without a query instruction, which matches this benchmark; an instructed query→description benchmark is a later, separate test.
#
# **Scope and limitations.** This is one fresh COCO confirmation set and three training seeds, not the full eight-week product roadmap. It does not include hard-negative mining, a new domain dataset, latency p95 measurements, or a human-judged video-editor benchmark. A supplemental Okapi BM25 keyword baseline is computed afterwards on the identical fresh groups by `tools/roadmap_bm25_baseline.py` and appended to the saved artifacts. Qwen is evaluated without query instructions in symmetric caption mode; that is a benchmark convention, not a claim that Qwen is fully optimized.

# %% [markdown]
# ## Setup and configuration

# %%
import importlib.util
import subprocess
import sys

for _pkg in ("transformers", "datasets"):
    if importlib.util.find_spec(_pkg) is None:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", _pkg])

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
from statistics import mean, stdev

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

QUICK_RUN = False  # True = tiny smoke check; False = full roadmap checkpoint


def build_config(quick: bool) -> dict:
    cfg = dict(
        profile="smoke" if quick else "main",
        train_groups=512 if quick else 40_000,
        batch_groups=16 if quick else 128,
        total_steps=12 if quick else 1_000,
        top_layers=2,
        encoder_lr=3e-6,
        weight_decay=0.01,
        warmup_fraction=0.10,
        grad_clip=1.0,
        tau=0.05,
        max_length=64,
        seeds=[42] if quick else [42, 123, 456],
        eval_steps=[4, 8, 12] if quick else [100, 250, 500, 750, 1_000],
        val_images=64 if quick else 2_000,
        test_images=64 if quick else 2_000,
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
        dataset_name="sentence-transformers/coco-captions",
        dataset_revision="bd2601822b9af9a41656d678ffbd5c80d81e276a",
        qwen_name="Qwen/Qwen3-Embedding-0.6B",
        bge_name="BAAI/bge-small-en-v1.5",
        qwen_batch_size=4 if quick else 32,
        bge_batch_size=16 if quick else 64,
        benchmark_qwen=not quick,
        benchmark_bge=not quick,
        fresh_val_seed=707,
        fresh_test_seed=808,
    )
    return cfg


CFG = build_config(QUICK_RUN)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEVICE.type != "cuda":
    raise RuntimeError("This roadmap checkpoint requires a Colab T4 GPU.")


def seed_all(seed: int) -> None:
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
RUN_START = time.time()
BASE_DIR = Path("/content") if Path("/content").is_dir() else Path.cwd()
OUT_DIR = BASE_DIR / "roadmap-checkpoint1-results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ENV_INFO = {
    "python": sys.version.split()[0], "torch": torch.__version__, "transformers": transformers.__version__,
    "datasets": datasets.__version__, "numpy": np.__version__, "pandas": pd.__version__,
    "platform": platform.platform(), "gpu": torch.cuda.get_device_name(0), "cuda": torch.version.cuda,
    "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2),
}
print("Environment:", json.dumps(ENV_INFO, indent=2))
print("Mode:", CFG["profile"].upper(), "| QUICK_RUN =", QUICK_RUN)
print(json.dumps(CFG, indent=2))

# %% [markdown]
# ## Data: same split, but fresh confirmation and validation galleries
#
# The original run selected a 512-group validation subset with seed 44 and a 2,000-group historical test subset with seed 45. Those subsets informed several design decisions. We exclude them and sample **new** 2,000-group validation and 2,000-group confirmation sets from the remaining groups in the same original validation/test splits. Training groups are unchanged. This gives a cleaner fresh test while preserving the group-disjoint protocol.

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


ds = load_dataset(CFG["dataset_name"], name="pair", split="train", revision=CFG["dataset_revision"])
all_groups = extract_caption_groups(ds)
if len(ds) != 414_010 or len(all_groups) != 82_796:
    raise ValueError("Unexpected dataset size or cycle count")
cycle_counts = dict(sorted(Counter(map(len, all_groups)).items()))
if cycle_counts != {1: 6, 2: 7, 3: 8, 4: 92, 5: 82_500, 6: 183}:
    raise ValueError(f"Unexpected cycle lengths: {cycle_counts}")
groups = [g for g in all_groups if len(g) >= 2]
assert len(groups) == 82_790
del all_groups, ds
gc.collect()

splits = make_splits(len(groups), seed=42)
selected_train = choose(splits["train"], CFG["train_groups"], 43, sort=False)
# Exact historical subsets from the original notebook; exclude them.
old_val = choose(splits["val"], 512, 44)
old_test = choose(splits["test"], 2_000, 45)
fresh_val = choose(splits["val"], CFG["val_images"], CFG["fresh_val_seed"], exclude=old_val)
fresh_test = choose(splits["test"], CFG["test_images"], CFG["fresh_test_seed"], exclude=old_test)
for a, b in ((old_val, fresh_val), (old_test, fresh_test), (selected_train, fresh_val), (selected_train, fresh_test)):
    assert len(np.intersect1d(a, b)) == 0
assert len(np.intersect1d(fresh_val, fresh_test)) == 0

val_texts, val_labels = caption_pool(fresh_val, groups)
test_texts, test_labels = caption_pool(fresh_test, groups)
DATA_STATS = {
    "caption_cycles_found": 82_796, "eligible_groups": 82_790,
    "cycle_length_distribution": {str(k): v for k, v in cycle_counts.items()},
    "splits": {k: int(len(v)) for k, v in splits.items()},
    "selected_train_groups": int(len(selected_train)),
    "old_val_groups_excluded": int(len(old_val)), "old_test_groups_excluded": int(len(old_test)),
    "fresh_val_groups": int(len(fresh_val)), "fresh_test_groups": int(len(fresh_test)),
    "fresh_test_captions": int(len(test_texts)),
    "fresh_val_captions": int(len(val_texts)),
}
print(json.dumps(DATA_STATS, indent=2))
print("Fresh test/validation groups are disjoint from training and from the historical validation/test subsets.")

# %% [markdown]
# ## Evaluation utilities — same retrieval protocol as the original experiment

# %%
def random_chance(group_sizes):
    sizes = np.asarray(group_sizes, dtype=np.int64)
    total = int(sizes.sum()); denom = total - 1; k = min(5, denom)
    return {"r@1": float(((sizes - 1) / denom).mean()),
            "r@5": float(np.mean([1 - math.comb(total - int(L), k) / math.comb(denom, k) for L in sizes]))}


@torch.no_grad()
def retrieval_metrics(embeddings, group_labels, query_chunk=512):
    if not torch.is_tensor(embeddings):
        embeddings = torch.as_tensor(embeddings)
    emb = F.normalize(embeddings.detach().float().cpu(), dim=1)
    labels = torch.as_tensor(np.asarray(group_labels), dtype=torch.long)
    M = emb.shape[0]; k = min(5, M - 1)
    if M != len(labels) or M < 2:
        raise ValueError("bad retrieval shapes")
    r1 = torch.empty(M); r5 = torch.empty(M); mrr = torch.empty(M)
    pos = torch.arange(M)
    for s in range(0, M, query_chunk):
        e = min(s + query_chunk, M)
        sims = emb[s:e] @ emb.T
        rows = torch.arange(e - s)
        sims[rows, torch.arange(s, e)] = -float("inf")
        order = torch.argsort(sims, dim=1, descending=True, stable=True)
        rel = (labels[order] == labels[s:e, None]) & (order != pos[s:e, None])
        first = torch.where(rel, pos[None, :], torch.full((1, M), M, dtype=torch.long)).min(dim=1).values
        mrr[s:e] = torch.where(first < M, 1.0 / (first.float() + 1), torch.zeros_like(first, dtype=torch.float32))
        r1[s:e] = rel[:, 0].float()
        r5[s:e] = rel[:, :k].any(dim=1).float()
    uniq, inv = np.unique(labels.numpy(), return_inverse=True)
    counts = np.bincount(inv).astype(np.float64)
    def pg(v):
        return np.bincount(inv, weights=v.numpy().astype(np.float64), minlength=len(uniq)) / counts
    r1g, r5g, mrrg = pg(r1), pg(r5), pg(mrr)
    ch = random_chance(counts)
    return {"r@1": float(r1g.mean()), "r@5": float(r5g.mean()), "mrr": float(mrrg.mean()),
            "random_r@1": float(ch["r@1"]), "random_r@5": float(ch["r@5"]),
            "n_images": int(len(uniq)), "n_queries": int(M),
            "r@1_per_group": r1g, "r@5_per_group": r5g, "mrr_per_group": mrrg}


def paired_bootstrap(a, b, n_boot=1000, seed=42):
    n = len(a["r@1_per_group"])
    idx = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))
    out = {}
    for k in ("r@1", "r@5", "mrr"):
        av, bv = np.asarray(a[f"{k}_per_group"], float), np.asarray(b[f"{k}_per_group"], float)
        d = av[idx].mean(1) - bv[idx].mean(1)
        out[k] = {"diff": float(av.mean() - bv.mean()),
                  "ci_low": float(np.percentile(d, 2.5)), "ci_high": float(np.percentile(d, 97.5))}
    return out


def scalar(m):
    return {k: (float(v) if isinstance(v, (float, np.floating)) else int(v) if isinstance(v, (int, np.integer)) else v)
            for k, v in m.items() if not isinstance(v, np.ndarray) and not k.startswith("_")}


# %% [markdown]
# ## Encoder and contrastive training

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
    assert n > 0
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
            anchors.append(block[int(i)]); targets.append(block[int(j)])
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


def eval_minilm(encoder, texts, labels):
    return retrieval_metrics(embed_minilm(encoder, tokenizer, texts), labels)


def train_seed(seed, base_backbone, train_ids, val_texts, val_labels, baseline_val_metrics, eval_fn):
    seed_all(seed)
    online = TextEncoder(copy.deepcopy(base_backbone)).to(DEVICE)
    n_trainable = freeze_to_top(online, CFG["top_layers"])
    seed_all(seed)  # common RNG start for dropout; predictor absent
    opt = torch.optim.AdamW([p for p in online.parameters() if p.requires_grad],
                           lr=CFG["encoder_lr"], weight_decay=CFG["weight_decay"])
    total = CFG["total_steps"]
    warmup = max(1, round(CFG["warmup_fraction"] * total))
    def lr_lambda(s):
        if s < warmup:
            return (s + 1) / warmup
        p = (s - warmup) / max(1, total - warmup)
        return .5 * (1 + math.cos(math.pi * p))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    stream = group_stream(train_ids, total, CFG["batch_groups"], seed + 101)
    val = [{"step": 0, "metrics": baseline_val_metrics}]
    hist = []
    t0 = time.time()
    for step, (ta_txt, tb_txt) in enumerate(stream, 1):
        online.train()
        ta = tokenizer(ta_txt, padding=True, truncation=True, max_length=CFG["max_length"], return_tensors="pt")
        tb = tokenizer(tb_txt, padding=True, truncation=True, max_length=CFG["max_length"], return_tensors="pt")
        ids_a, mask_a = ta["input_ids"].to(DEVICE), ta["attention_mask"].to(DEVICE)
        ids_b, mask_b = tb["input_ids"].to(DEVICE), tb["attention_mask"].to(DEVICE)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            za = online(ids_a, mask_a); zb = online(ids_b, mask_b)
            loss = info_nce(za, zb, CFG["tau"])
        lr_now = float(opt.param_groups[0]["lr"])
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_([p for p in online.parameters() if p.requires_grad], CFG["grad_clip"])
        scaler.step(opt); scaler.update(); sched.step()
        hist.append({"seed": seed, "step": step, "nce_loss": float(loss.detach().item()),
                     "grad_norm": float(gn.item() if hasattr(gn, "item") else gn), "lr": lr_now})
        if step % max(1, total // 10) == 0 or step == total:
            print(f"[seed {seed}] step {step}/{total} | NCE {hist[-1]['nce_loss']:.4f} | {time.time()-t0:.1f}s")
        if step in CFG["eval_steps"]:
            mv = eval_fn(online, val_texts, val_labels)
            val.append({"step": step, "metrics": mv})
            print(f"[seed {seed}] val step {step}: R@1={mv['r@1']:.4f} R@5={mv['r@5']:.4f} MRR={mv['mrr']:.4f}")
            online.train()
    rt = time.time() - t0
    return {"encoder": online, "history": hist, "validation": val, "runtime": rt, "trainable": n_trainable}


# %% [markdown]
# ## Pretrained baseline on the fresh confirmation set

# %%
tokenizer = AutoTokenizer.from_pretrained(CFG["model_name"], revision=CFG["model_revision"])
base_backbone = AutoModel.from_pretrained(CFG["model_name"], revision=CFG["model_revision"]).to(DEVICE).eval()
baseline_encoder = TextEncoder(base_backbone).to(DEVICE)
t0 = time.time()
baseline_val = eval_minilm(baseline_encoder, val_texts, val_labels)
baseline_test = eval_minilm(baseline_encoder, test_texts, test_labels)
baseline_embed_seconds = time.time() - t0
print(f"Baseline fresh validation: R@1={baseline_val['r@1']:.4f} R@5={baseline_val['r@5']:.4f} MRR={baseline_val['mrr']:.4f}")
print(f"Baseline fresh confirmation: R@1={baseline_test['r@1']:.4f} R@5={baseline_test['r@5']:.4f} MRR={baseline_test['mrr']:.4f}")
print("Random chance:", random_chance(np.bincount(test_labels)))

# %% [markdown]
# ## Three independent seeds — contrastive-only, identical recipe

# %%
seed_runs = {}
for seed in CFG["seeds"]:
    print("=" * 70 + f" SEED {seed} " + "=" * 70)
    run = train_seed(seed, base_backbone, selected_train, val_texts, val_labels, baseline_val, eval_minilm)
    tm = eval_minilm(run["encoder"], test_texts, test_labels)
    seed_runs[seed] = {"test": tm, "validation": run["validation"], "history": run["history"],
                       "runtime": run["runtime"], "trainable": run["trainable"]}
    print(f"SEED {seed} FRESH TEST: R@1={tm['r@1']:.4f} R@5={tm['r@5']:.4f} MRR={tm['mrr']:.4f} | runtime={run['runtime']:.1f}s")
    del run
    gc.collect(); torch.cuda.empty_cache()

seed_test = {s: seed_runs[s]["test"] for s in CFG["seeds"]}
seed_r1 = np.array([seed_test[s]["r@1"] for s in CFG["seeds"]])
seed_r5 = np.array([seed_test[s]["r@5"] for s in CFG["seeds"]])
seed_mrr = np.array([seed_test[s]["mrr"] for s in CFG["seeds"]])
r1_ddof1 = float(np.std(seed_r1, ddof=1)) if len(seed_r1) > 1 else 0.0
seed_summary = {
    "seeds": CFG["seeds"],
    "r1_per_seed": seed_r1.tolist(), "r5_per_seed": seed_r5.tolist(), "mrr_per_seed": seed_mrr.tolist(),
    "r1_mean": float(seed_r1.mean()), "r1_std": r1_ddof1,
    "r5_mean": float(seed_r5.mean()), "r5_std": float(np.std(seed_r5, ddof=1)) if len(seed_r5) > 1 else 0.0,
    "mrr_mean": float(seed_mrr.mean()),
    "baseline_r1": float(baseline_test["r@1"]), "baseline_r5": float(baseline_test["r@5"]),
    "baseline_mrr": float(baseline_test["mrr"]),
    "mean_r1_improvement_pp": float((seed_r1.mean() - baseline_test["r@1"]) * 100),
    "r1_std_pp": float(r1_ddof1 * 100),
    "gate_all_seeds_above_baseline_r1": bool(np.all(seed_r1 > baseline_test["r@1"])),
    "gate_mean_improvement_ge_1pp": bool((seed_r1.mean() - baseline_test["r@1"]) * 100 >= 1.0),
    "gate_std_lt_0_5pp": bool(r1_ddof1 * 100 < 0.5),
}
seed_summary["gate_pass"] = bool(seed_summary["gate_all_seeds_above_baseline_r1"] and
                                  seed_summary["gate_mean_improvement_ge_1pp"] and seed_summary["gate_std_lt_0_5pp"])
print(json.dumps(seed_summary, indent=2))

# %% [markdown]
# ## Benchmark Qwen3-Embedding-0.6B and BGE-small on the same fresh confirmation gallery
#
# Qwen is a symmetric embedding model benchmark here: both the query caption and candidate captions are encoded without an instruction. We report native 1,024-d and Qwen's supported reduced 384-d representation (first 384 dimensions, renormalized). An instruction-tuned query→description benchmark belongs to the later real-world product dataset.

# %%
benchmark_results = {}
if CFG["benchmark_qwen"] or CFG["benchmark_bge"]:
    # Qwen3-Embedding-0.6B: last-token pooling, left padding (model-card recipe).
    qwen_tok = AutoTokenizer.from_pretrained(CFG["qwen_name"])
    qwen_tok.padding_side = "left"
    try:
        qwen_model = AutoModel.from_pretrained(CFG["qwen_name"], dtype=torch.float16).to(DEVICE).eval()
    except TypeError:
        qwen_model = AutoModel.from_pretrained(CFG["qwen_name"], torch_dtype=torch.float16).to(DEVICE).eval()
    def last_token_pool(last_hidden_states, attention_mask):
        left_padding = (attention_mask[:, -1].sum() == attention_mask.shape[0])
        if left_padding:
            return last_hidden_states[:, -1]
        seq = attention_mask.sum(dim=1) - 1
        return last_hidden_states[torch.arange(last_hidden_states.shape[0], device=last_hidden_states.device), seq]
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
    qemb = embed_qwen(test_texts, batch_size=CFG["qwen_batch_size"])
    q_seconds = time.time() - t0
    benchmark_results["Qwen3-Embedding-0.6B (1024-d)"] = {
        "metrics": retrieval_metrics(qemb, test_labels), "embed_seconds": q_seconds,
        "embedding_dim": int(qemb.shape[1]), "params": "0.6B", "instruction": "none (symmetric)",
    }
    qemb384 = F.normalize(qemb[:, :384].float(), p=2, dim=-1)
    benchmark_results["Qwen3-Embedding-0.6B (384-d)"] = {
        "metrics": retrieval_metrics(qemb384, test_labels), "embed_seconds": q_seconds,
        "embedding_dim": 384, "params": "0.6B", "instruction": "none (symmetric)",
    }
    print(f"Qwen3-Embedding-0.6B: 1024-d R@1={benchmark_results['Qwen3-Embedding-0.6B (1024-d)']['metrics']['r@1']:.4f}, "
          f"384-d R@1={benchmark_results['Qwen3-Embedding-0.6B (384-d)']['metrics']['r@1']:.4f} | {q_seconds:.1f}s")
    del qwen_model, qwen_tok
    del qemb, qemb384
    gc.collect(); torch.cuda.empty_cache()

    # BGE-small-en-v1.5: BERT CLS pooling + normalization, no query instruction in symmetric mode.
    bge_tok = AutoTokenizer.from_pretrained(CFG["bge_name"])
    bge_model = AutoModel.from_pretrained(CFG["bge_name"]).to(DEVICE).eval()
    @torch.no_grad()
    def embed_bge(texts, batch_size=64, max_length=64):
        out = []
        for s in range(0, len(texts), batch_size):
            tok = bge_tok(texts[s:s + batch_size], padding=True, truncation=True,
                          max_length=max_length, return_tensors="pt").to(DEVICE)
            h = bge_model(**tok).last_hidden_state[:, 0]
            out.append(F.normalize(h.float(), p=2, dim=-1).cpu())
        return torch.cat(out, 0)
    t0 = time.time()
    bemb = embed_bge(test_texts, batch_size=CFG["bge_batch_size"])
    b_seconds = time.time() - t0
    benchmark_results["BGE-small-en-v1.5 (384-d)"] = {
        "metrics": retrieval_metrics(bemb, test_labels), "embed_seconds": b_seconds,
        "embedding_dim": int(bemb.shape[1]), "params": "33M", "instruction": "none (symmetric)",
    }
    print(f"BGE-small-en-v1.5: R@1={benchmark_results['BGE-small-en-v1.5 (384-d)']['metrics']['r@1']:.4f} | {b_seconds:.1f}s")
    del bge_model, bge_tok, bemb
    gc.collect(); torch.cuda.empty_cache()

# %% [markdown]
# ## Gate report and model comparison

# %%
rows = [{"Model": "MiniLM-L6-v2 pretrained", "R@1": baseline_test["r@1"], "R@5": baseline_test["r@5"], "MRR": baseline_test["mrr"], "dim": 384, "params": "22.7M"}]
for s in CFG["seeds"]:
    m = seed_test[s]
    rows.append({"Model": f"Contrastive-only seed {s}", "R@1": m["r@1"], "R@5": m["r@5"], "MRR": m["mrr"], "dim": 384, "params": "22.7M"})
for name, rec in benchmark_results.items():
    m = rec["metrics"]
    rows.append({"Model": name, "R@1": m["r@1"], "R@5": m["r@5"], "MRR": m["mrr"], "dim": rec["embedding_dim"], "params": rec["params"]})
comparison_df = pd.DataFrame(rows)
comparison_df["R@1_pp_vs_baseline"] = (comparison_df["R@1"] - baseline_test["r@1"]) * 100
print(comparison_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

qwen_entry = benchmark_results.get("Qwen3-Embedding-0.6B (1024-d)")
best_ours_r1 = float(seed_r1.mean())
if qwen_entry is not None:
    qgap = (qwen_entry["metrics"]["r@1"] - best_ours_r1) * 100
    print(f"\nQwen native R@1 − our seed-mean R@1 = {qgap:+.2f} pp")
    if qgap < 0:
        decision = "Our model beats Qwen on this fresh benchmark — continue specialization."
    elif qgap <= 2:
        decision = "Within 2 pp of Qwen on this fresh benchmark — lightweight candidate; compare cost."
    elif qgap <= 5:
        decision = "Qwen wins by 2–5 pp — investigate hybrid retrieval or distillation."
    else:
        decision = "Qwen wins by more than 5 pp — prefer Qwen unless our cost advantage is decisive."
else:
    qgap = None
    decision = "Qwen benchmark not run in this profile."
print("Competitive decision rule:", decision)

# %% [markdown]
# ## Plots and saved artifacts

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
for ax, metric, title in zip(axes, ("r@1", "r@5"), ("Fresh validation R@1", "Fresh validation R@5")):
    for s in CFG["seeds"]:
        recs = seed_runs[s]["validation"]
        ax.plot([r["step"] for r in recs], [r["metrics"][metric] for r in recs], marker="o", label=f"seed {s}")
    ax.axhline(baseline_val[metric], color="#6b7280", linestyle="--", label="pretrained baseline")
    ax.set_xlabel("Optimizer step"); ax.set_ylabel(metric.upper()); ax.set_title(title); ax.grid(alpha=.3); ax.legend(fontsize=8)
fig.suptitle(f"Seed validation on fresh 2,000-group gallery — {CFG['profile']} profile")
fig.tight_layout(); val_plot = OUT_DIR / "validation_curves.png"; fig.savefig(val_plot, dpi=150, bbox_inches="tight"); plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
for ax, metric in zip(axes, ("r@1", "r@5", "mrr")):
    vals = [baseline_test[metric]] + [seed_test[s][metric] for s in CFG["seeds"]]
    labels = ["Pretrained\nMiniLM"] + [f"Seed\n{s}" for s in CFG["seeds"]]
    cols = ["#6b7280"] + ["#2563eb"] * len(CFG["seeds"])
    display_names = {
        "Qwen3-Embedding-0.6B (1024-d)": "Qwen3\n1024-d",
        "Qwen3-Embedding-0.6B (384-d)": "Qwen3\n384-d",
        "BGE-small-en-v1.5 (384-d)": "BGE-small\n384-d",
    }
    for name, rec in benchmark_results.items():
        vals.append(rec["metrics"][metric]); labels.append(display_names.get(name, name.split(" (")[0])); cols.append("#dc2626")
    bars = ax.bar(range(len(vals)), vals, color=cols)
    ax.set_xticks(range(len(vals)), labels, fontsize=7, rotation=20, ha="right")
    ax.set_title(metric.upper()); ax.set_ylim(0, min(1.18, max(.1, max(vals) * 1.15 + .02))); ax.grid(axis="y", alpha=.3)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + ax.get_ylim()[1] * .02, f"{v:.3f}", ha="center", va="bottom", fontsize=7)
fig.suptitle("Fresh confirmation retrieval — MiniLM seeds vs embedding models")
fig.tight_layout(); comp_plot = OUT_DIR / "model_comparison.png"; fig.savefig(comp_plot, dpi=150, bbox_inches="tight"); plt.close(fig)
for p in (val_plot, comp_plot):
    print("Saved:", p)
    if Image is not None: display(Image(filename=str(p)))

# per-seed paired bootstrap vs baseline
boot_by_seed = {}
for s in CFG["seeds"]:
    b = paired_bootstrap(seed_test[s], baseline_test, 1000, 42)
    boot_by_seed[str(s)] = b
    print(f"Seed {s} − baseline R@1: {b['r@1']['diff']*100:+.2f} pp (95% CI {b['r@1']['ci_low']*100:+.2f}, {b['r@1']['ci_high']*100:+.2f})")

# history and config
hist_rows = []
for s in CFG["seeds"]:
    hist_rows.extend(seed_runs[s]["history"])
hist_df = pd.DataFrame(hist_rows); hist_df.to_csv(OUT_DIR / "training_log.csv", index=False)
config_record = json.loads(json.dumps(CFG)); config_record["data"] = DATA_STATS; config_record["environment"] = ENV_INFO
(OUT_DIR / "config.json").write_text(json.dumps(config_record, indent=2), encoding="utf-8")

metrics_record = {
    "profile": CFG["profile"], "data": DATA_STATS,
    "baseline_validation": scalar(baseline_val), "baseline_test": scalar(baseline_test),
    "seed_summary": seed_summary,
    "seed_validation": {str(s): [{"step": int(r["step"]), "metrics": scalar(r["metrics"])} for r in seed_runs[s]["validation"]] for s in CFG["seeds"]},
    "seed_bootstrap_vs_baseline": boot_by_seed,
    "seed_runtime_seconds": {str(s): float(seed_runs[s]["runtime"]) for s in CFG["seeds"]},
    "benchmark": {k: {"metrics": scalar(v["metrics"]), "embed_seconds": float(v["embed_seconds"]),
                      "embedding_dim": v["embedding_dim"], "params": v["params"], "instruction": v["instruction"]}
                  for k, v in benchmark_results.items()},
    "qwen_r1_gap_pp": qgap, "competitive_decision": decision,
    "baseline_embed_seconds_for_val_and_test": float(baseline_embed_seconds),
}
(OUT_DIR / "metrics.json").write_text(json.dumps(metrics_record, indent=2), encoding="utf-8")

lines = ["# Roadmap checkpoint 1 — reproducibility, fresh confirmation, and Qwen benchmark", ""]
if CFG["profile"] == "smoke":
    lines += ["> **SMOKE ONLY — NOT A SCIENTIFIC RESULT.**"]
lines += [
    "## Setup",
    f"- Fresh confirmation gallery: {len(fresh_test)} previously unused test groups → {len(test_texts):,} captions. Fresh validation gallery: {len(fresh_val)} previously unused validation groups → {len(val_texts):,} captions. Historical subsets (validation seed 44; test seed 45) were excluded.",
    f"- Seeds: {CFG['seeds']}; {CFG['total_steps']} steps each; {CFG['batch_groups']} groups × 2 captions; top-2 MiniLM layers; encoder LR 3e-6; τ={CFG['tau']}; JEPA disabled.",
    "- Qwen3-Embedding-0.6B was evaluated symmetrically without instruction in native 1,024-d and Qwen-supported 384-d (first 384 dims, renormalized).",
    "",
    "## Fresh confirmation results", "", "| Model | R@1 | R@5 | MRR | Dim | Params |", "|---|---:|---:|---:|---:|---:|",
]
for _, r in comparison_df.iterrows():
    lines.append(f"| {r['Model']} | {r['R@1']:.4f} | {r['R@5']:.4f} | {r['MRR']:.4f} | {int(r['dim'])} | {r['params']} |")
lines += ["", "## Reproducibility gates", "",
          f"- R@1 per seed: {', '.join(f'{v:.4f}' for v in seed_r1)}; mean {seed_r1.mean():.4f}; sample SD {r1_ddof1*100:.3f} pp; baseline {baseline_test['r@1']:.4f}.",
          f"- Mean improvement over baseline: {seed_summary['mean_r1_improvement_pp']:+.2f} pp.",
          f"- Gate A — all seeds above baseline R@1: {seed_summary['gate_all_seeds_above_baseline_r1']}",
          f"- Gate B — mean R@1 improvement ≥1.0 pp: {seed_summary['gate_mean_improvement_ge_1pp']}",
          f"- Gate C — across-seed R@1 SD <0.5 pp: {seed_summary['gate_std_lt_0_5pp']}",
          f"- **Seed-replication gate pass: {seed_summary['gate_pass']}**",
          "", f"**Competitive rule:** {decision}"]
if qwen_entry is not None:
    lines.append(f"- Qwen native R@1 = {qwen_entry['metrics']['r@1']:.4f}; our seed-mean R@1 = {seed_r1.mean():.4f}; Qwen gap = {qgap:+.2f} pp.")
    lines.append(f"- Embedding wall time on this T4 (fresh test captions only): Qwen {qwen_entry['embed_seconds']:.1f}s for {len(test_texts):,} captions (batch {CFG['qwen_batch_size']}); BGE-small {benchmark_results['BGE-small-en-v1.5 (384-d)']['embed_seconds']:.1f}s. The MiniLM baseline value ({baseline_embed_seconds:.1f}s) covers validation+confirmation embeddings and retrieval metrics, so it is not a matched latency comparison. No >=3x speed claim is made.")
lines += ["", "## Limits",
          "- COCO-domain symmetric caption retrieval; not the human-judged video-editor benchmark.",
          "- Qwen comparison uses symmetric no-instruction embeddings; instruction-tuned query→description retrieval can score differently.",
          "- One T4 wall-time measurement is an efficiency proxy, not a production p95 latency test.",
          "- The seed gate is a validity gate, not proof of commercial competitiveness; the real-domain dataset remains the next major step."]
summary_text = "\n".join(lines).rstrip() + "\n"
(OUT_DIR / "summary.md").write_text(summary_text, encoding="utf-8")

files_to_zip = [OUT_DIR / "config.json", OUT_DIR / "metrics.json", OUT_DIR / "training_log.csv", val_plot, comp_plot, OUT_DIR / "summary.md"]
zip_path = OUT_DIR / "roadmap-checkpoint1-results.zip"
with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for p in files_to_zip: zf.write(p, arcname=p.name)
with zipfile.ZipFile(zip_path) as zf:
    assert set(zf.namelist()) == {p.name for p in files_to_zip}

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
