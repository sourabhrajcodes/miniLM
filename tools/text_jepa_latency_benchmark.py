# %% [markdown]
# # Checkpoint 2A — matched T4 latency/cost benchmark (GPU FP16)
#
# This notebook follows `retrieval-sprint/kit/timing.md` and the frozen decision:
# **MiniLM-384 seed 42** (efficiency candidate), **Qwen3-Embedding-0.6B 1,024-d** (quality reference), and **Qwen3-Embedding-0.6B 384-d** (storage reference).
#
# Protocol in brief:
# - Seed-shuffle the fresh validation caption IDs with seed 1729; first 5,000 become documents, next 600 become distinct queries.
# - Same texts/order, dynamic padding, native tokenizers, 128-token maximum. Report clipping.
# - Index in host FP32; exact inner product; stable descending ranks, ascending doc-ID ties; return top five.
# - Warm 20 batches per arm/batch size per round; 200 batch-one queries (one call each) and 10 batches each at 8 and 32 per round; 3 rounds with arm order ABC → BCA → CAB.
# - Timing includes tokenization, transfers, full forward, pooling, FP32 normalization, CPU exact search, sort and ID return; CUDA synchronized before and after. Model loading excluded from query latency.
# - **Qwen-384 still performs the full forward pass for every query**; only the output slice and index shrink.
# - GPU FP16 only in this first pass; CPU FP32 fallback remains to be run in a separate pass. No T4 hourly price is assumed; report throughput and the cost formula.
#
# This notebook also deterministically reproduces the frozen seed-42 MiniLM checkpoint (all three saved metrics gated), records its fresh-confirmation R@1 (expected 0.470075), saves the complete encoder state plus a lightweight top-two-layer state, and checks reload equivalence.

# %%
import importlib.util
import subprocess
import sys
for _pkg in ("transformers", "datasets"):
    if importlib.util.find_spec(_pkg) is None:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", _pkg])

import os, io, gc, json, math, random, time, copy, hashlib, platform, zipfile, contextlib
from pathlib import Path
from collections import defaultdict

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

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
import transformers, datasets

try:
    from IPython.display import display, Markdown, Image
except ImportError:
    def display(x): print(x)
    def Markdown(x): return x
    Image = None

CFG = {
    "profile": "gpu-fp16",
    "seed_reproduce": 42,
    "expected_seed42_fresh": {"r@1": 0.470075, "r@5": 0.6988916666666668, "mrr": 0.5760762610970517},
    "seed_timing": 1729,
    "train_groups": 40_000,
    "batch_groups": 128,
    "total_steps": 1_000,
    "top_layers": 2,
    "encoder_lr": 3e-6,
    "weight_decay": 0.01,
    "warmup_fraction": 0.10,
    "grad_clip": 1.0,
    "tau": 0.05,
    "train_max_length": 64,
    "max_length": 128,
    "docs": 5_000,
    "queries": 600,
    "batch_sizes": [1, 8, 32],
    "rounds": 3,
    "warmup_batches": 20,
    "single_calls_per_round": 200,
    "batched_calls_per_round": 10,
    "cpu_threads": 2,
    "run_cpu": False,
    "model_name": "sentence-transformers/all-MiniLM-L6-v2",
    "model_revision": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    "qwen_name": "Qwen/Qwen3-Embedding-0.6B",
    "qwen_revision": "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
    "dataset_name": "sentence-transformers/coco-captions",
    "dataset_revision": "bd2601822b9af9a41656d678ffbd5c80d81e276a",
    "fresh_val_seed": 707,
    "fresh_test_seed": 808,
    "arms": ["MiniLM384", "Qwen1024", "Qwen384"],
    "gates": {"gpu_interactive_p95_ms_max": 100.0, "gpu_peak_reserved_gib_max": 12.0},
    "hourly_rate_usd": None,
    "price_source": None,
}
DEVICE = torch.device("cuda")
torch.set_num_threads(CFG["cpu_threads"])
if not torch.cuda.is_available():
    raise RuntimeError("T4 GPU required for the GPU FP16 pass")
# Kaggle exposes both /content and /kaggle/working; prefer /kaggle/working so outputs persist.
BASE_DIR = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else (Path("/content") if Path("/content").is_dir() else Path.cwd())
OUT_DIR = BASE_DIR / "retrieval-latency-results"
OUT_DIR.mkdir(parents=True, exist_ok=True)
RUN_START = time.time()
print("GPU:", torch.cuda.get_device_name(0), "| CUDA:", torch.version.cuda)
print(json.dumps(CFG, indent=2))

# %% [markdown]
# ## Reconstruct the exact fresh validation and confirmation galleries from checkpoint 1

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
        first = c1[start]; block = [first]; link = c2[start]; pos = start + 1
        while link != first:
            if pos >= len(c1) or c1[pos] != link:
                raise ValueError(f"Broken caption cycle at row {pos}")
            block.append(link); link = c2[pos]; pos += 1
            if len(block) > 64: raise ValueError("Caption cycle too long")
        groups.append(block); start = pos
    return groups


def make_splits(n, seed=42):
    perm = np.random.default_rng(seed).permutation(n)
    ntr, nv = int(.90 * n), int(.05 * n)
    out = {"train": perm[:ntr].astype(np.int64), "val": perm[ntr:ntr + nv].astype(np.int64), "test": perm[ntr + nv:].astype(np.int64)}
    assert len(np.intersect1d(out["train"], out["val"])) == 0
    assert len(np.intersect1d(out["train"], out["test"])) == 0
    assert len(np.intersect1d(out["val"], out["test"])) == 0
    return out


def choose(ids, n, seed, exclude=None, sort=True):
    arr = np.asarray(ids, dtype=np.int64)
    if exclude is not None: arr = np.setdiff1d(arr, np.asarray(exclude, dtype=np.int64))
    if n > len(arr): raise ValueError(f"Requested {n} from {len(arr)}")
    out = np.random.default_rng(seed).choice(arr, size=n, replace=False)
    return np.sort(out).astype(np.int64) if sort else out.astype(np.int64)


def caption_pool(ids, groups):
    texts, labels = [], []
    for pos, g in enumerate(np.asarray(ids, dtype=np.int64)):
        b = groups[int(g)]; texts.extend(b); labels.extend([pos] * len(b))
    return texts, np.asarray(labels, dtype=np.int64)


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


seed_all(42)
ds = load_dataset(CFG["dataset_name"], name="pair", split="train", revision=CFG["dataset_revision"])
all_groups = extract_caption_groups(ds)
assert len(ds) == 414_010 and len(all_groups) == 82_796
groups = [g for g in all_groups if len(g) >= 2]
assert len(groups) == 82_790
del all_groups, ds; gc.collect()
splits = make_splits(len(groups), 42)
selected_train = choose(splits["train"], CFG["train_groups"], 43, sort=False)
old_val = choose(splits["val"], 512, 44); old_test = choose(splits["test"], 2_000, 45)
fresh_val = choose(splits["val"], 2_000, CFG["fresh_val_seed"], exclude=old_val)
fresh_test = choose(splits["test"], 2_000, CFG["fresh_test_seed"], exclude=old_test)
val_texts, val_labels = caption_pool(fresh_val, groups)
test_texts, test_labels = caption_pool(fresh_test, groups)
assert len(val_texts) == 9_997 and len(test_texts) == 9_997
perm = np.random.default_rng(CFG["seed_timing"]).permutation(len(val_texts))
docs = [val_texts[int(i)] for i in perm[:CFG["docs"]]]
queries = [val_texts[int(i)] for i in perm[CFG["docs"]:CFG["docs"] + CFG["queries"]]]
assert len(docs) == 5_000 and len(queries) == 600 and len(set(perm[:5000]) & set(perm[5000:5600])) == 0
print("Reconstructed fresh val/test galleries; timing docs=5000, queries=600")

# %% [markdown]
# ## Minimal metrics for the reproduction check

# %%
@torch.no_grad()
def retrieval_metrics(embeddings, labels, chunk=512):
    emb = F.normalize(torch.as_tensor(embeddings).float().cpu(), dim=1)
    labels = torch.as_tensor(np.asarray(labels), dtype=torch.long); M = emb.shape[0]; k = min(5, M - 1)
    r1 = torch.empty(M); r5 = torch.empty(M); mrr = torch.empty(M); pos = torch.arange(M)
    for s in range(0, M, chunk):
        e = min(s + chunk, M); sims = emb[s:e] @ emb.T; rows = torch.arange(e - s); sims[rows, torch.arange(s, e)] = -float("inf")
        order = torch.argsort(sims, dim=1, descending=True, stable=True)
        rel = (labels[order] == labels[s:e, None]) & (order != pos[s:e, None])
        first = torch.where(rel, pos[None, :], torch.full((1, M), M, dtype=torch.long)).min(dim=1).values
        mrr[s:e] = torch.where(first < M, 1.0 / (first.float() + 1), torch.zeros_like(first, dtype=torch.float32))
        r1[s:e] = rel[:, 0].float(); r5[s:e] = rel[:, :k].any(dim=1).float()
    uniq, inv = np.unique(labels.numpy(), return_inverse=True); counts = np.bincount(inv).astype(float)
    def macro(v): return float((np.bincount(inv, weights=v.numpy().astype(np.float64), minlength=len(uniq)) / counts).mean())
    return {"r@1": macro(r1), "r@5": macro(r5), "mrr": macro(mrr), "n_images": len(uniq), "n_queries": M}

# %% [markdown]
# ## Deterministically reproduce the frozen MiniLM-384 seed-42 checkpoint

# %%
def mean_pool(h, mask):
    mask = mask.unsqueeze(-1).float()
    return (h.float() * mask).sum(1) / mask.sum(1).clamp(min=1e-9)


class TextEncoder(nn.Module):
    def __init__(self, backbone):
        super().__init__(); self.backbone = backbone
    def forward(self, input_ids, attention_mask):
        o = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        return F.normalize(mean_pool(o.last_hidden_state, attention_mask), p=2, dim=-1)


def freeze_to_top(encoder, k):
    for p in encoder.backbone.parameters(): p.requires_grad_(False)
    for layer in encoder.backbone.encoder.layer[-k:]:
        for p in layer.parameters(): p.requires_grad_(True)
    n = sum(p.numel() for p in encoder.parameters() if p.requires_grad)
    assert n > 0; return n


def info_nce(z_a, z_b, tau):
    B = z_a.size(0); zall = torch.cat([z_a, z_b], 0).float(); logits = zall @ zall.T / tau
    logits = logits.masked_fill(torch.eye(2 * B, dtype=torch.bool, device=z_a.device), -float("inf"))
    labels = torch.cat([torch.arange(B, 2 * B, device=z_a.device), torch.arange(0, B, device=z_a.device)])
    return F.cross_entropy(logits, labels)


def group_stream(selected_ids, total_steps, batch_groups, seed):
    rng = np.random.default_rng(seed); sel = np.asarray(selected_ids, dtype=np.int64)
    for _ in range(total_steps):
        gs = sel[rng.choice(len(sel), size=batch_groups, replace=False)]
        anchors, targets = [], []
        for g in gs:
            block = groups[int(g)]; i, j = rng.choice(len(block), size=2, replace=False)
            anchors.append(block[int(i)]); targets.append(block[int(j)])
        yield anchors, targets


@torch.no_grad()
def eval_fp32(encoder, tokenizer, texts, labels, batch_size=128, max_length=64):
    was = encoder.training; encoder.eval(); out = []
    for s in range(0, len(texts), batch_size):
        tok = tokenizer(texts[s:s + batch_size], padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        z = encoder(tok["input_ids"].to(DEVICE), tok["attention_mask"].to(DEVICE)); out.append(z.detach().float().cpu())
    encoder.train(was)
    return retrieval_metrics(torch.cat(out, 0), labels)


tokenizer = AutoTokenizer.from_pretrained(CFG["model_name"], revision=CFG["model_revision"])
base_backbone = AutoModel.from_pretrained(CFG["model_name"], revision=CFG["model_revision"]).to(DEVICE).eval()
seed_all(CFG["seed_reproduce"])
online = TextEncoder(copy.deepcopy(base_backbone)).to(DEVICE)
n_trainable = freeze_to_top(online, CFG["top_layers"])
seed_all(CFG["seed_reproduce"])
opt = torch.optim.AdamW([p for p in online.parameters() if p.requires_grad], lr=CFG["encoder_lr"], weight_decay=CFG["weight_decay"])
total = CFG["total_steps"]; warmup = max(1, round(CFG["warmup_fraction"] * total))
def lr_lambda(s):
    if s < warmup: return (s + 1) / warmup
    return .5 * (1 + math.cos(math.pi * (s - warmup) / max(1, total - warmup)))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
scaler = torch.amp.GradScaler("cuda", enabled=True)
stream = group_stream(selected_train, total, CFG["batch_groups"], CFG["seed_reproduce"] + 101)
t_repro = time.time(); losses = []
for step, (ta_txt, tb_txt) in enumerate(stream, 1):
    online.train()
    ta = tokenizer(ta_txt, padding=True, truncation=True, max_length=CFG["train_max_length"], return_tensors="pt")
    tb = tokenizer(tb_txt, padding=True, truncation=True, max_length=CFG["train_max_length"], return_tensors="pt")
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.float16):
        za = online(ta["input_ids"].to(DEVICE), ta["attention_mask"].to(DEVICE)); zb = online(tb["input_ids"].to(DEVICE), tb["attention_mask"].to(DEVICE))
        loss = info_nce(za, zb, CFG["tau"])
    scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_([p for p in online.parameters() if p.requires_grad], CFG["grad_clip"])
    scaler.step(opt); scaler.update(); sched.step(); losses.append(float(loss.detach().item()))
    if step % 100 == 0 or step == total: print(f"[seed 42 replay] {step}/{total} NCE {losses[-1]:.4f} | {time.time()-t_repro:.1f}s")
repro_seconds = time.time() - t_repro
online.eval()
repro_metrics = eval_fp32(online, tokenizer, test_texts, test_labels)
expected = CFG["expected_seed42_fresh"]
repro_deltas = {k: float(repro_metrics[k] - expected[k]) for k in expected}
repro_ok = all(abs(v) < 5e-6 for v in repro_deltas.values())
repro_record_early = {"seed": 42, "expected": expected, "observed": {k: float(repro_metrics[k]) for k in expected},
                      "deltas": repro_deltas, "matches_saved_checkpoint1": bool(repro_ok)}
print("Replayed seed-42 fresh confirmation:", repro_metrics, "| deltas:", repro_deltas, "| matches:", repro_ok)
(OUT_DIR / "reproduction_check.json").write_text(json.dumps(repro_record_early, indent=2), encoding="utf-8")
if not repro_ok:
    raise RuntimeError("STOP: reproduced seed-42 model does not match all archived checkpoint-1 metrics (R@1/R@5/MRR, tolerance 5e-6). Refusing to time it as the frozen candidate.")

# Save the complete encoder state plus the lightweight top-two-layer state, tokenizer and manifest.
layer_prefixes = tuple(f"backbone.encoder.layer.{i}." for i in range(6 - CFG["top_layers"], 6))
full_state = {k: v.detach().cpu().clone() for k, v in online.state_dict().items()}
state_path = OUT_DIR / "minilm_seed42_encoder_state_dict.pt"
torch.save(full_state, state_path)
state_hash = hashlib.sha256(state_path.read_bytes()).hexdigest()
top2_state = {k: v.detach().cpu().clone() for k, v in online.state_dict().items() if k.startswith(layer_prefixes)}
top2_path = OUT_DIR / "minilm_seed42_top2_state_dict.pt"
torch.save(top2_state, top2_path)
tokenizer.save_pretrained(OUT_DIR / "minilm_tokenizer")
# Reload-equivalence check before converting the serving model to FP16.
reloaded = TextEncoder(copy.deepcopy(base_backbone)).to(DEVICE).eval()
reloaded.load_state_dict(full_state)
sample_tok = tokenizer(test_texts[:8], padding=True, truncation=True, max_length=CFG["train_max_length"], return_tensors="pt")
with torch.inference_mode():
    e_orig = online(sample_tok["input_ids"].to(DEVICE), sample_tok["attention_mask"].to(DEVICE)).float().cpu()
    e_reload = reloaded(sample_tok["input_ids"].to(DEVICE), sample_tok["attention_mask"].to(DEVICE)).float().cpu()
reload_max_abs = float((e_orig - e_reload).abs().max().item())
assert reload_max_abs < 1e-6, reload_max_abs
del reloaded, e_orig, e_reload
checkpoint_manifest = {"seed": 42, "full_state_file": state_path.name, "full_state_sha256": state_hash,
                       "full_state_bytes": state_path.stat().st_size, "top2_state_file": top2_path.name,
                       "top2_state_parameter_count": int(sum(v.numel() for v in top2_state.values())),
                       "tokenizer_dir": "minilm_tokenizer", "model_name": CFG["model_name"], "model_revision": CFG["model_revision"],
                       "layer_prefixes": list(layer_prefixes), "reload_max_abs_embedding_diff": reload_max_abs,
                       "expected_seed42_fresh": expected, "observed_seed42_fresh": {k: float(repro_metrics[k]) for k in expected}}
(OUT_DIR / "minilm_checkpoint_manifest.json").write_text(json.dumps(checkpoint_manifest, indent=2), encoding="utf-8")
print("Saved full encoder state:", state_path, state_path.stat().st_size, "bytes sha256", state_hash, "| reload max abs diff", reload_max_abs)

if __name__ == "__main__" and "--train-only" in sys.argv:
    print("Verified seed 42 outputs:", OUT_DIR)
    raise SystemExit(0)

# Convert the reproduced encoder to GPU FP16 for serving measurements.
for p in online.parameters(): p.grad = None; p.requires_grad_(False)
minilm_encoder = online.half().to(DEVICE).eval()
del base_backbone, opt, scaler, sched
gc.collect(); torch.cuda.empty_cache()

# %% [markdown]
# ## Load Qwen3-Embedding-0.6B (pinned revision), prepare tokenizers and the timing texts

# %%
t_load = time.time()
qwen_tok = AutoTokenizer.from_pretrained(CFG["qwen_name"], revision=CFG["qwen_revision"])
qwen_tok.padding_side = "left"
try:
    qwen_model = AutoModel.from_pretrained(CFG["qwen_name"], revision=CFG["qwen_revision"], dtype=torch.float16).to(DEVICE).eval()
except TypeError:
    qwen_model = AutoModel.from_pretrained(CFG["qwen_name"], revision=CFG["qwen_revision"], torch_dtype=torch.float16).to(DEVICE).eval()
qwen_load_seconds = time.time() - t_load
print("Qwen loaded in %.1fs" % qwen_load_seconds)

# Token length clipping report at the 128-token limit.
def clip_stats(tok, texts, max_length):
    lengths = []
    for s in range(0, len(texts), 256):
        enc = tok(texts[s:s + 256], add_special_tokens=True, truncation=False, return_length=True)
        lengths.extend(int(x) for x in enc["length"])
    arr = np.asarray(lengths)
    return {"n": int(len(arr)), "max": int(arr.max()), "mean": float(arr.mean()), "p95": float(np.percentile(arr, 95)), "fraction_over_limit": float((arr > max_length).mean())}
CLIP = {"MiniLM384": {"docs": clip_stats(tokenizer, docs, CFG["max_length"]), "queries": clip_stats(tokenizer, queries, CFG["max_length"])},
        "Qwen": {"docs": clip_stats(qwen_tok, docs, CFG["max_length"]), "queries": clip_stats(qwen_tok, queries, CFG["max_length"])}}
print(json.dumps(CLIP, indent=2))

# %% [markdown]
# ## Serving path: batch encoding to FP32 normalized vectors, then exact top-5 search

# %%
def last_token_pool(h, attention_mask):
    left_padding = (attention_mask[:, -1].sum() == attention_mask.shape[0]).item()
    if left_padding:
        return h[:, -1]
    seq = attention_mask.sum(dim=1) - 1
    return h[torch.arange(h.shape[0], device=h.device), seq]


def encode_batch(arm, texts):
    """Return [B,D] FP32 CPU L2-normalized embeddings. Timing-relevant work only."""
    if arm == "MiniLM384":
        tok = tokenizer(texts, padding=True, truncation=True, max_length=CFG["max_length"], return_tensors="pt")
        ids, mask = tok["input_ids"].to(DEVICE), tok["attention_mask"].to(DEVICE)
        with torch.inference_mode():
            z = minilm_encoder(ids, mask)
        return z.float().cpu()
    elif arm in ("Qwen1024", "Qwen384"):
        tok = qwen_tok(texts, padding=True, truncation=True, max_length=CFG["max_length"], return_tensors="pt")
        ids, mask = tok["input_ids"].to(DEVICE), tok["attention_mask"].to(DEVICE)
        with torch.inference_mode():
            h = qwen_model(input_ids=ids, attention_mask=mask).last_hidden_state
            e = last_token_pool(h, mask).float()
            if arm == "Qwen384":
                e = e[:, :384]
            z = F.normalize(e, p=2, dim=-1)
        return z.cpu()
    raise ValueError(arm)


def build_doc_matrix(arm, docs, batch_size=32):
    torch.cuda.synchronize(); t0 = time.perf_counter(); chunks = []
    for s in range(0, len(docs), batch_size):
        chunks.append(encode_batch(arm, docs[s:s + batch_size]))
    torch.cuda.synchronize()
    mat = np.ascontiguousarray(torch.cat(chunks, dim=0).float().numpy().astype(np.float32, copy=False))
    norms = np.linalg.norm(mat, axis=1)
    assert np.isfinite(mat).all() and np.allclose(norms, 1.0, atol=1e-4)
    torch.cuda.synchronize(); t1 = time.perf_counter()
    return mat, t1 - t0


def timed_query(arm, texts, doc_matrix):
    """One request (one or more texts); returns top-5 doc IDs and wall seconds."""
    torch.cuda.synchronize(); t0 = time.perf_counter()
    emb = encode_batch(arm, texts).float().numpy()
    scores = emb @ doc_matrix.T
    top = np.argsort(-scores, axis=1, kind="stable")[:, :5].astype(np.int32)
    ids = top.tolist()
    torch.cuda.synchronize(); t1 = time.perf_counter()
    return ids, t1 - t0


# Build each arm's index before timing. This build time is recorded separately; it is not query latency.
doc_matrices = {}; build_times = {}
for arm in CFG["arms"]:
    print("Building doc index:", arm)
    mat, secs = build_doc_matrix(arm, docs, batch_size=32)
    doc_matrices[arm] = mat; build_times[arm] = secs
    print(f"  built {mat.shape} in {secs:.2f}s | raw bytes {mat.nbytes:,}")
torch.cuda.synchronize()
# Reset after reproduction, model loading and index building: the peak below is the serving-timing high-water mark only.
torch.cuda.synchronize(); gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()

# %% [markdown]
# ## Rotating three-round timing (ABC → BCA → CAB)

# %%
rows = []
timing_start = time.time()
round_orders = {}
ARM_LETTER = {"MiniLM384": "A", "Qwen1024": "B", "Qwen384": "C"}
for rnd in range(CFG["rounds"]):
    order = CFG["arms"][rnd:] + CFG["arms"][:rnd]
    arm_order_str = "".join(ARM_LETTER[a] for a in order)
    round_orders[str(rnd)] = {"order_letters": arm_order_str, "order": order}
    qround = queries[rnd * CFG["single_calls_per_round"]:(rnd + 1) * CFG["single_calls_per_round"]]
    assert len(qround) == CFG["single_calls_per_round"]
    print("Round", rnd, "order", order)
    for arm in order:
        for bs in CFG["batch_sizes"]:
            # 20 warmup calls per arm/batch size/round, cycling through this round's query stream.
            for wi in range(CFG["warmup_batches"]):
                chunk = [qround[(wi * bs + j) % len(qround)] for j in range(bs)]
                timed_query(arm, chunk, doc_matrices[arm])
            n_calls = CFG["single_calls_per_round"] if bs == 1 else CFG["batched_calls_per_round"]
            for ci in range(n_calls):
                if bs == 1:
                    chunk = [qround[ci]]
                else:
                    chunk = [qround[(ci * bs + j) % len(qround)] for j in range(bs)]
                ids, secs = timed_query(arm, chunk, doc_matrices[arm])
                rows.append({"round": rnd, "arm_order": arm_order_str, "arm": arm, "device": "gpu", "batch_size": bs,
                             "call_index": ci, "n_texts": len(chunk), "latency_ms": secs * 1000.0,
                             "throughput_texts_per_s": len(chunk) / secs, "top1_id_first": int(ids[0][0])})
        print(f"  finished {arm} for round {rnd} | elapsed {time.time()-timing_start:.1f}s")
df = pd.DataFrame(rows)
print("Measured calls:", len(df), "| range:", df["latency_ms"].min(), df["latency_ms"].max())

# %% [markdown]
# ## Summary metrics, gates, and cost formula

# %%
summary_rows = []
for arm in CFG["arms"]:
    for bs in CFG["batch_sizes"]:
        sub = df[(df.arm == arm) & (df.batch_size == bs)]
        by_round = [sub[sub["round"] == r]["latency_ms"].to_numpy() for r in range(CFG["rounds"])]
        lat = sub["latency_ms"].to_numpy()
        p50, p95, p99 = np.percentile(lat, [50, 95, 99])
        round_p95 = [float(np.percentile(x, 95)) for x in by_round]
        summary_rows.append({"arm": arm, "device": "gpu", "batch_size": bs, "batch_wall_latency_ms_mean": float(lat.mean()),
                             "p50_ms": float(p50), "p95_ms": float(p95), "p99_ms": float(p99),
                             "max_round_p95_ms": float(max(round_p95)), "round_p95_ms": round_p95,
                             "throughput_texts_per_s": float(sub["n_texts"].sum() / (lat.sum() / 1000.0)),
                             "n_calls": int(len(sub)), "n_texts": int(sub["n_texts"].sum())})
summary_df = pd.DataFrame(summary_rows)
print(summary_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

# Peak memory is for the complete serving benchmark (all three models resident; conservative relative to per-arm).
peak_reserved = torch.cuda.max_memory_reserved() / (1024 ** 3)
peak_allocated = torch.cuda.max_memory_allocated() / (1024 ** 3)

# Gate applies to GPU interactive single-query p95; batch walls are reported separately.
gate_rows = []
for arm in CFG["arms"]:
    s = summary_df[(summary_df.arm == arm) & (summary_df.batch_size == 1)].iloc[0]
    gate_rows.append({"arm": arm, "max_round_p95_ms": float(s.max_round_p95_ms),
                      "p95_le_100ms": bool(s.max_round_p95_ms <= CFG["gates"]["gpu_interactive_p95_ms_max"]),
                      "peak_reserved_gib_all_arms": float(peak_reserved)})
print("GPU interactive gate (max round p95):")
for g in gate_rows: print(" ", g)
print(f"Peak CUDA reserved (all models resident): {peak_reserved:.2f} GiB | allocated: {peak_allocated:.2f} GiB")

# Cost table: show workbook at explicit hypothetical hourly rates; source not supplied so not claimed as actual.
rate_options = [0.50, 1.00, 2.00]
cost_rows = []
for arm in CFG["arms"]:
    s = summary_df[(summary_df.arm == arm) & (summary_df.batch_size == 1)].iloc[0]
    r = float(s["throughput_texts_per_s"])
    rec = {"arm": arm, "batch1_throughput_qps": r}
    for h in rate_options: rec[f"busy_cost_per_1000_usd_at_{h:.2f}_per_hour"] = h * 1000 / (3600 * r)
    cost_rows.append(rec)
cost_df = pd.DataFrame(cost_rows)
print(cost_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
print("Hourly T4 rate source: NOT SUPPLIED. These are formula illustrations, not observed prices.")

# %% [markdown]
# ## Plots and artifacts

# %%
fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
x = np.arange(len(CFG["arms"])); width = .25
for i, bs in enumerate(CFG["batch_sizes"]):
    vals = [float(summary_df[(summary_df.arm == a) & (summary_df.batch_size == bs)].p95_ms.iloc[0]) for a in CFG["arms"]]
    ax[0].bar(x + (i - 1) * width, vals, width, label=f"batch {bs}")
ax[0].axhline(CFG["gates"]["gpu_interactive_p95_ms_max"], color="#dc2626", linestyle="--", label="interactive gate (batch 1)")
ax[0].set_xticks(x, CFG["arms"]); ax[0].set_ylabel("p95 wall latency (ms)"); ax[0].set_title("T4 GPU FP16 latency"); ax[0].legend(fontsize=8); ax[0].grid(axis="y", alpha=.3)
for i, bs in enumerate(CFG["batch_sizes"]):
    vals = [float(summary_df[(summary_df.arm == a) & (summary_df.batch_size == bs)].throughput_texts_per_s.iloc[0]) for a in CFG["arms"]]
    ax[1].bar(x + (i - 1) * width, vals, width, label=f"batch {bs}")
ax[1].set_xticks(x, CFG["arms"]); ax[1].set_ylabel("texts / second"); ax[1].set_title("Measured throughput"); ax[1].legend(fontsize=8); ax[1].grid(axis="y", alpha=.3)
fig.suptitle("Matched T4 latency/cost benchmark — 5,000 documents, 600 queries, 3 rotated rounds"); fig.tight_layout()
plot_path = OUT_DIR / "latency_comparison.png"; fig.savefig(plot_path, dpi=150, bbox_inches="tight"); plt.close(fig)

# Data manifest (no private data; COCO captions only).
def sha_list(xs): return hashlib.sha256("\n".join(xs).encode("utf-8")).hexdigest()
manifest = {"source_dataset": CFG["dataset_name"], "dataset_revision": CFG["dataset_revision"], "fresh_val_groups": int(len(fresh_val)),
            "fresh_val_captions": len(val_texts), "timing_seed": CFG["seed_timing"], "docs": len(docs), "queries": len(queries),
            "docs_sha256_lf": sha_list(docs), "queries_sha256_lf": sha_list(queries),
            "queries_disjoint_from_docs": True}
(OUT_DIR / "timing_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
df.to_csv(OUT_DIR / "latency_measurements.csv", index=False)
summary_df.to_csv(OUT_DIR / "latency_summary.csv", index=False)

repro_record = {"seed": CFG["seed_reproduce"], "expected_fresh_metrics": expected,
                "observed_fresh_metrics": {k: float(repro_metrics[k]) for k in expected}, "deltas": repro_deltas,
                "matches_saved_checkpoint1": bool(repro_ok), "reproduction_runtime_seconds": float(repro_seconds),
                "trainable_params": int(n_trainable), "full_state_path": state_path.name,
                "full_state_sha256": state_hash, "full_state_bytes": int(state_path.stat().st_size),
                "top2_state_path": top2_path.name, "top2_state_parameter_count": int(sum(v.numel() for v in top2_state.values())),
                "tokenizer_dir": "minilm_tokenizer", "reload_max_abs_embedding_diff": float(reload_max_abs),
                "layer_prefixes": list(layer_prefixes)}
results = {"config": CFG, "environment": {"python": sys.version.split()[0], "torch": torch.__version__, "transformers": transformers.__version__,
           "datasets": datasets.__version__, "numpy": np.__version__, "pandas": pd.__version__, "gpu": torch.cuda.get_device_name(0),
           "cuda": torch.version.cuda, "cpu_count": os.cpu_count(), "platform": platform.platform(),
           "thread_env": {k: os.environ.get(k) for k in ("TOKENIZERS_PARALLELISM","OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","CUBLAS_WORKSPACE_CONFIG")},
           "torch_num_threads": torch.get_num_threads()},
           "reproduction": repro_record, "clipping": CLIP, "index_build_seconds": {k: float(v) for k, v in build_times.items()},
           "index_raw_bytes": {k: int(m.nbytes) for k, m in doc_matrices.items()}, "summary": summary_rows,
           "round_orders": round_orders,
           "gpu_peak_reserved_gib_all_models_resident": float(peak_reserved), "gpu_peak_allocated_gib": float(peak_allocated),
           "gpu_interactive_gate": gate_rows, "cost_formula_illustrations": cost_rows, "hourly_rate_usd": CFG["hourly_rate_usd"],
           "price_source": CFG["price_source"], "cpu_status": "not run in this GPU FP16 pass", "qwen_load_seconds_including_download": float(qwen_load_seconds),
           "script_elapsed_seconds": float(time.time() - RUN_START)}
(OUT_DIR / "timing_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

lines = ["# Checkpoint 2A — matched T4 GPU FP16 latency/cost (first pass)", "",
         "## Scope and caveats", "",
         "- Same fresh validation caption pool as checkpoint 1: seed-shuffled caption IDs (seed 1729); first 5,000 documents and next 600 distinct queries.",
         "- Three frozen arms: MiniLM-384 contrastive seed 42, Qwen3-Embedding-0.6B 1,024-d, and Qwen3-Embedding-0.6B 384-d. Qwen 384-d still pays the full forward cost; only storage shrinks.",
         "- GPU FP16 only. CPU FP32 fallback is **not yet run**; no claim about CPU latency. No T4 hourly price supplied; throughput is measured and the cost formula is shown for illustration only.",
         "- All three models were resident for the benchmark; reported peak reserved VRAM is therefore a conservative whole-benchmark figure, not a single-arm isolation measurement.",
         "- Timing includes tokenization, device transfers, full forward, pooling, FP32 normalization, CPU exact inner product, stable sort, top-five IDs and CUDA synchronization. It excludes model downloads and initial model loading.",
         "",
         "## Frozen-checkpoint reproduction", "",
         f"- Replayed seed 42 with the same numerical training recipe (no intermediate validation evals): fresh confirmation R@1 **{repro_metrics['r@1']:.6f}**, R@5 {repro_metrics['r@5']:.6f}, MRR {repro_metrics['mrr']:.6f}; all three match the saved checkpoint1 metrics within 5e-6 = **{repro_ok}**. The run aborts if this gate fails.",
         f"- Complete encoder state saved: {state_path.name} ({state_path.stat().st_size:,} bytes, SHA-256 {state_hash[:16]}…); reload max abs embedding diff {reload_max_abs:.2e}. Lightweight top-two-layer state: {top2_path.name}; tokenizer: minilm_tokenizer/.",
         "",
         "## GPU FP16 results", "",
         "| Arm | Batch | p50 ms | p95 ms | p99 ms | Max round p95 ms | Throughput texts/s |",
         "|---|---:|---:|---:|---:|---:|---:|"]
for _, r in summary_df.iterrows():
    lines.append(f"| {r['arm']} | {int(r['batch_size'])} | {r['p50_ms']:.2f} | {r['p95_ms']:.2f} | {r['p99_ms']:.2f} | {r['max_round_p95_ms']:.2f} | {r['throughput_texts_per_s']:.1f} |")
lines += ["", "Interpretation: batch 1 is the interactive request. Batch 8 and 32 are batch wall times, not per-request service times. Compare arms only within the same batch size.", ""]
for g in gate_rows: lines.append(f"- **{g['arm']}** batch-1 maximum round p95 = {g['max_round_p95_ms']:.2f} ms → gate ≤100 ms: **{g['p95_le_100ms']}**.")
lines += [f"- Peak CUDA reserved while all arms were resident: **{peak_reserved:.2f} GiB** (allocated {peak_allocated:.2f} GiB). Gate is ≤12 GiB.",
           f"- Qwen tokenizer+model load: {qwen_load_seconds:.1f} s (first load may include download; exclude from latency).",
           "- Clipping at 128 tokens: " + json.dumps(CLIP),
           "", "## Cost", "",
           "Busy cost per 1,000 queries = hourly rate × 1,000 / (3,600 × batch-1 queries/s). No hourly rate or runtime receipt was supplied, so do not interpret the illustrative dollars as observed costs.",
           "", "| Arm | Batch-1 queries/s | $/1000 @ $0.50/h | $/1000 @ $1/h | $/1000 @ $2/h |", "|---|---:|---:|---:|---:|"]
for r in cost_rows: lines.append(f"| {r['arm']} | {r['batch1_throughput_qps']:.2f} | {r['busy_cost_per_1000_usd_at_0.50_per_hour']:.4f} | {r['busy_cost_per_1000_usd_at_1.00_per_hour']:.4f} | {r['busy_cost_per_1000_usd_at_2.00_per_hour']:.4f} |")
lines += ["", "## What is still missing before a deployment decision", "",
          "- **CPU FP32 fallback pass** (not run). Run on a controlled machine before any CPU deployment claim.",
          "- **BM25 + dense RRF** shortlist latency and quality are separate; this is dense top-5 retrieval latency only.",
          "- Approved PlixMedia real-domain text timing and the human-judged benchmark. COCO numbers are proxies.",
          "- Actual hourly rate/session cost; report measured throughput and total allocated runtime separately.",
          "- Index rebuild timing and on-disk serialization: only in-memory doc index build times are recorded here.", ""]
summary_text = "\n".join(lines)
(OUT_DIR / "summary.md").write_text(summary_text, encoding="utf-8")

files_to_zip = [OUT_DIR / n for n in ["summary.md", "timing_summary.json", "latency_measurements.csv", "latency_summary.csv", "latency_comparison.png", "timing_manifest.json", "reproduction_check.json", "minilm_checkpoint_manifest.json", state_path.name, top2_path.name]]
zip_path = OUT_DIR / "retrieval-latency-results.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for p in files_to_zip: zf.write(p, arcname=p.name)
print("ZIP:", zip_path, zip_path.stat().st_size, "bytes")
display(Markdown(summary_text))
if Image is not None: display(Image(filename=str(plot_path)))
if "google.colab" in sys.modules:
    try:
        from google.colab import files as colab_files
        colab_files.download(str(zip_path))
    except Exception:
        print("Automatic browser download unavailable; retrieve the zip from Colab Files.")
else:
    print("Non-Colab environment: download the generated zip from this runtime's working directory.")
print("TOTAL SECONDS", time.time() - RUN_START)

