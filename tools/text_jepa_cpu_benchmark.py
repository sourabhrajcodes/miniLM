# %% [markdown]
# # Checkpoint 3 — CPU fallback benchmark (controlled Kaggle CPU, isolated processes)
#
# Configurations: pretrained MiniLM FP32 (PyTorch), fine-tuned MiniLM seed-42 FP32 (PyTorch), fine-tuned MiniLM ONNX FP32, fine-tuned MiniLM ONNX INT8, and Qwen3-Embedding-0.6B 1,024-d FP32 if memory permits.
#
# Protocol: fresh validation pool reconstructed exactly; seed 1729 shuffle → first 5,000 documents, next 1,000 distinct queries. Each config runs in its own subprocess for a clean peak-RSS reading. After per-batch-size warm-up, every config records **1,000 query instances at batch 1, 1,000 at batch 8, and 1,000 at batch 32**. Latency includes tokenization, CPU forward, pooling, FP32 normalization, exact inner-product search over 5,000 docs, stable sort and top-5 IDs. Only batch-1 p95/p99 is the interactive gate; batch 8/32 are batch wall times and throughput.
#
# This notebook first reproduces the frozen seed-42 MiniLM on the available T4 for training, saves the full state, exports ONNX FP32 and dynamically quantizes weights to INT8. It then runs CPU subprocesses sequentially with no concurrent workload. No private data or human judgments are used.

# %%
import os, sys, importlib.util, subprocess, json, math, random, copy, gc, time, platform, zipfile, base64, re, tempfile
from pathlib import Path

# Fixed CPU threads for all configs; set before torch/numpy imports.
THREAD_COUNT = int(os.environ.get("CPU_BENCH_THREADS", min(4, os.cpu_count() or 1)))
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = str(THREAD_COUNT)
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["KMP_BLOCKTIME"] = "0"

for _pkg, _mod in (("onnx", "onnx"), ("onnxruntime", "onnxruntime")):
    if importlib.util.find_spec(_mod) is None:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", _pkg])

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

torch.set_num_threads(THREAD_COUNT)
try: torch.set_num_interop_threads(1)
except Exception: pass

BASE = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path.cwd()
OUT_DIR = BASE / "cpu-fallback-results"
WORK = OUT_DIR / "work"
WORK.mkdir(parents=True, exist_ok=True)
RUN_START = time.time()

CFG = {
    "profile": "checkpoint3-cpu-fallback",
    "model_name": "sentence-transformers/all-MiniLM-L6-v2",
    "model_revision": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    "qwen_name": "Qwen/Qwen3-Embedding-0.6B",
    "qwen_revision": "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
    "dataset_name": "sentence-transformers/coco-captions",
    "dataset_revision": "bd2601822b9af9a41656d678ffbd5c80d81e276a",
    "seed_reproduce": 42,
    "expected_fresh_metrics": {"r@1": 0.470075, "r@5": 0.6988916666666668, "mrr": 0.5760762610970517},
    "train_groups": 40_000, "batch_groups": 128, "total_steps": 1_000, "top_layers": 2, "encoder_lr": 3e-6,
    "weight_decay": 0.01, "warmup_fraction": 0.10, "grad_clip": 1.0, "tau": 0.05, "train_max_length": 64,
    "max_length": 128, "timing_seed": 1729, "docs": 5_000, "queries": 1_000,
    "batch_sizes": [1, 8, 32], "warmup_batches": 20, "threads": THREAD_COUNT,
    "configs": ["pretrained_minilm_fp32", "finetuned_minilm_fp32", "onnx_minilm_fp32", "onnx_minilm_int8", "qwen1024_fp32"],
    "quality_configs": ["pretrained_minilm_fp32", "finetuned_minilm_fp32", "onnx_minilm_fp32", "onnx_minilm_int8"],
    "gates": {"cpu_interactive_p95_ms_max": 100.0, "cpu_interactive_p99_ms_max": 200.0,
              "minilm_process_rss_gib_max": 2.0, "int8_r1_degradation_pp_max": 0.5, "int8_speedup_min": 1.5},
    "clock_note": "Wall-clock perf_counter; CPU threads fixed; all CPU configs sequential in fresh subprocesses. Kaggle VM; power governor cannot be controlled.",
}
print(json.dumps({k: CFG[k] for k in ["threads", "docs", "queries", "batch_sizes", "warmup_batches"]}, indent=2))
print("CPU:", platform.processor(), "| logical CPUs:", os.cpu_count(), "| threads set:", THREAD_COUNT)

# %% [markdown]
# ## Data reconstruction (identical fresh validation/test galleries)

# %%
def normalize_caption(s): return " ".join(str(s).split())

def extract_caption_groups(ds):
    raw1, raw2 = ds["caption1"], ds["caption2"]
    c1 = [normalize_caption(s) for s in raw1]; c2 = [normalize_caption(s) for s in raw2]
    groups=[]; start=0
    while start < len(c1):
        first=c1[start]; block=[first]; link=c2[start]; pos=start+1
        while link != first:
            if pos >= len(c1) or c1[pos] != link: raise ValueError("Broken caption cycle")
            block.append(link); link=c2[pos]; pos += 1
            if len(block)>64: raise ValueError("cycle too long")
        groups.append(block); start=pos
    return groups

def make_splits(n, seed=42):
    perm=np.random.default_rng(seed).permutation(n); ntr=int(.90*n); nv=int(.05*n)
    out={"train":perm[:ntr].astype(np.int64), "val":perm[ntr:ntr+nv].astype(np.int64), "test":perm[ntr+nv:].astype(np.int64)}
    assert all(len(np.intersect1d(out[a],out[b]))==0 for a,b in (("train","val"),("train","test"),("val","test")))
    return out

def choose(ids, n, seed, exclude=None, sort=True):
    arr=np.asarray(ids,dtype=np.int64)
    if exclude is not None: arr=np.setdiff1d(arr,np.asarray(exclude,dtype=np.int64))
    out=np.random.default_rng(seed).choice(arr,size=n,replace=False)
    return np.sort(out).astype(np.int64) if sort else out.astype(np.int64)

def caption_pool(ids, groups):
    texts=[]; labels=[]
    for pos,g in enumerate(np.asarray(ids,dtype=np.int64)):
        b=groups[int(g)]; texts.extend(b); labels.extend([pos]*len(b))
    return texts,np.asarray(labels,dtype=np.int64)

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True)

seed_all(42)
ds=load_dataset(CFG["dataset_name"], name="pair", split="train", revision=CFG["dataset_revision"])
all_groups=extract_caption_groups(ds); assert len(ds)==414_010 and len(all_groups)==82_796
groups=[g for g in all_groups if len(g)>=2]; assert len(groups)==82_790
splits=make_splits(len(groups),42)
selected_train=choose(splits["train"],CFG["train_groups"],43,sort=False)
old_val=choose(splits["val"],512,44); old_test=choose(splits["test"],2_000,45)
fresh_val=choose(splits["val"],2_000,707,exclude=old_val); fresh_test=choose(splits["test"],2_000,808,exclude=old_test)
val_texts,val_labels=caption_pool(fresh_val,groups); test_texts,test_labels=caption_pool(fresh_test,groups)
assert len(val_texts)==9997 and len(test_texts)==9997
perm=np.random.default_rng(CFG["timing_seed"]).permutation(len(val_texts))
docs=[val_texts[int(i)] for i in perm[:CFG["docs"]]]
queries=[val_texts[int(i)] for i in perm[CFG["docs"]:CFG["docs"]+CFG["queries"]]]
assert len(docs)==5000 and len(queries)==1000 and len(set(perm[:5000]) & set(perm[5000:6000]))==0
print("Fresh val/test reconstructed; docs=5000, distinct queries=1000")

# %% [markdown]
# ## Reproduce frozen seed-42 MiniLM on GPU (training), verify, save full state

# %%
DEVICE=torch.device("cuda")
if not torch.cuda.is_available(): raise RuntimeError("A GPU session is required only for the seed-42 replay; no GPU will be used for CPU timing.")
print("GPU replay device:", torch.cuda.get_device_name(0), torch.version.cuda)

def mean_pool(h,mask):
    mask=mask.unsqueeze(-1).float(); return (h.float()*mask).sum(1)/mask.sum(1).clamp(min=1e-9)
class TextEncoder(nn.Module):
    def __init__(self,backbone): super().__init__(); self.backbone=backbone
    def forward(self,input_ids,attention_mask):
        o=self.backbone(input_ids=input_ids,attention_mask=attention_mask)
        return F.normalize(mean_pool(o.last_hidden_state,attention_mask),p=2,dim=-1)
def freeze_to_top(enc,k):
    for p in enc.backbone.parameters(): p.requires_grad_(False)
    for layer in enc.backbone.encoder.layer[-k:]:
        for p in layer.parameters(): p.requires_grad_(True)
    return sum(p.numel() for p in enc.parameters() if p.requires_grad)
def info_nce(za,zb,tau):
    B=za.size(0); z=torch.cat([za,zb],0).float(); logits=z@z.T/tau
    logits=logits.masked_fill(torch.eye(2*B,dtype=torch.bool,device=za.device),-float("inf"))
    labels=torch.cat([torch.arange(B,2*B,device=za.device),torch.arange(B,device=za.device)])
    return F.cross_entropy(logits,labels)
def group_stream(ids,total,bg,seed):
    rng=np.random.default_rng(seed); sel=np.asarray(ids,dtype=np.int64)
    for _ in range(total):
        gs=sel[rng.choice(len(sel),size=bg,replace=False)]; anchors=[]; targets=[]
        for g in gs:
            block=groups[int(g)]; i,j=rng.choice(len(block),size=2,replace=False); anchors.append(block[int(i)]); targets.append(block[int(j)])
        yield anchors,targets

tokenizer=AutoTokenizer.from_pretrained(CFG["model_name"],revision=CFG["model_revision"])
base_backbone=AutoModel.from_pretrained(CFG["model_name"],revision=CFG["model_revision"]).to(DEVICE).eval()
seed_all(CFG["seed_reproduce"])
online=TextEncoder(copy.deepcopy(base_backbone)).to(DEVICE)
n_trainable=freeze_to_top(online,CFG["top_layers"])
seed_all(CFG["seed_reproduce"])
opt=torch.optim.AdamW([p for p in online.parameters() if p.requires_grad],lr=CFG["encoder_lr"],weight_decay=CFG["weight_decay"])
total=CFG["total_steps"]; warmup=max(1,round(CFG["warmup_fraction"]*total))
def lr_lambda(s):
    if s<warmup: return (s+1)/warmup
    return .5*(1+math.cos(math.pi*(s-warmup)/max(1,total-warmup)))
sched=torch.optim.lr_scheduler.LambdaLR(opt,lr_lambda); scaler=torch.amp.GradScaler("cuda",enabled=True)
t_repro=time.time(); losses=[]
for step,(ta_txt,tb_txt) in enumerate(group_stream(selected_train,total,CFG["batch_groups"],CFG["seed_reproduce"]+101),1):
    online.train()
    ta=tokenizer(ta_txt,padding=True,truncation=True,max_length=CFG["train_max_length"],return_tensors="pt")
    tb=tokenizer(tb_txt,padding=True,truncation=True,max_length=CFG["train_max_length"],return_tensors="pt")
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda",dtype=torch.float16):
        za=online(ta["input_ids"].to(DEVICE),ta["attention_mask"].to(DEVICE)); zb=online(tb["input_ids"].to(DEVICE),tb["attention_mask"].to(DEVICE)); loss=info_nce(za,zb,CFG["tau"])
    scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_([p for p in online.parameters() if p.requires_grad],CFG["grad_clip"])
    scaler.step(opt); scaler.update(); sched.step(); losses.append(float(loss.detach().item()))
    if step%100==0 or step==total: print(f"[seed42 replay] {step}/{total} NCE {losses[-1]:.4f} | {time.time()-t_repro:.1f}s",flush=True)
replay_seconds=time.time()-t_repro

@torch.no_grad()
def eval_metrics(encoder,texts,labels,bs=128):
    encoder.eval(); out=[]
    for s in range(0,len(texts),bs):
        tok=tokenizer(texts[s:s+bs],padding=True,truncation=True,max_length=CFG["train_max_length"],return_tensors="pt")
        out.append(encoder(tok["input_ids"].to(DEVICE),tok["attention_mask"].to(DEVICE)).float().cpu())
    emb=F.normalize(torch.cat(out),dim=1); lab=torch.as_tensor(labels); n=len(lab); r1=torch.empty(n); r5=torch.empty(n); mrr=torch.empty(n); pos=torch.arange(n)
    for s in range(0,n,512):
        e=min(s+512,n); sims=emb[s:e]@emb.T; sims[torch.arange(e-s),torch.arange(s,e)]=-float("inf"); order=torch.argsort(sims,dim=1,descending=True,stable=True)
        rel=(lab[order]==lab[s:e,None])&(order!=pos[s:e,None]); first=torch.where(rel,pos[None,:],torch.full((1,n),n,dtype=torch.long)).min(dim=1).values
        mrr[s:e]=torch.where(first<n,1/(first.float()+1),torch.zeros_like(first,dtype=torch.float)); r1[s:e]=rel[:,0].float(); r5[s:e]=rel[:,:5].any(dim=1).float()
    uniq,inv=np.unique(labels,return_inverse=True); counts=np.bincount(inv).astype(float)
    def mac(v): return float((np.bincount(inv,weights=v.numpy().astype(float),minlength=len(uniq))/counts).mean())
    return {"r@1":mac(r1),"r@5":mac(r5),"mrr":mac(mrr)}
repro_metrics=eval_metrics(online,test_texts,test_labels)
deltas={k:repro_metrics[k]-CFG["expected_fresh_metrics"][k] for k in CFG["expected_fresh_metrics"]}
repro_ok=all(abs(v)<5e-6 for v in deltas.values())
print("Reproduced fresh metrics:",repro_metrics,"| deltas:",deltas,"| pass:",repro_ok)
if not repro_ok: raise RuntimeError("Seed-42 replay did not match all saved checkpoint-1 metrics; refusing to benchmark non-frozen MiniLM.")
state_cpu={k:v.detach().cpu().clone() for k,v in online.state_dict().items()}
state_path=WORK/"minilm_seed42_encoder_state.pt"; torch.save(state_cpu,state_path)
print("Saved full state:",state_path,state_path.stat().st_size)

# %% [markdown]
# ## Export ONNX FP32 and dynamic INT8 weights

# %%
# Everything below is CPU-only. Free GPU training/allocation before export.
del online, opt, scaler, sched, base_backbone
gc.collect(); torch.cuda.empty_cache()
torch.set_num_threads(THREAD_COUNT)

minilm_cpu=TextEncoder(AutoModel.from_pretrained(CFG["model_name"],revision=CFG["model_revision"]).eval())
minilm_cpu.load_state_dict(state_cpu); minilm_cpu.eval()
tok_cpu=AutoTokenizer.from_pretrained(CFG["model_name"],revision=CFG["model_revision"])
onnx_fp32=WORK/"minilm_seed42_encoder.onnx"; onnx_int8=WORK/"minilm_seed42_encoder_int8.onnx"
sample=tok_cpu(docs[:2],padding=True,truncation=True,max_length=64,return_tensors="pt")
t_export=time.time()
try:
    torch.onnx.export(minilm_cpu,(sample["input_ids"],sample["attention_mask"]),str(onnx_fp32),input_names=["input_ids","attention_mask"],output_names=["embedding"],
                      dynamic_axes={"input_ids":{0:"batch",1:"sequence"},"attention_mask":{0:"batch",1:"sequence"},"embedding":{0:"batch"}},
                      opset_version=17,do_constant_folding=True,dynamo=False)
finally:
    pass
export_seconds=time.time()-t_export
print("ONNX FP32 exported:",onnx_fp32,onnx_fp32.stat().st_size,"bytes in",round(export_seconds,1),"s")

import onnx, onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType
quant_weight_type="QInt8"
t_q=time.time()
try:
    quantize_dynamic(model_input=str(onnx_fp32),model_output=str(onnx_int8),weight_type=QuantType.QInt8)
except Exception as e:
    print("QInt8 quantize failed, trying QUInt8:",repr(e))
    quant_weight_type="QUInt8"; quantize_dynamic(model_input=str(onnx_fp32),model_output=str(onnx_int8),weight_type=QuantType.QUInt8)
quant_seconds=time.time()-t_q
print("ONNX INT8 quantized:",onnx_int8,onnx_int8.stat().st_size,"bytes | weight type",quant_weight_type,"| seconds",round(quant_seconds,1))

so=ort.SessionOptions(); so.intra_op_num_threads=THREAD_COUNT; so.inter_op_num_threads=1; so.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
s_fp=ort.InferenceSession(str(onnx_fp32),sess_options=so,providers=["CPUExecutionProvider"])
s_q=ort.InferenceSession(str(onnx_int8),sess_options=so,providers=["CPUExecutionProvider"])
def ort_embed(session,texts,batch=32):
    out=[]
    for s in range(0,len(texts),batch):
        tt=tok_cpu(texts[s:s+batch],padding=True,truncation=True,max_length=CFG["max_length"],return_tensors="np")
        y=session.run(None,{"input_ids":tt["input_ids"].astype(np.int64),"attention_mask":tt["attention_mask"].astype(np.int64)})[0].astype(np.float32)
        y=y/np.maximum(np.linalg.norm(y,axis=1,keepdims=True),1e-12); out.append(y)
    return np.concatenate(out,0)
@torch.no_grad()
def torch_embed(texts,batch=32):
    out=[]
    for s in range(0,len(texts),batch):
        tt=tok_cpu(texts[s:s+batch],padding=True,truncation=True,max_length=CFG["max_length"],return_tensors="pt")
        out.append(minilm_cpu(tt["input_ids"],tt["attention_mask"]).float().numpy())
    return np.concatenate(out,0)
probe=docs[:64]
e_t=torch_embed(probe); e_f=ort_embed(s_fp,probe); e_q=ort_embed(s_q,probe)
def parity(a,b):
    a=a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-12); b=b/np.maximum(np.linalg.norm(b,axis=1,keepdims=True),1e-12)
    return {"max_abs_embedding_diff":float(np.max(np.abs(a-b))),"mean_cosine":float(np.mean(np.sum(a*b,axis=1)))}
onnx_check={"fp32_vs_pytorch_fp32":parity(e_t,e_f),"int8_vs_pytorch_fp32":parity(e_t,e_q),"int8_vs_onnx_fp32":parity(e_f,e_q),
            "onnx_fp32_bytes":onnx_fp32.stat().st_size,"onnx_int8_bytes":onnx_int8.stat().st_size,"weight_type":quant_weight_type,
            "export_seconds":export_seconds,"quantize_seconds":quant_seconds,"opset":17,"max_length":CFG["max_length"]}
(OUT_DIR/"onnx_export_check.json").write_text(json.dumps(onnx_check,indent=2),encoding="utf-8")
print("Parity:",json.dumps(onnx_check,indent=2))
if onnx_check["fp32_vs_pytorch_fp32"]["max_abs_embedding_diff"]>1e-3: raise RuntimeError("ONNX FP32 does not match PyTorch FP32 closely enough.")

# %% [markdown]
# ## Prepare CPU worker inputs, then run one clean subprocess per config

# %%
# Worker source is embedded as base64 so this notebook is self-contained.
WORKER_B64 = "IiIiQ1BVIGZhbGxiYWNrIGJlbmNobWFyayB3b3JrZXIgZm9yIENoZWNrcG9pbnQgMy4KCkVhY2ggY29uZmlnIHJ1bnMgaW4gaXRzIG93biBwcm9jZXNzIHNvIHBlYWsgUlNTIGJlbG9uZ3MgdG8gdGhhdCBzZXJ2aW5nIHByb2Nlc3MsCm5vdCB0byB0aGUgdHJhaW5pbmcvcmVwcm9kdWN0aW9uIG5vdGVib29rLiBJdCByZWFkcyBwcmVwYXJlZCBwdWJsaWMgQ09DTyB0ZXh0CmZpbGVzIChubyBwcml2YXRlIGRhdGEpLCBsb2FkcyBvbmUgZW5jb2Rlciwgd2FybXMgdXAsIGFuZCByZWNvcmRzIDEsMDAwIG1lYXN1cmVkCnF1ZXJ5IGluc3RhbmNlcyBmb3IgZWFjaCBiYXRjaCBzaXplIDEsIDgsIGFuZCAzMi4KCkNvbmZpZyBuYW1lczoKICBwcmV0cmFpbmVkX21pbmlsbV9mcDMyLCBmaW5ldHVuZWRfbWluaWxtX2ZwMzIsIG9ubnhfbWluaWxtX2ZwMzIsCiAgb25ueF9taW5pbG1faW50OCwgcXdlbjEwMjRfZnAzMgoiIiIKZnJvbSBfX2Z1dHVyZV9fIGltcG9ydCBhbm5vdGF0aW9ucwoKaW1wb3J0IGFyZ3BhcnNlCmltcG9ydCBjc3YKaW1wb3J0IGdjCmltcG9ydCBqc29uCmltcG9ydCBtYXRoCmltcG9ydCBvcwppbXBvcnQgcmVzb3VyY2UKaW1wb3J0IHN5cwppbXBvcnQgdGltZQpmcm9tIHBhdGhsaWIgaW1wb3J0IFBhdGgKClAgPSBhcmdwYXJzZS5Bcmd1bWVudFBhcnNlcigpClAuYWRkX2FyZ3VtZW50KCItLWNvbmZpZyIsIHJlcXVpcmVkPVRydWUsIGNob2ljZXM9WyJwcmV0cmFpbmVkX21pbmlsbV9mcDMyIiwgImZpbmV0dW5lZF9taW5pbG1fZnAzMiIsICJvbm54X21pbmlsbV9mcDMyIiwgIm9ubnhfbWluaWxtX2ludDgiLCAicXdlbjEwMjRfZnAzMiJdKQpQLmFkZF9hcmd1bWVudCgiLS13b3JrZGlyIiwgcmVxdWlyZWQ9VHJ1ZSkKUC5hZGRfYXJndW1lbnQoIi0tb3V0ZGlyIiwgcmVxdWlyZWQ9VHJ1ZSkKUC5hZGRfYXJndW1lbnQoIi0tdGhyZWFkcyIsIHR5cGU9aW50LCBkZWZhdWx0PTQpClAuYWRkX2FyZ3VtZW50KCItLXF1YWxpdHkiLCBhY3Rpb249InN0b3JlX3RydWUiKQpBID0gUC5wYXJzZV9hcmdzKCkKCiMgTXVzdCBiZSBzZXQgYmVmb3JlIGltcG9ydGluZyBOdW1QeS90b3JjaC9PUlQgZm9yIENQVSB0aHJlYWQgY29udHJvbC4KZm9yIGsgaW4gKCJPTVBfTlVNX1RIUkVBRFMiLCAiT1BFTkJMQVNfTlVNX1RIUkVBRFMiLCAiTUtMX05VTV9USFJFQURTIiwgIk5VTUVYUFJfTlVNX1RIUkVBRFMiKToKICAgIG9zLmVudmlyb25ba10gPSBzdHIoQS50aHJlYWRzKQpvcy5lbnZpcm9uWyJUT0tFTklaRVJTX1BBUkFMTEVMSVNNIl0gPSAiZmFsc2UiCm9zLmVudmlyb25bIktNUF9CTE9DS1RJTUUiXSA9ICIwIgpvcy5lbnZpcm9uLnNldGRlZmF1bHQoIktNUF9BRkZJTklUWSIsICJncmFudWxhcml0eT1maW5lLGNvbXBhY3QsMSwwIikKCmltcG9ydCBudW1weSBhcyBucAoKV09SSyA9IFBhdGgoQS53b3JrZGlyKTsgT1VUID0gUGF0aChBLm91dGRpcik7IE9VVC5ta2RpcihwYXJlbnRzPVRydWUsIGV4aXN0X29rPVRydWUpCkNGRyA9IGpzb24ubG9hZHMoKFdPUksgLyAiY3B1X3dvcmtlcl9jb25maWcuanNvbiIpLnJlYWRfdGV4dChlbmNvZGluZz0idXRmLTgiKSkKRE9DUyA9IGpzb24ubG9hZHMoKFdPUksgLyAiY3B1X2RvY3MuanNvbiIpLnJlYWRfdGV4dChlbmNvZGluZz0idXRmLTgiKSkKUVVFUklFUyA9IGpzb24ubG9hZHMoKFdPUksgLyAiY3B1X3F1ZXJpZXMuanNvbiIpLnJlYWRfdGV4dChlbmNvZGluZz0idXRmLTgiKSkKVEVTVF9URVhUUyA9IGpzb24ubG9hZHMoKFdPUksgLyAiY3B1X3Rlc3RfdGV4dHMuanNvbiIpLnJlYWRfdGV4dChlbmNvZGluZz0idXRmLTgiKSkgaWYgQS5xdWFsaXR5IGVsc2UgTm9uZQpURVNUX0xBQkVMUyA9IG5wLmxvYWQoV09SSyAvICJjcHVfdGVzdF9sYWJlbHMubnB5IikgaWYgQS5xdWFsaXR5IGVsc2UgTm9uZQphc3NlcnQgbGVuKERPQ1MpID09IDUwMDAgYW5kIGxlbihRVUVSSUVTKSA9PSAxMDAwCk1PREVMX05BTUUgPSBDRkdbIm1vZGVsX25hbWUiXTsgTU9ERUxfUkVWID0gQ0ZHWyJtb2RlbF9yZXZpc2lvbiJdClFXRU5fTkFNRSA9IENGR1sicXdlbl9uYW1lIl07IFFXRU5fUkVWID0gQ0ZHWyJxd2VuX3JldmlzaW9uIl0KTUFYX0xFTkdUSCA9IENGR1sibWF4X2xlbmd0aCJdClRIUkVBRFMgPSBBLnRocmVhZHMKCgpkZWYgbG9nKG1zZyk6CiAgICBwcmludChmIlt7QS5jb25maWd9XSB7bXNnfSIsIGZsdXNoPVRydWUpCgoKZGVmIHBlYWtfcnNzX2J5dGVzKCk6CiAgICAjIExpbnV4IHJ1X21heHJzcyBpcyBLaUIuCiAgICByZXR1cm4gaW50KHJlc291cmNlLmdldHJ1c2FnZShyZXNvdXJjZS5SVVNBR0VfU0VMRikucnVfbWF4cnNzKSAqIDEwMjQKCgpkZWYgcmV0cmlldmFsX21ldHJpY3MoZW1iLCBsYWJlbHMsIGNodW5rPTI1Nik6CiAgICBlbWIgPSBucC5hc2FycmF5KGVtYiwgZHR5cGU9bnAuZmxvYXQzMikKICAgIGVtYiA9IGVtYiAvIG5wLm1heGltdW0obnAubGluYWxnLm5vcm0oZW1iLCBheGlzPTEsIGtlZXBkaW1zPVRydWUpLCAxZS0xMikKICAgIGxhYmVscyA9IG5wLmFzYXJyYXkobGFiZWxzKQogICAgbiA9IGxlbihsYWJlbHMpOyByMSA9IDAuMDsgcjUgPSAwLjA7IG1yciA9IDAuMAogICAgZ3JvdXBfc3VtcyA9IHt9CiAgICBmb3IgcyBpbiByYW5nZSgwLCBuLCBjaHVuayk6CiAgICAgICAgZSA9IG1pbihzICsgY2h1bmssIG4pCiAgICAgICAgc2ltcyA9IGVtYltzOmVdIEAgZW1iLlQKICAgICAgICBzaW1zW25wLmFyYW5nZShlIC0gcyksIG5wLmFyYW5nZShzLCBlKV0gPSAtbnAuaW5mCiAgICAgICAgb3JkZXIgPSBucC5hcmdzb3J0KC1zaW1zLCBheGlzPTEsIGtpbmQ9InN0YWJsZSIpCiAgICAgICAgcmVsID0gbGFiZWxzW29yZGVyXSA9PSBsYWJlbHNbczplLCBOb25lXQogICAgICAgIGZpcnN0ID0gbnAud2hlcmUocmVsLCBucC5hcmFuZ2UobilbTm9uZSwgOl0sIG4pLm1pbihheGlzPTEpCiAgICAgICAgZm9yIHJvdyBpbiByYW5nZShlIC0gcyk6CiAgICAgICAgICAgIGcgPSBpbnQobGFiZWxzW3MgKyByb3ddKTsgZCA9IGdyb3VwX3N1bXMuc2V0ZGVmYXVsdChnLCBbMC4wLCAwLjAsIDAuMCwgMF0pCiAgICAgICAgICAgIGRbMF0gKz0gZmxvYXQoZmlyc3Rbcm93XSA9PSAwKTsgZFsxXSArPSBmbG9hdChmaXJzdFtyb3ddIDwgNSk7IGRbMl0gKz0gZmxvYXQoMS4wIC8gKGZpcnN0W3Jvd10gKyAxKSk7IGRbM10gKz0gMQogICAgbl9ncm91cHMgPSBsZW4oZ3JvdXBfc3VtcykKICAgIGZvciB2IGluIGdyb3VwX3N1bXMudmFsdWVzKCk6CiAgICAgICAgcjEgKz0gdlswXSAvIHZbM107IHI1ICs9IHZbMV0gLyB2WzNdOyBtcnIgKz0gdlsyXSAvIHZbM10KICAgIHJldHVybiB7InJAMSI6IHIxIC8gbl9ncm91cHMsICJyQDUiOiByNSAvIG5fZ3JvdXBzLCAibXJyIjogbXJyIC8gbl9ncm91cHMsICJuX2ltYWdlcyI6IG5fZ3JvdXBzLCAibl9xdWVyaWVzIjogaW50KG4pfQoKCmNsYXNzIEVuY29kZXI6CiAgICBkZWYgX19pbml0X18oc2VsZiwgY29uZmlnKToKICAgICAgICBzZWxmLmNvbmZpZyA9IGNvbmZpZwogICAgICAgIHNlbGYua2luZCA9IE5vbmUKICAgICAgICBpZiBjb25maWcgPT0gInF3ZW4xMDI0X2ZwMzIiOgogICAgICAgICAgICBpbXBvcnQgdG9yY2gKICAgICAgICAgICAgZnJvbSB0cmFuc2Zvcm1lcnMgaW1wb3J0IEF1dG9Ub2tlbml6ZXIsIEF1dG9Nb2RlbAogICAgICAgICAgICBpbXBvcnQgdG9yY2gubm4uZnVuY3Rpb25hbCBhcyBGCiAgICAgICAgICAgIHRvcmNoLnNldF9udW1fdGhyZWFkcyhUSFJFQURTKTsgdG9yY2guc2V0X251bV9pbnRlcm9wX3RocmVhZHMoMSkKICAgICAgICAgICAgc2VsZi50b2sgPSBBdXRvVG9rZW5pemVyLmZyb21fcHJldHJhaW5lZChRV0VOX05BTUUsIHJldmlzaW9uPVFXRU5fUkVWKQogICAgICAgICAgICBzZWxmLnRvay5wYWRkaW5nX3NpZGUgPSAibGVmdCIKICAgICAgICAgICAgc2VsZi5tb2RlbCA9IEF1dG9Nb2RlbC5mcm9tX3ByZXRyYWluZWQoUVdFTl9OQU1FLCByZXZpc2lvbj1RV0VOX1JFVikudG8oImNwdSIpLmV2YWwoKQogICAgICAgICAgICBzZWxmLnRvcmNoID0gdG9yY2g7IHNlbGYuRiA9IEY7IHNlbGYua2luZCA9ICJxd2VuX3RvcmNoIgogICAgICAgIGVsaWYgY29uZmlnIGluICgicHJldHJhaW5lZF9taW5pbG1fZnAzMiIsICJmaW5ldHVuZWRfbWluaWxtX2ZwMzIiKToKICAgICAgICAgICAgaW1wb3J0IHRvcmNoCiAgICAgICAgICAgIGZyb20gdG9yY2ggaW1wb3J0IG5uCiAgICAgICAgICAgIGltcG9ydCB0b3JjaC5ubi5mdW5jdGlvbmFsIGFzIEYKICAgICAgICAgICAgZnJvbSB0cmFuc2Zvcm1lcnMgaW1wb3J0IEF1dG9Ub2tlbml6ZXIsIEF1dG9Nb2RlbAogICAgICAgICAgICB0b3JjaC5zZXRfbnVtX3RocmVhZHMoVEhSRUFEUyk7IHRvcmNoLnNldF9udW1faW50ZXJvcF90aHJlYWRzKDEpCiAgICAgICAgICAgIHNlbGYudG9rID0gQXV0b1Rva2VuaXplci5mcm9tX3ByZXRyYWluZWQoTU9ERUxfTkFNRSwgcmV2aXNpb249TU9ERUxfUkVWKQogICAgICAgICAgICBiYWNrYm9uZSA9IEF1dG9Nb2RlbC5mcm9tX3ByZXRyYWluZWQoTU9ERUxfTkFNRSwgcmV2aXNpb249TU9ERUxfUkVWKS50bygiY3B1IikuZXZhbCgpCiAgICAgICAgICAgICMgTWVhbi1wb29sICsgTDItbm9ybWFsaXplIGV4YWN0bHkgYXMgdGhlIGNoZWNrcG9pbnQgd3JhcHBlci4KICAgICAgICAgICAgY2xhc3MgVGV4dEVuY29kZXIobm4uTW9kdWxlKToKICAgICAgICAgICAgICAgIGRlZiBfX2luaXRfXyhzZWxmLCBiYik6CiAgICAgICAgICAgICAgICAgICAgc3VwZXIoKS5fX2luaXRfXygpOyBzZWxmLmJhY2tib25lID0gYmIKICAgICAgICAgICAgICAgIGRlZiBmb3J3YXJkKHNlbGYsIGlucHV0X2lkcywgYXR0ZW50aW9uX21hc2spOgogICAgICAgICAgICAgICAgICAgIG8gPSBzZWxmLmJhY2tib25lKGlucHV0X2lkcz1pbnB1dF9pZHMsIGF0dGVudGlvbl9tYXNrPWF0dGVudGlvbl9tYXNrKQogICAgICAgICAgICAgICAgICAgIG1hc2sgPSBhdHRlbnRpb25fbWFzay51bnNxdWVlemUoLTEpLmZsb2F0KCkKICAgICAgICAgICAgICAgICAgICBoID0gKG8ubGFzdF9oaWRkZW5fc3RhdGUuZmxvYXQoKSAqIG1hc2spLnN1bSgxKSAvIG1hc2suc3VtKDEpLmNsYW1wKG1pbj0xZS05KQogICAgICAgICAgICAgICAgICAgIHJldHVybiBGLm5vcm1hbGl6ZShoLCBwPTIsIGRpbT0tMSkKICAgICAgICAgICAgc2VsZi5tb2RlbCA9IFRleHRFbmNvZGVyKGJhY2tib25lKS5ldmFsKCkKICAgICAgICAgICAgaWYgY29uZmlnID09ICJmaW5ldHVuZWRfbWluaWxtX2ZwMzIiOgogICAgICAgICAgICAgICAgc3RhdGVfcGF0aCA9IFdPUksgLyAibWluaWxtX3NlZWQ0Ml9lbmNvZGVyX3N0YXRlLnB0IgogICAgICAgICAgICAgICAgc2QgPSB0b3JjaC5sb2FkKHN0YXRlX3BhdGgsIG1hcF9sb2NhdGlvbj0iY3B1Iiwgd2VpZ2h0c19vbmx5PVRydWUpCiAgICAgICAgICAgICAgICBzZWxmLm1vZGVsLmxvYWRfc3RhdGVfZGljdChzZCkKICAgICAgICAgICAgc2VsZi50b3JjaCA9IHRvcmNoOyBzZWxmLkYgPSBGOyBzZWxmLmtpbmQgPSAibWluaWxtX3RvcmNoIgogICAgICAgIGVsaWYgY29uZmlnIGluICgib25ueF9taW5pbG1fZnAzMiIsICJvbm54X21pbmlsbV9pbnQ4Iik6CiAgICAgICAgICAgIGltcG9ydCB0b3JjaCAgIyBvbmx5IHVzZWQgZm9yIFRocmVhZCBzZXR0aW5ncy9uby1vcDsga2VlcCB0b2tlbml6ZXIgaWRlbnRpY2FsCiAgICAgICAgICAgIGZyb20gdHJhbnNmb3JtZXJzIGltcG9ydCBBdXRvVG9rZW5pemVyCiAgICAgICAgICAgIGltcG9ydCBvbm54cnVudGltZSBhcyBvcnQKICAgICAgICAgICAgdG9yY2guc2V0X251bV90aHJlYWRzKFRIUkVBRFMpOyB0b3JjaC5zZXRfbnVtX2ludGVyb3BfdGhyZWFkcygxKQogICAgICAgICAgICB0cnk6CiAgICAgICAgICAgICAgICB0b3JjaC5zZXRfbnVtX2ludGVyb3BfdGhyZWFkcygxKQogICAgICAgICAgICBleGNlcHQgRXhjZXB0aW9uOgogICAgICAgICAgICAgICAgcGFzcwogICAgICAgICAgICBzZWxmLnRvayA9IEF1dG9Ub2tlbml6ZXIuZnJvbV9wcmV0cmFpbmVkKE1PREVMX05BTUUsIHJldmlzaW9uPU1PREVMX1JFVikKICAgICAgICAgICAgc28gPSBvcnQuU2Vzc2lvbk9wdGlvbnMoKQogICAgICAgICAgICBzby5pbnRyYV9vcF9udW1fdGhyZWFkcyA9IFRIUkVBRFM7IHNvLmludGVyX29wX251bV90aHJlYWRzID0gMQogICAgICAgICAgICBzby5leGVjdXRpb25fbW9kZSA9IG9ydC5FeGVjdXRpb25Nb2RlLk9SVF9TRVFVRU5USUFMCiAgICAgICAgICAgIHNvLmdyYXBoX29wdGltaXphdGlvbl9sZXZlbCA9IG9ydC5HcmFwaE9wdGltaXphdGlvbkxldmVsLk9SVF9FTkFCTEVfQUxMCiAgICAgICAgICAgIHBhdGggPSBXT1JLIC8gKCJtaW5pbG1fc2VlZDQyX2VuY29kZXJfaW50OC5vbm54IiBpZiBjb25maWcgPT0gIm9ubnhfbWluaWxtX2ludDgiIGVsc2UgIm1pbmlsbV9zZWVkNDJfZW5jb2Rlci5vbm54IikKICAgICAgICAgICAgc2VsZi5zZXNzaW9uID0gb3J0LkluZmVyZW5jZVNlc3Npb24oc3RyKHBhdGgpLCBzZXNzX29wdGlvbnM9c28sIHByb3ZpZGVycz1bIkNQVUV4ZWN1dGlvblByb3ZpZGVyIl0pCiAgICAgICAgICAgIHNlbGYub3J0ID0gb3J0OyBzZWxmLmtpbmQgPSAibWluaWxtX29ubngiCiAgICAgICAgZWxzZToKICAgICAgICAgICAgcmFpc2UgVmFsdWVFcnJvcihjb25maWcpCgogICAgZGVmIGVuY29kZShzZWxmLCB0ZXh0cyk6CiAgICAgICAgaWYgc2VsZi5raW5kID09ICJtaW5pbG1fdG9yY2giOgogICAgICAgICAgICB0b2sgPSBzZWxmLnRvayh0ZXh0cywgcGFkZGluZz1UcnVlLCB0cnVuY2F0aW9uPVRydWUsIG1heF9sZW5ndGg9TUFYX0xFTkdUSCwgcmV0dXJuX3RlbnNvcnM9InB0IikKICAgICAgICAgICAgd2l0aCBzZWxmLnRvcmNoLmluZmVyZW5jZV9tb2RlKCk6CiAgICAgICAgICAgICAgICB6ID0gc2VsZi5tb2RlbChpbnB1dF9pZHM9dG9rWyJpbnB1dF9pZHMiXSwgYXR0ZW50aW9uX21hc2s9dG9rWyJhdHRlbnRpb25fbWFzayJdKQogICAgICAgICAgICByZXR1cm4gei5mbG9hdCgpLm51bXB5KCkKICAgICAgICBpZiBzZWxmLmtpbmQgPT0gInF3ZW5fdG9yY2giOgogICAgICAgICAgICB0b2sgPSBzZWxmLnRvayh0ZXh0cywgcGFkZGluZz1UcnVlLCB0cnVuY2F0aW9uPVRydWUsIG1heF9sZW5ndGg9TUFYX0xFTkdUSCwgcmV0dXJuX3RlbnNvcnM9InB0IikKICAgICAgICAgICAgd2l0aCBzZWxmLnRvcmNoLmluZmVyZW5jZV9tb2RlKCk6CiAgICAgICAgICAgICAgICBoID0gc2VsZi5tb2RlbChpbnB1dF9pZHM9dG9rWyJpbnB1dF9pZHMiXSwgYXR0ZW50aW9uX21hc2s9dG9rWyJhdHRlbnRpb25fbWFzayJdKS5sYXN0X2hpZGRlbl9zdGF0ZQogICAgICAgICAgICAgICAgbWFzayA9IHRva1siYXR0ZW50aW9uX21hc2siXQogICAgICAgICAgICAgICAgbGVmdCA9IGJvb2woKG1hc2tbOiwgLTFdLnN1bSgpID09IG1hc2suc2hhcGVbMF0pLml0ZW0oKSkKICAgICAgICAgICAgICAgIGlmIGxlZnQ6CiAgICAgICAgICAgICAgICAgICAgcG9vbGVkID0gaFs6LCAtMV0KICAgICAgICAgICAgICAgIGVsc2U6CiAgICAgICAgICAgICAgICAgICAgc2VxID0gbWFzay5zdW0oZGltPTEpIC0gMQogICAgICAgICAgICAgICAgICAgIHBvb2xlZCA9IGhbc2VsZi50b3JjaC5hcmFuZ2UoaC5zaGFwZVswXSksIHNlcV0KICAgICAgICAgICAgICAgIHogPSBzZWxmLkYubm9ybWFsaXplKHBvb2xlZC5mbG9hdCgpLCBwPTIsIGRpbT0tMSkKICAgICAgICAgICAgcmV0dXJuIHoubnVtcHkoKQogICAgICAgIGlmIHNlbGYua2luZCA9PSAibWluaWxtX29ubngiOgogICAgICAgICAgICB0b2sgPSBzZWxmLnRvayh0ZXh0cywgcGFkZGluZz1UcnVlLCB0cnVuY2F0aW9uPVRydWUsIG1heF9sZW5ndGg9TUFYX0xFTkdUSCwgcmV0dXJuX3RlbnNvcnM9Im5wIikKICAgICAgICAgICAgb3V0ID0gc2VsZi5zZXNzaW9uLnJ1bihOb25lLCB7ImlucHV0X2lkcyI6IHRva1siaW5wdXRfaWRzIl0uYXN0eXBlKG5wLmludDY0KSwgImF0dGVudGlvbl9tYXNrIjogdG9rWyJhdHRlbnRpb25fbWFzayJdLmFzdHlwZShucC5pbnQ2NCl9KVswXQogICAgICAgICAgICB6ID0gbnAuYXNhcnJheShvdXQsIGR0eXBlPW5wLmZsb2F0MzIpCiAgICAgICAgICAgIHogPSB6IC8gbnAubWF4aW11bShucC5saW5hbGcubm9ybSh6LCBheGlzPTEsIGtlZXBkaW1zPVRydWUpLCAxZS0xMikKICAgICAgICAgICAgcmV0dXJuIHoKICAgICAgICByYWlzZSBSdW50aW1lRXJyb3Ioc2VsZi5raW5kKQoKCnRfbG9hZCA9IHRpbWUudGltZSgpOyBlbmMgPSBFbmNvZGVyKEEuY29uZmlnKTsgbG9hZF9zZWNvbmRzID0gdGltZS50aW1lKCkgLSB0X2xvYWQKbG9nKGYibG9hZGVkIG1vZGVsIGluIHtsb2FkX3NlY29uZHM6LjFmfXM7IHBlYWsgUlNTIHtwZWFrX3Jzc19ieXRlcygpLzIqKjMwOi4zZn0gR2lCIikKCiMgQnVpbGQgdGhlIGhvc3QgaW5kZXggZm9yIHRoaXMgY29uZmlnLiBUaGVuIHByb2JlIGVtYmVkZGluZ3MgZm9yIHBhcml0eSBjaGVja3MuCnQwID0gdGltZS50aW1lKCk7IGRvY19jaHVua3MgPSBbXQpmb3IgcyBpbiByYW5nZSgwLCBsZW4oRE9DUyksIDMyKToKICAgIGRvY19jaHVua3MuYXBwZW5kKGVuYy5lbmNvZGUoRE9DU1tzOnMgKyAzMl0pLmFzdHlwZShucC5mbG9hdDMyKSkKRE9DX0VNQiA9IG5wLmFzY29udGlndW91c2FycmF5KG5wLmNvbmNhdGVuYXRlKGRvY19jaHVua3MsIGF4aXM9MCkpCkRPQ19FTUIgLz0gbnAubWF4aW11bShucC5saW5hbGcubm9ybShET0NfRU1CLCBheGlzPTEsIGtlZXBkaW1zPVRydWUpLCAxZS0xMikKaW5kZXhfc2Vjb25kcyA9IHRpbWUudGltZSgpIC0gdDAKcHJvYmVfdGV4dHMgPSBET0NTWzo2NF0KcHJvYmUgPSBucC5hc2FycmF5KGVuYy5lbmNvZGUocHJvYmVfdGV4dHMpLCBkdHlwZT1ucC5mbG9hdDMyKQpucC5zYXZlKE9VVCAvIGYiY3B1X3Byb2JlX3tBLmNvbmZpZ30ubnB5IiwgcHJvYmUpCmxvZyhmImJ1aWx0IGluZGV4IHtET0NfRU1CLnNoYXBlfSBpbiB7aW5kZXhfc2Vjb25kczouMWZ9cyB8IHBlYWsgUlNTIHtwZWFrX3Jzc19ieXRlcygpLzIqKjMwOi4zZn0gR2lCIikKClFVQUxJVFkgPSBOb25lCmlmIEEucXVhbGl0eToKICAgIHQwID0gdGltZS50aW1lKCk7IGNodW5rcyA9IFtdCiAgICBmb3IgcyBpbiByYW5nZSgwLCBsZW4oVEVTVF9URVhUUyksIDMyKToKICAgICAgICBjaHVua3MuYXBwZW5kKGVuYy5lbmNvZGUoVEVTVF9URVhUU1tzOnMgKyAzMl0pLmFzdHlwZShucC5mbG9hdDMyKSkKICAgIGVtYiA9IG5wLmNvbmNhdGVuYXRlKGNodW5rcywgYXhpcz0wKQogICAgUVVBTElUWSA9IHJldHJpZXZhbF9tZXRyaWNzKGVtYiwgVEVTVF9MQUJFTFMpCiAgICBRVUFMSVRZWyJlbmNvZGVfc2Vjb25kcyJdID0gdGltZS50aW1lKCkgLSB0MAogICAgbG9nKGYicXVhbGl0eSBmcmVzaCB0ZXN0OiBSQDEge1FVQUxJVFlbJ3JAMSddOi42Zn0gUkA1IHtRVUFMSVRZWydyQDUnXTouNmZ9IE1SUiB7UVVBTElUWVsnbXJyJ106LjZmfSIpCgoKZGVmIHRpbWVkX3F1ZXJ5KHRleHRzKToKICAgIHQwID0gdGltZS5wZXJmX2NvdW50ZXIoKQogICAgeiA9IGVuYy5lbmNvZGUodGV4dHMpLmFzdHlwZShucC5mbG9hdDMyKQogICAgc2NvcmVzID0geiBAIERPQ19FTUIuVAogICAgb3JkZXIgPSBucC5hcmdzb3J0KC1zY29yZXMsIGF4aXM9MSwga2luZD0ic3RhYmxlIilbOiwgOjVdLmFzdHlwZShucC5pbnQzMikKICAgIGlkcyA9IG9yZGVyLnRvbGlzdCgpCiAgICB0MSA9IHRpbWUucGVyZl9jb3VudGVyKCkKICAgIHJldHVybiBpZHMsICh0MSAtIHQwKSAqIDEwMDAuMAoKCnJvd3MgPSBbXQpzdW1tYXJ5X2JhdGNoZXMgPSBbXQpmb3IgYnMgaW4gKDEsIDgsIDMyKToKICAgICMgV2FybSB1cCAyMCBiYXRjaGVzIG9mIHRoaXMgc2l6ZSBhZnRlciB0aGUgbW9kZWwgYW5kIGluZGV4IGFyZSBsb2FkZWQuCiAgICBmb3Igd2kgaW4gcmFuZ2UoMjApOgogICAgICAgIGNodW5rID0gW1FVRVJJRVNbKHdpICogYnMgKyBqKSAlIGxlbihRVUVSSUVTKV0gZm9yIGogaW4gcmFuZ2UoYnMpXQogICAgICAgIHRpbWVkX3F1ZXJ5KGNodW5rKQogICAgY2h1bmtzID0gW1FVRVJJRVNbaTppICsgYnNdIGZvciBpIGluIHJhbmdlKDAsIGxlbihRVUVSSUVTKSwgYnMpXQogICAgbGF0ZW5jaWVzID0gW10KICAgIHRleHRzX3MgPSAwCiAgICBmb3IgY2ksIGNodW5rIGluIGVudW1lcmF0ZShjaHVua3MpOgogICAgICAgIGlkcywgbXMgPSB0aW1lZF9xdWVyeShjaHVuaykKICAgICAgICBsYXRlbmNpZXMuYXBwZW5kKG1zKTsgdGV4dHNfcyArPSBsZW4oY2h1bmspCiAgICAgICAgcm93cy5hcHBlbmQoeyJjb25maWciOiBBLmNvbmZpZywgImJhdGNoX3NpemUiOiBicywgImNhbGxfaW5kZXgiOiBjaSwgIm5fdGV4dHMiOiBsZW4oY2h1bmspLCAibGF0ZW5jeV9tcyI6IG1zfSkKICAgICAgICBpZiBjaSAlIDEwMCA9PSAwIG9yIGNpID09IGxlbihjaHVua3MpIC0gMToKICAgICAgICAgICAgbG9nKGYiYnM9e2JzfSBjYWxsIHtjaSsxfS97bGVuKGNodW5rcyl9OyBsYXN0IHttczouMmZ9IG1zOyBwZWFrIFJTUyB7cGVha19yc3NfYnl0ZXMoKS8yKiozMDouM2Z9IEdpQiIpCiAgICBhID0gbnAuYXNhcnJheShsYXRlbmNpZXMsIGR0eXBlPW5wLmZsb2F0NjQpCiAgICBwNTAsIHA5NSwgcDk5ID0gbnAucGVyY2VudGlsZShhLCBbNTAsIDk1LCA5OV0pLnRvbGlzdCgpCiAgICBzdW1tYXJ5X2JhdGNoZXMuYXBwZW5kKHsiYmF0Y2hfc2l6ZSI6IGJzLCAibWVhc3VyZW1lbnRfY2FsbHMiOiBpbnQobGVuKGEpKSwgIm1lYXN1cmVkX3F1ZXJ5X2luc3RhbmNlcyI6IGludCh0ZXh0c19zKSwKICAgICAgICAgICAgICAgICAgICAgICAgICAgICAiYmF0Y2hfcDUwX21zIjogZmxvYXQocDUwKSwgImJhdGNoX3A5NV9tcyI6IGZsb2F0KHA5NSksICJiYXRjaF9wOTlfbXMiOiBmbG9hdChwOTkpLAogICAgICAgICAgICAgICAgICAgICAgICAgICAgICJtZWFuX2NhbGxfbXMiOiBmbG9hdChhLm1lYW4oKSksICJ0aHJvdWdocHV0X3F1ZXJpZXNfcGVyX3MiOiBmbG9hdCh0ZXh0c19zIC8gKGEuc3VtKCkgLyAxMDAwLjApKSwKICAgICAgICAgICAgICAgICAgICAgICAgICAgICAid2FybXVwX2JhdGNoZXMiOiAyMCwgInRvdGFsX3F1ZXJ5X2luc3RhbmNlc19hbGxfaW5jbHVkaW5nX3dhcm11cCI6IGludCh0ZXh0c19zICsgMjAgKiBicyl9KQogICAgbG9nKGYiYmF0Y2gge2JzfTogY2FsbHMge2xlbihhKX0gdGV4dHMge3RleHRzX3N9IHA1MCB7cDUwOi4yZn0gcDk1IHtwOTU6LjJmfSBwOTkge3A5OTouMmZ9IHRocm91Z2hwdXQge3RleHRzX3MvKGEuc3VtKCkvMTAwMCk6LjFmfSBxL3MiKQoKd2l0aCAoT1VUIC8gZiJjcHVfdGltaW5nX3tBLmNvbmZpZ30uY3N2Iikub3BlbigidyIsIG5ld2xpbmU9IiIsIGVuY29kaW5nPSJ1dGYtOCIpIGFzIGZoOgogICAgdyA9IGNzdi5EaWN0V3JpdGVyKGZoLCBmaWVsZG5hbWVzPVsiY29uZmlnIiwgImJhdGNoX3NpemUiLCAiY2FsbF9pbmRleCIsICJuX3RleHRzIiwgImxhdGVuY3lfbXMiXSk7IHcud3JpdGVoZWFkZXIoKTsgdy53cml0ZXJvd3Mocm93cykKCnJlc3VsdCA9IHsiY29uZmlnIjogQS5jb25maWcsICJ0aHJlYWRzIjogVEhSRUFEUywgImxvYWRfc2Vjb25kcyI6IGZsb2F0KGxvYWRfc2Vjb25kcyksICJpbmRleF9idWlsZF9zZWNvbmRzIjogZmxvYXQoaW5kZXhfc2Vjb25kcyksCiAgICAgICAgICAicGVha19yc3NfZ2liIjogcGVha19yc3NfYnl0ZXMoKSAvIDIqKjMwLCAicXVhbGl0eSI6IFFVQUxJVFksICJiYXRjaGVzIjogc3VtbWFyeV9iYXRjaGVzLAogICAgICAgICAgImVtYmVkZGluZ19kaW0iOiBpbnQoRE9DX0VNQi5zaGFwZVsxXSksICJkb2NzIjogbGVuKERPQ1MpLCAicXVlcmllcyI6IGxlbihRVUVSSUVTKSwKICAgICAgICAgICJob3N0bmFtZSI6IG9zLnVuYW1lKCkubm9kZW5hbWUsICJweXRob24iOiBzeXMudmVyc2lvbi5zcGxpdCgpWzBdfQooT1VUIC8gZiJjcHVfcmVzdWx0X3tBLmNvbmZpZ30uanNvbiIpLndyaXRlX3RleHQoanNvbi5kdW1wcyhyZXN1bHQsIGluZGVudD0yKSwgZW5jb2Rpbmc9InV0Zi04IikKbG9nKCJ3cm90ZSByZXN1bHQiKQo="
worker_path=OUT_DIR/"cpu_worker.py"; worker_path.write_bytes(base64.b64decode(WORKER_B64))
# Public COCO texts only; written to local working data for the subprocesses.
(WORK/"cpu_docs.json").write_text(json.dumps(docs,ensure_ascii=False),encoding="utf-8")
(WORK/"cpu_queries.json").write_text(json.dumps(queries,ensure_ascii=False),encoding="utf-8")
(WORK/"cpu_test_texts.json").write_text(json.dumps(test_texts,ensure_ascii=False),encoding="utf-8")
np.save(WORK/"cpu_test_labels.npy",test_labels.astype(np.int64))
worker_cfg={"model_name":CFG["model_name"],"model_revision":CFG["model_revision"],"qwen_name":CFG["qwen_name"],"qwen_revision":CFG["qwen_revision"],"max_length":CFG["max_length"]}
(WORK/"cpu_worker_config.json").write_text(json.dumps(worker_cfg),encoding="utf-8")

# CPU machine inventory.
raw_cpu=subprocess.check_output(["lscpu"],text=True)
cpu_lines=raw_cpu.splitlines()
def cpu_field(name):
    for line in cpu_lines:
        if line.startswith(name+":"): return line.split(":",1)[1].strip()
    return None
mem_total_kb=0
for line in Path("/proc/meminfo").read_text().splitlines():
    if line.startswith("MemTotal:"): mem_total_kb=int(line.split()[1]); break
gov="unavailable (not exposed by virtualized Kaggle runtime)"
for p in ("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor","/sys/devices/system/cpu/cpu0/cpufreq/scaling_driver"):
    try: gov=p+" = "+Path(p).read_text().strip(); break
    except Exception: pass
turbo="unavailable"
try: turbo="intel_pstate/no_turbo = "+Path("/sys/devices/system/cpu/intel_pstate/no_turbo").read_text().strip()
except Exception: pass
machine={"lscpu":raw_cpu,"model_name":cpu_field("Model name"),"logical_cpus":os.cpu_count(),"cpus_field":cpu_field("CPU(s)"),
         "cores_per_socket":cpu_field("Core(s) per socket"),"sockets":cpu_field("Socket(s)"),"threads_per_core":cpu_field("Thread(s) per core"),
         "architecture":cpu_field("Architecture"),"cpu_max_mhz":cpu_field("CPU max MHz"),"cpu_min_mhz":cpu_field("CPU min MHz"),
         "ram_gib":mem_total_kb/1024/1024,"thread_count_set":THREAD_COUNT,"power_governor":gov,"turbo":turbo,
         "power_note":"Kaggle virtual machine; no host power management UI was available. No concurrent workload; all configs run sequentially in fresh processes.",
         "python":sys.version.split()[0],"platform":platform.platform(),"torch":torch.__version__,"transformers":transformers.__version__,
         "datasets":datasets.__version__,"numpy":np.__version__,"pandas":pd.__version__,"onnx":onnx.__version__,
         "onnxruntime":ort.__version__,"cuda_available_for_training_replay":True,"gpu_model":torch.cuda.get_device_name(0)}
(OUT_DIR/"cpu_machine.json").write_text(json.dumps(machine,indent=2),encoding="utf-8")
print({k:machine[k] for k in ["model_name","logical_cpus","cores_per_socket","sockets","threads_per_core","architecture","ram_gib","thread_count_set","power_governor","turbo"]})

# Run each config in a fresh process; existing completed result files are reused on reruns.
env=os.environ.copy()
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"): env[k]=str(THREAD_COUNT)
env["TOKENIZERS_PARALLELISM"]="false"; env["KMP_BLOCKTIME"]="0"
config_runs={}
for cfgname in CFG["configs"]:
    outp=OUT_DIR/f"cpu_result_{cfgname}.json"
    if outp.exists():
        try:
            old=json.loads(outp.read_text()); print("Reusing completed result",cfgname); config_runs[cfgname]={"returncode":0,"seconds":None,"result":old}; continue
        except Exception: pass
    cmd=[sys.executable,str(worker_path),"--config",cfgname,"--workdir",str(WORK),"--outdir",str(OUT_DIR),"--threads",str(THREAD_COUNT)]
    if cfgname in CFG["quality_configs"]: cmd.append("--quality")
    print("RUN",cfgname,flush=True); t0=time.time()
    proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1,env=env)
    lines=[]
    for line in iter(proc.stdout.readline,""):
        if line:
            lines.append(line.rstrip("\n")); print(line,end="",flush=True)
    rc=proc.wait(); elapsed=time.time()-t0
    # Include tail if process failed.
    res=None
    if outp.exists():
        try: res=json.loads(outp.read_text())
        except Exception: pass
    config_runs[cfgname]={"returncode":int(rc),"seconds":float(elapsed),"result":res}
    if rc!=0 or res is None:
        print("WORKER FAILED",cfgname,"rc",rc,"tail",lines[-8:]); (OUT_DIR/f"cpu_error_{cfgname}.txt").write_text("\n".join(lines),encoding="utf-8")
    else:
        print(f"FINISHED {cfgname} in {elapsed:.1f}s")

# %% [markdown]
# ## Gate calculation and artifacts

# %%
res={k:v["result"] for k,v in config_runs.items() if v.get("result") is not None}
# Primary table: batch 1 interactive and batch 8/32 throughput.
rows=[]
for cfgname,r in res.items():
    for b in r["batches"]:
        rows.append({"config":cfgname,"batch_size":b["batch_size"],"calls":b["measurement_calls"],"query_instances":b["measured_query_instances"],
                     "p50_ms":b["batch_p50_ms"],"p95_ms":b["batch_p95_ms"],"p99_ms":b["batch_p99_ms"],"throughput_qps":b["throughput_queries_per_s"],
                     "peak_rss_gib":r["peak_rss_gib"],"r1":r["quality"]["r@1"] if r.get("quality") else None,
                     "r5":r["quality"]["r@5"] if r.get("quality") else None,"mrr":r["quality"]["mrr"] if r.get("quality") else None,
                     "load_seconds":r["load_seconds"],"index_build_seconds":r["index_build_seconds"]})
sumdf=pd.DataFrame(rows); sumdf.to_csv(OUT_DIR/"cpu_benchmark_rows.csv",index=False)

base_ft=res.get("finetuned_minilm_fp32",{}).get("quality"); onnx_f=res.get("onnx_minilm_fp32",{}).get("quality"); onnx_q=res.get("onnx_minilm_int8",{}).get("quality")
def b1(name):
    r=res.get(name)
    if not r: return None
    return next((b for b in r["batches"] if b["batch_size"]==1),None)
i_fp32=b1("onnx_minilm_fp32"); i_int8=b1("onnx_minilm_int8"); i_ft=b1("finetuned_minilm_fp32"); i_pre=b1("pretrained_minilm_fp32"); i_q=b1("qwen1024_fp32")
int8_speed={"onnx_int8_vs_onnx_fp32_throughput": (i_int8["throughput_queries_per_s"]/i_fp32["throughput_queries_per_s"]) if i_int8 and i_fp32 else None,
             "onnx_int8_vs_onnx_fp32_latency_ratio": (i_fp32["batch_p95_ms"]/i_int8["batch_p95_ms"]) if i_int8 and i_fp32 else None,
             "onnx_int8_vs_pytorch_finetuned_throughput": (i_int8["throughput_queries_per_s"]/i_ft["throughput_queries_per_s"]) if i_int8 and i_ft else None}
deg_vs_ft=(base_ft["r@1"]-onnx_q["r@1"])*100 if base_ft and onnx_q else None
deg_vs_onnx=(onnx_f["r@1"]-onnx_q["r@1"])*100 if onnx_f and onnx_q else None
gates={
 # Linux child ru_maxrss can inherit the parent's pre-exec high-water mark.
 # Do not use it as a per-config serving memory measurement; run cpu_memory_recheck.py after this notebook.
 "minilm_memory_le_2gib": "not assessed from child ru_maxrss; parent-sampled VmHWM in cpu_memory_recheck.py output",
 "batch1_p95_le_100ms": {k: bool(b1(k)["batch_p95_ms"]<=100.0) for k in res},
 "batch1_p99_le_200ms": {k: bool(b1(k)["batch_p99_ms"]<=200.0) for k in res},
 "int8_r1_degradation_pp_vs_onnx_fp32": deg_vs_onnx,"int8_r1_degradation_pp_vs_pytorch_finetuned":deg_vs_ft,
 "int8_r1_degradation_gate_le_0_5pp": bool(deg_vs_onnx is not None and deg_vs_onnx<=0.5),
 "int8_speed_improvement": int8_speed,
 "int8_speedup_gate_ge_1_5x": bool(int8_speed["onnx_int8_vs_onnx_fp32_throughput"] is not None and int8_speed["onnx_int8_vs_onnx_fp32_throughput"]>=1.5),
}
record={"config":CFG,"machine":machine,"reproduction":{"metrics":repro_metrics,"deltas":deltas,"pass":bool(repro_ok),"replay_seconds":replay_seconds,"trainable_params":n_trainable},
        "onnx_export_check":onnx_check,"config_runs":config_runs,"gates":gates,"notebook_elapsed_seconds":time.time()-RUN_START}
(OUT_DIR/"cpu_benchmark_summary.json").write_text(json.dumps(record,indent=2),encoding="utf-8")

# Plot batch-1 p95 and throughput, including batch8/32 throughput separately.
fig,axes=plt.subplots(1,2,figsize=(15,4.8))
for ax,metric in zip(axes,("p95_ms","throughput_qps")):
    for bsz in CFG["batch_sizes"]:
        vals=[]; labels=[]
        for cfgname in CFG["configs"]:
            rr=res.get(cfgname); bb=next((b for b in rr["batches"] if b["batch_size"]==bsz),None) if rr else None
            if bb: labels.append(cfgname.replace("_minilm","").replace("_fp32","").replace("_fp16","")); vals.append(bb[metric])
        ax.bar(np.arange(len(vals))+(list(CFG["batch_sizes"]).index(bsz)-1)*.27,vals,width=.27,label=f"batch {bsz}")
    ax.set_xticks(range(len(CFG["configs"])),[c.replace("_minilm","").replace("_fp32","").replace("_fp16","") for c in CFG["configs"]],rotation=15,ha="right",fontsize=8)
    ax.set_title("CPU batch-1 p95 latency (ms)" if metric=="p95_ms" else "CPU throughput (query instances/s)"); ax.legend(fontsize=8); ax.grid(axis="y",alpha=.3)
    if metric=="p95_ms": ax.set_yscale("log")
fig.suptitle("Checkpoint 3 CPU fallback benchmark — 5,000 docs, 1,000 queries per batch size")
fig.tight_layout(); plot_path=OUT_DIR/"cpu_latency_comparison.png"; fig.savefig(plot_path,dpi=150,bbox_inches="tight"); plt.close(fig)

lines=["# Checkpoint 3 — CPU fallback benchmark (first pass)","",
"## Controlled machine", "",
f"- CPU: **{machine['model_name']}**; logical CPUs {machine['logical_cpus']}; cores/socket {machine['cores_per_socket']}; sockets {machine['sockets']}; threads/core {machine['threads_per_core']}; RAM {machine['ram_gib']:.1f} GiB.",
f"- Threads fixed to **{THREAD_COUNT}** for PyTorch, NumPy/BLAS and ONNX Runtime; sequential fresh subprocess per config; GPU not used for CPU timing.",
f"- Power governor: {machine['power_governor']}; turbo: {machine['turbo']}",
f"- Runtime: Python {machine['python']}, torch {machine['torch']}, transformers {machine['transformers']}, onnx {machine['onnx']}, onnxruntime {machine['onnxruntime']}. All CPU configs on the same Kaggle machine.",
"", "## Workload", "",
"- Reconstructed fresh validation gallery from checkpoint-1: seed 1729 shuffle → first 5,000 captions = documents; next 1,000 distinct captions = query pool.",
"- Every config processed 1,000 query instances at each batch size 1, 8, 32 (measured calls: 1000, 125, 32) after 20 warm batches per size.",
"- Latency includes tokenization, full CPU encoder pass, pooling, FP32 normalization, exact inner product against 5,000 documents, stable sort and top-5 IDs. Only batch-1 p95/p99 is the interactive latency gate; batch8/32 values are batch wall times.",
"", "## Seed-42 reproduction and ONNX export", "",
f"- Seed-42 replay reproduced all saved checkpoint-1 metrics: {repro_metrics}; deltas {deltas}; pass={repro_ok}.",
f"- ONNX FP32 ({onnx_check['onnx_fp32_bytes']:,} bytes) vs PyTorch FP32 max embedding diff: {onnx_check['fp32_vs_pytorch_fp32']['max_abs_embedding_diff']:.2e}, mean cosine {onnx_check['fp32_vs_pytorch_fp32']['mean_cosine']:.8f}.",
f"- Dynamic INT8 ({onnx_check['weight_type']}, {onnx_check['onnx_int8_bytes']:,} bytes) vs PyTorch FP32 max diff: {onnx_check['int8_vs_pytorch_fp32']['max_abs_embedding_diff']:.4f}, mean cosine {onnx_check['int8_vs_pytorch_fp32']['mean_cosine']:.6f}.",
"", "## Batch-1 interactive results (1,000 measured calls)", "",
"| Config | p50 ms | p95 ms | p99 ms | q/s | Peak RSS GiB | R@1 | R@5 | MRR |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
for cfgname in CFG["configs"]:
    r=res.get(cfgname); b=next((x for x in r["batches"] if x["batch_size"]==1),None) if r else None
    if not b: lines.append(f"| {cfgname} | not completed | | | | | | | |"); continue
    q=r.get("quality"); qs=(f"{q['r@1']:.4f} | {q['r@5']:.4f} | {q['mrr']:.4f}" if q else "not measured here | | ")
    lines.append(f"| {cfgname} | {b['batch_p50_ms']:.2f} | {b['batch_p95_ms']:.2f} | {b['batch_p99_ms']:.2f} | {b['throughput_queries_per_s']:.1f} | {r['peak_rss_gib']:.3f} | {qs} |")
lines+=["", "## Multi-batch results (1,000 query instances per batch size)", "",
"| Config | Batch | calls | p50 ms | p95 ms | p99 ms | texts/s |", "|---|---:|---:|---:|---:|---:|---:|"]
for cfgname in CFG["configs"]:
    r=res.get(cfgname)
    if not r: continue
    for b in r["batches"]:
        if b["batch_size"]!=1: lines.append(f"| {cfgname} | {b['batch_size']} | {b['measurement_calls']} | {b['batch_p50_ms']:.2f} | {b['batch_p95_ms']:.2f} | {b['batch_p99_ms']:.2f} | {b['throughput_queries_per_s']:.1f} |")
lines+=["", "## Gates", "",
f"- INT8 R@1 degradation vs ONNX FP32: **{deg_vs_onnx:+.4f} pp** (gate ≤0.5 pp); vs fine-tuned PyTorch FP32: **{deg_vs_ft:+.4f} pp**." if deg_vs_onnx is not None else "- INT8 quality not available.",
f"- INT8 throughput speedup vs ONNX FP32: **{int8_speed['onnx_int8_vs_onnx_fp32_throughput']:.2f}×**; p95 latency ratio FP32/INT8 **{int8_speed['onnx_int8_vs_onnx_fp32_latency_ratio']:.2f}×**; vs PyTorch fine-tuned FP32 **{int8_speed['onnx_int8_vs_pytorch_finetuned_throughput']:.2f}×** throughput." if int8_speed['onnx_int8_vs_onnx_fp32_throughput'] is not None else "- INT8 speed not available.",
f"- Batch-1 p95 ≤100 ms: "+", ".join(f"{k}={'PASS' if v else 'FAIL'}" for k,v in gates['batch1_p95_le_100ms'].items())+".",
f"- Batch-1 p99 ≤200 ms: "+", ".join(f"{k}={'PASS' if v else 'FAIL'}" for k,v in gates['batch1_p99_le_200ms'].items())+".",
"- MiniLM process RSS gate: raw child ru_maxrss is inherited from the parent and invalid; apply tools/cpu_memory_recheck.py (parent-sampled /proc/<pid>/status VmHWM) before reporting memory.",
"", "## Scope and limitations", "",
"- This is a Kaggle virtual machine CPU measurement. It is not a controlled physical workstation and power/frequency settings were not controllable; record those as unavailable. Re-run on the intended production CPU class before procurement.",
"- No NVIDIA GPU was used for CPU timing; the T4 was used only to replay the frozen checkpoint. Qwen FP32's full 5,000-doc CPU index attempt was cancelled; a separate 128-document batch-one probe is in qwen_cpu_batch1_probe.json (p95 556.88 ms).",
"- Human judgments, PlixMedia queries/assets, persistent application integration, and CPU end-to-end FastAPI/Streamlit latency are not measured here.",
"- ONNX INT8 dynamic weight quantization does not reduce activation cost; expected speedup is hardware/operator dependent. We report measured results without assuming a speedup.",
]
summary_text="\n".join(lines)+"\n"; (OUT_DIR/"summary.md").write_text(summary_text,encoding="utf-8")
print("\n"+"="*78+"\n"+summary_text+"="*78)

# Lightweight archive for offline inspection (no model weights; they remain in Kaggle working dir).
include=["summary.md","cpu_benchmark_summary.json","cpu_machine.json","onnx_export_check.json","cpu_benchmark_rows.csv","cpu_latency_comparison.png","cpu_worker.py"]
include += [f"cpu_result_{c}.json" for c in res]
include += [f"cpu_timing_{c}.csv" for c in res]
with zipfile.ZipFile(OUT_DIR/"cpu-fallback-summary.zip","w",zipfile.ZIP_DEFLATED) as z:
    for n in include:
        p=OUT_DIR/n
        if p.exists(): z.write(p,arcname=n)
if Image is not None: display(Image(filename=str(plot_path)))
display(Markdown(summary_text))
print("DONE minutes",round((time.time()-RUN_START)/60,2))
