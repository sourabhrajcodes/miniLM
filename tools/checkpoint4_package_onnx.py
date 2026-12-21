"""Checkpoint 4 Day 1 — package frozen fine-tuned MiniLM seed-42 as ONNX FP32 CPU bundle.

Self-contained Kaggle script. Reconstructs the checkpoint-1 seed 42 recipe,
verifies fresh-confirmation metrics, exports an opset-17 ONNX graph (tokenization
stays in the app; the graph includes masked mean pooling + L2 normalization),
saves the Hugging Face tokenizer files, writes manifest hashes and a zip.
"""
import os, sys, json, time, math, random, copy, gc, hashlib, zipfile, importlib.util
from pathlib import Path
for _k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "4"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModel

BASE = Path("/kaggle/working")
BUNDLE = BASE / "checkpoint4-minilm-seed42-onnx-fp32"
BUNDLE.mkdir(parents=True, exist_ok=True)
T0 = time.time()
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REV = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
DATASET = "sentence-transformers/coco-captions"
DATASET_REV = "bd2601822b9af9a41656d678ffbd5c80d81e276a"
EXPECTED = {"r@1": 0.470075, "r@5": 0.6988916666666668, "mrr": 0.5760762610970517}
DEVICE = torch.device("cuda")
if not torch.cuda.is_available(): raise RuntimeError("GPU required for deterministic seed-42 replay; CPU is used only for export.")
torch.set_num_threads(4)
print("GPU:", torch.cuda.get_device_name(0), torch.version.cuda)


def normalize(s): return " ".join(str(s).split())
def extract_groups(ds):
    c1=[normalize(x) for x in ds["caption1"]]; c2=[normalize(x) for x in ds["caption2"]]
    groups=[]; start=0
    while start < len(c1):
        first=c1[start]; block=[first]; link=c2[start]; pos=start+1
        while link != first:
            if pos>=len(c1) or c1[pos]!=link: raise ValueError("broken cycles")
            block.append(link); link=c2[pos]; pos+=1
        groups.append(block); start=pos
    return groups
def choose(ids,n,seed,exclude=None,sort=True):
    a=np.asarray(ids,dtype=np.int64)
    if exclude is not None: a=np.setdiff1d(a,np.asarray(exclude,dtype=np.int64))
    out=np.random.default_rng(seed).choice(a,size=n,replace=False)
    return np.sort(out).astype(np.int64) if sort else out.astype(np.int64)
def splits_of(n):
    p=np.random.default_rng(42).permutation(n); ntr=int(.90*n); nv=int(.05*n)
    return {"train":p[:ntr].astype(np.int64),"val":p[ntr:ntr+nv].astype(np.int64),"test":p[ntr+nv:].astype(np.int64)}
def pool(ids,groups):
    texts=[]; labels=[]
    for pos,g in enumerate(np.asarray(ids,dtype=np.int64)):
        b=groups[int(g)]; texts.extend(b); labels.extend([pos]*len(b))
    return texts,np.asarray(labels,dtype=np.int64)
def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True)

seed_all(42)
ds=load_dataset(DATASET,name="pair",split="train",revision=DATASET_REV)
all_groups=extract_groups(ds); groups=[g for g in all_groups if len(g)>=2]; assert len(all_groups)==82796 and len(groups)==82790
sp=splits_of(len(groups))
selected_train=choose(sp["train"],40000,43,sort=False)
old_val=choose(sp["val"],512,44); old_test=choose(sp["test"],2000,45)
fresh_val=choose(sp["val"],2000,707,exclude=old_val); fresh_test=choose(sp["test"],2000,808,exclude=old_test)
_,_=pool(fresh_val,groups); test_texts,test_labels=pool(fresh_test,groups)
assert len(test_texts)==9997
print("data ready", round(time.time()-T0,1), "s")


def mean_pool(h,mask):
    m=mask.unsqueeze(-1).float(); return (h.float()*m).sum(1)/m.sum(1).clamp(min=1e-9)
class TextEncoder(nn.Module):
    def __init__(self,backbone): super().__init__(); self.backbone=backbone
    def forward(self,input_ids,attention_mask):
        o=self.backbone(input_ids=input_ids,attention_mask=attention_mask)
        return F.normalize(mean_pool(o.last_hidden_state,attention_mask),p=2,dim=-1)
def freeze(enc,k=2):
    for p in enc.backbone.parameters(): p.requires_grad_(False)
    for layer in enc.backbone.encoder.layer[-k:]:
        for p in layer.parameters(): p.requires_grad_(True)
    return sum(p.numel() for p in enc.parameters() if p.requires_grad)
def info_nce(za,zb,tau=.05):
    B=za.size(0); z=torch.cat([za,zb],0).float(); logits=z@z.T/tau
    logits=logits.masked_fill(torch.eye(2*B,dtype=torch.bool,device=za.device),-float("inf"))
    y=torch.cat([torch.arange(B,2*B,device=za.device),torch.arange(B,device=za.device)])
    return F.cross_entropy(logits,y)
def stream(ids,total=1000,bg=128,seed=143):
    rng=np.random.default_rng(seed); sel=np.asarray(ids,dtype=np.int64)
    for _ in range(total):
        gs=sel[rng.choice(len(sel),size=bg,replace=False)]; a=[]; b=[]
        for g in gs:
            block=groups[int(g)]; i,j=rng.choice(len(block),size=2,replace=False); a.append(block[int(i)]); b.append(block[int(j)])
        yield a,b

tok=AutoTokenizer.from_pretrained(MODEL_NAME,revision=MODEL_REV)
base=AutoModel.from_pretrained(MODEL_NAME,revision=MODEL_REV).to(DEVICE).eval()
seed_all(42); online=TextEncoder(copy.deepcopy(base)).to(DEVICE); ntrain=freeze(online)
seed_all(42)
opt=torch.optim.AdamW([p for p in online.parameters() if p.requires_grad],lr=3e-6,weight_decay=.01)
total=1000; warm=max(1,round(.10*total))
def lrfn(s):
    if s<warm: return (s+1)/warm
    return .5*(1+math.cos(math.pi*(s-warm)/(total-warm)))
sched=torch.optim.lr_scheduler.LambdaLR(opt,lrfn); scaler=torch.amp.GradScaler("cuda",enabled=True)
t0=time.time()
for step,(ta,tb) in enumerate(stream(selected_train),1):
    online.train()
    a=tok(ta,padding=True,truncation=True,max_length=64,return_tensors="pt"); b=tok(tb,padding=True,truncation=True,max_length=64,return_tensors="pt")
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda",dtype=torch.float16):
        loss=info_nce(online(a["input_ids"].to(DEVICE),a["attention_mask"].to(DEVICE)),online(b["input_ids"].to(DEVICE),b["attention_mask"].to(DEVICE)))
    scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_([p for p in online.parameters() if p.requires_grad],1.0); scaler.step(opt); scaler.update(); sched.step()
    if step%100==0 or step==total: print(f"seed42 {step}/1000 loss {float(loss.detach()):.4f} elapsed {time.time()-t0:.1f}s",flush=True)
replay=time.time()-t0

@torch.no_grad()
def eval_metrics(enc,texts,labels,bs=128):
    enc.eval(); outs=[]
    for i in range(0,len(texts),bs):
        t=tok(texts[i:i+bs],padding=True,truncation=True,max_length=64,return_tensors="pt")
        outs.append(enc(t["input_ids"].to(DEVICE),t["attention_mask"].to(DEVICE)).float().cpu())
    e=F.normalize(torch.cat(outs),dim=1); lab=torch.as_tensor(labels); n=len(lab); pos=torch.arange(n); r1=torch.empty(n); r5=torch.empty(n); mrr=torch.empty(n)
    for s in range(0,n,512):
        end=min(s+512,n); sim=e[s:end]@e.T; sim[torch.arange(end-s),torch.arange(s,end)]=-float("inf"); order=torch.argsort(sim,dim=1,descending=True,stable=True)
        rel=(lab[order]==lab[s:end,None])&(order!=pos[s:end,None]); first=torch.where(rel,pos[None,:],torch.full((1,n),n,dtype=torch.long)).min(dim=1).values
        mrr[s:end]=torch.where(first<n,1/(first.float()+1),torch.zeros_like(first,dtype=torch.float)); r1[s:end]=rel[:,0].float(); r5[s:end]=rel[:,:5].any(dim=1).float()
    uniq,inv=np.unique(labels,return_inverse=True); counts=np.bincount(inv).astype(float)
    def mac(v): return float((np.bincount(inv,weights=v.numpy().astype(float),minlength=len(uniq))/counts).mean())
    return {"r@1":mac(r1),"r@5":mac(r5),"mrr":mac(mrr)}
observed=eval_metrics(online,test_texts,test_labels); deltas={k:observed[k]-EXPECTED[k] for k in EXPECTED}; assert all(abs(v)<5e-6 for v in deltas.values()), deltas
print("reproduced", observed, "deltas", deltas)
state={k:v.detach().cpu().clone() for k,v in online.state_dict().items()}
torch.save(state, BASE/"checkpoint4-minilm-state.pt")

# CPU export from a clean base + saved state.
del online,base,opt,scaler,sched
gc.collect(); torch.cuda.empty_cache(); torch.set_num_threads(4)
cpu_model=TextEncoder(AutoModel.from_pretrained(MODEL_NAME,revision=MODEL_REV).eval()); cpu_model.load_state_dict(state); cpu_model.eval()
if importlib.util.find_spec("onnx") is None:
    import subprocess; subprocess.check_call([sys.executable,"-m","pip","install","-q","onnx","onnxruntime"])
if importlib.util.find_spec("onnxruntime") is None:
    import subprocess; subprocess.check_call([sys.executable,"-m","pip","install","-q","onnxruntime"])
import onnxruntime as ort
sample=tok(["A sample caption for ONNX export."],padding=True,truncation=True,max_length=64,return_tensors="pt")
onnx_path=BUNDLE/"model.onnx"; t0=time.time()
torch.onnx.export(cpu_model,(sample["input_ids"],sample["attention_mask"]),str(onnx_path),input_names=["input_ids","attention_mask"],output_names=["embedding"],
                  dynamic_axes={"input_ids":{0:"batch",1:"sequence"},"attention_mask":{0:"batch",1:"sequence"},"embedding":{0:"batch"}},opset_version=17,do_constant_folding=True,dynamo=False)
export_s=time.time()-t0
# Tokenizer files
tok.save_pretrained(BUNDLE/"tokenizer")
tokjson=BUNDLE/"tokenizer"/"tokenizer.json"; assert tokjson.is_file()
# parity on real captions
probe=test_texts[:32]
with torch.no_grad():
    pp=tok(probe,padding=True,truncation=True,max_length=128,return_tensors="pt"); torch_emb=cpu_model(pp["input_ids"],pp["attention_mask"]).float().numpy()
so=ort.SessionOptions(); so.intra_op_num_threads=4; so.inter_op_num_threads=1; so.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
sess=ort.InferenceSession(str(onnx_path),sess_options=so,providers=["CPUExecutionProvider"])
pn=tok(probe,padding=True,truncation=True,max_length=128,return_tensors="np")
onnx_emb=sess.run(None,{"input_ids":pn["input_ids"].astype(np.int64),"attention_mask":pn["attention_mask"].astype(np.int64)})[0].astype(np.float32)
maxdiff=float(np.max(np.abs(torch_emb-onnx_emb)))
assert maxdiff<1e-4, maxdiff
print("ONNX parity maxdiff",maxdiff,"size",onnx_path.stat().st_size)
# Manifest / config
config={"bundle_version":"checkpoint4-minilm-seed42-onnx-fp32-v1","encoder":"sentence-transformers/all-MiniLM-L6-v2 + contrastive-only seed-42 top-2-layer fine-tune",
 "model_name":MODEL_NAME,"model_revision":MODEL_REV,"dataset_revision":DATASET_REV,"dimensions":384,"pooling":"masked mean inside graph","normalization":"L2 inside graph, FP32",
 "onnx_opset":17,"onnx_inputs":["input_ids","attention_mask"],"onnx_output":"embedding","max_length":128,"quantization":"disabled (fp32)","jepa":"disabled","bm25":"disabled",
 "training":{"seed":42,"steps":1000,"batch_groups":128,"captions_per_group":2,"top_layers":2,"encoder_lr":3e-6,"tau":0.05,"trainable_parameters":ntrain,"replay_seconds":replay,"fresh_confirmation_metrics":observed},
 "preprocessing":{"tokenizer":"tokenizer/tokenizer.json (Hugging Face fast tokenizer, uncased)","IDS_join":"description, tags, transcript, orientation"}}
(BUNDLE/"encoder_config.json").write_text(json.dumps(config,indent=2),encoding="utf-8")
files=[]
for p in sorted(BUNDLE.rglob("*")):
    if p.is_file() and p.name!="manifest.json":
        h=hashlib.sha256(p.read_bytes()).hexdigest(); files.append({"path":p.relative_to(BUNDLE).as_posix(),"bytes":p.stat().st_size,"sha256":h})
manifest={"bundle_version":config["bundle_version"],"files":files,"total_bytes":sum(f["bytes"] for f in files)}
(BUNDLE/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
zip_path=BASE/"checkpoint4-minilm-seed42-onnx-fp32.zip"
with zipfile.ZipFile(zip_path,"w",zipfile.ZIP_DEFLATED) as z:
    for p in sorted(BUNDLE.rglob("*")):
        if p.is_file(): z.write(p,arcname=p.relative_to(BASE).as_posix())
print("BUNDLE",BUNDLE,"zip",zip_path,zip_path.stat().st_size,"bytes; total elapsed",round(time.time()-T0,1))
print(json.dumps(config,indent=2))
try:
    from IPython.display import FileLink, display
    display(FileLink(str(zip_path),result_html_prefix="DOWNLOAD CHECKPOINT4 MODEL BUNDLE: "))
except Exception: pass
