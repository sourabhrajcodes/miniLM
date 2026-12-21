# Retrieval sprint — working notes and status

**Current state (2026-12-21):** GPU/COCO comparisons, the CPU fallback benchmark (including the corrected memory audit and Qwen batch-one probe), and the persistent search-prototype scaffold are complete. Checkpoint 4 still needs the frozen ONNX FP32 model packaged with the app, end-to-end API/UI tests, and rebuild/serialization checks. The real-domain track is blocked on written authorization for two editing projects and genuine editor searches.

## Frozen decision

Checkpoint 1's three-seed replication gate formally **failed**: mean R@1 improvement was +0.954 pp against the pre-registered ≥1.00 pp threshold, although all three seeds improved with bootstrap CIs excluding zero. Do not re-run seeds to chase the threshold. See [checkpoint1_decision.md](checkpoint1_decision.md).

Frozen candidates:

- **MiniLM-384** contrastive seed 42 (efficiency candidate; reproduced and checkpointed during checkpoint 2A)
- **Qwen3-Embedding-0.6B 1,024-d** (quality reference, revision `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`)
- **Qwen3-Embedding-0.6B 384-d** (storage reference; full forward cost, first 384 coords renormalized)

## Completed in engineering track

### Checkpoint 2A — matched Kaggle T4 GPU FP16 timing

Artifacts: [summary](../artifacts/roadmap-checkpoint2a-latency/extracted/summary.md), [raw JSON](../artifacts/roadmap-checkpoint2a-latency/extracted/timing_summary.json), [comparison plot](../artifacts/roadmap-checkpoint2a-latency/extracted/latency_comparison.png), [summary zip](../artifacts/roadmap-checkpoint2a-latency/retrieval-latency-summary.zip).

Protocol: 5,000 fresh-validation documents; 600 distinct queries; batch sizes 1/8/32; 3 rotated rounds (ABC/BCA/CAB); 20 warm batches per arm/batch/round; 200 single-query calls plus 10 batched calls at 8/32 per round; FP16 GPU; exact FP32 CPU cosine search; top-5 returned; tokenization, transfer, forward, pooling, normalization, search, sort and CUDA sync included.

Seed 42 reproduced all three saved checkpoint-1 metrics exactly: R@1 0.470075, R@5 0.698892, MRR 0.576076; reload max absolute embedding difference was 0.

| Arm | Batch-1 p95 ms | Max round p95 ms | Batch-1 queries/s | GPU interactive ≤100 ms gate |
|---|---:|---:|---:|---|
| MiniLM384 (seed 42) | 22.42 | 22.75 | 47.2 | PASS |
| Qwen1024 | 106.07 | 106.44 | 9.9 | FAIL (narrow) |
| Qwen384 | 107.56 | 109.29 | 9.8 | FAIL (narrow) |

MiniLM is ~4.7–4.8× lower p95 latency and ~4.8× higher single-query throughput than either Qwen arm on this T4 run. Peak reserved CUDA memory was 1.51 GiB for all models resident. No text truncated at 128 tokens. Qwen tokenizer+model load was 11.7 s including first download. No hourly rate was supplied; cost is shown only as formula illustrations. **CPU FP32 fallback, per-arm memory isolation, index rebuild/serialization, and domain-text timing remain undone.**

### Checkpoint 2B — fixed BM25+dense RRF evaluation (executed on Kaggle T4)

Artifacts: [summary](../artifacts/roadmap-checkpoint2b-hybrid/extracted/summary.md), [hybrid_results.json](../artifacts/roadmap-checkpoint2b-hybrid/extracted/hybrid_results.json), [plot](../artifacts/roadmap-checkpoint2b-hybrid/extracted/shortlist_comparison.png), [zip](../artifacts/roadmap-checkpoint2b-hybrid/text-jepa-hybrid-eval-results.zip).

[text-jepa-hybrid-eval.ipynb](../text-jepa-hybrid-eval.ipynb) replayed all three seeds exactly (R@1/R@5/MRR within tolerance), loaded pinned Qwen1024, recomputed deterministic BM25 top-100, fused with dense top-100, and ran 10,000 paired image-group bootstrap resamples (seed 1729). **The fixed hybrid lost to its dense parent and failed every quality gate.**

| Primary system | Dense R@1 | Hybrid R@1 | Hybrid − dense R@1 | Dense R@5 | Hybrid R@5 | ΔR@5 (95% CI) | MRR@200 Δ | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| MiniLM seed-average (42/123/456) | 0.4702 | 0.4242 | −4.61 pp | 0.6995 | 0.6585 | −4.09 pp [−4.88, −3.29] | −0.0420 | FAIL |
| Qwen3-Embedding-0.6B native 1,024-d | 0.4762 | 0.4226 | −5.36 pp | 0.6966 | 0.6535 | −4.31 pp [−5.09, −3.53] | −0.0471 | FAIL |

The per-seed MiniLM hybrids all failed with similar losses (ΔR@5 −4.07 to −4.12 pp). This is a descriptive result on the already-examined confirmation gallery; fusion constants were frozen (top-100 BM25 + top-100 dense, equal-weight RRF k=60, self excluded). Latency overhead was not measured in this quality-only notebook, so a full shortlist gate is not claimed. **Do not deploy equal-weight BM25+RRF for this system; retain the simpler dense retriever.**

Two bugs in the first swarm-built run were fixed and re-executed: a split-size list ordering assertion, and an incorrect dense self-mask that excluded any document ID equal to its rank column. The final run passed gallery SHA-256 checks and exact seed replay checks.

BM25 correction: the first helper used an argpartition top-5 slice; its R@5 was slightly tie-dependent and its "MRR" was truncated at top 5. Corrected deterministic BM25 on the fresh gallery: R@1 0.3165, R@5 0.5332, full MRR 0.4204, MRR@200 0.4203, pool hit@100 0.8967, pool hit@200 0.9403. Checkpoint-1 artifacts were corrected.

### Checkpoint 3 — CPU fallback benchmark (executed on Kaggle CPU)

Artifacts: [corrected summary](../artifacts/checkpoint3-cpu-fallback/extracted/summary.md), [gates JSON](../artifacts/checkpoint3-cpu-fallback/extracted/cpu_benchmark_summary.json), [quality-gallery audit](../artifacts/checkpoint3-cpu-fallback/extracted/quality_gallery_audit.json), [plot](../artifacts/checkpoint3-cpu-fallback/extracted/cpu_latency_comparison.png), [corrected zip](../artifacts/checkpoint3-cpu-fallback/cpu-fallback-summary-corrected.zip). Notebook source: [text-jepa-cpu-benchmark.ipynb](../text-jepa-cpu-benchmark.ipynb), the correcting [CPU memory recheck](../tools/cpu_memory_recheck.py), and the [Qwen batch-one probe](../tools/qwen_cpu_batch1_probe.py).

Controlled Kaggle CPU: Intel Xeon @ 2.00 GHz, 4 logical CPUs (2 cores/socket, 1 socket, 2 threads/core), 31.3 GiB RAM, 4 fixed threads; power governor not exposed by the VM. Workload: 5,000 documents, 1,000 distinct queries; 1,000 measured query instances at each batch size 1/8/32 after warm-up. Batch-1 includes tokenization, forward, pooling, normalization, exact search over 5,000 docs and top-5 return. RSS is parent-sampled `/proc/<pid>/status` VmHWM from fresh workers; the first child `ru_maxrss` values were inherited and invalid.

| Config | Batch-1 p50 | p95 | p99 | q/s | Peak RSS GiB | R@1 | R@5 | MRR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pretrained MiniLM FP32 (PyTorch) | 94.97 ms | 145.06 | 151.23 | 10.8 | 1.005 | 0.460792 | 0.686975 | 0.565963 |
| Fine-tuned MiniLM seed 42 FP32 (PyTorch) | 98.64 ms | 143.17 | 146.83 | 10.6 | 1.061 | 0.469975 | 0.698792 | 0.576039 |
| **Fine-tuned MiniLM ONNX FP32** | **17.91 ms** | **24.08** | **30.14** | **59.3** | **0.987** | **0.469975** | **0.698792** | **0.576040** |
| Fine-tuned MiniLM ONNX INT8 | 12.00 ms | 17.98 | 19.62 | 78.7 | 0.935 | 0.468058 | 0.691142 | 0.571987 |

- **Pass:** ONNX FP32 and INT8 meet p95 ≤100 ms, p99 ≤200 ms, and MiniLM RSS ≤2 GiB on this machine. PyTorch FP32 fails p95 (145/143 ms) but meets p99 and memory. **If CPU serving is desired, use ONNX FP32.**
- **INT8 quality passes:** R@1 degradation +0.1917 pp (gate ≤0.5 pp); INT8 file 22.9 MB vs FP32 ONNX 90.4 MB. **INT8 speed gate fails:** 1.33× throughput / 1.34× p95 vs ONNX FP32 (needs ≥1.5×); vs PyTorch FP32 it is 7.42× faster, but ONNX FP32 is the correct same-runtime baseline.
- **Quality vs latency galleries (clarified):** latency uses 5,000 docs + 1,000 distinct queries from fresh validation; quality uses the complete checkpoint-1 fresh confirmation gallery (2,000 image groups / 9,997 captions). Quality R@1/R@5/MRR are macro-averaged over the 2,000 image groups, not per-query over the 1,000 latency queries. No quality query lacks a relevant document. INT8 uses the same INT8 model for documents and queries. See the audit JSON in the artifact.
- **Qwen FP32 CPU measured separately:** the full 5,000-document CPU index attempt was cancelled, but a 128-document real-index probe measured **1,000 distinct batch-one queries** after warm-up: p50 444.45 ms, **p95 556.88 ms**, p99 609.80 ms, **2.28 queries/s**. It was not a memory failure; Qwen CPU ran but misses the proposed interactive CPU latency gate by >5× on this VM.
- Scope: model microbenchmark, Kaggle VM; no FastAPI end-to-end latency, no PlixMedia data, no human judgments. Re-measure on the intended serving CPU; a virtual-machine governor is not controllable.

### Persistent search prototype (scaffolding and tests)

[search-prototype](../search-prototype/) is a FastAPI + SQLite + exact FAISS/NumPy fallback service with persistent versioned generations, client-partitioned access control, asset upsert/delete, ONNX Runtime encoder seam, Streamlit UI and tests. Service-level tests pass (7/7); 3 API-level TestClient tests were skipped because FastAPI/httpx were not available in this environment. No production data or weights are bundled; no production claim.

### Domain evaluation and pilot kit

- [DOMAIN_PILOT_PLAYBOOK.md](DOMAIN_PILOT_PLAYBOOK.md) and [templates](templates/): editor ask script, authorization checklist, private-store layout, 50-query/500-description pilot sequence, capture and annotation rules.
- [tools/domain_eval.py](../tools/domain_eval.py) + [tests](../tests/test_domain_eval.py): weighted kappa, binary agreement, Success@K, pooled nDCG@5, coverage-aware reporting; 20 tests pass.
- [kit](kit/): original schema, structural validator, RRF reference, timing protocol and tests (tests pass with a workspace-local fixture directory in this Windows sandbox).

## Next actions

1. Keep dense MiniLM-384 as the efficiency candidate; archive the failed equal-weight BM25+RRF for this system (a reranker or different fusion is a new, separately pre-registered experiment).
2. ONNX FP32 is the CPU candidate; finish rebuilding/serialization checks and the three skipped API tests in an environment with FastAPI/httpx. INT8 speed is only 1.33× vs ONNX FP32 (gate 1.5×).
3. Obtain written PlixMedia/content-owner authorization for two real editing projects and genuine editor searches; capture the 50-query/500-description pilot in an approved private store outside this repository.
4. Hard-negative training stays locked until the kit's domain-data gate is met.
