# Checkpoint 3 — CPU fallback benchmark (corrected memory report)

## Controlled machine

- CPU model: **Intel(R) Xeon(R) CPU @ 2.00GHz**; logical CPUs 4; cores/socket 2; sockets 1; threads/core 2; RAM 31.3 GiB.
- Threads fixed to **4** for PyTorch, NumPy/BLAS and ONNX Runtime; all timings on the same Kaggle machine, no concurrent workload.
- Power governor: unavailable (not exposed by virtualized Kaggle runtime); turbo: unavailable
- Runtime: Python 3.13.16, torch 2.11.0+cu130, transformers 5.20.2, onnx 1.23.2, onnxruntime 1.32.0.

## Protocol

- Fresh validation pool reconstructed from checkpoint 1: seed-1729 shuffle → first 5,000 documents; next 1,000 distinct queries. Every config processed 1,000 query instances at each batch size 1,8,32 after 20 warm batches per size.
- Timing includes tokenization, CPU forward, pooling, FP32 normalization, exact inner product over 5,000 docs, stable sort and top-5 IDs. Only batch-1 is the interactive p95/p99 gate. Batch 8/32 p95 are batch wall times.
- Each benchmark config ran in a fresh subprocess. **RSS correction:** the first-run Linux child ru_maxrss (2.509 GiB in every config) inherited the parent's pre-exec high-water mark and is invalid. This report replaces memory with parent-sampled `/proc/<pid>/status VmHWM` on fresh workers (same workload, same machine). First-run timing and quality data are preserved. The raw first-run JSONs are in `first_timing_run/` inside the Kaggle output.
- Qwen3-Embedding-0.6B FP32: the initial attempt to build the full 5,000-document CPU index was cancelled after several minutes. A separate **batch-one CPU probe with a small precomputed index** was then completed: see the Qwen section below. Qwen CPU inference did run; the initial time-out was not a memory failure.

## Batch-1 interactive results (1,000 measured calls)

| Config | p50 ms | p95 ms | p99 ms | q/s | Peak RSS GiB | Quality R@1* | Quality R@5* | Quality MRR* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| pretrained_minilm_fp32 | 94.97 | 145.06 | 151.23 | 10.8 | 1.005 | 0.460792 | 0.686975 | 0.565963 |
| finetuned_minilm_fp32 | 98.64 | 143.17 | 146.83 | 10.6 | 1.061 | 0.469975 | 0.698792 | 0.576039 |
| onnx_minilm_fp32 | 17.91 | 24.08 | 30.14 | 59.3 | 0.987 | 0.469975 | 0.698792 | 0.576040 |
| onnx_minilm_int8 | 12.00 | 17.98 | 19.62 | 78.7 | 0.935 | 0.468058 | 0.691142 | 0.571987 |

## Batch 8 / 32 results

| Config | Batch | calls | p50 ms | p95 ms | p99 ms | texts/s |
|---|---:|---:|---:|---:|---:|---:|
| pretrained_minilm_fp32 | 8 | 125 | 153.19 | 164.34 | 170.49 | 54.7 |
| pretrained_minilm_fp32 | 32 | 32 | 193.89 | 251.20 | 271.83 | 155.7 |
| finetuned_minilm_fp32 | 8 | 125 | 152.89 | 166.41 | 175.02 | 54.1 |
| finetuned_minilm_fp32 | 32 | 32 | 197.54 | 245.88 | 253.80 | 155.8 |
| onnx_minilm_fp32 | 8 | 125 | 91.85 | 129.69 | 155.05 | 82.7 |
| onnx_minilm_fp32 | 32 | 32 | 189.52 | 244.78 | 254.24 | 165.9 |
| onnx_minilm_int8 | 8 | 125 | 68.59 | 104.50 | 140.71 | 111.0 |
| onnx_minilm_int8 | 32 | 32 | 170.73 | 209.65 | 221.17 | 182.8 |

## Gates

- **Batch-1 p95 ≤100 ms:** pretrained_minilm_fp32=FAIL (145.06 ms), finetuned_minilm_fp32=FAIL (143.17 ms), onnx_minilm_fp32=PASS (24.08 ms), onnx_minilm_int8=PASS (17.98 ms).
- **Batch-1 p99 ≤200 ms:** pretrained_minilm_fp32=PASS (151.23 ms), finetuned_minilm_fp32=PASS (146.83 ms), onnx_minilm_fp32=PASS (30.14 ms), onnx_minilm_int8=PASS (19.62 ms).
- **MiniLM peak RSS ≤2 GiB (corrected sampling):** pretrained_minilm_fp32=PASS (1.005 GiB), finetuned_minilm_fp32=PASS (1.061 GiB), onnx_minilm_fp32=PASS (0.987 GiB), onnx_minilm_int8=PASS (0.935 GiB).
- **INT8 R@1 degradation vs ONNX FP32:** +0.1917 pp → gate ≤0.5 pp: **PASS**.
- **INT8 speedup vs ONNX FP32:** throughput 1.33×, p95 latency 1.34× → gate ≥1.5×: **FAIL**.
- **INT8 throughput vs PyTorch fine-tuned FP32:** 7.42× (for context; this is a much larger gain because PyTorch is slow here).
- **INT8 R@1 degradation vs PyTorch fine-tuned FP32:** +0.1917 pp.

*Quality columns are group-macro on the full fresh confirmation gallery (2,000 images / 9,997 captions), not the 1,000-query latency pool; see next section.

## Evaluation galleries and averaging (clarified)

- **Latency workload:** the 5,000-document / 1,000-query pool comes from the **fresh validation** gallery of checkpoint 1. Seed-1729 shuffle takes the first 5,000 captions as documents and the next 1,000 distinct captions as queries. The 1,000-call latency measurements use this pool only.
- **Quality workload:** R@1, R@5 and MRR are **not** computed from the 1,000 latency queries. They come from the complete **fresh confirmation gallery** from checkpoint 1: 2,000 held-out image groups / 9,997 captions (distinct from the timing validation gallery). All 9,997 captions were embedded for each config; each caption is a query, its own row is excluded from candidates, and every other caption of the same image group is relevant.
- **No zero-relevant queries.** Every one of the 2,000 confirmation image groups has at least two captions, so each query has at least one relevant gallery document; no query is dropped for having no positives.
- **Averaging:** R@1, R@5 and MRR are **macro-averaged over the 2,000 image groups** with equal weight per image, not an unweighted average over 9,997 captions. For example, 0.469975 is a group-macro quality score from the 2,000/9,997 confirmation gallery; it is not a binary Hit@1 over the 1,000-query latency pool. Its closeness to the earlier checkpoint-1 result is expected because it is the same frozen confirmation gallery; CPU FP32 ranking differences of ~0.01 pp explain the small shift from .470075.
- **INT8 is used consistently for both sides.** For the ONNX INT8 config, the same INT8 ONNX session embeds the timing documents, the latency queries, and all 9,997 captions used for quality; no FP32 documents are mixed with INT8 queries. The INT8 quality drop is measured with the same model in both roles.

## Qwen3-Embedding-0.6B FP32 — separate CPU batch-one probe

- Same Kaggle CPU VM (Intel Xeon 2.00 GHz, 4 logical CPUs, 4 threads), CPU only; no GPU used.
- Model load 11.1 s. A **128-document real index** was embedded in 40.8 s (build time excluded from query latency). After 20 warm-up calls, **1,000 distinct batch-one queries** were timed (700 before a soft 300-s cap, then the remaining 300 in the same live process).
- Query path includes tokenization, Qwen FP32 forward, FP32 normalization, exact cosine top-5 search over the 128 documents, and IDs. 
- **p50 444.45 ms; p95 556.88 ms; p99 609.80 ms; mean 439.38 ms; throughput 2.28 queries/s.**
- This is a smaller index than the 5,000-doc MiniLM table (search cost is therefore lower), so it is a favourable-order probe for Qwen, not an apples-to-apples table row. Even with the small index, Qwen fails the proposed 100 ms batch-one p95 gate by >5× and is ~23× slower than fine-tuned MiniLM ONNX FP32 (24.08 ms p95).
- It was **not** a memory failure: Qwen loaded and executed. No Qwen CPU retrieval-quality result is claimed from this probe; quality was independently measured previously (GPU) and is not mixed here.
- This shows Qwen CPU inference is possible but not low-latency on this VM; other hardware or batching can differ. Raw: qwen_cpu_batch1_probe.json.

## Interpretation

- ONNX Runtime FP32 is the clear CPU speed win: p95 drops from ~143–145 ms (PyTorch) to about 24 ms. The PyTorch FP32 path fails the proposed interactive p95 gate on this machine; ONNX FP32 passes comfortably.
- ONNX INT8 preserves quality (R@1 drop <0.5 pp) and passes the p95/p99 latency gates, but measured throughput gain over ONNX FP32 is ~1.3×, short of the proposed 1.5× gate. It is a viable compact deployment option, not a fully passed INT8 gate.
- Corrected RSS clears the ≤2 GiB gate for all four MiniLM variants: 1.005 GiB pretrained PyTorch, 1.061 GiB fine-tuned PyTorch, 0.987 GiB ONNX FP32, and 0.935 GiB ONNX INT8. PyTorch still fails the batch-1 p95 target; ONNX Runtime is the CPU-serving candidate. The earlier ru_maxrss values inherited from the parent were not valid memory measurements.
- CPU model, logical CPUs and RAM are recorded in cpu_machine.json. The power governor was not controllable on this Kaggle VM; these are not a controlled physical workstation and should be rechecked on the intended serving CPU.
- No PlixMedia data, queries, judgments, FastAPI end-to-end latency, or functional application integration were tested here. This remains a model-inference microbenchmark.

