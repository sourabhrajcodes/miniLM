# Checkpoint 2A — matched T4 GPU FP16 latency/cost (first pass)

## Scope and caveats

- Same fresh validation caption pool as checkpoint 1: seed-shuffled caption IDs (seed 1729); first 5,000 documents and next 600 distinct queries.
- Three frozen arms: MiniLM-384 contrastive seed 42, Qwen3-Embedding-0.6B 1,024-d, and Qwen3-Embedding-0.6B 384-d. Qwen 384-d still pays the full forward cost; only storage shrinks.
- GPU FP16 only. CPU FP32 fallback is **not yet run**; no claim about CPU latency. No T4 hourly price supplied; throughput is measured and the cost formula is shown for illustration only.
- All three models were resident for the benchmark; reported peak reserved VRAM is therefore a conservative whole-benchmark figure, not a single-arm isolation measurement.
- Timing includes tokenization, device transfers, full forward, pooling, FP32 normalization, CPU exact inner product, stable sort, top-five IDs and CUDA synchronization. It excludes model downloads and initial model loading.

## Frozen-checkpoint reproduction

- Replayed seed 42 with the same numerical training recipe (no intermediate validation evals): fresh confirmation R@1 **0.470075**, R@5 0.698892, MRR 0.576076; all three match the saved checkpoint1 metrics within 5e-6 = **True**. The run aborts if this gate fails.
- Complete encoder state saved: minilm_seed42_encoder_state_dict.pt (90,889,622 bytes, SHA-256 d9cbbdb3a3257a6b…); reload max abs embedding diff 0.00e+00. Lightweight top-two-layer state: minilm_seed42_top2_state_dict.pt; tokenizer: minilm_tokenizer/.

## GPU FP16 results

| Arm | Batch | p50 ms | p95 ms | p99 ms | Max round p95 ms | Throughput texts/s |
|---|---:|---:|---:|---:|---:|---:|
| MiniLM384 | 1 | 21.12 | 22.42 | 24.47 | 22.75 | 47.2 |
| MiniLM384 | 8 | 26.16 | 27.59 | 28.83 | 28.02 | 303.3 |
| MiniLM384 | 32 | 42.59 | 44.83 | 45.00 | 44.98 | 751.2 |
| Qwen1024 | 1 | 101.21 | 106.07 | 126.32 | 106.44 | 9.9 |
| Qwen1024 | 8 | 88.60 | 92.85 | 94.42 | 94.33 | 90.1 |
| Qwen1024 | 32 | 103.68 | 145.50 | 160.17 | 159.91 | 292.3 |
| Qwen384 | 1 | 101.08 | 107.56 | 133.88 | 109.29 | 9.8 |
| Qwen384 | 8 | 84.84 | 88.47 | 89.55 | 88.63 | 93.9 |
| Qwen384 | 32 | 101.46 | 145.35 | 160.52 | 160.48 | 299.1 |

Interpretation: batch 1 is the interactive request. Batch 8 and 32 are batch wall times, not per-request service times. Compare arms only within the same batch size.

- **MiniLM384** batch-1 maximum round p95 = 22.75 ms → gate ≤100 ms: **True**.
- **Qwen1024** batch-1 maximum round p95 = 106.44 ms → gate ≤100 ms: **False**.
- **Qwen384** batch-1 maximum round p95 = 109.29 ms → gate ≤100 ms: **False**.
- Peak CUDA reserved while all arms were resident: **1.51 GiB** (allocated 1.40 GiB). Gate is ≤12 GiB.
- Qwen tokenizer+model load: 11.7 s (first load may include download; exclude from latency).
- Clipping at 128 tokens: {"MiniLM384": {"docs": {"n": 5000, "max": 48, "mean": 13.8792, "p95": 19.0, "fraction_over_limit": 0.0}, "queries": {"n": 600, "max": 44, "mean": 13.951666666666666, "p95": 19.0, "fraction_over_limit": 0.0}}, "Qwen": {"docs": {"n": 5000, "max": 42, "mean": 12.8384, "p95": 18.0, "fraction_over_limit": 0.0}, "queries": {"n": 600, "max": 43, "mean": 12.896666666666667, "p95": 18.0, "fraction_over_limit": 0.0}}}

## Cost

Busy cost per 1,000 queries = hourly rate × 1,000 / (3,600 × batch-1 queries/s). No hourly rate or runtime receipt was supplied, so do not interpret the illustrative dollars as observed costs.

| Arm | Batch-1 queries/s | $/1000 @ $0.50/h | $/1000 @ $1/h | $/1000 @ $2/h |
|---|---:|---:|---:|---:|
| MiniLM384 | 47.20 | 0.0029 | 0.0059 | 0.0118 |
| Qwen1024 | 9.87 | 0.0141 | 0.0281 | 0.0563 |
| Qwen384 | 9.82 | 0.0141 | 0.0283 | 0.0566 |

## What is still missing before a deployment decision

- **CPU FP32 fallback pass** (not run). Run on a controlled machine before any CPU deployment claim.
- **BM25 + dense RRF** shortlist latency and quality are separate; this is dense top-5 retrieval latency only.
- Approved PlixMedia real-domain text timing and the human-judged benchmark. COCO numbers are proxies.
- Actual hourly rate/session cost; report measured throughput and total allocated runtime separately.
- Index rebuild timing and on-disk serialization: only in-memory doc index build times are recorded here.
