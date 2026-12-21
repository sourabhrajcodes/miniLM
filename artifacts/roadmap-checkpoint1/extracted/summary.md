# Roadmap checkpoint 1 — seed replication and Qwen benchmark (fresh confirmation)

## Headline

- **Three seeds all beat pretrained MiniLM**, but the pre-registered seed-replication gate **failed**: mean R@1 gain **+0.95 pp** versus the required ≥1.00 pp; across-seed R@1 SD was 0.015 pp.
- **Qwen3-Embedding-0.6B (1,024-d) scored R@1 47.62%**, only **+0.60 pp** above our seed-mean R@1 47.02%. Our MiniLM has higher R@5 than Qwen; Qwen has higher R@1 and MRR. This is a COCO caption benchmark, not the commercial video-editor benchmark.
- On this set, **BGE-small-en-v1.5** scored below the pretrained MiniLM baseline, and **Okapi BM25** reached R@1 0.3165 / R@5 0.5332 / MRR 0.4204 (MRR@200 0.4203; local CPU, identical 9,997 captions). A human-judged domain benchmark and matched production latency remain untested.

## Fresh confirmation set

- Both fresh galleries were sampled from groups **never used** in the prior experiments: the historical validation subset (seed 44, 512 groups) and historical test subset (seed 45, 2,000 groups) were excluded first.
- Fresh validation: 2,000 groups → 9,997 captions. Fresh confirmation: 2,000 groups → 9,997 captions. Training: same 40,000 selected groups. All disjoint.
- Model-selection policy for these seeds: final step 1,000; validation checkpoints were monitored, not cherry-picked.

## Fresh confirmation results

| Model | R@1 | R@5 | MRR | Dim | Params |
|---|---:|---:|---:|---:|---:|
| MiniLM-L6-v2 pretrained | 0.4607 | 0.6868 | 0.5659 | 384 | 22.7M |
| Contrastive-only seed 42 | 0.4701 | 0.6989 | 0.5761 | 384 | 22.7M |
| Contrastive-only seed 123 | 0.4703 | 0.6994 | 0.5760 | 384 | 22.7M |
| Contrastive-only seed 456 | 0.4704 | 0.7001 | 0.5762 | 384 | 22.7M |
| Qwen3-Embedding-0.6B (1024-d) | 0.4762 | 0.6966 | 0.5786 | 1024 | 0.6B |
| Qwen3-Embedding-0.6B (384-d, truncated+normalized) | 0.4728 | 0.6915 | 0.5743 | 384 | 0.6B |
| BGE-small-en-v1.5 (384-d) | 0.4511 | 0.6798 | 0.5587 | 384 | 33M |
| BM25 Okapi (k1=1.5, b=0.75; local CPU) | 0.3165 | 0.5332 | 0.4204 | lexical | keyword baseline |

Qwen3 and BGE were embedded symmetrically with no query instruction; Qwen3-Embedding-0.6B uses last-token pooling. Qwen reduced 384-d uses the first 384 dimensions, renormalized (the model card supports MRL dimensions from 32–1024).

## Seed replication gate (pre-specified)

| Gate | Result | Measured |
|---|---|---|
| A. All 3 seeds beat baseline R@1 | PASS | 0.4701, 0.4703, 0.4704 > 0.4607 |
| B. Mean improvement ≥1.00 pp | **FAIL** | +0.954 pp |
| C. Across-seed R@1 SD <0.50 pp | PASS | 0.015 pp |

**Seed-replication gate: FAIL (Gate B narrowly missed by 0.046 pp).** Do not rewrite the threshold after seeing the result.

Per-seed paired group-bootstrap R@1 changes versus baseline:

| Seed | ΔR@1 (pp) | 95% CI (pp) | ΔR@5 (pp) [95% CI] | ΔMRR (pp) [95% CI] |
|---|---:|---:|---:|---:|
| 42 | +0.94 | [+0.51, +1.40] | +1.21 [+0.77, +1.61] | +1.01 [+0.74, +1.29] |
| 123 | +0.96 | [+0.52, +1.40] | +1.26 [+0.84, +1.70] | +1.01 [+0.73, +1.28] |
| 456 | +0.97 | [+0.56, +1.43] | +1.33 [+0.90, +1.75] | +1.03 [+0.76, +1.31] |

All three seeds show a positive R@1 shift with confidence intervals excluding zero. The improvement replicates qualitatively; its mean magnitude is just under the pre-registered practical threshold.

## Qwen / BGE comparison

- Seed mean: R@1 0.4702, R@5 0.6995, MRR 0.5761.
- Qwen 1,024-d minus seed mean: R@1 +0.60 pp; R@5 -0.29 pp; MRR +0.25 pp (negative means MiniLM is higher).
- Qwen 384-d minus seed mean: R@1 +0.26 pp; R@5 -0.79 pp; MRR -0.18 pp.
- BGE-small minus seed mean: R@1 -1.92 pp; R@5 -1.97 pp; MRR -1.74 pp.
- BM25 Okapi minus seed mean: R@1 -15.37 pp; R@5 -16.63 pp; MRR -15.57 pp. Lexical overlap alone is far weaker than any of the embedding models on this benchmark. BM25 uses its full MRR here; MRR@200 is 0.4203.
- **Quality verdict:** Qwen is within 2 pp on R@1, so the roadmap rule says MiniLM is a lightweight-quality candidate — but only if its cost advantage is real. We did not measure a matched ≥3× speed advantage.
- **Cost observation (not matched):** Qwen embedding-only wall time was 23.1 s for 9,997 fresh test captions on the T4 (batch 32); BGE-small was 4.76 s; the recorded MiniLM baseline wall time (28.8 s) covers both validation and confirmation galleries plus retrieval metrics, so do not use these numbers to claim a speed ratio. A dedicated per-caption latency benchmark is required.

## What this means for the roadmap

- **Continue?** The contrastive recipe is reproducible in direction across seeds, and quality is credible for a 22.7M encoder on COCO. However, the pre-registered seed gate is formally failed; do not mark “reproducible improvement” as fully passed.
- **Do not train more COCO variants yet.** The highest-value next step remains a real dataset and human-judged query→description benchmark (500 queries / 5,000 descriptions initial target). The BM25 keyword baseline is now in place; next is a hybrid BM25+MiniLM baseline on that real domain.
- **Run a matched latency benchmark** for MiniLM vs Qwen3-Embedding-0.6B (CPU/GPU, batch and single-query, including normalization). The quality case is close enough that cost decides the product choice.
- Next work items from ChatGPT’s roadmap: build the real-world dataset, then evaluate hard-negative mining and multi-positive training on it; only distill from Qwen if Qwen remains clearly better on the real benchmark.

## Limits and provenance

- Symmetric COCO caption retrieval, fresh from the original held-out splits but still COCO domain. Not evidence for a video-editor product.
- One T4, three seeds, one recipe; training instances: 1,000 optimizer steps, batch 128 groups × 2 captions, top-2 layers, LR 3e-6, τ=0.05. Seeds differ in data order and dropout; JEPA disabled.
- Qwen was run without instructions in symmetric caption mode, which favors comparability here but is not its full instructed query-document setup.
- BM25 was run locally on CPU (project venv, duckdb) on exactly the same 2,000 fresh confirmation groups and 9,997 captions; tokenization is lowercase regex `[a-z0-9]+`, k1=1.5, b=0.75, self excluded, macro by image group.
- The two Qwen dimensional modes share the same embedding pass; 384-d is a truncated/renormalized representation.
- Original raw archive: `roadmap-checkpoint1-results.zip` downloaded from Colab. In this repository the comparison plot labels and this summary were cleaned from the same metrics. A supplemental local CPU BM25 baseline was then computed on the identical fresh confirmation groups and appended to `metrics.json`; `bm25_metrics.json` records that run. All other numeric files are unchanged. **Corrected BM25 baseline (checkpoint 2):** the first local BM25 helper took an argpartition top-5 slice, so its reported R@5 slightly depended on cutoff ties and its “MRR” was truncated at top 5 (0.3959). The artifact now uses a full stable descending sort with ascending row-ID ties and reports full MRR 0.4204 (MRR@200 0.4203, R@5 0.5332). The corrected numbers supersede the earlier BM25 row.
