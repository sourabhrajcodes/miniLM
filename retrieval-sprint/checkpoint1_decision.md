# Checkpoint 1 decision — frozen 2026-12-21

## Result

The pre-registered three-seed replication test on a fresh 2,000-group COCO confirmation gallery is **FAIL**.

| Gate | Result | Decision |
|---|---:|---|
| All three seeds beat pretrained MiniLM on R@1 | 3/3 | PASS |
| Mean R@1 gain ≥ 1.00 pp | +0.954 pp | FAIL |
| Across-seed R@1 sample SD < 0.50 pp | 0.015 pp | PASS |
| Overall replication | — | **FAIL** |

Conclusion: **a reproducible improvement that missed the predefined practical-significance threshold.** Keep the threshold unchanged. Do not run more seeds to chase the threshold; the observed seed variation is already very small, and the larger uncertainty is domain transfer.

All three per-seed R@1 confidence intervals exclude zero (+0.51 to +1.40 pp, +0.52 to +1.40 pp, +0.56 to +1.43 pp), so the direction replicated even though the pre-registered magnitude gate failed.

## Frozen models for the next sprint

| Role | Frozen candidate | How selected |
|---|---|---|
| Efficiency candidate | **MiniLM-384**, contrastive-only seed **42** | first seed in the original run manifest; not selected by test score |
| Quality reference | **Qwen3-Embedding-0.6B, 1,024-d** | public model, revision `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` |
| Storage-efficient reference | **Qwen3-Embedding-0.6B, 384-d** | first 384 coordinates after the full forward pass, renormalized |

Archive BGE-small and the JEPA hybrid for now. Keep BM25 (k1=1.5, b=0.75, lowercase regex `[a-z0-9]+`) as the lexical baseline.

**Checkpoint persistence note.** The seed models were evaluated and discarded in memory by the checkpoint-1 notebook; only metrics, logs and plots were archived. Before latency testing, deterministically reproduce seed 42 and save its encoder state dict plus tokenizer/config manifest. Do not choose another seed by score.

## Fresh confirmation numbers (COCO, 2,000 images / 9,997 captions)

| Model | R@1 | R@5 | MRR |
|---|---:|---:|---:|
| Pretrained MiniLM | 0.4607 | 0.6868 | 0.5659 |
| Contrastive seed 42 | 0.4701 | 0.6989 | 0.5761 |
| Contrastive seed 123 | 0.4703 | 0.6994 | 0.5760 |
| Contrastive seed 456 | 0.4704 | 0.7001 | 0.5762 |
| Seed mean | 0.4702 | 0.6995 | 0.5761 |
| Qwen3-Embedding-0.6B — 1,024-d | 0.4762 | 0.6966 | 0.5786 |
| Qwen3-Embedding-0.6B — 384-d | 0.4728 | 0.6915 | 0.5743 |
| BGE-small-en-v1.5 | 0.4511 | 0.6798 | 0.5587 |
| BM25 Okapi | 0.3165 | 0.5334 | 0.3959 |

The fresh confirmation gallery was sampled from previously unused groups after excluding the historical validation/test subsets. It has now been examined, so new COCO hybrid results are descriptive, not confirmatory. See [the original checkpoint-1 summary](../artifacts/roadmap-checkpoint1/extracted/summary.md) and [metrics](../artifacts/roadmap-checkpoint1/extracted/metrics.json).

## Immediate next actions

1. Do **not** train more COCO variants.
2. Run matched latency/cost measurements for MiniLM-384, Qwen-1024 and Qwen-384 using [timing.md](kit/timing.md).
3. Run the fixed BM25+dense RRF shortlist experiment on the fresh confirmation gallery; treat it as descriptive.
4. Adopt the collection kit: start the permission-gated PlixMedia dataset and annotation pilot.
5. Hard-negative training is locked until the domain-data gate in the kit README is met.

The single user action blocking real-domain work: **written authorization from PlixMedia and relevant content owners to use two real editing projects and genuine editor search requests for evaluation, with data-processing/storage location specified.**
