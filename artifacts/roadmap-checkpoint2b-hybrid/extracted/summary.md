# Fixed BM25 + dense RRF shortlist evaluation — descriptive results on the examined COCO confirmation gallery

> **Descriptive only — not confirmatory.** The 2,000-group / 9,997-caption fresh confirmation gallery was already examined in checkpoint 1. Fusion constants and thresholds were frozen before this run and were not tuned. No new model variation was trained. The latency criterion of the full shortlist gate is not measured here.

## Frozen protocol

- **Gallery:** exact checkpoint-1 fresh confirmation set (`fresh_test`, seed 808 after excluding historical seed-45 test groups): 2,000 image groups, 9,997 captions. Selection/content SHA-256 checks passed. Relevance is a different caption of the same image; macro averages are over the 2,000 image groups.
- **BM25:** lowercase regex `[a-z0-9]+`, k1=1.5, b=0.75; ranking ties resolved by ascending caption row ID. The legacy saved BM25 scalar row used different top-5 tie handling and a top-5-truncated field named `mrr`; it is not a replay target and is not directly comparable to the recomputed BM25 full MRR here.
- **Dense parents:** deterministic replays of contrastive seeds 42, 123 and 456 on the same 40,000 selected training groups with the same 1,000-step recipe; and Qwen3-Embedding-0.6B native 1,024-d at pinned revision `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`. Pretrained MiniLM is an extra reference. MiniLM uses masked mean pooling and max_length 64; Qwen is loaded once and all 9,997 captions are embedded symmetrically with no instruction, left padding and last-token pooling at max_length 64.
- **Candidates:** for every query caption, its own row ID is excluded before top-k. Each dense arm takes top-100 by exact FP32 cosine on L2-normalized embeddings (stable descending order, ascending row ID for ties). BM25 takes its deterministic top-100. Dense full ranking is over the 9,996 non-self captions; dense MRR@200 uses the top-200 truncation. Hybrid uses only its fused union (at most 200 candidates), so a missing positive gives reciprocal rank 0; its full MRR equals MRR@200.
- **RRF:** `rrf.fuse(dense_ids, lexical_ids, self_id)` reference semantics, equal weights, contribution `1/(60 + rank)`, at most 100 unique IDs per arm, capped union of 200. Ties in fused score go to the ascending caption row ID. No fusion constant or threshold was tuned.
- **Bootstrap:** 10,000 paired image-group resamples, seed 1729, shared index matrix, 2.5th/97.5th percentile intervals for hybrid minus dense parent. For MiniLM the family gate first averages the three paired per-image deltas within each image, then bootstraps those 2,000 seed-averaged deltas; per-seed rows are diagnostics. Qwen is separate.
- **Pre-frozen quality gates:** R@5 gain ≥ 0.50 pp with paired 95% CI lower bound > 0; R@1 degradation ≤ 0.20 pp; MRR@200 loss ≤ 0.002. The full shortlist gate also requires ≤ 10 ms extra p95, which is **not assessed here**; quality-only gate results therefore do not establish a full gate pass.

## Raw per-system metrics

Proportions, macro over 2,000 image groups. `Pool hit` is candidate-pool hit rate: fused union for hybrid arms, own top-200 for dense parents and BM25. `ranked_pool_hit@100` (in the JSON/CSV) is hit rate within the first 100 positions of the system's own ranking. For hybrid, `MRR (full)` equals `MRR@200` because the fused union has at most 200 candidates.

| System | R@1 | R@5 | MRR@200 | MRR (full) | Pool hit | Mean pool size |
|---|---:|---:|---:|---:|---:|---:|
| BM25 Okapi (k1=1.5, b=0.75) | 0.3165 | 0.5332 | 0.4203 | 0.4204 | 0.9403 | 200.0 |
| MiniLM-L6-v2 pretrained (dense) | 0.4607 | 0.6868 | 0.5659 | 0.5659 | 0.9913 | 200.0 |
| BM25 + MiniLM pretrained RRF | 0.4135 | 0.6460 | 0.5237 | 0.5237 | 0.9838 | 162.7 |
| MiniLM contrastive seed 42 (dense) | 0.4701 | 0.6989 | 0.5761 | 0.5761 | 0.9920 | 200.0 |
| BM25 + MiniLM seed 42 RRF | 0.4238 | 0.6582 | 0.5338 | 0.5338 | 0.9844 | 164.1 |
| MiniLM contrastive seed 123 (dense) | 0.4703 | 0.6994 | 0.5760 | 0.5760 | 0.9920 | 200.0 |
| BM25 + MiniLM seed 123 RRF | 0.4246 | 0.6585 | 0.5345 | 0.5345 | 0.9847 | 164.1 |
| MiniLM contrastive seed 456 (dense) | 0.4704 | 0.7001 | 0.5762 | 0.5762 | 0.9919 | 200.0 |
| BM25 + MiniLM seed 456 RRF | 0.4241 | 0.6589 | 0.5341 | 0.5341 | 0.9847 | 164.0 |
| Qwen3-Embedding-0.6B native 1024-d (dense) | 0.4762 | 0.6966 | 0.5786 | 0.5786 | 0.9911 | 200.0 |
| BM25 + Qwen3-Embedding-0.6B native 1024-d RRF | 0.4226 | 0.6535 | 0.5315 | 0.5315 | 0.9848 | 163.9 |

## Paired comparisons and pre-frozen quality gates

All deltas are **hybrid minus its dense parent**. R@1 and R@5 deltas are in percentage points (pp); MRR@200 deltas are raw. Brackets are 95% percentile intervals from 10,000 paired image-group bootstrap resamples (seed 1729). Negative R@1/MRR deltas mean the hybrid is worse.

| Comparison | Scope | ΔR@5 pp (95% CI) | ΔR@1 pp (95% CI) | ΔMRR@200 (95% CI) | Quality-only gate |
|---|---|---:|---:|---:|---|
| MiniLM seed 42 | per seed diagnostic | -4.068 pp [-4.863, -3.262] | -4.630 pp [-5.467, -3.800] | -0.0423 [-0.0484, -0.0362] | FAIL |
| MiniLM seed 123 | per seed diagnostic | -4.090 pp [-4.893, -3.283] | -4.570 pp [-5.413, -3.750] | -0.0415 [-0.0477, -0.0355] | FAIL |
| MiniLM seed 456 | per seed diagnostic | -4.118 pp [-4.922, -3.303] | -4.628 pp [-5.463, -3.793] | -0.0422 [-0.0483, -0.0359] | FAIL |
| MiniLM seed average (42/123/456) | primary family gate | -4.092 pp [-4.881, -3.287] | -4.609 pp [-5.443, -3.780] | -0.0420 [-0.0481, -0.0359] | FAIL |
| Qwen3-Embedding-0.6B native 1024-d | primary family gate | -4.308 pp [-5.090, -3.528] | -5.362 pp [-6.197, -4.520] | -0.0471 [-0.0533, -0.0410] | FAIL |
| MiniLM pretrained (reference) | reference only | -4.078 pp [-4.888, -3.270] | -4.722 pp [-5.565, -3.882] | -0.0422 [-0.0485, -0.0361] | FAIL |

Quality-only gate criteria (all four must hold): ΔR@5 point ≥ 0.50 pp; ΔR@5 95% CI lower bound > 0; R@1 degradation ≤ 0.20 pp; MRR@200 loss ≤ 0.002. The latency criterion (extra p95 ≤ 10 ms) is not measured here, so **no full shortlist gate pass is declared**.

- **MiniLM seed average (42/123/456) — primary family gate:** quality-only gate **FAIL** (ΔR@5 -4.092 pp, CI low -4.881 pp; R@1 degradation +4.609 pp; MRR@200 loss +0.0420).
- **Qwen3-Embedding-0.6B native 1024-d — primary family gate:** quality-only gate **FAIL** (ΔR@5 -4.308 pp, CI low -5.090 pp; R@1 degradation +5.362 pp; MRR@200 loss +0.0471).
- These are descriptive, previously examined-gallery results. An arm that fails the quality-only gate is reference-only; even a pass is not a full gate pass without the latency criterion and locks on independent human-judged domain data.

## Deterministic replay checks

| Seed | Saved fresh R@1 | Replayed fresh R@1 | Absolute delta | Within 5e-6 |
|---|---:|---:|---:|---|
| 42 | 0.4700750 | 0.4700750 | 0.00e+00 | PASS |
| 123 | 0.4702750 | 0.4702750 | 0.00e+00 | PASS |
| 456 | 0.4703583 | 0.4703583 | 0.00e+00 | PASS |

All three seed-replay R@1 checks are hard requirements and passed within 5.0e-06. Replayed R@5 and full MRR max absolute deltas vs saved: R@5 0.00e+00, full MRR 1.17e-09.
The auxiliary R@5 and full-MRR replay deltas are also within the frozen 5e-6 tolerance.
- Informational reference check, MiniLM pretrained: replayed R@1 0.4606917 vs saved 0.4606917; |delta| = 0.00e+00 (within 5e-6).
- Informational reference check, Qwen3-Embedding-0.6B native 1024-d: replayed R@1 0.4761917 vs saved 0.4761917; |delta| = 0.00e+00 (within 5e-6).

## Limitations

- **Descriptive, not confirmatory.** The gallery has been examined and this is a fixed shortlist experiment on it. It cannot establish a new confirmatory claim, and no threshold or fusion constant was tuned here.
- **COCO caption retrieval, not a video-editor benchmark.** Relevance is a different caption of the same image. These symmetric caption-retrieval numbers are not human-judged video-editor relevance; domain promotion requires locked, independent, human-judged data and the kit's domain gates.
- **Model scope.** Qwen is the native 1,024-d model evaluated symmetrically with no query instruction at max_length 64; instructed or differently truncated retrieval can differ. Only three MiniLM seeds and one pinned Qwen checkpoint are evaluated. Pretrained MiniLM is a reference, not a primary dense parent.
- **Uncertainty scope.** The 95% intervals come only from 10,000 paired image-group bootstrap resamples (seed 1729). They describe image-group sampling variability for these fixed models, not all training, model, or benchmark uncertainty; they are descriptive intervals.
- **Latency not measured.** This notebook evaluates retrieval quality only. The pre-frozen full shortlist gate also requires at most 10 ms extra p95 within the total latency budget; that criterion (and a production latency budget) remains untested, so no full shortlist gate pass is claimed.
- **Replay sensitivity.** Deterministic replay is sensitive to GPU and library versions. The notebook aborts unless all three saved fresh R@1 values reproduce within 5e-6; results belong only to the runtime recorded in `environment`/`config.json`.
- **Metric scope.** Hybrid ranking covers only the fused union of at most 200 candidates. For hybrid, full MRR equals MRR@200 by construction; like-for-like comparisons therefore use dense top-200 MRR, while dense full MRR is reported separately. Candidate-pool hit rate uses the fused union for hybrid and own top-200 for dense/BM25; see metric definitions in `metrics.json`.
- **Tie handling and legacy BM25.** Ties are resolved by ascending caption row ID, fixed before this run. The legacy BM25 helper's top-5 argpartition ties and its top-5-truncated `mrr` field differ, so legacy BM25 reference rows are not identical to the properly recomputed deterministic BM25 metrics here.
- **No new variants.** No new model, hard-negative variant, or fusion setting is trained or selected. Only the three frozen MiniLM replays and one frozen Qwen embedding pass are run; failed arms are reference-only.

## Files

- `/content/text-jepa-hybrid-eval-results/config.json` — frozen inputs, data checksums, environment, gate definition, saved checkpoint-1 reference values.
- `/content/text-jepa-hybrid-eval-results/metrics.json` — raw per-system metrics, reproduction checks, per-query/per-group metadata, runtime.
- `/content/text-jepa-hybrid-eval-results/hybrid_results.json` — paired deltas, bootstrap intervals, per-comparison gates, family gates, latency status.
- `/content/text-jepa-hybrid-eval-results/per_query_metrics.npz` — raw per-query metric arrays for every system plus query row IDs and group labels.
- `/content/text-jepa-hybrid-eval-results/per_group_metrics.csv` — per-image metrics for every system (the paired bootstrap unit).
- `/content/text-jepa-hybrid-eval-results/shortlist_comparison.png` — visual summary of primary systems and R@5 paired deltas.
- `/content/text-jepa-hybrid-eval-results/text-jepa-hybrid-eval-results.zip` — zip of the artifacts above.
