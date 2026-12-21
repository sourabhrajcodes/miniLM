# MiniLM failure and growth report

**Research review · 21 December 2026 · COCO caption retrieval → video search pilot**

## Decision

Take **contrastive MiniLM with ONNX Runtime FP32** into a controlled editor pilot. Keep pretrained MiniLM as the comparison. The strongest engineering result was a drop in CPU p95 from **143.17 to 24.08 ms** with virtually identical retrieval scores. The accuracy improvement was smaller. Three training seeds evaluated on one fresh gallery averaged **+0.95 percentage points**, just below the predefined +1.00 pp target. Production readiness remains open.

The project recovered by changing the training approach. **JEPA itself was never shown to improve retrieval.** The jump from the failed three-epoch model to contrastive training was 7.87 points. Of that, 6.41 points recovered lost performance and 1.46 points improved on the original model. Only the latter measures growth over the starting point on that test.

## Project progress

All eight original experiments are complete. Two extensions assessed compression and corrected memory measurements. The final three milestones cover the path from a working benchmark to a usable search service.

| Milestone | Status | Finding or open decision |
|---|---|---|
| 01 · JEPA hypothesis | Complete · rejected for this recipe | R@1 fell from 45.79% to 39.38% |
| 02 · Contrastive learning | Complete · improved | R@1 reached 47.25% on the original gallery |
| 03 · Three training seeds | Complete · target missed | +0.954 pp against a +1.000 pp minimum |
| 04 · Qwen comparison | Complete | Qwen won at rank one, MiniLM at rank five |
| 05 · GPU latency | Complete | MiniLM used 21% of Qwen's p95 time |
| 06 · BM25 hybrid | Complete · rejected | Average R@5 fell 4.09 pp |
| 07 · CPU FP32 | Complete · target missed | Fine-tuned PyTorch exceeded 100 ms p95 |
| 08 · ONNX conversion | Successful | 24.08 ms p95 with matching recall |
| 09 · INT8 quantization | Complete · mixed | 1.33× throughput against a 1.5× goal |
| 10 · Memory measurement | Corrected | All four MiniLM configurations below 2 GiB |
| 11 · Search prototype | Partial | Seven tests passed, three skipped |
| 12 · Editor evaluation | Pending | No human-judged results available |
| 13 · Production rollout | Pending | Integration and field evidence still needed |

## How to read the comparisons

Given one caption, find another describing the same image. A query cannot retrieve itself. R@1 measures how often the first result is relevant. R@5 counts a hit anywhere in the first five. Mean reciprocal rank (MRR) gives more credit when the first relevant result appears earlier. Scores average over images so images with more captions do not dominate. Differences between percentages are in percentage points (pp).

The team reconstructed 82,796 caption groups from 414,010 rows, removed six singletons and split by image into 74,511 training, 4,139 validation and 4,140 test groups. The original evaluation used 2,000 test images and 10,001 captions. The fresh evaluation used another 2,000 images and 9,997 captions. Compare each model with its own gallery's baseline. Tiny smoke runs are excluded.

## 01 · JEPA hypothesis and the failed recovery attempt

| Original gallery | R@1 | R@5 | MRR |
|---|---:|---:|---:|
| Pretrained all-MiniLM-L6-v2 | 45.79% | 68.78% | 0.5647 |
| JEPA, matched captions, 1 epoch | 39.94% | 60.82% | 0.4998 |
| JEPA, mismatched control, 1 epoch | 42.16% | 65.47% | 0.5299 |
| JEPA, matched captions, 3 epochs | 39.38% | 60.86% | 0.4967 |
| JEPA, mismatched control, 3 epochs | 40.17% | 62.73% | 0.5092 |
| **Contrastive only** | **47.25%** | **69.42%** | **0.5774** |
| Contrastive plus JEPA, online encoder | 47.25% | 69.44% | 0.5774 |

**What we tried.** Starting from pretrained MiniLM, a predictor learned to map one caption to a slowly updated target encoder's representation of another caption. We expected two descriptions of one image to teach the model shared meaning. We also trained with deliberately unrelated pairs to test whether the pairing mattered. The table includes the later recovery experiments for comparison.

**Failure 1 — Matching related captions did not preserve ranking.** The first JEPA run trained on 40,000 images for 1,562 steps. First-place accuracy fell 5.85 pp. Increasing training to 4,686 steps cost another 0.56 pp. Top-five accuracy changed by just +0.04 pp. More training under this recipe did not repair the loss.

**Failure 2 — The control challenged the original explanation.** After three epochs, matched training trailed pretrained by 6.41 pp at rank one (paired 95% interval −7.45 to −5.39). It also trailed deliberately mismatched training by 0.79 pp, although that interval included zero. The top-five deficit against mismatched training was clearer at −1.87 pp (−2.82 to −0.92). We cannot credit the same-image pairing with a retrieval benefit.

**Likely mechanism.** Predicting a related caption's embedding can succeed without teaching the model to rank that caption above a convincing distractor. For example, two captions about different red cars may both be close to a query about a red car. Search needs the correct scene to win. The results support this explanation, but they do not isolate a single cause or establish complete embedding collapse.

**What to improve.** If the team revisits JEPA, hold the encoder, training budget and evaluation checkpoint constant. Track the gap between correct and incorrect matches during training. Stop extending a run when validation retrieval deteriorates, even if the prediction loss keeps falling.

## 02 · Contrastive learning and the recovery

The follow-up trained only the top two transformer layers for 1,000 steps at an encoder learning rate of 0.000003. Each batch paired two captions from each of 128 images. Symmetric InfoNCE trained each caption to pick its partner against 254 alternatives. The average similarity margin between the best correct result and the strongest wrong result narrowed from −0.0117 to −0.0053. Wrong matches remained competitive.

**Evidence of recovery.** Against pretrained, contrastive training gained 1.46 pp at rank one (95% interval +1.00 to +1.95) and 0.64 pp at rank five (+0.18 to +1.09). Training duration, layer freezing and the evaluated encoder also changed from the original experiment. The recovery belongs to the combined recipe.

**What we removed.** In a matched comparison, adding JEPA at weight 0.1 changed R@1 by 0.00 pp (−0.06 to +0.06) and R@5 by +0.02 pp (−0.03 to +0.07). Neither result justifies maintaining an extra predictor and moving-average target for this task.

**Remaining weakness.** Even the recovered model missed the first result on roughly 53% of this benchmark. Inspect near misses before choosing harder training examples. Two captions marked unrelated by image ID can still describe visually similar scenes, so review ambiguous pairs before teaching the model to push them apart.

## 03 · Three-seed reproducibility

| Fresh gallery | R@1 | R@5 | MRR |
|---|---:|---:|---:|
| BM25 keyword search | 31.65% | 53.32% | 0.4204 |
| Pretrained MiniLM | 46.07% | 68.68% | 0.5659 |
| Contrastive seed 42 | 47.01% | 69.89% | 0.5761 |
| Contrastive seed 123 | 47.03% | 69.94% | 0.5760 |
| Contrastive seed 456 | 47.04% | 70.01% | 0.5762 |
| Qwen3-Embedding-0.6B, 1,024 dimensions | 47.62% | 69.66% | 0.5786 |

**Stable improvement, missed target.** Every seed beat baseline on the same fresh gallery. The across-seed standard deviation was 0.015 pp. The mean gain fell 0.05 pp short of the predefined minimum. Keep that decision recorded as a failure. Seed consistency measures sensitivity to training randomness and tells us little about new customer data.

**What changed after replication.** The initial +1.46 pp gain became +0.954 pp on fresh data. The gallery and seed coverage changed together, so the results cannot tell us which caused the smaller gain. Two criteria passed. All three seeds improved, and variability stayed below 0.50 pp. The third criterion missed by 0.046 pp. Keep the recipe as a pilot candidate and reserve a new holdout for any revised training method.

## 04 · Qwen GPU quality comparison

We tested whether a larger encoder justified its cost. The 22.7-million-parameter MiniLM produced 384 numbers per caption. Qwen3-Embedding-0.6B produced 1,024. We also truncated Qwen's output to 384 dimensions and normalized it again to compare equal vector widths.

| Fresh gallery | R@1 | R@5 | MRR |
|---|---:|---:|---:|
| MiniLM, mean of three seeds | 47.02% | 69.95% | 0.5761 |
| Qwen, native width | 47.62% | 69.66% | 0.5786 |
| Qwen, reduced width | 47.28% | 69.15% | 0.5743 |

Qwen's native vectors gained 0.60 pp at rank one over MiniLM but lost about 0.29 pp at rank five. Reducing Qwen's width cost 0.34 pp at rank one and 0.51 pp at rank five versus native Qwen. The shorter vector reduces index storage by 62.5% at equal precision. The model still computes the full representation.

**Decision.** Keep Qwen as a quality comparison. Test whether editors value the first suggestion or typically browse five results. These small benchmark differences alone cannot decide that question.

## 05 · GPU latency and checkpoint replay

Before timing, the team retrained seed 42 and matched all three saved quality metrics within 0.000005. Reloading the saved encoder produced zero observed embedding difference. That check ties the speed result to the model evaluated for quality.

On a T4 GPU using FP16, the benchmark used 600 distinct queries and 5,000 documents. It included tokenization, device transfers, encoding, normalization, exact CPU search, sorting and synchronization. It excluded initial loading. Batch 32 measures bulk processing, while batch one approximates an individual search.

| Encoder | Single query p50 | Single query p95 | Single query p99 | Batch 32 texts/s |
|---|---:|---:|---:|---:|
| MiniLM 384 | 21.12 ms | 22.42 ms | 24.47 ms | 751.2 |
| Qwen 1,024 | 101.21 ms | 106.07 ms | 126.32 ms | 292.3 |
| Qwen 384 | 101.08 ms | 107.56 ms | 133.88 ms | 299.1 |

**What worked.** Switching from full-width Qwen to MiniLM saved 83.65 ms at p95. Reducing Qwen's output width alone did not reduce latency. MiniLM also processed about 2.57 times as many texts per second at batch 32.

**Still unknown.** All models shared GPU memory during the run. Measure each separately before sizing a deployment. Add cold starts, simultaneous users and actual hourly pricing before estimating operating cost.

## 06 · BM25 hybrid evaluation

We tried to rescue exact-word matches by combining the first 100 keyword hits and first 100 semantic hits. Reciprocal rank fusion rewards results that rank highly on either list, particularly those appearing on both. The team fixed tie handling by sorting equal scores by row ID and recomputed full MRR because an earlier BM25 field only covered five ranks.

**Where it failed.** Combining keyword and dense rankings using fixed reciprocal rank fusion pushed seed 42 from 47.01% to 42.38% at rank one and from 69.89% to 65.82% at rank five. Both other seeds also lost ground. For seed 42, the candidate pool still contained a relevant result 98.44% of the time versus 99.20% for dense search. The larger top-five drop suggests that ordering deserves investigation. This gallery had already been examined. The comparison was exploratory and added latency was unmeasured. Keep dense search as the default and revisit keyword matching only for demonstrated editor needs.

Across the three seeds, fusion reduced R@1 by 4.609 pp, R@5 by 4.092 pp and MRR@200 by 0.0420. The plan required at least a 0.50 pp top-five gain and allowed at most 0.20 pp top-one loss. Keyword overlap may have promoted distractors, but the experiment did not classify errors. If editors report missed names or IDs, test a dedicated exact-match route on those queries and measure the proposed 10 ms extra p95 budget.

## 07 · CPU FP32 benchmark

The CPU test used four threads on a Kaggle Xeon, 20 warm-up batches and 1,000 measured single-query calls against 5,000 documents. It included tokenization, encoding and exact top-five search. The p95 time covers 95% of calls. Quality was measured separately on all 9,997 confirmation captions.

| CPU implementation | p95 ms | p99 ms | Queries/s | Peak GiB | R@1 | R@5 |
|---|---:|---:|---:|---:|---:|---:|
| Pretrained PyTorch | 145.06 | 151.23 | 10.8 | 1.005 | 46.08% | 68.70% |
| Fine-tuned PyTorch | 143.17 | 146.83 | 10.6 | 1.061 | 47.00% | 69.88% |
| **Fine-tuned ONNX FP32** | **24.08** | **30.14** | **59.3** | **0.987** | **47.00%** | **69.88%** |
| Fine-tuned ONNX INT8 | 17.98 | 19.62 | 78.7 | 0.935 | 46.81% | 69.11% |

**Diagnosis.** Fine-tuning moved PyTorch p95 from 145.06 to 143.17 ms. The latter still exceeded the target by 43.17 ms. Both versions were slow on this machine, so reverting to pretrained would sacrifice quality without solving the latency problem. The next experiment kept the trained weights and changed how the model ran.

**Qwen fallback.** After cancelling the full CPU index build, the team timed 1,000 queries on a 128-document index. Even with fewer documents, Qwen exceeded 500 ms p95. The model loaded and ran successfully. This smaller test cannot establish a matched CPU speed ratio. Recheck on target hardware if Qwen remains under consideration.

## 08 · ONNX conversion

**Runtime fix.** PyTorch missed the proposed 100 ms p95 target. Exporting the fine-tuned model to ONNX FP32 reduced p95 by 83.2%. Both versions scored 0.469975 at rank one and 0.698792 at rank five before rounding. Application and network overhead remain outside this test.

Throughput rose from 10.6 to 59.3 queries per second and p99 fell from 146.83 to 30.14 ms. MRR changed from 0.576039 to 0.576040. This is strong evidence for keeping full precision. Matching aggregate scores can conceal individual ranking changes, so compare the actual top-five IDs after packaging the tokenizer and model.

## 09 · INT8 quantization

We tested whether lower precision could save more time and memory. The same INT8 session encoded both queries and documents, preventing a mismatch between the two sides of the search.

**Quantization trade-off.** INT8 saved another 6.10 ms at p95 but lost 0.19 pp at rank one and 0.77 pp at rank five. Throughput rose 1.33× versus the required 1.5×. Retain FP32 unless a device benchmark makes the savings worthwhile.

Peak memory fell by 0.052 GiB. Rank-one loss stayed within the 0.50 pp allowance, but the larger top-five loss matters for an interface that displays five clips. Inspect FP32 hits displaced by INT8 and repeat the throughput test on the intended processor before accepting this trade-off.

## 10 · Memory measurement correction

**Measurement failure and correction.** Every initial worker reported the same 2.509 GiB peak because it inherited a parent process memory record. Sampling each fresh worker's own Linux VmHWM corrected the range to 0.935–1.061 GiB. All four cleared the proposed 2 GiB ceiling. Original timing and quality measurements were retained.

The original reading would have incorrectly disqualified every configuration. This correction changed the measurement method. It provides no evidence that the software itself freed memory. Preserve per-worker measurements and repeat with a larger index and concurrent requests.

## 11 · Search prototype

The team moved from notebook benchmarks to a service with versioned indexes. Tests covered client scope, deletion, deterministic fallback behavior, version mismatch rejection, rebuild timing, persistence after restart and updates. The recorded Windows environment lacked the API test dependencies. The three skipped cases covered CRUD and restart behavior through HTTP, identity precedence and default result count, and the optional admin token. The real ONNX model and tokenizer were also absent from the integration run.

**Verify the actual application.** The saved prototype run passed seven service tests and skipped three API tests. Exercise the real ONNX model and tokenizer through the API. Verify identity precedence, client isolation, create/update/delete, version checks, restart persistence and top-five consistency. Compare returned IDs with a frozen reference set and record end-to-end p95 on editor hardware.
## 12 · Real-world editor evaluation

COCO supplies a known image ID for each caption. An editor may accept several different clips, or reject an otherwise relevant scene because of framing or motion. A correct caption match therefore cannot establish that the retrieved footage is usable. The pilot plan exists, but there is no measured editor baseline or improvement yet.

**Measure usefulness for editors.** After written authorization, follow the planned private pilot with two editors, two eligible training project families, 500 descriptions and 50 queries. Keep records private and export anonymous aggregates only. Blind the model names and compare pretrained, fine-tuned and keyword results on the same queries. Record top-five success and time to the first usable clip. Use the pilot to refine the later 500-query study.
**Identify where search breaks.** For each miss, record whether the asset was absent, poorly described, missing from the candidate pool or ranked too low. Separate exact names and IDs from visual descriptions and ambiguous requests. Improve metadata for missing descriptions. Test harder negative examples only where a plausible wrong clip outranks a correct one.
## 13 · Production rollout

The current result is a candidate runtime and a partially tested prototype. There are no recorded production latency, reliability or time-saving results. Before rollout, replay representative traffic on the intended hardware, including cold starts, concurrent searches, index updates and restarts. Compare against the current search workflow under the same conditions.

**Proposed rollout.** Start with a limited editor group after the integration and pilot checks pass. Version the model, tokenizer and index together. Retain the previous working combination and rehearse rollback. Pause expansion if users see out-of-scope assets, search errors increase or response times exceed the agreed budget.

**Protect the next decision.** Freeze metrics, thresholds and model versions before examining a new holdout. Separate project families across splits. Report paired uncertainty and speed alongside quality. Keep the existing replication miss in the record even if a later model passes.

**Release decision.** Proceed with integration testing. Start the pilot once written authorization is in place. Defer production rollout until API behavior, target-device latency and human judgments are documented. A caption benchmark cannot establish how much editing time the system saves.

## How MiniLM could support a local assistant

MiniLM ranks text. A separate generative language model would read those results and write replies. Fine-tuning the encoder alone cannot give it ChatGPT-like conversation or reasoning. The following steps describe what the combined system could do and how to test it.

**1. Find the right moment.** Index time-stamped captions and transcripts. A search for “a child running by the sea” could find “a kid jogs on a beach.” Ask editors to verify the clip and timestamp. Details missing from the text would require visual analysis of the footage.

**2. Answer with evidence.** Give a local generator the highest-ranked passages and their source IDs. Compare its answers with and without retrieval. Check whether each citation supports the claim and whether the assistant acknowledges missing evidence on unanswerable questions.

**3. Handle follow-ups.** Keep the selected scene in conversation history and run another search when the editor asks “Was there an earlier take?” Test whether the assistant respects corrections and drops stale context when the user changes topics.

**4. Run locally under load.** Test CPU-only and GPU configurations separately with the network disconnected. Measure peak RAM and VRAM, time to first token, generation speed and end-to-end p95 under concurrent use. The measured 24.08 ms CPU p95 covers retrieval alone. Check data isolation and recovery after a restart.

**5. Define what matching ChatGPT would mean.** Choose a specific reference version, unseen tasks and an acceptable score gap before testing. Give both systems equivalent source access. Have reviewers blindly score correctness, citations and time to a usable result. Report uncertainty. Matching one editing workflow would leave broader reasoning, writing and coding untested. No such comparison has been run.

## Local benchmark · Snapdragon X X1-26-100

Input checkpoint minilm-full-15144c5c, seed 42. The ONNX graph uses FP32, opset 17, dynamic batch and sequence dimensions, masked mean pooling and L2 normalization. The tokenizer runs outside the graph. Each output has 384 components.

### Local CPU results

![CPU latency, throughput and memory](../docs/visuals/snapdragon.png)

| CPU runtime | Median ms | p95 ms | p99 ms | Queries/s | Median MiB | Peak MiB | R@1 | R@5 | MRR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PyTorch x64 2.8.0+cpu | 18.276 | 22.610 | 26.975 | 53.7 | 571.7 | 593.0 | 46.9975% | 69.8792% | 0.576040 |
| ONNX x64 1.31.0 | 5.818 | 7.997 | 9.313 | 165.3 | 276.0 | 295.9 | 46.9975% | 69.8792% | 0.576040 |
| ONNX ARM64 1.32.0 | 4.431 | 7.232 | 9.885 | 207.6 | 245.3 | 265.8 | 46.9975% | 69.8792% | 0.576040 |

ONNX x64 reduced p95 by 64.6% relative to PyTorch x64. Both ran under Windows x64 emulation with the same tokenizer and NumPy. Native ONNX changed architecture and library versions as well. Its 3.13× p95 speed ratio includes those changes.

### Accuracy checks

The same 9,997 COCO captions from 2,000 held-out image groups were embedded independently by each runtime, in batches of 32 with a 64-token limit. Each caption searches all others. The query itself is excluded. Results are averaged within image groups first. The same NumPy ranking code scores every backend. Near ties can change individual results even when rounded metrics agree.

Compared with PyTorch, x64 ONNX matched the first ID for 9,997 queries and the full ordered top five for 9,997. ARM64 matched the first ID for 9,997 queries and the full ordered top five for 9,997. The largest absolute differences in embedding components were 1.96e-07 and 2.46e-07, respectively.

### Timing and memory

One sequential pass per backend in a fresh process, four inference threads, CPU only. The separate validation pool uses seed 1729, 5,000 indexed captions and the next 1,000 for individual queries. The first 20 queries also warmed the runtime. Measured time includes tokenization (128-token cap), encoding, exact dot products, stable sorting and top-five selection. It excludes startup, index construction, storage and network. Throughput is the reciprocal of mean latency. The p95 is the 95th percentile. Background load and power settings were uncontrolled.

Median working set sampled every 25 queries. Peak is the Windows process high-water mark up through the last timed query, including imports, model load and indexing, before gallery evaluation. The PyTorch process includes Transformers. These are whole-process figures, not model-only allocations. One MiB is 1,048,576 bytes.

[Local measurements](../artifacts/snapdragon/comparison.json) · [Full T4 training run](../artifacts/full-t4/metrics.json)

## Evidence index

This review uses saved experiment reports and test records. No models were retrained. Links open the local source files.

- [one-epoch-run](../artifacts/one-epoch-run/extracted/summary.md)
- [text-jepa-mini-results](../artifacts/text-jepa-mini-results/extracted/summary.md)
- [text-jepa-followup-results](../artifacts/text-jepa-followup-results/extracted/summary.md)
- [roadmap-checkpoint1](../artifacts/roadmap-checkpoint1/extracted/summary.md)
- [roadmap-checkpoint2a-latency](../artifacts/roadmap-checkpoint2a-latency/extracted/summary.md)
- [roadmap-checkpoint2b-hybrid](../artifacts/roadmap-checkpoint2b-hybrid/extracted/summary.md)
- [checkpoint3-cpu-fallback](../artifacts/checkpoint3-cpu-fallback/extracted/summary.md)
- [Prototype tests](../search-prototype/TEST_RESULTS.md)
- [Pilot playbook](../retrieval-sprint/DOMAIN_PILOT_PLAYBOOK.md)
