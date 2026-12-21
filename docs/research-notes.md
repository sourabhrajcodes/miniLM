# How the research direction changed

This is a digest of the experiment questions, design feedback and sprint notes. The [report](../reports/MiniLM-report.md) and saved run artifacts supply measured results. Suggestions in this digest are hypotheses unless a run is linked.

| Question | What the team did | What remains open |
|---|---|---|
| Was one epoch too short? | Extended JEPA to three epochs with a cumulative step schedule. [Accuracy declined again.](../artifacts/text-jepa-mini-results/extracted/summary.md) | Extra epochs alone did not recover the loss. |
| Was the objective aligned with search? | [Compared contrastive learning with and without JEPA.](../artifacts/text-jepa-followup-results/extracted/summary.md) | The change also affected training duration and freezing. The exact cause of the original loss is unresolved. |
| Would multiple positives help? | The notes proposed sampling four captions and using a frozen pretrained teacher to limit drift. | No completed run for that proposal is documented. A future test should separate the change in sampling from the teacher loss. |
| Was the gain repeatable? | [Three seeds improved.](../retrieval-sprint/checkpoint1_decision.md) The mean missed the threshold. | Keep the threshold fixed. Evaluate real use before further optimization. |
| Which system should editors try? | GPU and CPU timing, keyword fusion and memory checks support testing ONNX FP32. | Human relevance, workflow time, operating cost and full application performance remain open. |

## Proposed evaluation sequence

1. Follow the [pilot playbook](../retrieval-sprint/DOMAIN_PILOT_PLAYBOOK.md). Start with 50 real searches and 500 descriptions only after authorization. Track time spent judging the first ten queries. Distinguish verified absence from an unresolved search.
2. Use independent review and measure agreement. A failed retrieval does not prove that no usable asset exists. Expand toward 500 queries and 5,000 descriptions only if recruitment, permissions and labeling quality support it.
3. The sprint notes proposed waiting for adequate agreement, 150 distinct training queries with a verified positive and two verified negatives each, and 75 answerable validation queries before hard-negative training. These are proposed prerequisites, not completed counts. Keep project families separate. Compare the frozen model with matched random-negative and hard-negative runs.
4. Measure cost on the intended hardware. Busy compute cost per 1,000 queries equals 1,000 times hourly price divided by (3,600 times sustained queries per second). Include idle time, indexing and storage separately. There was no measured hourly price in the GPU experiment.

The local generative assistant is a separate longer-term research direction. Evaluate the contribution of retrieval by keeping the generator fixed. A useful first test is whether cited answers improve without increasing unsupported claims.
