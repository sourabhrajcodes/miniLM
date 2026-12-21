# text-jepa follow-up — contrastive-only vs contrastive + JEPA auxiliary

## Question
When caption supervision is aligned with retrieval using InfoNCE, does adding a JEPA positive-view predictive auxiliary loss improve MiniLM over a matched contrastive-only fine-tune?

## Setup
- Same variable-length caption cycles and group split as the original experiment: 82,796 cycles → 82,790 eligible groups (six singletons excluded); 74,511 / 4,139 / 4,140 train/val/test groups.
- Training: 1000 steps per arm; each step samples 128 distinct image groups and 2 distinct captions per group (256 captions; 255 candidates per anchor, 1 positive and 254 negatives).
- Conservative fine-tuning: top 2 transformer layers trainable, lower layers and embeddings frozen; encoder LR 3e-06; predictor LR 3e-04; weight decay 0.01; warmup 10% then cosine decay; grad clip 1.0; FP16 autocast on CUDA.
- Contrastive: symmetric InfoNCE over 256 captions, temperature τ=0.05. Hybrid adds λ=0.1 times cosine prediction of the paired caption's EMA-target embedding through a 384→768→384 MLP predictor; EMA momentum 0.99→0.999.
- Evaluation: 2,000 fixed held-out test images, 10,001 captions, same protocol as the original notebook: macro-over-image R@1, R@5, MRR, paired 1,000-resample group bootstrap.
- Primary comparisons use the online encoder for all trained arms; the hybrid's EMA target is reported separately.

## Held-out test results

| Model | R@1 | R@5 | MRR |
|---|---:|---:|---:|
| Pretrained baseline | 0.4579 | 0.6878 | 0.5647 |
| Contrastive-only | 0.4725 | 0.6942 | 0.5774 |
| Contrastive + JEPA (online) | 0.4725 | 0.6944 | 0.5774 |
| Contrastive + JEPA (EMA target) | 0.4713 | 0.6939 | 0.5765 |

### Paired group-bootstrap comparisons

- Contrastive-only minus pretrained baseline: R@1 +1.46 pp (95% CI +1.00 pp to +1.95 pp) → improved; R@5 +0.64 pp (95% CI +0.18 pp to +1.09 pp) → improved; MRR +1.27 pp (95% CI +0.98 pp to +1.57 pp) → improved.
- Contrastive+JEPA online minus contrastive-only: R@1 +0.00 pp (95% CI -0.06 pp to +0.06 pp) → no clear difference; R@5 +0.02 pp (95% CI -0.03 pp to +0.07 pp) → no clear difference; MRR +0.00 pp (95% CI -0.03 pp to +0.04 pp) → no clear difference.
- Contrastive+JEPA EMA target minus contrastive-only: R@1 -0.12 pp (95% CI -0.26 pp to +0.02 pp) → no clear difference; R@5 -0.03 pp (95% CI -0.16 pp to +0.09 pp) → no clear difference; MRR -0.09 pp (95% CI -0.18 pp to -0.01 pp) → worsened.

### Retrieval geometry

- Pretrained baseline: best-positive cos 0.7266, hardest-negative cos 0.7383, margin -0.0117, positive-margin fraction 0.4576, mean pairwise cos 0.0890, effective rank 106.81, top-10 energy share 0.3622.
- Contrastive-only: best-positive cos 0.7740, hardest-negative cos 0.7793, margin -0.0053, positive-margin fraction 0.4722, mean pairwise cos 0.1180, effective rank 87.16, top-10 energy share 0.4166.
- Contrastive + JEPA (online): best-positive cos 0.7745, hardest-negative cos 0.7798, margin -0.0053, positive-margin fraction 0.4722, mean pairwise cos 0.1182, effective rank 87.00, top-10 energy share 0.4171.
- Contrastive + JEPA (EMA target): best-positive cos 0.7700, hardest-negative cos 0.7757, margin -0.0057, positive-margin fraction 0.4710, mean pairwise cos 0.1120, effective rank 89.52, top-10 energy share 0.4099.

## Plain-language reading

Against the pretrained baseline, contrastive-only fine-tuning improved R@1 (+1.46 pp (95% CI +1.00 pp to +1.95 pp)); its R@5 change was improved and MRR change improved.
Against contrastive-only, the contrastive+JEPA online encoder no clear difference R@1 (+0.00 pp (95% CI -0.06 pp to +0.06 pp)); its R@5 change was no clear difference and MRR change no clear difference.
Using the EMA target for the hybrid instead, it no clear difference R@1 vs contrastive-only (-0.12 pp (95% CI -0.26 pp to +0.02 pp)).
The geometry table above shows whether raw encoder cosines and margins moved in the same direction as retrieval; consult those numbers before attributing any gain to the predictor.

## Limits
- One training seed and one 1,000-step budget; these are screening results, not a multi-seed claim.
- Both fine-tuned arms freeze embeddings and the lower four layers; results do not generalize to full-model fine-tuning.
- MiniLM was pretrained contrastively on a large mixture that explicitly includes COCO captions (828,395 training tuples listed in its model card); exact overlap with our test captions is unverified. Even a gain over its weights is a gain over a COCO-exposed strong baseline, not evidence that text alone learns vision.
- This follow-up tests JEPA as an auxiliary to a retrieval-aligned InfoNCE loss. The original JEPA-only experiment remains a separate negative result; it is not superseded by this hybrid test.
- The dynamic batch sampler samples groups with replacement across steps and caps pairs at 2 captions per group; it does not yet use the multi-positive contrastive or frozen-anchor variants recommended as later steps.
- No hyperparameter tuning on the test set; intervals are conditional on this run and fixed gallery and do not include training-seed variance.

## Files
- `config.json`, `metrics.json`, `training_log.csv`, `validation_curves.png`, `training_diagnostics.png`, `retrieval_comparison.png`, `summary.md`, `text-jepa-followup-results.zip`
