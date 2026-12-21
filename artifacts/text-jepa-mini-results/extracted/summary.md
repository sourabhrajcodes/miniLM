# text-jepa-mini — result summary

## Question
Does training MiniLM as a text JEPA on same-image caption pairs improve held-out same-image caption retrieval over the pretrained encoder, and does the gain disappear with mismatched pairs?

## Setup
- Dataset: `sentence-transformers/coco-captions` (pair config, pinned revision), 414,010 rows / 82,796 caption cycles (mostly five captions) -> 82,790 eligible image groups; six singleton groups excluded.
- Split: 74,511 train / 4,139 validation / 4,140 test groups. No image group crosses splits.
- Selected training images: 40,000 -> 200,027 caption pairs per arm; 3 epoch(s) x 1562 steps = 4686 optimizer steps, batch size 128.
- Evaluation: 2,000 held-out test images -> 10,001 captions as queries and candidates; L−1 relevant alternatives per query (L = that image's caption count); macro average over image groups.
- Encoder: `sentence-transformers/all-MiniLM-L6-v2` at revision `1110a243fdf4…`, 384-d mean-pooled embeddings; predictor 384→768→384; EMA target 0.99→0.999.
- Training used tensor-core-friendly FP16 autocast/gradient scaling only on CUDA; primary metrics use the final EMA target encoder.

## Held-out test results

| Model | R@1 | R@5 | MRR |
|---|---:|---:|---:|
| Pretrained baseline | 0.4579 | 0.6878 | 0.5647 |
| Good-view JEPA | 0.3938 | 0.6086 | 0.4967 |
| Mismatched-pair JEPA | 0.4017 | 0.6273 | 0.5092 |

Exact random-retrieval chance for 2,000 images: R@1 = 0.000400, R@5 = 0.001999. MRR has no closed-form chance shown here.

## Good-view JEPA minus pretrained baseline

- R@1: -6.41 pp (95% CI -7.45 pp to -5.39 pp) — decreased.
- R@5: -7.92 pp (95% CI -8.92 pp to -6.87 pp) — decreased.
- MRR: -6.80 pp (95% CI -7.62 pp to -6.03 pp) — decreased.

## Good-view JEPA minus mismatched-pair JEPA

- R@1: -0.79 pp (95% CI -1.70 pp to +0.19 pp) — no clear change.
- R@5: -1.87 pp (95% CI -2.82 pp to -0.92 pp) — decreased.
- MRR: -1.25 pp (95% CI -2.01 pp to -0.47 pp) — decreased.

## Plain-language reading

Relative to the pretrained encoder, the good-view arm showed: R@1 decreased, R@5 decreased, MRR decreased (group-bootstrap 95% intervals). Relative to the mismatched-pair control, the good-view arm showed: R@1 no clear change, R@5 decreased, MRR decreased.
In this run, same-image JEPA training scored worse than the pretrained baseline on both R@1 and R@5. This is a valid, informative negative result for this setup.
The good-view arm scored below the mismatched-pair control on at least one ranking metric; in this run, same-scene pairing did not produce a clearer gain than mismatched pairing.

## Training diagnostics
- Good-view final batch: mean per-dim std 0.0499, effective rank 52.86, mean pairwise cosine 0.0132.
- Mismatched final batch: mean per-dim std 0.0455, effective rank 47.85, mean pairwise cosine 0.1893.
- Runtime: baseline eval 14.9s; good-view training 431.4s; mismatched training 428.4s.

## Limits
- Text-only mechanism test: no images, no vision encoder, no cross-modal alignment claim, and not a replication of the cited paper.
- MiniLM is already pretrained on large text corpora; this measures additional JEPA training over those weights, not learning a world model from scratch.
- COCO captions are human-written from images and are weak positives (not strict paraphrases); they carry image-grounded information.
- The mismatched-pair control uses random unrelated captions from the same dataset; it is not the paper's related-chunk 'bad views'.
- One seed, one fixed architecture, and a 40,000-image subset in the main profile; intervals are group-bootstrap intervals conditional on this run and do not include training-seed variance.
- The anti-collapse barrier is a simple differentiable standard-deviation hinge, not the full LeJEPA/SIGReg method.
- No hyperparameter tuning on the test set. A null or negative result is reported as-is.

## Files
- `config.json`, `metrics.json`, `training_log.csv`, `validation_curves.png`, `training_diagnostics.png`, `retrieval_comparison.png`, `summary.md`, `text-jepa-mini-results.zip`
