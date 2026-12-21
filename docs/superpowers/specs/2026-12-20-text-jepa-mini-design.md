# text-jepa-mini — notebook design

**Date:** 2026-12-20  
**Status:** Awaiting user review of the written spec  
**Deliverable:** One self-contained Colab notebook, executed and verified in the user's Colab browser session.

> **Revision note (2026-12-21): longer training.** The first fully executed main run used one epoch (1,562 steps per arm) and is preserved under `artifacts/one-epoch-run/` as a diagnostic. The user then asked for training to run longer. Qwen4-Max supplied the multi-epoch patch; the final main profile now uses **3 epochs = 4,686 optimizer steps per arm** with the same 40,000-group subset, batch size, learning rates, model, and seeds. Warmup, cosine decay, EMA schedule, and validation fractions span all 4,686 steps; the seeded DataLoader reshuffles each epoch. The smoke profile remains 1 epoch. The 3-epoch results under `artifacts/text-jepa-mini-results/` are the final primary results.

## 1. Context and research question

The source material describes a text-only JEPA that learns aligned representations by predicting the latent representation of one view from another. This project is a small, honest text-only test of that training mechanism. It is not a replication of the paper's cross-modal results and it does not use images, a vision encoder, or LLaVA-generated captions.

**Research question:** On COCO captions, does JEPA training on captions that describe the same image improve held-out same-image caption retrieval relative to the pretrained encoder weights — and does that gain disappear when training pairs are mismatched?

The intended user is building a first, portfolio-quality machine-learning project. The output must be understandable to a student reader, runnable on a free Colab T4, and scientifically candid about its scope.

## 2. Goals and non-goals

### Goals

1. Produce one self-contained notebook that runs the full experiment from a clean Colab runtime.
2. Train two models with identical architecture, initialization, data budget, and optimization settings:
   - **Good-view JEPA:** each pair contains two captions for the same COCO image.
   - **Mismatched-pair JEPA:** each anchor is paired with a caption from a different image.
3. Compare both against the original pretrained MiniLM encoder on held-out same-image caption retrieval.
4. Make data leakage, collapse, and evaluation behavior visible through assertions, logs, and plots.
5. Run a small smoke configuration first, then the main configuration, in the user's browser-based Colab session and save real outputs.

### Non-goals

- No vision model, image features, image classification, or text-to-image alignment metric.
- No full reimplementation of LeJEPA/SIGReg or the cited paper.
- No claim that results establish LeCun's broader world-model thesis.
- No training a language model or evaluating text generation.
- No local GPU run and no separate Python package or web app.
- No hyperparameter search on the held-out test set.

## 3. Success criteria

1. The notebook executes from a clean Colab T4 runtime in the order presented, with no manual code edits beyond the documented configuration switch.
2. A smoke configuration completes both arms and validates the full pipeline before the main run.
3. The main run produces a complete results table for **Pretrained baseline**, **Good-view JEPA**, and **Mismatched-pair JEPA** on the same fixed test images.
4. Data checks prove that train/validation/test image groups are disjoint and that every good-view pair shares an image group.
5. Training diagnostics include prediction loss, dimension-wise embedding standard deviation, effective rank, and validation retrieval over training.
6. The notebook saves reproducible artifacts and reports a concise, honest conclusion. A null or negative result is a valid reportable outcome; no target metric is guaranteed.

## 4. Data specification

### Source and revision

- Dataset: `sentence-transformers/coco-captions`
- Config: `pair`
- Split: `train`
- Pinned revision: `bd2601822b9af9a41656d678ffbd5c80d81e276a`
- Columns: `caption1`, `caption2`
- Verified structure: 414,010 rows = 82,796 caption cycles covering 82,790 usable image groups (after excluding six one-caption cycles).
- Dataset card: <https://huggingface.co/datasets/sentence-transformers/coco-captions>

The dataset has no image ID column. Consecutive rows for an image form a caption cycle: row *j*'s `caption2` equals row *j+1*'s `caption1`, and the last row wraps back to that cycle's first caption. The card implies five captions is typical, but the pinned data actually contains cycles of lengths 1–6: 82,500 groups of five, 183 of six, 92 of four, 8 of three, 7 of two, and 6 of one. The notebook must discover and validate cycles using whitespace-normalized string equality, using a clear `ValueError` for an unclosed or broken cycle, and must raise if the measured length distribution changes. The six singleton cycles are excluded because they have no second view and no positive retrieval candidate; 15 multi-caption groups contain repeated caption text and are retained as provided by the dataset.

### Group representation

- A **group** is one validated caption cycle (length `L` in 2..6 for usable groups) and represents one COCO image.
- The group's captions are the `L` distinct row positions of the cycle (`caption1` of each row); a group is not identified by `row_index // 5`.
- Training pairs are that group's `L` cycle edges: `(caption1[j], caption1[(j+1) % L])` for `j = 0..L-1`.
- One group is always wholly assigned to one split.

### Splits

- Seed: `42`.
- Deterministic random permutation of the 82,790 eligible group IDs (offsets within the filtered eligible-group list): 74,511 train / 4,139 validation / 4,140 test.
- Approximate fractions: 90% train, 5% validation, 5% test. Split boundaries operate on group indices, never rows.
- Assertion: pairwise intersections of `train_groups`, `val_groups`, and `test_groups` are empty.
- The default training budget samples `TRAIN_GROUPS = 40,000` groups deterministically from the training split, using all cycle-edge pairs per group (200,027 pairs in the pinned revision; 1,562 optimizer steps per epoch at batch size 128 with the final 91-pair partial batch dropped, and 4,686 steps over the final 3-epoch main run). Setting `TRAIN_GROUPS = None` uses the full training split. The exact selected group IDs and random seed are recorded in the output configuration.
- A fixed subset of `VAL_IMAGES = 512` validation groups is used for checkpoint retrieval; these currently contribute 2,560 caption queries.
- A fixed subset of `TEST_IMAGES = 2,000` test groups is used for the final reported test metrics; these currently contribute 10,001 caption embeddings.
- Validation and test subsets are selected deterministically from their own splits and never overlap training groups.

### Mismatched-pair control

- Lay out the good-view target captions grouped by image. Draw a seeded random circular offset strictly larger than the longest cycle (and leaving more than that many captions unrotated on the other side).
- Each anchor keeps its original `caption1`; its target is the shifted target caption. Because each image occupies a contiguous block no longer than the largest cycle, the shifted target is guaranteed to come from a different image.
- Both arms therefore see the same anchors, the exact same multiset of target captions (each used once), token budget, step count, and target marginal distribution. Only the anchor–target correspondence changes.
- Assertions: no mismatched pair shares a group ID, and the sorted target-side group IDs equal those of the good pairs.
- This is a **random-mismatched-pair control**, not an exact recreation of the paper's “bad views” (related chunks from one document). The notebook must state that distinction.

## 5. Model and training specification

### Encoder

- Checkpoint: `sentence-transformers/all-MiniLM-L6-v2`
- Pinned revision: `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`
- Backbone: BERT-style MiniLM, 6 layers, hidden size 384, approximately 22.7M parameters.
- Pooling: attention-mask-aware mean pooling over the last hidden state, followed by L2 normalization.
- Tokenization: matching `AutoTokenizer`; truncate to `MAX_LENGTH = 64` tokens; dynamic padding to the longest sequence in each batch.
- Baseline evaluation uses the untouched pretrained encoder with this same tokenizer, pooling, and normalization.

### Predictor

- Small MLP: `Linear(384, 768) → GELU → Linear(768, 384)`.
- Applied to the normalized online embedding and L2-normalized again before the loss.
- The predictor is discarded at evaluation time.

### EMA target encoder

- A deep copy of the online encoder at initialization.
- `requires_grad = False` and target-encoder evaluation mode; target outputs are computed without gradients.
- The target stays initialized from the same pretrained checkpoint for both runs.
- After every optimizer step, update parameters with an EMA coefficient scheduled from `0.99` to `0.999` over the run:
  `target = m * target + (1 - m) * online`.
- Primary evaluation uses the EMA target encoder's embeddings.

### Objective

For a batch with online view embedding `z_a` and target view embedding `z_b`:

1. Randomly swap the two views per batch with probability 0.5 (swap the roles of view A and view B).
2. `z_a = normalize(encoder(a))`.
3. `z_b = normalize(target_encoder(b))` under `no_grad`.
4. `p = normalize(predictor(z_a))`.
5. Prediction loss: mean of `2 - 2 * cosine_similarity(p, z_b)`.
6. Anti-collapse term: dimension-wise standard deviation of `z_a` across the batch, with a hinge penalty `mean(relu(floor - std))`, where `floor = 0.5 / sqrt(384)` and the coefficient is `1.0`.
7. Total loss: prediction loss + anti-collapse coefficient × anti-collapse term.

The anti-collapse term is a deliberately simple heuristic inspired by the supplied material, not the official LeJEPA regularizer or a full copy of the paper's method. No stop-gradient is needed on target outputs beyond `no_grad`.

### Optimization defaults

- Optimizer: AdamW.
- Parameter groups: encoder learning rate `2e-5`; predictor learning rate `1e-3`; weight decay `0.01`.
- Schedule: linear warmup over the first 10% of steps, then cosine decay toward zero.
- Gradient clipping: global norm `1.0`.
- Mixed precision: CUDA autocast float16 with gradient scaling; float32 when no CUDA device is available.
- Batch size: 128; drop the final partial batch when the dataset has at least one full batch. The smoke batch size is 32.
- Epochs: 1 in smoke (40 steps); 3 in the final main profile (4,686 steps). Each epoch re-iterates the seeded loader for a fresh deterministic shuffle. Warmup, cosine LR decay, EMA momentum, and validation fractions all span the total step budget.
- Both arms start from a fresh pretrained encoder and a freshly seeded predictor. Use the same training seed and batch order so that the comparison isolates pairing.

### Configuration profiles

- **Smoke (`QUICK_RUN = True`):** 256 training groups, batch size 32, one epoch (40 steps), 32 validation images, 64 test images, validation retrieval evaluated halfway and at the end. Both arms run. Its metrics are for code-path validation only and are never reported as the main result.
- **Main (`QUICK_RUN = False`):** the defaults in this section. The delivered notebook is left with the main configuration and its completed outputs.
- Config values and the resolved profile are printed and saved with the artifacts. The main configuration can be run again with `Run all` after the smoke check.

## 6. Evaluation and diagnostics

### Retrieval protocol

- Embed every caption of every image in the evaluation subset with the relevant encoder.
- The candidate pool is all captions from the evaluation images (validation: 2,560 captions; test: 10,001 captions at the pinned revision, because a few test cycles have four or six captions).
- For each caption used as a query, rank all other captions by cosine similarity (embeddings are L2-normalized, so this equals a dot product). Exclude the query itself.
- A retrieved caption is relevant if it belongs to the same image group as the query. A query from an image with `L` captions therefore has `L - 1` relevant captions (usually four; `L` is the image's measured cycle length).
- Metrics:
  - **R@1:** any same-image caption appears at rank 1.
  - **R@5:** any same-image caption appears in the top five.
  - **MRR:** reciprocal rank of the first same-image caption.
- Average each image's caption queries within that image, then average images equally (macro averaging); the paired group bootstrap uses the same per-image quantities.
- Compute similarity in chunks so the full 10,001 × 10,001 matrix is never required at once.
- Report exact random-retrieval expectations for the same pool. Let `L_i` be the caption count of evaluation image `i`, `N` the number of images, and `M = sum_i L_i` the total number of captions. For each image, with `k = min(5, M - 1)`:
  - R@1 chance = `(L_i - 1) / (M - 1)`.
  - R@5 chance = `1 - C(M - L_i, k) / C(M - 1, k)`, the hypergeometric probability that at least one of that query's `L_i - 1` relevant captions appears in the top five.
  - Report the unweighted mean of these per-image chances over the evaluation images. For the common case where all images have five captions this reduces to the earlier equal-size formula; the code uses the general form.
- A tiny synthetic test must verify the ranking function before real evaluation.

### Final comparison

Evaluate once on the fixed test images:

1. Pretrained encoder
2. Good-view JEPA, final EMA target encoder
3. Mismatched-pair JEPA, final EMA target encoder

Use identical captions, pooling, normalization, and ranking code. Report R@1, R@5, and MRR with counts. Use 1,000 paired group-level bootstrap resamples for 95% percentile intervals on the good-minus-baseline difference and the good-minus-mismatched difference. Resampling is over image groups, not captions, to respect within-image correlation.

### Validation curves

- For each training arm, evaluate validation retrieval before training and at 25%, 50%, 75%, and 100% of the main run (halfway and end for the smoke run).
- Use the EMA target encoder at each checkpoint; do not select a checkpoint or hyperparameter using the test set.
- Final metrics always use the final state of the fixed-budget run.

### Collapse and optimization diagnostics

Log each training interval (and at minimum once before the first optimizer step):

- Prediction loss and total loss.
- Mean per-dimension standard deviation of the online normalized embeddings.
- Effective rank of the batch embedding matrix: `exp(entropy(normalized squared singular values))`.
- Mean off-diagonal pairwise cosine similarity.
- Gradient norm and learning rate.

Plots:

- Validation R@1 and R@5 across training fractions for both arms, with the pretrained baseline shown as a horizontal reference.
- Collapse diagnostics (dimension-wise std and effective rank) by step for both arms.
- Training loss by step for both arms.

## 7. Notebook structure and artifacts

The single `.ipynb` file is organized as follows, with short markdown explanations before each code section:

1. **Title, plain-language question, and how to run.** State that this is a text-only mini-experiment and what the user should set (`QUICK_RUN`) before running.
2. **Setup and configuration.** Install minimal dependencies as needed; import libraries; define the configuration; set seeds; print runtime/GPU/package versions; create an artifact directory.
3. **Data.** Load the pinned dataset; discover and validate each variable-length caption cycle; exclude the six singleton cycles; split eligible groups; create the selected training groups, shifted mismatched control, validation subset, and test subset; run leakage assertions.
4. **Model.** Tokenizer, masked mean pooling, online encoder, predictor, EMA target encoder, EMA update, objective, and optimizer/scheduler construction.
5. **Evaluation utilities.** Batched embedding, chunked retrieval ranking, metric computation, random baseline, bootstrap, and synthetic sanity checks.
6. **Baseline and smoke run.** Evaluate the untouched baseline, train both arms under the smoke profile, and assert that shapes, gradients, EMA updates, and metric values are sane.
7. **Main training runs.** Run good-view and mismatched-pair arms, logging losses, diagnostics, validation retrieval, and timings. Show compact progress tables.
8. **Final results and interpretation.** Evaluate the three encoders on the fixed test set; show the comparison table, bootstrap intervals, validation curves, and collapse plots; print a generated plain-language summary.
9. **Save and download.** Write artifacts and create a zip archive.
10. **Limits and next steps.** State the scope limits, explain what a positive, null, or negative result means, and list principled next experiments without tuning on test.

### Saved artifacts

Written to a project-local Colab results directory (for example `/content/text-jepa-mini-results`) and zipped:

- `config.json` — resolved profile, seeds, revisions, hyperparameters, selected group counts.
- `metrics.json` — baseline, validation histories, and final test metrics with bootstrap intervals.
- `training_log.csv` — step-wise losses and collapse diagnostics for both arms.
- `retrieval_comparison.png` — final R@1/R@5 table or bar chart.
- `validation_curves.png`.
- `training_diagnostics.png`.
- `summary.md` — generated result summary, including runtime and limitations.
- `text-jepa-mini-results.zip` — archive for download.

The notebook itself is the primary deliverable. Supporting design and plan documents remain in the workspace and are not required to run it.

## 8. Verification and execution plan

1. Build the notebook locally with all code visible (no hidden helper package).
2. Run static checks for valid notebook JSON and Python syntax.
3. The user performs browser actions manually in Colab. The agent writes the code, supplies exact short instructions, and reviews outputs the user reports. The agent must not control the user's desktop or browser.
4. The user uploads the smoke copy, connects a T4 GPU runtime, and clicks *Run all*. If the runtime is unavailable, report that blocker rather than claiming execution.
5. The agent inspects the reported output, fixes any errors locally, rebuilds the notebook, and gives the user a new smoke copy to upload until the smoke path completes without failed cells.
6. The user then uploads the main-profile notebook, runs it on T4, and downloads the completed notebook and results zip. The agent inspects them for consistency and saves them to `artifacts/text-jepa-mini-results/` in the workspace.
7. Do not fabricate results, timings, or execution evidence. Clearly separate smoke results from main results.

## 9. Risks and limitations

- **Pretrained strength:** MiniLM is already a strong sentence encoder, so the baseline will be competitive. The scientific comparison is the size and sign of the change, not a win over a weak baseline.
- **Scale and provenance:** 40,000 training images for three epochs is still a small first experiment. COCO captions are human-written while viewing images, so this is image-grounded text, not evidence that pure language predicts vision.
- **Control is approximate:** random mismatched pairs do not match the paper's related-chunk “bad views.” It is a negative control for pairing correspondence.
- **Metric saturation:** with four relevant captions per query (five-caption images), R@5 can be high; R@1 and MRR help distinguish models. A few images have 2, 3, or 6 captions; evaluation handles these explicitly with macro averaging over images.
- **Dataset quirks:** caption cycles are not uniformly length five, and 15 multi-caption groups repeat caption text. The notebook reports the measured cycle distribution, excludes only the six singleton cycles, and retains the provided duplicate captions rather than silently rewriting the data.
- **Compute uncertainty:** the main run is sized for a free T4, but wall-clock time and memory will be measured, not assumed. If the run does not fit, reduce the explicitly recorded training-group or evaluation-image budget rather than changing the evaluation protocol mid-run.
- **No guarantee of improvement:** a null or worse result is reported honestly as evidence about this small setup, with no test-set hyperparameter tuning to manufacture a gain.
