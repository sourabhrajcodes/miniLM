# text-jepa-mini Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver one self-contained Colab notebook that trains and compares a good-view and mismatched-pair text JEPA against pretrained MiniLM on held-out COCO caption retrieval, with the experiment actually executed in the user's Colab browser session.

**Architecture:** A single notebook loads the pinned COCO caption-pair dataset, reconstructs variable-length caption cycles (verified lengths 1–6, despite the card implying five), validates each cycle, drops the six singleton cycles, and splits by image group. It fine-tunes a MiniLM encoder with a small predictor and EMA target encoder using cosine prediction loss plus a light, differentiable standard-deviation barrier. Both training arms use identical budgets; one receives same-image cycle edges and the other receives target captions shifted by a random offset so no anchor shares an image with its target. A chunked retrieval evaluator, macro-over-image metrics, group bootstrap, diagnostics, and artifact writer report the comparison.

**Tech Stack:** Google Colab (T4 GPU), PyTorch, Hugging Face `transformers` and `datasets`, NumPy, pandas, Matplotlib, standard-library `json`/`zipfile`/`ast`.

**Spec:** [`docs/superpowers/specs/2026-12-20-text-jepa-mini-design.md`](../specs/2026-12-20-text-jepa-mini-design.md)

> **Revision note (2026-12-21):** After the initial one-epoch main run, the user asked for longer training. Qwen4-Max supplied the multi-epoch patch; the main profile is now 3 epochs × 1,562 steps = 4,686 steps per arm, with warmup, cosine LR decay, EMA momentum, validation fractions, and ETA spanning the full budget and a seeded reshuffle each epoch. Smoke remains 1 epoch. The final artifacts are under `artifacts/text-jepa-mini-results/`; the earlier one-epoch run is preserved under `artifacts/one-epoch-run/`.

## Global Constraints

- One self-contained deliverable: `text-jepa-mini.ipynb`; no helper package is imported by the notebook.
- Dataset: `sentence-transformers/coco-captions`, config `pair`, split `train`, revision `bd2601822b9af9a41656d678ffbd5c80d81e276a`; 414,010 rows = 82,796 caption cycles (82,500 of length 5, 183 of length 6, 92 of length 4, 8 of length 3, 7 of length 2, 6 singletons). Exclude the six singleton groups; 82,790 eligible groups remain.
- Encoder: `sentence-transformers/all-MiniLM-L6-v2`, revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`; 6 layers, hidden size 384, about 22.7M trainable parameters.
- Main defaults: seed 42, 40,000 selected training groups (200,027 cycle-edge pairs per epoch), 3 epochs, batch size 128, max token length 64, `VAL_IMAGES=512` (2,560 captions), `TEST_IMAGES=2,000` (10,001 captions). Expected optimizer steps: 4,686 per arm.
- Smoke defaults: 256 training groups (1,281 pairs), batch size 32, one epoch (40 steps), 32 validation images (160 captions), 64 test images (320 captions), checkpoint evaluation at 50% and 100%.
- Optimizer: AdamW; encoder LR `2e-5`; predictor LR `1e-3`; weight decay `0.01`; 10% linear warmup then cosine decay; gradient clipping `1.0`.
- Predictor: `Linear(384, 768) → GELU → Linear(768, 384)`, with L2 normalization of its output.
- EMA: target starts as a no-grad deep copy of the online encoder; coefficient follows cosine schedule from `0.99` to `0.999`; update after each optimizer step.
- Loss: mean `2 - 2*cos(prediction, target_embedding)` plus `1.0 * mean(relu(0.5/sqrt(384) - std(z_online, dim=0, unbiased=False)))`; swap view roles with probability 0.5 per batch.
- Primary evaluation uses the final EMA target encoder; baseline uses the untouched pretrained encoder; both use attention-mask mean pooling and L2 normalization.
- Evaluation ranks each held-out caption against all other captions in the same fixed evaluation subset; same-image captions are relevant. Results are macro-averaged over image groups. Report R@1, R@5, MRR, exact random expectations conditional on the measured cycle lengths, and 1,000-resample paired group-bootstrap 95% intervals.
- Never report smoke metrics as the scientific result. Never fabricate metrics, timings, or execution evidence.
- Use Qwen4-Max in the user's Edge session to produce the first complete code draft and the later multi-epoch patch. Review, test, correct, and execute it as the agent; Qwen4 output is untrusted until verified.

## Review Focus

- **Malformed caption cycle:** an unclosed cycle, a caption2 that does not point to the next caption1, or an unexpected cycle-length distribution must raise a clear `ValueError` rather than produce silent leakage or a wrong grouping.
- **Leakage across splits:** an image group must exist in exactly one split and the mismatched control must never pair two rows from the same group.
- **Empty/very short captions and padding:** mean pooling must use the attention mask, avoid division by zero, and remain finite; empty text must not create NaNs.
- **Retrieval edge cases:** a query must never retrieve itself; ranking and MRR must be correct under ties, multiple relevant captions, and chunked evaluation; per-group bootstrap must resample groups, not captions.
- **Device/runtime boundaries:** fp16 scaling is enabled only on CUDA; metrics tensors are float32 on CPU; the full test similarity matrix is never built at once; smoke and main budgets must not overflow T4 memory.
- **Stale Colab state:** rerunning a cell or switching the profile must rebuild models and loaders from fresh seeded state rather than reuse a trained or mismatched encoder.

---

### Task 1: Notebook scaffold, configuration, and static QA

**Files:**
- Create: `text-jepa-mini.ipynb`
- Create: `tools/notebook_qa.py`
- Create: `docs/superpowers/plans/2026-12-20-text-jepa-mini.md` (this plan)

**Interfaces:**
- Consumes: the approved spec.
- Produces: a valid notebook with markdown sections matching the spec; a config dictionary `CONFIG` with keys `profile`, `seed`, `train_groups`, `val_images`, `test_images`, `batch_size`, `epochs`, `max_length`, `encoder_lr`, `predictor_lr`, `weight_decay`, `warmup_fraction`, `grad_clip`, `ema_start`, `ema_end`, `std_coef`, `eval_fractions`, `model_name`, `model_revision`, `dataset_name`, `dataset_revision`; `tools/notebook_qa.py` exits zero only when the notebook parses, has unique cell IDs, has at least the required section headings, and every code cell compiles with `ast.parse`.

- [ ] **Step 1: Ask Qwen4-Max for the first full draft.**

  In the user's existing Edge Qwen tab, send a concise prompt containing the approved spec, the interfaces in this plan, and a request for a single self-contained Colab notebook. Require: `QUICK_RUN = False` at the top with a comment to set `True` for smoke; visible code cells; markdown explanations; all functions named in this plan; no image models; no invented results; a final results cell that prints a plain-language summary. If Qwen cannot reliably return a whole notebook, ask for it section by section and assemble locally; do not send credentials or unrelated browser content.

- [ ] **Step 2: Create the static QA script and notebook from the reviewed draft.**

  `python tools/notebook_qa.py text-jepa-mini.ipynb` must validate JSON, unique cell IDs, markdown section markers, required config keys, and `ast.parse` for every code cell. It must print `OK: <n> cells, <m> code cells`.

- [ ] **Step 3: Run static QA to verify the initial notebook passes.**

  Run: `python tools/notebook_qa.py text-jepa-mini.ipynb`  
  Expected: `OK:` and exit code 0.

- [ ] **Step 4: Commit the scaffold.**

  `git add text-jepa-mini.ipynb tools/notebook_qa.py docs/superpowers/plans/2026-12-20-text-jepa-mini.md && git commit -m "feat: scaffold text-jepa-mini notebook"`

### Task 2: Validated data grouping, split, and pair construction

**Files:**
- Modify: `text-jepa-mini.ipynb` (data cells and their in-notebook self-tests)
- Test: `tools/notebook_qa.py` (extend required sections if needed)

**Interfaces:**
- Consumes: `CONFIG` from Task 1.
- Produces:
  - `normalize_caption(s: str) -> str`: collapse whitespace and strip.
  - `extract_caption_groups(ds) -> list[list[str]]`: read caption columns by length, normalize whitespace, follow each caption cycle until it closes back on its first caption, raise `ValueError` on an unclosed/mismatched cycle or an expected-length mismatch, and return 82,796 cycles (lengths 1–6). The call site verifies the measured length distribution, drops six singleton cycles, and keeps 82,790 image groups.
  - `split_groups(groups, seed=42) -> dict[str, np.ndarray]`: keys `train`, `val`, `test`; disjoint group-id arrays covering all groups, fractions 0.90/0.05/0.05.
  - `select_training_groups(train_ids, limit, seed) -> np.ndarray`: deterministic selection; `None` keeps all.
  - `make_good_pairs(selected_ids, groups) -> tuple[list[str], list[str], np.ndarray, np.ndarray]`: one cycle-edge pair per caption `(j, (j+1) % L)`; anchor and target group IDs agree.
  - `make_bad_pairs(selected_ids, groups, seed=202) -> tuple[list[str], list[str], np.ndarray, np.ndarray]`: same anchors and exact same target multiset as good pairs, but target captions are circularly shifted by a seeded offset larger than the longest cycle; no anchor–target group equality.
  - `caption_pool(selected_ids, groups) -> tuple[list[str], np.ndarray]`: flattened captions plus group-position labels repeated by each image's actual caption count (not fixed at five).

- [ ] **Step 1: Add in-notebook data self-tests first.**

  Use a synthetic fixture of cycles with lengths 5, 3, and 1, plus copies with (a) a swapped caption breaking the cycle and (b) a cycle missing its first caption. Assert valid extraction returns the original groups; both bad inputs raise `ValueError`; split arrays are disjoint over a 100-group index fixture; `caption_pool` labels reflect actual group sizes; and the real selection's good pairs share groups while shifted bad pairs never do. Call the test function so a failed assertion stops execution.

- [ ] **Step 2: Run the data cell in Colab smoke mode before proceeding.**

  Expected: all self-tests pass; the real dataset parses to 82,796 cycles, six singleton groups are excluded, 82,790 eligible groups split into 74,511 train / 4,139 validation / 4,140 test, and the smoke selection yields 1,281 good pairs and 1,281 shifted bad pairs with zero same-group bad pairs.

- [ ] **Step 3: Implement the production data load with the pinned revision and real-data assertions.**

  Load only the `pair` config train split; record cycle-length counts, eligible group counts, and split counts; fail loudly on any structure drift. `caption_pool` must produce the actual summed caption count for validation (2,560) and test (10,001) with contiguous group-position labels. Print concise counts and two example good and bad pairs.

- [ ] **Step 4: Verify leakage and rerun determinism.**

  Assert pairwise disjointness of train/val/test selected IDs and that running the split/selection/shifted-mismatch control twice with the same seed returns identical arrays. Record the resolved counts in `config.json` later.

- [ ] **Step 5: Commit.**

  `git add text-jepa-mini.ipynb && git commit -m "feat: add leakage-safe COCO caption grouping"`

### Task 3: Encoder, predictor, EMA target, objective, and diagnostics

**Files:**
- Modify: `text-jepa-mini.ipynb` (model cells, training utilities, self-tests)

**Interfaces:**
- Consumes: `CONFIG`.
- Produces:
  - `mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor`: masked mean; add a safe denominator clamp.
  - `class TextEncoder(nn.Module)`: wraps a BERT backbone; `forward(input_ids, attention_mask) -> normalized float tensor [B, 384]`; exposes `.backbone` for parameter counting/state copies.
  - `class Predictor(nn.Module)`: `Linear(384,768) → GELU → Linear(768,384)`; forward returns L2-normalized output.
  - `ema_momentum(step: int, total_steps: int, start: float, end: float) -> float`: clamped cosine schedule; value at `step == total_steps` equals `end`.
  - `update_ema(online: nn.Module, target: nn.Module, momentum: float) -> None`: in-place parameter EMA under `torch.no_grad()`.
  - `jepa_loss(z_online, z_target, predictor, std_floor, std_coef) -> tuple[Tensor, dict[str, Tensor]]`: total loss plus detached scalars for prediction loss, std penalty, mean per-dimension std, finite flags.
  - `collapse_stats(z: Tensor) -> dict[str, float]`: `std_mean`, `effective_rank` (entropy of normalized squared singular values), `mean_offdiag_cos`; float32, detached.
  - `make_optimizer_and_scheduler(online, predictor, total_steps, config)`.
- **Model names and dimensions are fixed:** `TextEncoder` uses `AutoModel.from_pretrained(CONFIG["model_name"], revision=CONFIG["model_revision"])`; tokenizer is loaded from the same name/revision.

- [ ] **Step 1: Add in-notebook model self-tests first.**

  Assert: mean pooling on a batch with masked tail tokens matches manual masked mean; no NaNs for a single-token caption; encoder output shape `[B, 384]`, unit L2 norms, and 22.6M–22.8M trainable parameters; predictor output shape and unit norms; `ema_momentum(0,total,0.99,0.999) == 0.99` and `ema_momentum(total,total,...) == 0.999`; after `momentum=0` update, target parameters equal online parameters; after `momentum=1` update they equal the old target; target parameter `requires_grad` is false and `.grad is None` after a target forward; total loss is finite, and its prediction component is zero when predictor output exactly equals target.

- [ ] **Step 2: Run the model cell in Colab and confirm the self-tests pass.**

  Record the actual parameter count and printed shapes. Do not continue if any assertion fails.

- [ ] **Step 3: Implement the objective and diagnostics.**

  Compute `z_online = online_encoder(tokens_a)`, `z_target = target_encoder(tokens_b)` under no-grad/eval, `pred = predictor(z_online)`. Use cosine prediction error as specified in Global Constraints. The std barrier is computed on `z_online`, with `std(dim=0, unbiased=False)`; add a small epsilon before sqrt only in monitoring. Compute collapse stats outside the graph. Ensure target encoding does not update any gradients.

- [ ] **Step 4: Verify gradients and EMA behavior in a small synthetic forward/backward.**

  Assert online encoder and predictor parameters receive gradients, target encoder gradients remain `None`, all logged scalar losses are finite, and after one optimizer step + EMA update the target parameters changed from their initial values. Use `torch.autograd.grad` or `.grad is not None` checks.

- [ ] **Step 5: Commit.**

  `git add text-jepa-mini.ipynb && git commit -m "feat: add text JEPA encoder, predictor, EMA, and loss"`

### Task 4: Chunked retrieval evaluator, bootstrap, and synthetic tests

**Files:**
- Modify: `text-jepa-mini.ipynb` (evaluation utilities)

**Interfaces:**
- Consumes: encoder class, tokenizer, `CONFIG`.
- Produces:
  - `embed_texts(encoder, tokenizer, texts, batch_size=128, max_length=64, device=None) -> torch.Tensor`: float32 CPU normalized embeddings `[N, 384]`; uses `eval()` and `no_grad` without permanently changing the caller's training mode; temporally sets eval and restores.
  - `random_expected_metrics(group_sizes) -> dict`: exact mostly-macro random chance for variable `L_i`: `R@1 = mean_i[(L_i - 1)/(M - 1)]`, `R@5 = mean_i[1 - C(M - L_i, k)/C(M - 1, k)]`, `M = sum_i L_i`, `k = min(5, M - 1)`.
  - `retrieval_metrics(embeddings, group_labels, query_chunk=512) -> dict`: keys `r@1`, `r@5`, `mrr`, `random_r@1`, `random_r@5`, `n_images`, `n_queries`, and per-group arrays `r@1_per_group`, `r@5_per_group`, `mrr_per_group`, plus `_per_query` for tests. Excludes each query itself; chunks queries; averages each image's query hits then averages image groups equally (macro). Random chance uses the actual per-group counts.
  - `paired_group_bootstrap(a_metrics, b_metrics, n_boot=1000, seed=42) -> dict`: for each metric key returns `diff`, `ci_low`, `ci_high` for `a - b`, resampling group positions with replacement.
  - `format_metrics_table(results: dict) -> pandas.DataFrame`: rows Baseline, Good-view JEPA, Mismatched-pair JEPA; columns R@1, R@5, MRR.

- [ ] **Step 1: Add in-notebook ranking self-tests first.**

  Compare the chunked ranking with a brute-force NumPy implementation, including cross-group duplicate embeddings and ties. Include 4 groups × 5 captions around orthogonal axes yielding R@1 = R@5 = MRR = 1; check chunk sizes 2 vs 512; check self-exclusion with an extreme self-similarity; assert the macro per-group mean equals the overall metric. Check chance for `[5,5,5,5]` equals `4/19` and `1 - comb(15,5)/comb(19,5)`, and add a variable-size check for `[2,3]` (R@1 `.375`, R@5 `1.0`).

- [ ] **Step 2: Implement and run the evaluator tests in Colab.**

  Expected: all retrieved-metric assertions pass, no full-matrix memory allocation, and the real test pool (10,001 captions in 2,000 groups) works in chunks.

- [ ] **Step 3: Add bootstrap self-test.**

  With identical per-group arrays, `diff == 0.0` and both CI bounds equal `0.0`. With a constant improvement of 0.1, diff equals 0.1 and CI is exactly [0.1, 0.1]. Use a fixed seed and assert determinism.

- [ ] **Step 4: Confirm the real test chance levels using the actual group sizes.**

  The pinned split's 2,000 test groups contain 10,001 captions (1,993 groups of five, four of six, three of four). Exact macro chance computed from those sizes: `random_r@1 ≈ 0.00040005`, `random_r@5 ≈ 0.00199905`. Hard-coding a `4/(5N-1)` formula would be wrong for the general structure.

- [ ] **Step 5: Commit.**

  `git add text-jepa-mini.ipynb && git commit -m "feat: add chunked retrieval metrics and group bootstrap"`

### Task 5: Training loop, validation checkpoints, and smoke run

**Files:**
- Modify: `text-jepa-mini.ipynb` (datasets, training loop, baseline, smoke runner)

**Interfaces:**
- Consumes: data helpers, model classes, loss, evaluator.
- Produces:
  - `class PairDataset(torch.utils.data.Dataset)` returning `(anchor_text, target_text)` for a pair list; accepts `anchors` and `targets` lists.
  - `make_loader(anchors, targets, tokenizer, batch_size, shuffle, seed) -> DataLoader`: tokenizes both sides in a collate function with truncation, dynamic padding, `return_tensors="pt"`; supports deterministic shuffle via seeded generator; `drop_last=True` when `len >= batch_size`.
  - `build_profile(quick_run: bool) -> dict`: returns the resolved values for the config keys in Task 1; main has 40,000 groups, 128 batch, 1 epoch, 512 val images, 2,000 test images, eval fractions `[0.25, 0.5, 0.75, 1.0]`; smoke has 256 groups, 32 batch, 1 epoch, 32 val images, 64 test images, eval fractions `[0.5, 1.0]`.
  - `evaluate_encoder(encoder, tokenizer, eval_captions, eval_labels, device) -> dict`: embeddings + metrics.
  - `train_jepa(arm: str, config: dict, base_backbone, tokenizer, anchors, targets, val_captions, val_labels, device) -> dict`: returns `train_result` with keys `target_encoder`, `online_encoder`, `predictor`, `history`, `validation`, `runtime_seconds`, `steps`, `initial_loss`; uses fresh seeded copies of the base backbone; logs per-step metrics and full validation metrics at each fraction; final state after the fixed number of steps.
  - `run_baseline(config, base_backbone, tokenizer, eval_captions, eval_labels, device) -> tuple[encoder, metrics]`.
  - `run_smoke(config, base_backbone, tokenizer, data...) -> dict`: executes baseline, good, bad for the small profile, asserts expected counts and finite results, prints table.

- [ ] **Step 1: Add training-loop self-check expectations inside the smoke path.**

  Assert `len(pair_dataset) == train_group_count * 5`; `len(loader) == len(dataset) // batch_size` with `drop_last` (40 smoke batches, 1,562 main batches); all smoke batch tensors have shape `[32, L]` with `L <= 64`; first logged EMA momentum equals scheduled start; after training, target weights differ from initial and gradients on the target were never created. Assert validation fractions include exactly 0.5 and 1.0 in smoke and validation records count 3 (before + two checkpoints). Assert runtimes and losses are finite.

- [ ] **Step 2: Implement the training loop.**

  Order per batch: zero grads; tokenize; forward online on view A and target on view B (target `no_grad`, eval); with probability 0.5 swap both token batches so online sees B and target sees A; compute loss; autocast + GradScaler on CUDA only; backward; unscale; clip grad norm; optimizer step; scheduler step; EMA update with momentum computed for the completed step; append detached log scalars. Keep online in train mode and target in eval mode. Restore target eval after any switch. Set `torch.manual_seed(seed)`, `np.random.default_rng`, and DataLoader generator identically for both arms so init/batches match.

- [ ] **Step 3: Add baseline evaluation and the smoke profile switch in Colab.**

  Set `QUICK_RUN = True` temporarily for the smoke execution. Expected: baseline, good-view, and mismatched arms each evaluate on 64 test images (320 queries) without error, produce finite R@1/R@5/MRR between 0 and 1, and a validation curve with points at 0, 0.5, and 1.0. Print smoke metrics but label them clearly as non-reportable.

- [ ] **Step 4: Fix any Colab errors and rerun smoke until clean.**

  Confirm all smoke self-tests pass and inspect the GPU name/VRAM line. If the T4 is unavailable, stop and report rather than switching to a different experiment silently.

- [ ] **Step 5: Commit.**

  `git add text-jepa-mini.ipynb && git commit -m "feat: add baseline, training loop, and smoke profile"`

### Task 6: Main Colab run, reporting, plots, and artifacts

**Files:**
- Modify: `text-jepa-mini.ipynb` (results cells, plots, save/zip logic, final markdown)
- Create: `artifacts/text-jepa-mini-results/` (downloaded output files from Colab)
- Modify: `text-jepa-mini.ipynb` with execution outputs (completed run)

**Interfaces:**
- Consumes: all earlier helpers and `train_jepa`, `evaluate_encoder`.
- Produces:
  - `plot_validation(histories, baseline_val, path)`.
  - `plot_training_diagnostics(histories, path)`.
  - `plot_final_comparison(table, path)`.
  - `save_artifacts(output_dir, config, baseline, runs, final_results, ...) -> list[Path]`.
  - `build_summary(config, final_results, bootstrap, runtime_seconds) -> str`.
  - In `/content/text-jepa-mini-results/`: `config.json`, `metrics.json`, `training_log.csv`, `retrieval_comparison.png`, `validation_curves.png`, `training_diagnostics.png`, `summary.md`, and `text-jepa-mini-results.zip`.

- [ ] **Step 1: Set `QUICK_RUN = False` and run the main profile in Colab on T4.**

  Expected resolved config: 40,000 training groups, 200,027 pairs, batch 128, one epoch, 512 validation images (2,560 captions), 2,000 test images (10,001 captions); 1,562 optimizer steps after dropping the 91-pair partial batch. Both arms must complete. Save timings for baseline, good run, bad run, and total.

- [ ] **Step 2: Verify main run invariants.**

  Assert main pair counts for both arms are equal (`200,027`); no bad pair shares a group; the shifted control uses the same target multiset; test set has 2,000 unique groups and 10,001 queries; all metrics in `[0,1]` or MRR up to 1; no NaNs in logs or embeddings; histories contain five validation points (0 plus 4 checkpoints) per arm; plot files exist and are non-empty. Confirm baseline/good/bad test metrics are produced by identical fixed `test_captions` and labels.

- [ ] **Step 3: Generate and inspect plots and the comparison table.**

  `plot_validation` must show R@1 and R@5 by training fraction for both arms with the baseline as a horizontal reference. `plot_training_diagnostics` must show dimension-wise std and effective rank by step; loss may share the diagnostics figure. `plot_final_comparison` shows R@1/R@5 for the three models. Use clear titles/legends, no placeholder values, and honest smoke labels when smoke is active.

- [ ] **Step 4: Generate artifacts and zip; verify contents.**

  Run `save_artifacts`; assert all eight expected files exist in the zip; load `metrics.json` back and assert the three final model names and metric keys exist; read `summary.md` to confirm it includes actual numbers from this run. Do not include any fixed expected score in the summary template.

- [ ] **Step 5: Download the completed notebook and results zip from Colab to the workspace.**

  Use the browser/Colab download controls or another user-authorised route. Place the finished notebook at `text-jepa-mini.ipynb` with outputs preserved. Extract or copy artifacts to `artifacts/text-jepa-mini-results/`. Verify files exist locally and the notebook JSON still parses; run `python tools/notebook_qa.py text-jepa-mini.ipynb` again. Commit the verified notebook and artifacts with `git add text-jepa-mini.ipynb artifacts && git commit -m "feat: deliver executed text-jepa-mini Colab results"`.

### Task 7: Final verification and handoff

**Files:**
- Inspect: `text-jepa-mini.ipynb`, `artifacts/text-jepa-mini-results/*`, `summary.md`
- Update if needed: the notebook markdown conclusions or README text embedded in the notebook.

**Interfaces:**
- Consumes: completed main-run artifacts.
- Produces: a verified final response with actual metrics, plot links, limitations, and the notebook/result files presented to the user.

- [ ] **Step 1: Re-open the executed notebook state and confirm every main code cell has an execution count and no error tracebacks.**

  Use the saved notebook JSON: scan code cell outputs for `output_type == "error"`; fail if any. Confirm main results in the notebook match `metrics.json` in the extracted artifacts.

- [ ] **Step 2: Check scientific wording against numbers.**

  The plain-language summary must state what improved or worsened, report the mismatch control and baseline, avoid claiming cross-modal alignment or general intelligence, and include the random-mismatched control limitation and COCO caption provenance caveat. If the good-view model does not outperform baseline, say so explicitly and do not alter the test protocol to hide it.

- [ ] **Step 3: Verify deliverables are present and linkable.**

  Confirm `text-jepa-mini.ipynb` and `artifacts/text-jepa-mini-results/text-jepa-mini-results.zip` (or the extracted files and plots) exist locally. Present the notebook and key result image/summary to the user. Report actual smoke/main status, runtime, final metrics, and any remaining caveat.

- [ ] **Step 4: Commit final fixes.**

  `git add text-jepa-mini.ipynb artifacts docs tools && git commit -m "docs: finalize verified text-jepa-mini results"` (Do not add the pre-existing unrelated `computational-neuroscience-github-leads.md` unless the user asks.)
