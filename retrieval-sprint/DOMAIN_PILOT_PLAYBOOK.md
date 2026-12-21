# PlixMedia domain retrieval pilot: operator playbook

**Real records stay in an approved private store and never in this repository.** This playbook and the blank templates may be versioned. Completed notes, authorization records, identifying mappings, aliases, real queries, descriptions, media/previews, judgments, indexes, embeddings, traces, and raw results must not be committed. Export anonymous aggregates only.

This is an operator's translation of the [kit README](kit/README.md). It introduces no new statistical or legal gates; if this summary and a source differ, the source wins. The kit's budgets are proposed engineering budgets to freeze before measurement, not results. The authorization template is an operator record, not a legal document or legal advice.

The ten-day sprint has two concurrent tracks: engineering benchmarks start immediately; the real-data pilot starts **only after written authorization**. This playbook covers the private-data operator path. Its target is a human-judged **50-query pilot using two eligible train project families and two editors**, with **500 descriptions**. The complete 500-query benchmark is a later milestone.

## 1. One-page editor ask script

_Confirm authorization first; work only with an authorized project and editor. Print this section or copy it to an approved private note; never fill it in the repository. Quoted lines are what you say._

**Open — before any results or descriptions**

- Have a blank private copy of [pilot_session_notes.md](templates/pilot_session_notes.md) ready. Do not show results, catalog descriptions, example queries, or a category list.
- “We’re checking whether PlixMedia search finds usable shots for real editing work. I’ll note your first search, then you can search as usual. May I ask again when you start a different task?”
- If the editor has not agreed or scope is unclear, stop.

**Ask, then record immediately**

“For the task you’re working on now, what would you type into search right now?”

- Write the first request exactly as spoken, then redact before saving. Do not suggest keywords, filters, categories, examples, or spellings; do not correct grammar or code-switching. Keep natural language, spelling mistakes, and Hinglish. Capture misses and failed searches.
- Take one first request per distinct task. Never generate a query from a description; later in-scope selections are not automatic relevance grades.
- Replace a sensitive reference with an approved alias used consistently in catalog and searches, or exclude the task if the meaning would change. Keep aliases in the restricted register. Do not use names, paths, phone numbers, or URLs as identifiers.

**After the wording is fixed**

“What are you trying to find, and what must the shot include or avoid?”

- Record intent, `must_have`, and `exclude` separately before judging. Assign one category after capture: `visual`, `camera`, `mood`, `speech`, `identifier`, or `compound` (two or more independent hard constraints; otherwise the dominant intent). Never rewrite or synthesize a request to hit counts.
- Record language (BCP 47 or `mul`), `source`, opaque IDs, `permission_id`, and split `train`; use `[]` if empty. Set `redaction_checked` to `true` only after checking. Save only in the approved private store; later results must not change wording or intent.

**Close**

“Thank you. These notes stay in [approved private location]. May I come back for another first request when you begin a different task?”

- Log skipped or excluded tasks and reasons; report shortages. Do not invent requests to fill gaps.

## 2. Authorization and the private store

Do not collect a real request, description, or selection until the following is true. Copy [authorization_record.template.md](templates/authorization_record.template.md) into the restricted authorization register and complete it there; the committed template stays blank. Only recorded written approvals authorize work.

### Authorization checklist

- [ ] **Who approved:** written authorization is recorded from **PlixMedia** and the **relevant content owner(s)** for both projects. Record each name or role, date, and evidence reference. If one party covers both projects, say so.
- [ ] **What is approved:** use of **two real editing projects** and **genuine editor search requests** for this retrieval evaluation. Link the `permission_id` used in the tables to this approved scope.
- [ ] **Evaluation and training rights:** record these separately. Do not treat evaluation permission as training permission; training requires an explicit grant.
- [ ] **People and platforms:** allowable users and permitted platforms/tools are stated.
- [ ] **Where:** both **processing locations** and **storage locations** are explicitly defined. The operator's working store is a local, approved private location outside the repository and cloud sync.
- [ ] **Previews:** whether local previews are allowed, and where they may be accessed. If not allowed, do not use them.
- [ ] **Expiry and deletion:** the expiry/review date and deletion procedure are recorded, including how restricted derived artifacts are handled.
- [ ] **Separate restricted register:** permissions and identifying mappings, including any approved alias map, stay separate from the evaluation tables. Never use paths, phone numbers, URLs, or names as record identifiers.

This checklist is not legal advice and does not decide whether an authorization is legally sufficient. Missing or unclear scope stays a blocker; ask the named authorizers rather than inferring permission.

### Approved local private data layout

After authorization, create an approved local root outside `research line`, Git, and cloud-synced folders. Use this suggested layout consistently (labels in angle brackets are placeholders):

```text
<APPROVED_PRIVATE_ROOT>/
└── plixmedia-retrieval-pilot/
    ├── authorization/                  # restricted register; not the evaluation gallery
    │   ├── authorization_record_<record_id>.md
    │   ├── evidence_pointers.md        # where the written approvals live
    │   └── alias_register.md           # only if approved aliases are needed
    ├── data/                           # validator target; four UTF-8 JSONL tables
    │   ├── queries.jsonl
    │   ├── assets.jsonl
    │   ├── judgments.jsonl
    │   └── coverage.jsonl
    ├── manifests/
    │   ├── assignment_<version>.json
    │   ├── index_manifest_<version>.json
    │   ├── pool_manifest_<version>.json
    │   └── rubric_<version>.md
    ├── working/
    │   ├── session_notes/
    │   ├── timing_log.md
    │   ├── blind_rating_batches/
    │   └── adjudication/
    ├── previews/                       # only if authorized; otherwise do not create/use
    └── reports/                        # restricted evidence; anonymous aggregates only leave
```

Copy `retrieval-sprint/kit/empty/` into the private `data/` directory. Do not put real rows in the repository copy. The authorization register, footage, aliases, source mappings, and completed session notes are restricted; derived indexes, embeddings, traces, and judgments are restricted too.

From `retrieval-sprint/kit/`, install and check the kit before opening sensitive records:

```text
python -m pip install "jsonschema>=4.18,<5"
python test_kit.py
python validate.py empty
```

After authorized collection begins, run the structural validator against the private directory:

```text
python validate.py "<APPROVED_PRIVATE_ROOT>/plixmedia-retrieval-pilot/data"
python validate.py "<APPROVED_PRIVATE_ROOT>/plixmedia-retrieval-pilot/data" --complete
```

Use the matching file for each record, one UTF-8 JSON object per line, with all required fields. Use `[]` or an empty transcript where appropriate; the schema does not allow extra fields. The `--complete` option adds checks for final ratings and coverage. The validator cannot verify consent, redaction, pool depth, rater independence, duplicate detection, or statistical gates; passing it is not permission or evidence that those checks were done.

## 3. Sprint sequence

The plan's ten-day clock is below. Keep the lanes concurrent, but let no real-domain work start before the written authorization is recorded. The engineering lane is summarized here for sequencing; its benchmark details stay in the plan and kit.

| Day | Engineering — start immediately | PlixMedia — permission dependent |
| --- | --- | --- |
| 1 | Freeze checkpoints, manifests, and gates | Obtain authorization and recruit two editors |
| 2 | Build shared embedding and retrieval interface | Inventory two project families |
| 3 | Run matched T4 benchmarks | Collect first 10 genuine searches |
| 4 | Run CPU and indexing benchmarks | Prepare first 100 descriptions |
| 5 | Implement BM25 and fixed RRF fusion | Reach 25 queries and 250 descriptions |
| 6 | Validate fusion on COCO validation | Reach 50 queries and 500 descriptions |
| 7 | Run frozen COCO confirmation comparisons | Generate blinded judgment pools |
| 8 | Implement evaluation and agreement metrics | Independently annotate overlapping samples |
| 9 | Build hard-negative mining pipeline | Adjudicate disagreements and audit missing assets |
| 10 | Produce decision report and reproducibility tests | Evaluate pilot and estimate full collection effort |

**Sprint completion target:** a functioning retrieval prototype, matched benchmark results, and, if access arrives in time, a human-judged 50-query pilot. The complete 500-query benchmark is a subsequent milestone. The earlier counts in the plan (10 queries, 100 descriptions, 25/250) are progress checkpoints, not reasons to invent rows. The paired **50 genuine queries + 500 descriptions** input gate opens pool and judgment work.

## 4. Run the two-editor, two-project pilot

### Scope and assignments

1. Freeze **two eligible train project families** before scoring. Use one `project_id` per independent family and group related jobs by client/campaign, reused footage, derivative edits, shared searches, and near duplicates before assigning splits. Neither pilot family goes to dev or test.
2. For a simple two-editor/two-project pairing, assign one editor to each authorized family. Both editors follow the same ask. Record actual query counts by editor and family; do not relabel one editor's work or imply broader coverage than you have.
3. In each family, target about **250 distinct usable shots** and **25 independent tasks**. The pair therefore targets **50 first-request queries** and **500 descriptions**. Capture consecutive requests from live work or existing approved records; do not cherry-pick only convenient tasks or rewrite the wording to fit a category cell.
4. Stay inside the authorized search scope. Search only assets that the editor could actually use. If access varies, keep a separate private allowlist per query and prefilter every arm, including mining. Never mix access scopes. If fewer families exist, report actual counts and limit conclusions.
5. The full collection design (20 families, 10/4/6 train/dev/test families, 250/100/150 queries and 2,500/1,000/1,500 descriptions) is not this pilot. Pilot families stay in train, and the plan's production gate remains a later locked-domain decision.

### Capture genuine requests first

- Use only live work with authorized editors or existing approved records. For live work, ask “What would you type into search right now?” **before exposing search results or catalog descriptions**. Take the first search for each distinct task.
- Retain failed searches, natural language, spelling mistakes, Hinglish, and code-switching. Preserve only redacted wording. If a sensitive reference is replaced, use a stable approved alias in both the catalog and the searches; if that changes the meaning, exclude the task. Log excluded counts.
- Record intent, `must_have`, and `exclude` separately before judging. Record later selections only when in scope and only in `used_asset_ids`; never treat a selection as an automatic relevance grade.
- Never generate queries from existing descriptions and call them real. Do not paraphrase, translate, correct, or invent a request to reach a count.
- Transcribe the required schema fields into `queries.jsonl`. A completed worksheet in [pilot_session_notes.md](templates/pilot_session_notes.md) is a private working aid, not validator input.

### Six query categories for the 50-query pilot

Assign **one primary class after capture**. A `compound` query has two or more independent hard constraints; otherwise choose the dominant intent. These are collection targets for a consecutive pilot; preserve and report the natural distribution separately.

| Collection label | Schema `category` | 50-query pilot target | Full-dataset target |
| --- | --- | ---: | ---: |
| Objects, subjects, and actions | `visual` | 15 | 150 |
| Camera movement and framing | `camera` | 8 | 75 |
| Mood and visual style | `mood` | 7 | 75 |
| Spoken or visible words | `speech` | 8 | 75 |
| Exact identifiers | `identifier` | 5 | 50 |
| Multiple constraints | `compound` | 7 | 75 |
| **Total** | | **50** | **500** |

Keep the pilot requests consecutive even if the mix is unbalanced. Log the natural mix, shortages, and excluded counts. Do not rewrite requests to fill cells; the larger-sample seeded draw within strata is not a pilot fix-up step.

### Inventory shots and prepare 500 descriptions

- Inventory shots **before examining query text**. Sample across shoots and dates in proportion to inventory with a fixed seed, avoiding adjacent duplicates. Keep one coherent shot per asset, with `[start_ms,end_ms)` relative to its source and a unique duplicate-family ID for singletons; for stills use the intended display duration.
- Write one description per coherent shot in 1–2 factual sentences covering visible subjects, actions, setting, camera movement, lighting, legible text, and approved searchable aliases. Use consistent tags and approved short transcript snippets. Record language as a BCP 47 tag or `mul`, and log time spent per asset.
- A separate editor, or an existing catalog, supplies descriptions **without looking at the queries**. Record the allowed `description_source` value. Do not force a chosen shot into the gallery after sampling. Use the [records schema](kit/records.schema.json) for every required `assets.jsonl` field.

### Gate: 50 queries and 500 descriptions

Before generating blinded judgment pools, check both halves of the gate:

- [ ] **50 genuine captured queries**, two eligible train families, two editors, and first requests for distinct tasks; all redacted, consecutive capture documented, and actual mix/shortages/exclusions reported against targets `15/8/7/8/5/7`. No synthetic backfill.
- [ ] **500 descriptions** for two families of about 250 distinct usable shots each, written independently of query wording, with per-asset description time logged and the required source recorded.
- [ ] Permission IDs, `train` split, and access scopes are correct for every included asset and query; excluded/unavailable tasks are reported rather than hidden.
- [ ] Versioned private manifests are frozen with hashes. These inputs must not be replaced by generated text to make the count appear complete.

At retrieval handoff use **only query text** for retrieval. Every arm indexes the same string formed by joining nonempty description, space-joined tags, transcript, and orientation with a single space, in that order. Never index judgments, intent notes, editor/session/project IDs, selected assets, timestamps, or permissions. Log token truncation by model and freeze the versioned manifest locally.

## 5. Blind review, double annotation, and coverage

### Build the pool and calibrate

- Build a private pool manifest with `query_id`, `asset_id`, contributing systems and ranks, random seed, and manifest version. Pool the top five from BM25, MiniLM, the native Qwen arm, and both corresponding hybrids, plus in-scope selected assets and two random unused eligible assets; deduplicate by asset ID. At 50 queries this is at most 1,350 pairs plus selections before overlap. Blind order and hide provenance.
- Use local previews only when allowed. Text-only judgments measure description match only. If a constraint cannot be verified, request a preview or mark the task unresolved outside scoring; do not silently treat it as a negative.
- Calibrate on **30 train pairs**, then rerate those pairs under the frozen rubric. Record `stage`, `grade`, `reason`, `rater_id`, and `rubric_version` in `judgments.jsonl`, using the schema's values.
- Grades: **3** = ready to insert; **2** = usable with trim or crop; **1** = related but unusable; **0** = unrelated, excluded, or violates a hard requirement. Grades 2–3 are relevant. Multiple positives are allowed.

### Double annotation and agreement

- Independently double-rate a **random 20% of pairs, stratified by project and intent, at least 100 overlapping pairs when available**. Keep original blind ratings and calculate agreement **before adjudication**.
- Require linear-weighted Cohen's κ **≥ 0.70** and binary agreement **≥ 85%**. Use labels `[0,1,2,3]` with weight `|i-j|/3`; an undefined kappa is inconclusive.
- Resolve differences with the requesting editor. Record one final row even when ratings were unanimous or only one rating exists, while retaining the original blind rows. If agreement fails, revise the rubric and rerate the affected rows.
- Record annotation time on the first ten queries. Do not convert a pool miss into a negative or an absent asset.

### Coverage statuses

Coverage is per query. Add one `coverage.jsonl` record for each query using the schema's reviewer ID and evidence.

| `status` | What can support it | Evidence / rule |
| --- | --- | --- |
| `answerable` | A graded relevant hit establishes answerability. | Use `graded_hit`; the hit must actually be graded. |
| `verified_absent` | Only a full eligible-catalog check can establish verified absence. | Use `catalog_audit`; a missed search or pool is not enough. |
| `unresolved` | Any other miss, or a task affected by unavailable previews or insufficient verification. | Use `pool_only` for a pool-only miss; report the unresolved count rather than dropping it. |

Never assume an unjudged pair is negative. Report each count, including editorial tasks lost to unavailable previews.

### Report and decide

- Evaluate quality on the same answerable set and report raw hit counts over **all** requests too. The kit's reporting measures are Success@1, Success@5, and pooled nDCG@5 (gains `0,0,1,3`; discount `log2(rank+1)`). A forced top five cannot establish abstention performance. Re-pool and blind-judge new top-five entries before comparing a new system.
- Keep the conclusion within the pilot: this is evidence from two train families, not a locked-test production result. **Do not train or tune on the pilot.** A pilot alone never triggers tuning.
- Preserve the original replication failure and its decision record. Keep the hard-negative mining work as pipeline prototyping/test only until the plan's separate training permissions and gates are met.

## 6. Artifacts the team must produce

### Sprint deliverables named in the plan

Record actual status and evidence in `sprint_decision.md`; do not mark an item complete because its file exists.

| Artifact | Required content |
| --- | --- |
| `checkpoint1_decision.md` | Frozen replication failure and model selection |
| `benchmark_config.yaml` | Hardware, revisions, seeds, and gates |
| `benchmark_latency.py` | Reproducible timing harness |
| `latency_results.csv` | Raw measurements and costs |
| `hybrid_eval.py` | BM25, dense, and RRF comparisons |
| `hybrid_results.json` | Metrics, paired intervals, and gates |
| `annotation_pool.py` | Blinded candidate generation |
| `domain_eval.py` | Success@K, nDCG, and agreement |
| `mine_negatives.py` | Training-only verified candidate export |
| `sprint_decision.md` | Evidence-based promotion decisions |

The kit supplies the schema, empty tables, validator, fusion reference, and timing protocol; it does not supply model results, real data, or a completed authorization. The complete 500-query benchmark remains later work.

### Restricted pilot artifacts (approved private store only)

| Artifact | Location in the suggested store | Purpose |
| --- | --- | --- |
| Completed authorization record, written-approval pointers, restricted mappings/aliases | `authorization/` | Preflight; never commit or copy into the evaluation gallery |
| Completed session notes | `working/session_notes/` | Capture provenance and shortages; not validator input |
| `queries.jsonl`, `assets.jsonl`, `judgments.jsonl`, `coverage.jsonl` | `data/` | The four schema-valid tables |
| Frozen assignment, index/rubric, and pool manifests with hashes; blind batches and original blind ratings | `manifests/`, `working/` | Reproducibility and provenance; pool seed/version and contributors |
| Description timing log and annotation-time log (first ten queries) | `working/` | Effort estimate for full collection |
| Coverage audit evidence and adjudication records | `working/` | Support statuses and the single final judgment rows |
| Evaluation evidence and the effort estimate for full collection | `reports/` | Feed `sprint_decision.md`; release only anonymous aggregates |

Blank versions of [pilot_session_notes.md](templates/pilot_session_notes.md) and [authorization_record.template.md](templates/authorization_record.template.md) are safe to keep in Git. Filled copies are restricted records and must never be committed. Do not create fake real-domain examples to demonstrate either template or the tables.

