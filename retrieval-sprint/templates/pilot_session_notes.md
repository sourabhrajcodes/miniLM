# Pilot session notes — restricted working template

> **Private copy only. Never commit completed notes.** This repository copy must stay blank. Before filling any field, copy this template into `<APPROVED_PRIVATE_ROOT>/plixmedia-retrieval-pilot/working/session_notes/`, an approved local store outside the repository and cloud sync. Real notes, queries, editor/project identifiers, aliases, and outcomes stay there. If you cannot save to the approved store, stop; do not type into this repository copy.
>
> This is an operator worksheet, not a validated JSONL file and not legal advice. Completed content is restricted. Transcribe only the required fields into the four JSONL tables and export anonymous aggregates only. Do not create example or invented requests to fill it.

Use after the [authorization checklist](../DOMAIN_PILOT_PLAYBOOK.md#2-authorization-and-the-private-store) is satisfied. Follow the [one-page editor ask script](../DOMAIN_PILOT_PLAYBOOK.md#1-one-page-editor-ask-script).

## Session setup — complete before the first request

| Field | Entry |
| --- | --- |
| Private authorization record reference (ID/location in register) | |
| `permission_id` | |
| `project_id` (opaque) | |
| This session’s family stays in `train` (pilot families stay in `train`) | [ ] Confirmed |
| `editor_id` (opaque) | |
| `session_id` (opaque) | |
| Operator ID (opaque) | |
| Date and local time zone | |
| Approved private data root (from authorization) | |
| Retention / deletion date or expiry (from authorization) | |
| Approved collection route: `live_search` / `log` / `live_request` | |
| Local previews permitted under the authorization? | [ ] Yes, where: ______  [ ] No |
| Rubric or manifest version, if already allocated (optional) | |

### Pre-capture checks

- [ ] The written authorization is recorded in the private register and covers this project, the evaluation use, this editor's participation, and the processing and storage locations.
- [ ] The editor has agreed to the ask; I will not collect if they have not.
- [ ] I will ask for the first request **before** exposing any search result or catalog description.
- [ ] I will not seed keywords, filters, categories, examples, spelling corrections, or preferred answers.
- [ ] This worksheet is only in the approved private store. No results, descriptions, or example queries are on screen for the editor before the wording is recorded.
- [ ] The source is authorized live work or an approved existing record. I will not synthesize, rewrite, translate, or correct a request to reach a target.

## First-request capture

Repeat one block per request, in the order requests occurred. Capture only the **first request for each distinct task**. Do not add worksheet-only fields to the JSONL tables.

### Request ___ of this session — global sequence ___

- Captured at (local time):
- `query_id` (opaque):
- `task_id` (opaque):
- `source` (`live_search` / `log` / `live_request`):
- Editor’s first request — redacted wording only:
  >
- `language` (BCP 47 tag, or `mul` for mixed):
- `intent` (goal, recorded before judging):
- `must_have` (one per line; write `[]` if none):
  -
- `exclude` (one per line; write `[]` if none):
  -
- Primary `category`, assigned **after** capture (`visual` / `camera` / `mood` / `speech` / `identifier` / `compound`):
- Category basis (dominant intent; for `compound`, name the two or more independent hard constraints):
- `used_asset_ids` (only later in-scope selections; write `[]` if none):
- Redaction check completed: [ ] Yes. No names, paths, phone numbers, URLs, or other identifying references remain in wording or IDs.
- Sensitive reference handling: [ ] Not applicable  [ ] Approved alias used consistently in catalog and request — alias register reference: ______  [ ] Task excluded because an alias would change the meaning.
- Coverage follow-up / preview needed:
- Outcome or miss note (worksheet only; does not establish absence):

For each request, confirm before moving on: the wording was recorded before results/descriptions; natural language, spelling mistakes, and code-switching were retained; intent and constraints were recorded separately before judging; and a later selection has not been graded merely because it was selected.

## Category tally

Assign the primary class from the recorded wording, intent, and constraints. Counts are 50-query pilot targets, not quotas. Keep consecutive requests even if the mix is unbalanced; do not rewrite a request to fill a cell.

| Collection label | Schema `category` | 50-query target | This session | Running total |
| --- | --- | ---: | ---: | ---: |
| Objects, subjects, and actions | `visual` | 15 | | |
| Camera movement and framing | `camera` | 8 | | |
| Mood and visual style | `mood` | 7 | | |
| Spoken or visible words | `speech` | 8 | | |
| Exact identifiers | `identifier` | 5 | | |
| Multiple constraints | `compound` | 7 | | |
| **Total** | | **50** | | |

Record the natural mix, shortages, and excluded counts separately. Never backfill a missing category with a generated or edited request.

## Skipped, excluded, and unavailable tasks

Log these here without turning them into invented query rows. Record the local sequence, what was skipped or excluded, the reason, the alias/meaning-change decision, and whether it counts toward the excluded tally.

-

## Session close and handoff

- [ ] Requests are in consecutive order; each is the first request for a distinct task, not a paraphrase or synthetic query.
- [ ] Wording, language, spelling, and code-switching were preserved after allowed redaction.
- [ ] Intent, `must_have`, and `exclude` were captured separately before any relevance judgment.
- [ ] Later in-scope selections are only in `used_asset_ids`; no selection was treated as automatic relevance.
- [ ] All identifiers are opaque. No names, paths, phone numbers, or URLs appear in fields, and redaction was actually checked before `redaction_checked` is set to `true` in JSONL.
- [ ] Every value needed for `queries.jsonl` is present; use `[]` where a list is empty. The completed note is not itself validator input.
- [ ] This note is saved only in the approved private store and was not committed, attached to a ticket/chat, or copied to a synced or unauthorized platform.
- [ ] Category counts, natural mix, shortages, and excluded counts were passed to the data owner; coverage follow-up was passed to the reviewer. A search miss was not recorded as verified absence.
- [ ] Retention/deletion action noted:

Operator (opaque ID): ____________________   Date: ____________________

Private store path where this completed note is saved: ____________________

## Restricted-data reminder

Do not paste raw queries, descriptions, identifiers, aliases, outcomes, or completed notes into Git, issue trackers, chat, or any unauthorized cloud tool. Keep them in the approved private store. Export only anonymous aggregates.
