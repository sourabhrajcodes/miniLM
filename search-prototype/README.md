# Search prototype (Checkpoint 3 / Task 4)

**Prototype only — not production-validated.** This is a small persistent search scaffold for the
text-jepa-mini / PlixMedia retrieval work. It contains **no PlixMedia data, no client data, no model
weights, and no tokenizer files**. All test assets are synthetic `TEST_ONLY` fixtures. CPU
ONNX/INT8 inference is an integration seam here, not a benchmarked production serving path.

## What is implemented

- **FastAPI** search/document API with dependency-injected encoder/service and consistent JSON errors.
- **Exact cosine retrieval**: per-client FAISS `IndexFlatIP` (auto-selected when `faiss-cpu` is
  importable) or a small exact numpy inner-product fallback when it is not. Vectors are L2-normalised.
- **SQLite** is the canonical store for asset metadata, full-precision normalized embeddings, model
  version columns, and `state_revision`. WAL and `synchronous=FULL` are enabled.
- **Version pinning**: index, metadata schema, index format, model, tokenizer, embedding dimension,
  pooling, max length, quantisation tag, and metric are compared before load/search. Mixing versions
  is rejected instead of silently scoring mismatched vectors.
- **Client scoping at the candidate level**: each client has its own physical index partition, built
  from `allowed_clients`. Search only queries the caller's partition, then re-checks metadata.
- **Generation-manifest persistence**: every build writes a fresh `index/generations/gen-.../` and
  atomically replaces `index/manifest.json` last. A stale manifest is rebuilt from SQLite on startup.
  The manifest records `built_at`, `build_reason`, `build_duration_ms`, `state_revision`, versions
  and per-partition vector IDs.
- **Encoders**: `OnnxEncoder` (ONNX Runtime `CPUExecutionProvider`, `tokenizers.Tokenizer`, mean/CLS
  pooling, optional INT8 tag) and a deterministic `HashingEncoder` for offline smoke tests.
- **Streamlit UI** with a client selector querying the API for a top-5 list of descriptions.

See [Known limitations](#known-limitations) before using this beyond a local prototype.

## Run

Python 3.10+. From `search-prototype/`:

```powershell
python -m pip install -r requirements.txt
# Optional exact FAISS backend (needs a wheel for your OS/architecture/Python):
python -m pip install -r requirements-faiss.txt
python -m uvicorn search_app.api:create_app --factory --host 127.0.0.1 --port 8000
```

In a second terminal (the selector's default labels are synthetic):

```powershell
$env:SEARCH_API_URL = "http://127.0.0.1:8000"
python -m streamlit run search_app/ui.py
```

No data is seeded automatically. Add a synthetic asset, then search:

```powershell
$headers = @{ "X-Client-ID" = "client-a" }
$body = @{ description = "TEST_ONLY synthetic fixture about lantern protocols" } | ConvertTo-Json
Invoke-RestMethod -Method Put -Uri "http://127.0.0.1:8000/v1/assets/demo-1" -Headers $headers -ContentType "application/json" -Body $body
$query = @{ query = "lantern protocols"; top_k = 5 } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/v1/search" -Headers $headers -ContentType "application/json" -Body $query
```

API docs are at `/docs`. Data defaults to `./data`; set `SEARCH_DATA_DIR` to relocate it.

## API

| Method | Path | Notes |
| --- | --- | --- |
| `GET` | `/health` | Liveness plus index/version summary. |
| `POST` | `/v1/search` | Body `{ "query": "...", "top_k": 5 }` (`top_k` 1–50, default 5). Client from `X-Client-ID` header or `?client_id=...`; conflicting/missing identity → 400. |
| `PUT` | `/v1/assets/{asset_id}` | Upsert for the caller. Body `{ "description": "...", "allowed_clients": ["client-a", "client-b"], "state": "active" }`; scope/state optional. Updates increment `version`; archived assets stay stored but leave the index. Returns `{asset, index}`. |
| `DELETE` | `/v1/assets/{asset_id}` | Owner-only hard delete from SQLite and all affected index partitions. Missing/not-owned → 404. Returns `{deleted, asset_id, client_id, index}`. |
| `POST` | `/v1/index/rebuild` | Global maintenance: re-embeds all stored descriptions with the active encoder, increments `state_revision`, rebuilds generations, returns status. If `SEARCH_ADMIN_TOKEN` is set, requires matching `X-Admin-Token`; otherwise open. |
| `GET` | `/v1/index/status` | Public manifest summary (no client IDs or vectors). |

Search also accepts optional assertion headers `X-Model-Version`, `X-Tokenizer-Version`, and
`X-Index-Version`. Any mismatch with the active index → **409** `version_mismatch` before encoding.
Other errors use `{ "detail": "...", "code": "..." }`: 400 `invalid_input`, 404 `asset_not_found`,
403 `forbidden`, 409 `version_mismatch`, 503 `encoder_dependency_missing`, 500 persistence/encoder
errors. Invalid JSON/schema returns FastAPI's 422.

### Asset metadata

SQLite `assets` stores `vector_id`, `client_id` (owner), `asset_id`, `description`,
`allowed_clients` (JSON list, always contains the owner; defaults to `[owner]`), `version`, `state`
(`active`/`archived`), normalized `embedding` BLOB, `embedding_dim`, `model_version`,
`tokenizer_version`, and timestamps. `(client_id, asset_id)` is unique. `state_revision` is in `meta`.
A shared asset appears once in each allowed client's partition; deleting it removes every copy.

## Versions and persistence

The pinned identity is `schema_version`, `index_format_version`, `index_version`, `model_version`,
`tokenizer_version`, `embedding_dim`, `pooling`, `max_length`, `quantization`, and `metric`
(`cosine`). It is stored in both SQLite and the manifest. On startup an incompatible manifest or
SQLite identity raises `VersionMismatchError` (HTTP 409 if reached through the API) listing every
differing field; no vectors are mixed. Asset rows also carry model/tokenizer/dimension fields and
are checked before indexing and after candidate retrieval.

Changing any pinned field is an explicit migration, and **no migration tool is included**: point
`SEARCH_DATA_DIR` at a new empty directory (or remove the prototype's old data directory yourself).
The rebuild endpoint only re-embeds under the already-loaded, matching versions. Switching between
the numpy fallback and FAISS with the same version identity is safe: the next startup rebuilds from
SQLite's normalized vectors and records `startup_rebuild`.

SQLite is canonical. Upsert/delete commit metadata + `state_revision` first, then the service builds
a new generation, fsyncs partition files, writes the manifest to a temp file, fsyncs, and calls
`os.replace`. The previous generation is untouched until that switch, and is removed afterward.
If commit succeeds but publishing fails, the call raises `persistence_error` although SQLite already
committed; the service marks itself dirty and retries the build on the next operation. A restart
compares manifest and SQLite revisions/partitions and rebuilds from SQLite if they disagree. This is
atomic-enough for a single-process prototype, not a distributed transaction: directory-entry fsync
is not portable, and concurrent processes are not supported.

## Encoder configuration

With no `SEARCH_ONNX_MODEL`, the app uses `HashingEncoder` (default 64 dims). It is deterministic
feature hashing for plumbing tests, **not a semantic or production encoder**.

| Environment variable | Meaning |
| --- | --- |
| `SEARCH_DATA_DIR` | SQLite + index generations directory (default `data`). |
| `SEARCH_INDEX_VERSION` | Pinned index version string (default `searchprototype-index-v1`). |
| `SEARCH_INDEX_BACKEND` | `auto` (FAISS when available, else numpy) or `faiss`. `numpy` is fallback-only. |
| `SEARCH_ONNX_MODEL`, `SEARCH_TOKENIZER_JSON` | Paths to an ONNX graph and Hugging Face `tokenizer.json`; both required for ONNX. |
| `SEARCH_MODEL_VERSION`, `SEARCH_TOKENIZER_VERSION` | Pinned version strings. For ONNX they default to file stems; set them explicitly. |
| `SEARCH_POOLING`, `SEARCH_MAX_LENGTH` | `mean` (masked) or `cls`; token limit (defaults `mean`, `128`). |
| `SEARCH_QUANTIZATION` | `fp32` or `int8`. `int8` tags/records an **externally quantised** ONNX artifact loaded through the CPU provider; no quantisation is performed here. |
| `SEARCH_HASH_DIM` | Hashing fallback dimension (default 64); ignored when ONNX is configured. |
| `SEARCH_ADMIN_TOKEN` | Optional rebuild endpoint token. Unset means rebuild is open. |
| `SEARCH_CLIENTS`, `SEARCH_API_URL` | UI selector choices (synthetic default `client-a,client-b`) and API base URL. |

`OnnxEncoder` supports ONNX inputs named `input_ids`, optional `attention_mask` and
`token_type_ids`, and takes the first output (or `output_name`): `[batch, seq, hidden]` is pooled,
`[batch, hidden]` is accepted as already pooled. Missing `onnxruntime`/`tokenizers` raises a
`503 encoder_dependency_missing`-style error, missing files raise `EncoderError`; no weights or
tokenizer are downloaded or shipped. **CPU ONNX and INT8 weight files are not included.**

## Tests

Tests are offline and use synthetic fixtures only. Run from `search-prototype/`:

```powershell
python -m unittest discover -s tests -t . -v
# or, if pytest is installed: python -m pytest -q
```

Core tests need only numpy and run with the numpy fallback when FAISS is absent. API tests use
`fastapi.testclient.TestClient` and are skipped cleanly if FastAPI or httpx is not installed.
Disposable directories live under `tests/_artifacts/` and are removed by passing tests.

Coverage: save/reload top-5 IDs and scores; reload via a new service without rebuilding; duration
and revision recorded by rebuild; deletion removes SQLite rows/results and persists; upsert versions,
scope and archived state; candidate-level isolation with identical vectors for many competing
clients; shared-scope behavior; model/tokenizer/index/dimension/max-length mismatch rejection;
manifest-loss recovery from SQLite; encoder fallback errors and determinism; API CRUD, identity
precedence, top-5 default, isolation, version-header 409s, optional admin token, and API restart.

## Known limitations

- Prototype-grade and **not production-validated**. No real ONNX/INT8 model or tokenizer was
  supplied, so no real-model accuracy, latency, or memory claim is made. The ONNX inference path
  needs validation with the intended text-jepa-mini ONNX artifact, pooling choice and tokenizer.
- FAISS is used only when `faiss-cpu` imports; the numpy fallback is exact cosine but scans a whole
  client partition and is intended for small test sets. If `faiss-cpu` is unavailable, that path is
  not runtime-exercised by the suite (the suite covers the active backend).
- `X-Client-ID` (and `X-Admin-Token` when enabled) is caller-asserted, not authentication. There is
  no user auth, TLS, rate limiting, audit log, quota or tenant provisioning; never expose the
  prototype API/rebuild endpoint publicly as-is. A caller can choose any valid client ID or share
  assets with any other valid client ID. Use a trusted gateway that sets identity.
- Single-process locking via `RLock`; no cross-process/worker coordination. Mutations rebuild all
  partitions from SQLite and are O(total assets) per write; embeddings are duplicated in SQLite and
  index files. At larger scale this needs incremental index maintenance, compaction, fsync of
  directories/journal, and operational tooling.
- No version-migration tool, embedding backfill, sharding, hybrid/BM25 retrieval, reranker,
  pagination, relevance thresholds, or evaluation pipeline. All returned scores are exact cosine
  similarities, including low/negative ones.
- ONNX support is limited to the common three-input text encoder graph and outputs described
  above; models needing `position_ids` or other inputs are rejected. The `int8` setting is metadata
  only; the graph must already be quantised. Mean pooling assumes token-level hidden states.
- The Streamlit UI is a single-query demo with no editing/admin screens and no automated UI test.
