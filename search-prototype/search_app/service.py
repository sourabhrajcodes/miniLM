"""Canonical SQLite metadata + generation-manifested, per-client exact vector indexes."""

from __future__ import annotations

import hashlib, json, os, re, shutil, sqlite3, threading, time, uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np

from .config import DEFAULT_INDEX_VERSION, INDEX_FORMAT_VERSION, METADATA_SCHEMA_VERSION, METRIC
from .encoder import Encoder
from .errors import (AssetNotFoundError, ConfigError, EncoderError, InvalidInputError,
                     PersistenceError, SearchError, VersionMismatchError)
from .vector_index import ClientIndex, resolve_backend

_CLIENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_ASSET_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")
_GENERATION_RE = re.compile(r"^gen-r[0-9]{12}-[0-9a-f]{10}$")
_IDENTITY_KEYS = ("schema_version", "index_format_version", "index_version", "model_version",
                  "tokenizer_version", "embedding_dim", "pooling", "max_length", "quantization", "metric")
_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS assets (
    vector_id INTEGER PRIMARY KEY AUTOINCREMENT, client_id TEXT NOT NULL, asset_id TEXT NOT NULL,
    description TEXT NOT NULL, allowed_clients TEXT NOT NULL, version INTEGER NOT NULL,
    state TEXT NOT NULL CHECK (state IN ('active', 'archived')), embedding BLOB NOT NULL,
    embedding_dim INTEGER NOT NULL, model_version TEXT NOT NULL, tokenizer_version TEXT NOT NULL,
    created_at TEXT NOT NULL, updated_at TEXT NOT NULL, UNIQUE (client_id, asset_id)
);
CREATE INDEX IF NOT EXISTS idx_assets_client ON assets (client_id);
"""


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def validate_client_id(value: Any) -> str:
    if not isinstance(value, str) or not _CLIENT_RE.fullmatch(value):
        raise InvalidInputError("client_id must match [A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
    return value


def validate_asset_id(value: Any) -> str:
    if not isinstance(value, str) or not _ASSET_RE.fullmatch(value):
        raise InvalidInputError("asset_id must match [A-Za-z0-9][A-Za-z0-9_.:-]{0,127}")
    return value


def _clean_text(value: Any, what: str, limit: int) -> str:
    if not isinstance(value, str): raise InvalidInputError(f"{what} must be a string")
    text = value.strip()
    if not text: raise InvalidInputError(f"{what} must not be blank")
    if len(text) > limit: raise InvalidInputError(f"{what} must be at most {limit} characters")
    return text


def _normalize_allowed(owner: str, allowed_clients: Any) -> list[str]:
    if isinstance(allowed_clients, (str, bytes)):
        raise InvalidInputError("allowed_clients must be a list of client ids")
    try:
        raw = list(allowed_clients)
    except TypeError as exc:
        raise InvalidInputError("allowed_clients must be a list of client ids") from exc
    if not raw or len(raw) > 100: raise InvalidInputError("allowed_clients must contain 1 to 100 client ids")
    allowed = sorted({validate_client_id(item) for item in raw})
    if owner not in allowed: raise InvalidInputError("allowed_clients must include the owning client_id")
    return allowed


def _allowed_list(raw: Any, label: str) -> list[str]:
    try:
        value = json.loads(raw)
    except (TypeError, json.JSONDecodeError) as exc:
        raise PersistenceError(f"allowed_clients metadata for {label} is corrupt") from exc
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise PersistenceError(f"allowed_clients metadata for {label} must be a list of strings")
    return value


def _unit_rows(raw: Any, rows: int, dim: int, label: str) -> np.ndarray:
    """Validate encoder output and L2-normalise again, so stored/query vectors use cosine."""
    try:
        array = np.asarray(raw, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise EncoderError(f"{label} encoder output is not a float matrix: {exc}") from exc
    if array.shape != (rows, dim) or not np.all(np.isfinite(array)):
        raise EncoderError(f"{label} encoder output must be finite with shape ({rows}, {dim}); got {array.shape}")
    if rows == 0: return np.ascontiguousarray(array, dtype=np.float32)
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    if np.any(norms <= 1e-12): raise EncoderError(f"{label} encoder returned a zero-norm vector")
    return np.ascontiguousarray(array / norms, dtype=np.float32)


def _unpack_embedding(blob: Any, dim: int, label: str) -> np.ndarray:
    if not isinstance(blob, (bytes, bytearray, memoryview)) or len(blob) != dim * 4:
        raise PersistenceError(f"Stored embedding for {label} is corrupt or has the wrong dimension")
    vector = np.frombuffer(blob, dtype=np.float32).copy()
    if not np.all(np.isfinite(vector)) or abs(float(np.linalg.norm(vector)) - 1.0) > 1e-3:
        raise PersistenceError(f"Stored embedding for {label} is non-finite or not unit-normalised")
    return np.ascontiguousarray(vector, dtype=np.float32)


class SearchService:
    """Single-process prototype. SQLite is canonical; index generations are rebuildable."""

    def __init__(self, data_dir: str | Path, encoder: Encoder, *, index_version: str = DEFAULT_INDEX_VERSION,
                 default_top_k: int = 5, max_top_k: int = 50, backend: str = "auto"):
        self.encoder, self._identity = encoder, self._build_identity(encoder, index_version)
        if type(default_top_k) is not int or type(max_top_k) is not int:
            raise ConfigError("top_k limits must be integers")
        if default_top_k < 1 or max_top_k < default_top_k: raise ConfigError("Require 1 <= default_top_k <= max_top_k")
        self.default_top_k, self.max_top_k, self.backend = default_top_k, max_top_k, resolve_backend(backend)
        self.data_dir = Path(data_dir)
        self.index_dir, self.generations_dir = self.data_dir / "index", self.data_dir / "index" / "generations"
        self.manifest_path, self.db_path = self.index_dir / "manifest.json", self.data_dir / "metadata.sqlite3"
        self._lock = threading.RLock()
        self._manifest: dict[str, Any] | None = None
        self._indexes: dict[str, ClientIndex] = {}
        self._revision = 0
        self._needs_rebuild = True
        self._initialize()

    @staticmethod
    def _build_identity(encoder: Encoder, index_version: str) -> dict[str, Any]:
        if not isinstance(index_version, str) or not index_version.strip():
            raise ConfigError("index_version must be a non-empty string")
        try:
            identity = {"schema_version": METADATA_SCHEMA_VERSION, "index_format_version": INDEX_FORMAT_VERSION,
                        "index_version": index_version, "model_version": encoder.model_version,
                        "tokenizer_version": encoder.tokenizer_version, "embedding_dim": int(encoder.embedding_dim),
                        "pooling": encoder.pooling, "max_length": int(encoder.max_length),
                        "quantization": encoder.quantization, "metric": METRIC}
        except (AttributeError, TypeError, ValueError) as exc:
            raise ConfigError(f"Encoder lacks required version/dimension attributes: {exc}") from exc
        for key in ("model_version", "tokenizer_version", "pooling", "quantization"):
            if not isinstance(identity[key], str) or not identity[key]: raise ConfigError(f"Encoder {key} must be non-empty")
        if identity["embedding_dim"] < 1 or identity["max_length"] < 1:
            raise ConfigError("Encoder embedding_dim and max_length must be positive integers")
        return identity

    # ---------- connections, validation and persistence ----------

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path, timeout=10.0, isolation_level=None)
        connection.row_factory = sqlite3.Row
        for pragma in ("PRAGMA journal_mode=WAL", "PRAGMA synchronous=FULL", "PRAGMA busy_timeout=10000"):
            connection.execute(pragma)
        return connection

    @contextmanager
    def _db(self) -> Iterator[sqlite3.Connection]:
        connection = self._connect()
        try:
            yield connection
        finally:
            connection.close()

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            yield connection
            connection.execute("COMMIT")
        except BaseException:
            if connection.in_transaction: connection.execute("ROLLBACK")
            raise
        finally:
            connection.close()

    @staticmethod
    def _set_revision(connection: sqlite3.Connection, revision: int) -> None:
        connection.execute("UPDATE meta SET value=? WHERE key='state_revision'", (str(revision),))

    def _read_manifest(self) -> dict[str, Any]:
        try:
            data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise PersistenceError(f"Index manifest is unreadable: {exc}. Fix or remove it explicitly.") from exc
        if not isinstance(data, dict): raise PersistenceError("Index manifest must be a JSON object")
        return data

    def _assert_compatible(self, stored: dict[str, Any], subject: str) -> None:
        differences = [f"{key}: stored={stored.get(key)!r}, active={self._identity[key]!r}"
                       for key in _IDENTITY_KEYS if stored.get(key) != self._identity[key]]
        if differences:
            raise VersionMismatchError(
                f"Incompatible {subject}: " + "; ".join(differences)
                + ". Refusing to mix embeddings/index versions. Use matching model, tokenizer, index settings "
                "and embedding dimension; changing versions requires migrating/rebuilding into a new data directory."
            )

    def _initialize(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        manifest = None
        if self.manifest_path.exists():
            manifest = self._read_manifest()
            self._assert_compatible(manifest, "persisted index manifest")
        with self._db() as connection:
            connection.executescript(_SCHEMA)
            row = connection.execute("SELECT value FROM meta WHERE key='identity'").fetchone()
            fresh = row is None
            if fresh:
                if connection.execute("SELECT COUNT(*) FROM assets").fetchone()[0]:
                    raise PersistenceError("SQLite contains assets but no encoder/index identity metadata")
                with self._write() as writer:
                    writer.execute("INSERT INTO meta VALUES ('identity', ?)", (json.dumps(self._identity, sort_keys=True),))
                    writer.execute("INSERT INTO meta VALUES ('state_revision', '0')")
            else:
                try:
                    stored = json.loads(row["value"])
                except (TypeError, json.JSONDecodeError) as exc:
                    raise PersistenceError("SQLite identity metadata is unreadable") from exc
                if not isinstance(stored, dict): raise PersistenceError("SQLite identity metadata must be an object")
                self._assert_compatible(stored, "SQLite index identity")
            revision_row = connection.execute("SELECT value FROM meta WHERE key='state_revision'").fetchone()
            if revision_row is None:
                with self._write() as writer:
                    writer.execute("INSERT INTO meta VALUES ('state_revision', '0')")
                self._revision = 0
            else:
                try:
                    self._revision = int(revision_row["value"])
                except (TypeError, ValueError) as exc:
                    raise PersistenceError("SQLite state_revision is corrupt") from exc
        if manifest is not None and self._try_load(manifest): return
        self._rebuild("initial" if fresh else "startup_rebuild")

    def _expected_partitions(self) -> dict[str, list[int]]:
        partitions: dict[str, list[int]] = {}
        with self._db() as connection:
            rows = connection.execute(
                "SELECT vector_id, allowed_clients, embedding_dim, model_version, tokenizer_version "
                "FROM assets WHERE state='active' ORDER BY vector_id").fetchall()
        for row in rows:
            self._check_row_versions(row)
            for client_id in _allowed_list(row["allowed_clients"], f"asset {row['vector_id']}"):
                partitions.setdefault(client_id, []).append(int(row["vector_id"]))
        return partitions

    def _try_load(self, manifest: dict[str, Any]) -> bool:
        """Accept a generation only if it matches canonical SQLite state; otherwise rebuild."""
        try:
            if manifest.get("backend") != self.backend or manifest.get("state_revision") != self._revision:
                return False
            generation = manifest.get("generation")
            if not isinstance(generation, str) or not _GENERATION_RE.fullmatch(generation): return False
            generation_dir = self.generations_dir / generation
            raw_partitions, expected = manifest.get("partitions"), self._expected_partitions()
            if not generation_dir.is_dir() or not isinstance(raw_partitions, list) or len(raw_partitions) != len(expected):
                return False
            loaded: dict[str, ClientIndex] = {}
            for part in raw_partitions:
                if not isinstance(part, dict): return False
                client_id, filename = part.get("client_id"), part.get("file")
                if (not isinstance(client_id, str) or client_id in loaded or client_id not in expected
                        or not isinstance(filename, str) or Path(filename).name != filename or filename in (".", "..")):
                    return False
                ids = np.asarray(part.get("vector_ids"), dtype=np.int64)
                if (ids.ndim != 1 or part.get("vectors") != len(ids)
                        or not np.array_equal(ids, np.asarray(expected[client_id], dtype=np.int64))):
                    return False
                loaded[client_id] = ClientIndex.load(self.backend, generation_dir / filename, self._identity["embedding_dim"], ids)
            if set(loaded) != set(expected): return False
        except Exception:
            return False
        self._manifest, self._indexes, self._needs_rebuild = dict(manifest), loaded, False
        return True

    def _atomic_write_manifest(self, manifest: dict[str, Any]) -> None:
        temporary = self.manifest_path.with_name(f"{self.manifest_path.name}.{uuid.uuid4().hex}.tmp")
        try:
            with temporary.open("wb") as handle:
                handle.write((json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8"))
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, self.manifest_path)
        finally:
            temporary.unlink(missing_ok=True)

    def _check_row_versions(self, row: sqlite3.Row) -> None:
        stored = {"embedding_dim": int(row["embedding_dim"]), "model_version": row["model_version"],
                  "tokenizer_version": row["tokenizer_version"]}
        differences = [f"{key}: stored={value!r}, active={self._identity[key]!r}"
                       for key, value in stored.items() if value != self._identity[key]]
        if differences:
            raise VersionMismatchError(
                f"Asset {row['client_id']}/{row['asset_id']} was embedded with different versions: "
                + "; ".join(differences) + ". Refusing to mix vectors in one index; no migration tool is included."
            )

    def _rebuild(self, reason: str) -> None:
        """Build a fresh generation from SQLite, then atomically switch the manifest pointer."""
        started = time.perf_counter()
        revision, dim = self._revision, self._identity["embedding_dim"]
        generation = f"gen-r{revision:012d}-{uuid.uuid4().hex[:10]}"
        generation_dir = self.generations_dir / generation
        try:
            with self._db() as connection:
                rows = connection.execute(
                    "SELECT vector_id, client_id, asset_id, allowed_clients, state, embedding, embedding_dim, "
                    "model_version, tokenizer_version FROM assets ORDER BY vector_id").fetchall()
            partitions: dict[str, list[tuple[int, np.ndarray]]] = {}
            active_assets = 0
            for row in rows:
                self._check_row_versions(row)
                label = f"{row['client_id']}/{row['asset_id']}"
                allowed = _allowed_list(row["allowed_clients"], f"asset {label}")
                if row["client_id"] not in allowed:
                    raise PersistenceError(f"allowed_clients metadata for asset {label} omits its owner")
                vector = _unpack_embedding(row["embedding"], dim, label)
                if row["state"] == "active":
                    active_assets += 1
                    for client_id in sorted(set(allowed)):
                        partitions.setdefault(client_id, []).append((int(row["vector_id"]), vector))
                elif row["state"] != "archived":
                    raise PersistenceError(f"Unknown asset state: {row['state']!r}")
            generation_dir.mkdir(parents=True, exist_ok=False)
            new_indexes: dict[str, ClientIndex] = {}
            records: list[dict[str, Any]] = []
            extension = "faiss" if self.backend == "faiss" else "npz"
            for client_id in sorted(partitions):
                entries = partitions[client_id]
                ids = np.asarray([entry[0] for entry in entries], dtype=np.int64)
                index = ClientIndex.empty(self.backend, dim)
                index.add(np.stack([entry[1] for entry in entries]).astype(np.float32, copy=False), ids)
                filename = hashlib.sha256(client_id.encode("utf-8")).hexdigest()[:24] + "." + extension
                path = generation_dir / filename
                index.save(path)
                with path.open("r+b") as handle:
                    handle.flush()
                    os.fsync(handle.fileno())
                new_indexes[client_id] = index
                records.append({"client_id": client_id, "file": filename, "vectors": len(ids), "vector_ids": ids.tolist()})
            manifest = {**self._identity, "backend": self.backend, "state_revision": revision,
                        "generation": generation, "built_at": _utcnow(),
                        "build_duration_ms": round((time.perf_counter() - started) * 1000.0, 4),
                        "build_reason": reason, "active_assets": active_assets,
                        "indexed_vectors": sum(record["vectors"] for record in records), "partitions": records}
            self._atomic_write_manifest(manifest)
        except Exception as exc:
            shutil.rmtree(generation_dir, ignore_errors=True)
            self._needs_rebuild = True
            if isinstance(exc, SearchError): raise
            raise PersistenceError(f"Failed to build/publish index generation: {exc}") from exc
        self._manifest, self._indexes, self._needs_rebuild = manifest, new_indexes, False
        for child in self.generations_dir.iterdir():
            if child.name != generation and child.is_dir(): shutil.rmtree(child, ignore_errors=True)

    def _ensure_ready(self) -> None:
        if self._needs_rebuild or self._manifest is None: self._rebuild("recovery")

    # ---------- assets ----------

    @staticmethod
    def _asset_public(row: sqlite3.Row) -> dict[str, Any]:
        return {"client_id": row["client_id"], "asset_id": row["asset_id"], "description": row["description"],
                "allowed_clients": _allowed_list(row["allowed_clients"], f"asset {row['client_id']}/{row['asset_id']}"),
                "version": int(row["version"]), "state": row["state"], "embedding_dim": int(row["embedding_dim"]),
                "model_version": row["model_version"], "tokenizer_version": row["tokenizer_version"],
                "created_at": row["created_at"], "updated_at": row["updated_at"]}

    def get_asset(self, client_id: str, asset_id: str) -> dict[str, Any]:
        owner, aid = validate_client_id(client_id), validate_asset_id(asset_id)
        with self._db() as connection:
            row = connection.execute("SELECT * FROM assets WHERE client_id=? AND asset_id=?", (owner, aid)).fetchone()
        if row is None: raise AssetNotFoundError("Asset not found for this client")
        return self._asset_public(row)

    def upsert_asset(self, client_id: str, asset_id: str, description: str, *,
                     allowed_clients: Sequence[str] | None = None, state: str = "active") -> dict[str, Any]:
        owner, aid = validate_client_id(client_id), validate_asset_id(asset_id)
        text = _clean_text(description, "description", 10_000)
        if state not in ("active", "archived"): raise InvalidInputError("state must be 'active' or 'archived'")
        requested = _normalize_allowed(owner, allowed_clients) if allowed_clients is not None else None
        dim = self._identity["embedding_dim"]
        embedding = _unit_rows(self.encoder.encode([text]), 1, dim, "asset")[0].tobytes()
        now = _utcnow()
        with self._lock:
            self._ensure_ready()
            with self._write() as connection:
                existing = connection.execute(
                    "SELECT vector_id, version, allowed_clients FROM assets WHERE client_id=? AND asset_id=?",
                    (owner, aid)).fetchone()
                if existing is None:
                    version, allowed = 1, requested or [owner]
                    vector_id = int(connection.execute(
                        "INSERT INTO assets (client_id, asset_id, description, allowed_clients, version, state, embedding, "
                        "embedding_dim, model_version, tokenizer_version, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                        (owner, aid, text, json.dumps(allowed), version, state, embedding, dim,
                         self._identity["model_version"], self._identity["tokenizer_version"], now, now)).lastrowid)
                else:
                    vector_id, version = int(existing["vector_id"]), int(existing["version"]) + 1
                    allowed = requested if requested is not None else _normalize_allowed(
                        owner, _allowed_list(existing["allowed_clients"], f"asset {owner}/{aid}"))
                    connection.execute(
                        "UPDATE assets SET description=?, allowed_clients=?, version=?, state=?, embedding=?, "
                        "embedding_dim=?, model_version=?, tokenizer_version=?, updated_at=? WHERE vector_id=?",
                        (text, json.dumps(allowed), version, state, embedding, dim,
                         self._identity["model_version"], self._identity["tokenizer_version"], now, vector_id))
                revision = self._revision + 1
                self._set_revision(connection, revision)
            self._revision, self._needs_rebuild = revision, True
            self._rebuild("upsert")
            return self.get_asset(owner, aid)

    def delete_asset(self, client_id: str, asset_id: str) -> bool:
        owner, aid = validate_client_id(client_id), validate_asset_id(asset_id)
        with self._lock:
            self._ensure_ready()
            with self._write() as connection:
                row = connection.execute("SELECT vector_id FROM assets WHERE client_id=? AND asset_id=?",
                                         (owner, aid)).fetchone()
                if row is None: raise AssetNotFoundError("Asset not found for this client")
                connection.execute("DELETE FROM assets WHERE vector_id=?", (int(row["vector_id"]),))
                revision = self._revision + 1
                self._set_revision(connection, revision)
            self._revision, self._needs_rebuild = revision, True
            self._rebuild("delete")
            return True

    # ---------- retrieval and operations ----------

    def search(self, client_id: str, query: str, *, top_k: int | None = None, model_version: str | None = None,
               tokenizer_version: str | None = None, index_version: str | None = None) -> dict[str, Any]:
        started = time.perf_counter()
        client, text = validate_client_id(client_id), _clean_text(query, "query", 8_000)
        limit = self.default_top_k if top_k is None else top_k
        if type(limit) is not int or not 1 <= limit <= self.max_top_k:
            raise InvalidInputError(f"top_k must be an integer between 1 and {self.max_top_k}")
        requested = {"model_version": model_version, "tokenizer_version": tokenizer_version, "index_version": index_version}
        differences = [f"{key} requested={value!r}, active={self._identity[key]!r}"
                       for key, value in requested.items() if value is not None and value != self._identity[key]]
        if differences:
            raise VersionMismatchError("Query version mismatch: " + "; ".join(differences)
                                       + ". Refusing to encode or search against an incompatible index.")
        dim = self._identity["embedding_dim"]
        with self._lock:
            self._ensure_ready()
            index, candidates = self._indexes.get(client), []
            if index is not None and index.ntotal:
                query_vector = _unit_rows(self.encoder.encode([text]), 1, dim, "query")[0]
                scores, vector_ids = index.search(query_vector, limit)
                candidates = [(float(score), int(vid)) for score, vid in zip(scores, vector_ids)]
            results: list[dict[str, Any]] = []
            if candidates:
                placeholders = ",".join("?" for _ in candidates)
                with self._db() as connection:
                    rows = connection.execute(f"SELECT * FROM assets WHERE vector_id IN ({placeholders})",
                                              [vid for _, vid in candidates]).fetchall()
                by_id = {int(row["vector_id"]): row for row in rows}
                for score, vector_id in candidates:
                    row = by_id.get(vector_id)
                    if row is None or row["state"] != "active": continue
                    self._check_row_versions(row)
                    allowed = _allowed_list(row["allowed_clients"], f"asset {row['client_id']}/{row['asset_id']}")
                    if client not in allowed: continue  # defence in depth; the partition is already client-scoped
                    results.append({"asset_id": row["asset_id"], "client_id": row["client_id"], "description": row["description"],
                                    "allowed_clients": allowed, "version": int(row["version"]), "state": row["state"], "score": score})
            return {"client_id": client, "query": text, "top_k": limit, "model_version": self._identity["model_version"],
                    "tokenizer_version": self._identity["tokenizer_version"], "index_version": self._identity["index_version"],
                    "state_revision": self._revision, "took_ms": round((time.perf_counter() - started) * 1000.0, 4),
                    "results": results}

    def rebuild(self, *, reembed: bool = True) -> dict[str, Any]:
        """Explicit rebuild under active versions; optional re-embedding of canonical descriptions."""
        dim = self._identity["embedding_dim"]
        with self._lock:
            self._ensure_ready()
            rows: list[sqlite3.Row] = []
            embeddings: list[bytes] = []
            if reembed:
                with self._db() as connection:
                    rows = connection.execute("SELECT vector_id, description FROM assets ORDER BY vector_id").fetchall()
                if rows:
                    matrix = _unit_rows(self.encoder.encode([row["description"] for row in rows]), len(rows), dim, "asset")
                    embeddings = [np.ascontiguousarray(matrix[i], dtype=np.float32).tobytes() for i in range(len(rows))]
            now, revision = _utcnow(), self._revision + 1
            with self._write() as connection:
                if reembed:
                    for row, blob in zip(rows, embeddings):
                        connection.execute(
                            "UPDATE assets SET embedding=?, embedding_dim=?, model_version=?, tokenizer_version=?, "
                            "updated_at=? WHERE vector_id=?",
                            (blob, dim, self._identity["model_version"], self._identity["tokenizer_version"], now, int(row["vector_id"])))
                self._set_revision(connection, revision)
            self._revision, self._needs_rebuild = revision, True
            self._rebuild("manual_reembed" if reembed else "manual_rebuild")
            return self.status()

    def status(self) -> dict[str, Any]:
        with self._lock:
            self._ensure_ready()
            manifest = self._manifest
            assert manifest is not None
            public = {key: manifest[key] for key in (*_IDENTITY_KEYS, "backend", "state_revision", "built_at", "build_duration_ms",
                                                       "build_reason", "active_assets", "indexed_vectors")}
            public["client_partitions"] = len(manifest["partitions"])
            public["index_class"] = "faiss.IndexFlatIP" if self.backend == "faiss" else "numpy-exact-ip-fallback"
            return public
