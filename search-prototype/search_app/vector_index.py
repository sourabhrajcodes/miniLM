"""Exact cosine partitions (unit vectors + inner product): FAISS IndexFlatIP or numpy fallback."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .errors import ConfigError, PersistenceError

try:  # Optional: fallback is used only when faiss-cpu is not importable.
    import faiss
except ImportError:  # pragma: no cover - host dependent
    faiss = None


def resolve_backend(requested: str = "auto") -> str:
    if requested not in ("auto", "faiss"):
        raise ConfigError("SEARCH_INDEX_BACKEND must be 'auto' or 'faiss' (numpy is fallback-only)")
    if requested == "faiss" and faiss is None:
        raise ConfigError("FAISS requested but faiss-cpu is not installed; install requirements-faiss.txt or use auto")
    return "faiss" if faiss is not None else "numpy"


class ClientIndex:
    """One client's candidate set; rows stay aligned with vector IDs stored in the manifest."""

    def __init__(self, backend: str, dim: int, native=None, ids: np.ndarray | None = None):
        self.backend, self.dim, self._native = backend, int(dim), native
        self._ids = np.empty(0, dtype=np.int64) if ids is None else np.asarray(ids, dtype=np.int64)

    @property
    def ntotal(self) -> int:
        return len(self._ids)

    @classmethod
    def empty(cls, backend: str, dim: int) -> "ClientIndex":
        if dim < 1:
            raise PersistenceError("Index dimension must be positive")
        if backend == "numpy":
            return cls(backend, dim, native=np.empty((0, dim), dtype=np.float32))
        if backend == "faiss" and faiss is not None:
            return cls(backend, dim, native=faiss.IndexFlatIP(dim))
        raise PersistenceError(f"Index backend '{backend}' is not available")

    def add(self, vectors: np.ndarray, ids: np.ndarray) -> None:
        matrix, row_ids = np.asarray(vectors, dtype=np.float32), np.asarray(ids, dtype=np.int64)
        if matrix.ndim != 2 or matrix.shape[1] != self.dim or len(matrix) != len(row_ids):
            raise PersistenceError("Index rows and ids have inconsistent shapes")
        if len(row_ids) and (not np.all(np.isfinite(matrix)) or len(np.unique(row_ids)) != len(row_ids)):
            raise PersistenceError("Index vectors must be finite and ids unique")
        if len(row_ids) == 0:
            return
        if self.ntotal:
            raise PersistenceError("ClientIndex.add expects a fresh partition during rebuild")
        matrix = np.ascontiguousarray(matrix, dtype=np.float32)
        if self.backend == "numpy":
            self._native = matrix
        else:
            self._native.add(matrix)
        self._ids = row_ids

    def search(self, query: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Search only this partition; return (scores, vector_ids), best first."""
        k = min(int(k), self.ntotal)
        vector = np.asarray(query, dtype=np.float32).reshape(-1)
        if k <= 0:
            return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.int64)
        if vector.shape[0] != self.dim or not np.all(np.isfinite(vector)):
            raise PersistenceError("Query vector has the wrong dimension or non-finite values")
        if self.backend == "numpy":
            scores = self._native @ vector
            rows = np.argsort(-scores, kind="stable")[:k]
            return scores[rows].astype(np.float32), self._ids[rows]
        scores, rows = self._native.search(np.ascontiguousarray(vector.reshape(1, -1)), k)
        rows, scores = rows[0], scores[0]
        valid = rows >= 0
        return scores[valid].astype(np.float32), self._ids[rows[valid]]

    def save(self, path: Path) -> None:
        if self.backend == "numpy":
            with path.open("wb") as handle:
                np.savez(handle, vectors=self._native)
        elif self.backend == "faiss":
            faiss.write_index(self._native, str(path))
        else:
            raise PersistenceError(f"Unsupported index backend: {self.backend}")

    @classmethod
    def load(cls, backend: str, path: Path, dim: int, expected_ids: np.ndarray) -> "ClientIndex":
        ids = np.asarray(expected_ids, dtype=np.int64)
        if not path.is_file():
            raise PersistenceError(f"Missing index partition file: {path.name}")
        if len(np.unique(ids)) != len(ids):
            raise PersistenceError("Duplicate vector ids in index manifest")
        if backend == "numpy":
            with np.load(path) as data:
                native = np.asarray(data["vectors"], dtype=np.float32)
            if native.shape != (len(ids), dim) or not np.all(np.isfinite(native)):
                raise PersistenceError("Numpy fallback partition shape/finiteness mismatch")
        elif backend == "faiss" and faiss is not None:
            try:
                native = faiss.read_index(str(path))
            except Exception as exc:
                raise PersistenceError(f"Could not read FAISS partition: {exc}") from exc
            if (not isinstance(native, faiss.IndexFlatIP) or native.d != dim
                    or native.metric_type != faiss.METRIC_INNER_PRODUCT or native.ntotal != len(ids)):
                raise PersistenceError("FAISS partition type, dimension, metric or length mismatch")
        else:
            raise PersistenceError(f"Index backend '{backend}' is not available for reload")
        return cls(backend, dim, native=native, ids=ids)
