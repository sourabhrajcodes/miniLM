"""Runtime configuration and version constants."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

METADATA_SCHEMA_VERSION, INDEX_FORMAT_VERSION = 1, 1
DEFAULT_INDEX_VERSION, METRIC = "searchprototype-index-v1", "cosine"
SUPPORTED_POOLING, SUPPORTED_QUANTIZATION = ("mean", "cls"), ("fp32", "int8")


def _env(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name)
    return value if value else default


def _text(name: str, default: str) -> str:
    return _env(name, default) or default


@dataclass(frozen=True)
class Settings:
    """Environment-backed settings; tests may construct this directly."""

    data_dir: Path = field(default_factory=lambda: Path(_text("SEARCH_DATA_DIR", "data")))
    index_version: str = field(default_factory=lambda: _text("SEARCH_INDEX_VERSION", DEFAULT_INDEX_VERSION))
    backend: str = field(default_factory=lambda: _text("SEARCH_INDEX_BACKEND", "auto"))
    top_k: int = 5
    max_top_k: int = 50
    model_path: str | None = field(default_factory=lambda: _env("SEARCH_ONNX_MODEL"))
    tokenizer_path: str | None = field(default_factory=lambda: _env("SEARCH_TOKENIZER_JSON"))
    model_version: str | None = field(default_factory=lambda: _env("SEARCH_MODEL_VERSION"))
    tokenizer_version: str | None = field(default_factory=lambda: _env("SEARCH_TOKENIZER_VERSION"))
    pooling: str = field(default_factory=lambda: _text("SEARCH_POOLING", "mean"))
    max_length: int = field(default_factory=lambda: int(_text("SEARCH_MAX_LENGTH", "128")))
    quantization: str = field(default_factory=lambda: _text("SEARCH_QUANTIZATION", "fp32"))
    embedding_dim: int = field(default_factory=lambda: int(_text("SEARCH_HASH_DIM", "64")))
    admin_token: str | None = field(default_factory=lambda: _env("SEARCH_ADMIN_TOKEN"))
