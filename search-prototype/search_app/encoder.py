"""Pluggable encoders: deterministic hashing fallback and ONNX Runtime CPU inference."""

from __future__ import annotations

import hashlib
import importlib.util
import re
from pathlib import Path
from typing import Protocol, Sequence, runtime_checkable

import numpy as np

from .config import SUPPORTED_POOLING, SUPPORTED_QUANTIZATION, Settings
from .errors import ConfigError, EncoderDependencyError, EncoderError


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    """Return finite float32 L2-normalised rows; reject zero/degenerate embeddings."""
    array = np.asarray(matrix, dtype=np.float32)
    if array.ndim != 2 or not np.all(np.isfinite(array)):
        raise EncoderError("Encoder produced a non-finite or non-matrix embedding")
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise EncoderError("Encoder produced a zero-norm embedding")
    return np.ascontiguousarray(array / norms, dtype=np.float32)


@runtime_checkable
class Encoder(Protocol):
    embedding_dim: int
    model_version: str
    tokenizer_version: str
    pooling: str
    max_length: int
    quantization: str

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Return float32 (len(texts), embedding_dim) L2-normalised rows."""


class HashingEncoder:
    """Deterministic bag-of-features test encoder; it is not semantic."""

    quantization, pooling = "none", "hashing"

    def __init__(self, embedding_dim: int = 64, *, model_version: str = "hashing-model-v1",
                 tokenizer_version: str = "hashing-tokenizer-v1", max_length: int = 128):
        if embedding_dim < 1 or max_length < 1 or not model_version or not tokenizer_version:
            raise ConfigError("HashingEncoder needs positive dims/max_length and non-empty versions")
        self.embedding_dim, self.max_length = int(embedding_dim), int(max_length)
        self.model_version, self.tokenizer_version = model_version, tokenizer_version

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.embedding_dim), dtype=np.float32)
        seed = "\x1f".join([self.model_version, self.tokenizer_version, self.pooling, str(self.max_length)])
        for row, text in enumerate(texts):
            tokens = re.findall(r"[a-z0-9]+", text.lower())[: self.max_length]
            features = [f"w:{t}" for t in tokens]
            features += [f"c:{t[i:i + 3]}" for t in tokens for i in range(len(t) - 2)]
            features = features + [f"b:{tokens[i]} {tokens[i + 1]}" for i in range(len(tokens) - 1)] if tokens else ["<empty>"]
            for feature in features:
                digest = hashlib.blake2b((seed + "\x1f" + feature).encode(), digest_size=16).digest()
                out[row, int.from_bytes(digest[:8], "little") % self.embedding_dim] += 1.0 if digest[8] & 1 else -1.0
        return _normalize_rows(out)


class OnnxEncoder:
    """CPU ONNX text encoder using a Hugging Face tokenizer.json (mean or CLS pooling).

    quantization='int8' tags an externally quantised ONNX graph; the CPU provider runs it as-is.
    """

    def __init__(
        self, model_path: str | Path, tokenizer_path: str | Path, *, max_length: int = 128,
        pooling: str = "mean", quantization: str = "fp32", model_version: str | None = None,
        tokenizer_version: str | None = None, output_name: str | None = None,
        intra_op_num_threads: int = 0,
    ):
        if pooling not in SUPPORTED_POOLING:
            raise EncoderError(f"OnnxEncoder pooling must be one of {SUPPORTED_POOLING}")
        if quantization not in SUPPORTED_QUANTIZATION:
            raise EncoderError(f"OnnxEncoder quantization must be one of {SUPPORTED_QUANTIZATION}")
        if max_length < 1:
            raise EncoderError("OnnxEncoder max_length must be positive")
        model_file, tokenizer_file = Path(model_path), Path(tokenizer_path)
        if not model_file.is_file():
            raise EncoderError(f"OnnxEncoder model file not found: {model_file}. CPU ONNX/INT8 weights are not bundled.")
        if not tokenizer_file.is_file():
            raise EncoderError(f"OnnxEncoder tokenizer.json not found: {tokenizer_file}. No tokenizer is bundled.")
        missing = [name for name in ("onnxruntime", "tokenizers") if importlib.util.find_spec(name) is None]
        if missing:
            raise EncoderDependencyError("OnnxEncoder requires " + ", ".join(missing) + "; pip install -r requirements.txt")
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.max_length, self.pooling, self.quantization = int(max_length), pooling, quantization
        self.model_version = model_version or model_file.stem
        self.tokenizer_version = tokenizer_version or tokenizer_file.stem
        self._output_name = output_name
        self._tokenizer = Tokenizer.from_file(str(tokenizer_file))
        self._tokenizer.enable_truncation(max_length=self.max_length)
        pad_id = self._tokenizer.token_to_id("[PAD]")
        self._tokenizer.enable_padding(length=max_length, pad_id=0 if pad_id is None else pad_id)
        options = ort.SessionOptions()
        options.intra_op_num_threads = int(intra_op_num_threads)
        self._session = ort.InferenceSession(str(model_file), sess_options=options, providers=["CPUExecutionProvider"])
        inputs = [item.name for item in self._session.get_inputs()]
        unsupported = [name for name in inputs if name not in {"input_ids", "attention_mask", "token_type_ids"}]
        if "input_ids" not in inputs or unsupported:
            raise EncoderError(f"OnnxEncoder needs input_ids and only optional attention_mask/token_type_ids; got {inputs}")
        if output_name is not None and output_name not in {item.name for item in self._session.get_outputs()}:
            raise EncoderError(f"OnnxEncoder output_name '{output_name}' is not in model outputs")
        self._inputs = inputs
        self.embedding_dim = int(self._forward(["dimension probe"]).shape[1])

    def _forward(self, texts: list[str]) -> np.ndarray:
        encoded = self._tokenizer.encode_batch(texts)
        ids = np.asarray([item.ids for item in encoded], dtype=np.int64)
        mask = np.asarray([item.attention_mask for item in encoded], dtype=np.int64)
        feeds = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
        feeds = {name: feeds[name] for name in self._inputs}
        raw = self._session.run([self._output_name] if self._output_name else None, feeds)[0]
        hidden = np.asarray(raw, dtype=np.float32)
        if hidden.ndim == 3:
            if self.pooling == "mean":
                weights = mask[..., None].astype(np.float32)
                pooled = (hidden * weights).sum(axis=1) / np.clip(weights.sum(axis=1), 1e-9, None)
            else:
                pooled = hidden[:, 0, :]
        elif hidden.ndim == 2:
            pooled = hidden  # Model graph already emits a pooled embedding.
        else:
            raise EncoderError(f"OnnxEncoder expected rank-2/3 output, got shape {hidden.shape}")
        return _normalize_rows(pooled)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        items = list(texts)
        return self._forward(items) if items else np.empty((0, self.embedding_dim), dtype=np.float32)


def build_encoder(settings: Settings) -> Encoder:
    """Use ONNX when SEARCH_ONNX_MODEL is configured; otherwise use the non-semantic hashing stub."""
    if settings.model_path:
        if not settings.tokenizer_path:
            raise ConfigError("SEARCH_TOKENIZER_JSON is required when SEARCH_ONNX_MODEL is set")
        return OnnxEncoder(
            settings.model_path, settings.tokenizer_path, max_length=settings.max_length,
            pooling=settings.pooling, quantization=settings.quantization,
            model_version=settings.model_version, tokenizer_version=settings.tokenizer_version,
        )
    return HashingEncoder(
        settings.embedding_dim, model_version=settings.model_version or "hashing-model-v1",
        tokenizer_version=settings.tokenizer_version or "hashing-tokenizer-v1", max_length=settings.max_length,
    )
