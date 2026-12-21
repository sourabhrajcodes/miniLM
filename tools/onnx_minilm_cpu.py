"""Checkpoint-3 CPU inference helpers for the fine-tuned MiniLM seed-42 encoder.

The encoder is ``TextEncoder`` from ``tools/text_jepa_latency_benchmark.py``:
``backbone`` is a Hugging Face ``AutoModel`` loaded from
``sentence-transformers/all-MiniLM-L6-v2`` at revision
``1110a243fdf4706b3f48f1d95db1a4f5529b4d41``; its last hidden state is mean-pooled
over ``attention_mask`` and L2-normalized.  The saved checkpoint is the wrapper's
``state_dict`` (keys ``backbone.*``), not a bare ``BertModel`` state dict.

Only the standard library is imported at module import time.  ``torch``,
``transformers``, ``numpy``, ``onnx`` and ``onnxruntime`` are imported inside the
functions that use them, so this module imports in a bare environment and the
parity helpers are testable with the standard library alone.

Install for the Kaggle CPU session (torch and transformers are already present)::

    pip install "onnx>=1.14" "onnxruntime>=1.16"

``onnxscript`` is only needed if you bypass these helpers and call
``torch.onnx.export(..., dynamo=True)`` yourself; :func:`export_onnx` selects the
TorchScript exporter (``dynamo=False``) and does not need it.

Typical use inside the checkpoint-3 notebook::

    import torch
    from tools.onnx_minilm_cpu import (
        OnnxMinilmEncoder, embedding_parity_stats, export_onnx,
        load_minilm_encoder, load_minilm_tokenizer, quantize_dynamic_int8,
    )

    tokenizer = load_minilm_tokenizer()  # or tokenizer_dir=work / "minilm_tokenizer"
    encoder = load_minilm_encoder(state_path)  # CPU FP32 nn.Module, eval(), no grads
    fp32_onnx = export_onnx(encoder, tokenizer, work / "minilm_seed42_encoder.onnx", max_length=128)
    quant = quantize_dynamic_int8(fp32_onnx)  # writes ..._int8.onnx via ORT
    print(quant["weight_type"], quant["output_path"])

    texts = docs[:64]
    tok = tokenizer(texts, padding=True, truncation=True, max_length=128, return_tensors="pt")
    with torch.inference_mode():
        reference = encoder(tok["input_ids"], tok["attention_mask"]).float().numpy()
    ort_fp32 = OnnxMinilmEncoder(
        fp32_onnx, tokenizer, max_length=128,
        intra_op_num_threads=THREAD_COUNT, inter_op_num_threads=1,
    )
    onnx_emb = ort_fp32.encode(texts, batch_size=32)
    stats = embedding_parity_stats(reference, onnx_emb, max_abs_tol=1e-3)

Known caveats
-------------
* FP32 ONNX should track PyTorch FP32 closely (the draft checkpoint-3 gate is
  ``max_abs_embedding_diff <= 1e-3``); verify on probe texts before timing.
* Dynamic INT8 quantizes weights and computes activation scales on the fly.  It is
  lossy: embedding directions drift, so retrieval quality (R@1/R@5/MRR) must be
  re-measured on the fresh test set rather than inferred from the FP32 checkpoint.
* Fix ONNX Runtime thread counts (``intra_op_num_threads`` and
  ``inter_op_num_threads``) and the matching ``OMP_NUM_THREADS``/BLAS variables for
  every compared arm, and report them.  The defaults here are a single intra-op and
  a single inter-op thread; pass the benchmark's fixed ``THREAD_COUNT`` explicitly.
* Never assume INT8 is faster: dynamic weight-only quantization may or may not help
  for this model/CPU.  Report only measured latency and throughput.
"""

from __future__ import annotations

import copy
import math
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
ONNX_INPUT_NAMES = ("input_ids", "attention_mask")
ONNX_OUTPUT_NAME = "embedding"
ONNX_OPSET = 17
DEFAULT_MAX_LENGTH = 128
DEFAULT_ORT_INTRA_OP_THREADS = 1
DEFAULT_ORT_INTER_OP_THREADS = 1

__all__ = [
    "DEFAULT_MODEL_NAME", "DEFAULT_MODEL_REVISION", "ONNX_INPUT_NAMES", "ONNX_OUTPUT_NAME",
    "ONNX_OPSET", "DEFAULT_MAX_LENGTH", "MinilmEncoder", "mean_pool", "load_minilm_tokenizer",
    "load_minilm_encoder", "export_onnx", "OnnxMinilmEncoder", "quantized_model_path",
    "quantize_dynamic_int8", "embedding_parity_stats", "ranking_consistency",
]


def mean_pool(hidden, attention_mask):
    """Masked mean over token positions, identical to ``mean_pool`` in the benchmark."""
    mask = attention_mask.unsqueeze(-1).float()
    return (hidden.float() * mask).sum(1) / mask.sum(1).clamp(min=1e-9)


_ENCODER_CLASS = None


def _get_encoder_class():
    """Build ``MinilmEncoder(nn.Module)`` on first use so importing this file needs no torch."""
    global _ENCODER_CLASS
    if _ENCODER_CLASS is not None:
        return _ENCODER_CLASS
    import torch.nn as nn
    import torch.nn.functional as F

    class MinilmEncoder(nn.Module):
        """``backbone`` wrapper with the checkpoint's mean-pool + L2-normalize head.

        State-dict keys are ``backbone.*``, matching ``TextEncoder`` in the benchmark.
        """

        def __init__(self, backbone):
            super().__init__()
            self.backbone = backbone

        def forward(self, input_ids, attention_mask):
            output = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
            return F.normalize(mean_pool(output.last_hidden_state, attention_mask), p=2, dim=-1)

    MinilmEncoder.__module__ = __name__
    MinilmEncoder.__qualname__ = "MinilmEncoder"
    _ENCODER_CLASS = MinilmEncoder
    return MinilmEncoder


def __getattr__(name: str):
    if name == "MinilmEncoder":
        cls = _get_encoder_class()
        globals()[name] = cls
        return cls
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | {"MinilmEncoder"})


def load_minilm_tokenizer(
    tokenizer_dir: str | Path | None = None,
    *,
    model_name: str = DEFAULT_MODEL_NAME,
    revision: str | None = DEFAULT_MODEL_REVISION,
):
    """Load the MiniLM tokenizer from a saved local directory or the pinned Hub revision.

    Pass ``tokenizer_dir=OUT_DIR / "minilm_tokenizer"`` to avoid any Hub access when
    the Kaggle session saved the tokenizer next to the checkpoint.
    """
    from transformers import AutoTokenizer

    if tokenizer_dir is not None:
        path = Path(tokenizer_dir)
        if not path.is_dir():
            raise FileNotFoundError(f"MiniLM tokenizer directory not found: {path}")
        return AutoTokenizer.from_pretrained(str(path))
    kwargs = {"revision": revision} if revision is not None else {}
    return AutoTokenizer.from_pretrained(model_name, **kwargs)


def _load_backbone_fp32(AutoModel, model_name: str, revision: str | None, attn_implementation: str | None):
    """``AutoModel.from_pretrained`` across transformers 4.x/5.x dtype keyword changes."""
    import torch

    kwargs: dict[str, Any] = {}
    if revision is not None:
        kwargs["revision"] = revision
    if attn_implementation is not None:
        kwargs["attn_implementation"] = attn_implementation
    try:
        # transformers >= 4.56 / 5.x: `dtype` (torch_dtype is deprecated or rejected in 5.x).
        return AutoModel.from_pretrained(model_name, dtype=torch.float32, **kwargs)
    except TypeError as exc:
        message = str(exc)
        if "dtype" in message:
            dtype_kwarg = "torch_dtype"  # transformers < 4.56
        elif "attn_implementation" in message:
            kwargs.pop("attn_implementation", None)
            dtype_kwarg = "dtype"
        else:
            raise
        try:
            return AutoModel.from_pretrained(model_name, **{dtype_kwarg: torch.float32}, **kwargs)
        except TypeError as second:
            if "attn_implementation" not in str(second):
                raise
            kwargs.pop("attn_implementation", None)
            return AutoModel.from_pretrained(model_name, **{dtype_kwarg: torch.float32}, **kwargs)


def load_minilm_encoder(
    state_dict_path: str | Path,
    *,
    model_name: str = DEFAULT_MODEL_NAME,
    revision: str | None = DEFAULT_MODEL_REVISION,
    attn_implementation: str | None = "eager",
    device: str | Any = "cpu",
):
    """Load the base ``AutoModel`` at the pinned revision and apply a saved wrapper state dict.

    ``state_dict_path`` must point to the full ``TextEncoder`` state dict (all six
    layers, ``backbone.*`` keys), e.g.
    ``/kaggle/working/retrieval-latency-results/minilm_seed42_encoder_state_dict.pt``.
    The top-two-layer state file is not a full checkpoint and will fail strict loading.

    Returns an eval-mode, grad-free ``MinilmEncoder`` in CPU FP32 by default.
    ``attn_implementation="eager"`` is the default so the CPU reference and the traced
    ONNX graph both use plain eager attention instead of SDPA kernels; the weights,
    pooling and normalization are unchanged.  Pass ``revision=None`` for a local
    ``model_name`` directory or an unpinned model.
    """
    import torch
    from transformers import AutoModel

    state_path = Path(state_dict_path)
    if not state_path.is_file():
        raise FileNotFoundError(f"MiniLM encoder state dict not found: {state_path}")
    backbone = _load_backbone_fp32(AutoModel, model_name, revision, attn_implementation)
    try:
        state = torch.load(state_path, map_location="cpu", weights_only=True)
    except TypeError:  # torch < 2.0 has no weights_only keyword
        state = torch.load(state_path, map_location="cpu")
    if not isinstance(state, Mapping) or not state:
        raise ValueError(f"Expected a non-empty state_dict mapping in {state_path}, got {type(state).__name__}")
    encoder = _get_encoder_class()(backbone)
    encoder.load_state_dict(state, strict=True)
    encoder.to(device=device, dtype=torch.float32)
    encoder.eval()
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    return encoder


def _force_eager_attention(module) -> None:
    """Switch BERT's attention interface to eager on our private export copy (transformers 5.x)."""
    backbone = getattr(module, "backbone", module)
    config = getattr(backbone, "config", None)
    if config is not None and hasattr(config, "_attn_implementation"):
        config._attn_implementation = "eager"


def export_onnx(
    minilm_module,
    tokenizer,
    output_path: str | Path,
    max_length: int = DEFAULT_MAX_LENGTH,
    *,
    opset_version: int = ONNX_OPSET,
):
    """Export ``MinilmEncoder`` to a single-output ONNX graph (opset 17 by default).

    Graph interface: inputs ``input_ids`` and ``attention_mask`` (int64
    ``[batch, sequence]``), output ``embedding`` (float32 ``[batch, 384]``,
    already mean-pooled and L2-normalized).  Batch and sequence dimensions are
    dynamic.  The input is exported on a private CPU FP32 eval copy (the caller's
    module is not mutated) with eager attention and under ``torch.no_grad()``.

    API pitfalls handled here:
    * PyTorch >= 2.9 defaults ``torch.onnx.export`` to the dynamo exporter, which
      needs ``onnxscript``, interprets ``dynamic_axes`` differently and writes
      external-data files for larger models.  We pass ``dynamo=False`` explicitly
      for the TorchScript exporter; PyTorch < 2.5 lacks that keyword and is retried
      without it.
    * transformers 5.x defaults BERT to SDPA attention, which is fragile to trace.
      The export copy's ``config._attn_implementation`` is set to ``"eager"``.
    * Only ``input_ids`` and ``attention_mask`` are graph inputs: ``token_type_ids``
      is omitted exactly as in the benchmark's ``TextEncoder.forward`` call, so the
      model uses its zero token-type buffer.

    ``max_length`` only bounds the dummy text used for tracing; runtime clipping is
    done by the tokenizer in :class:`OnnxMinilmEncoder`.  Returns the output path
    after ``onnx.checker`` accepts the artifact.  Exported weights remain FP32.
    """
    import onnx
    import torch

    if not isinstance(max_length, int) or isinstance(max_length, bool) or max_length < 2:
        raise ValueError("max_length must be an integer >= 2")
    if not isinstance(opset_version, int) or isinstance(opset_version, bool) or opset_version < 11:
        raise ValueError("opset_version must be an integer >= 11")
    out_path = Path(output_path)
    if out_path.exists() and out_path.is_dir():
        raise IsADirectoryError(f"ONNX output path is a directory: {out_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    export_model = copy.deepcopy(minilm_module).to(device="cpu", dtype=torch.float32)
    export_model.eval()
    for parameter in export_model.parameters():
        parameter.requires_grad_(False)
    _force_eager_attention(export_model)

    dummy_texts = [
        "short export example",
        "a longer onnx export example with a few extra words for dynamic sequence tracing",
    ]
    encoded = tokenizer(dummy_texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
    input_ids = encoded["input_ids"].long()
    attention_mask = encoded["attention_mask"].long()
    export_kwargs = {
        "export_params": True,
        "opset_version": opset_version,
        "do_constant_folding": True,
        "input_names": list(ONNX_INPUT_NAMES),
        "output_names": [ONNX_OUTPUT_NAME],
        "dynamic_axes": {
            "input_ids": {0: "batch", 1: "sequence"},
            "attention_mask": {0: "batch", 1: "sequence"},
            "embedding": {0: "batch"},
        },
    }
    with torch.no_grad():
        try:
            torch.onnx.export(export_model, (input_ids, attention_mask), str(out_path), dynamo=False, **export_kwargs)
        except TypeError as exc:
            if "dynamo" not in str(exc):
                raise
            torch.onnx.export(export_model, (input_ids, attention_mask), str(out_path), **export_kwargs)
    if not out_path.is_file() or out_path.stat().st_size == 0:
        raise RuntimeError(f"torch.onnx.export did not write a non-empty model to {out_path}")
    onnx.checker.check_model(str(out_path))
    return out_path


class OnnxMinilmEncoder:
    """ONNX Runtime CPU encoder with per-batch tokenization, dynamic padding and clipping.

    Each mini-batch is tokenized with ``padding=True, truncation=True,
    max_length=max_length``; ``encode`` returns a contiguous ``float32`` numpy
    array of shape ``[len(texts), 384]``.  The exported graph (FP32 or quantized)
    already L2-normalizes, so :meth:`encode` does not add a NumPy re-normalization
    to the timed path.

    ``intra_op_num_threads`` / ``inter_op_num_threads`` are fixed when the session
    is created and exposed via :attr:`thread_settings` for the timing manifest.
    Pass the benchmark's fixed ``THREAD_COUNT`` as ``intra_op_num_threads``; the
    default of 1/1 is deterministic but single-threaded.  Right padding (the
    MiniLM tokenizer default) is expected: BERT position ids depend on padded
    positions, so a left-padded tokenizer makes embeddings batch-dependent.
    """

    def __init__(
        self,
        onnx_path: str | Path,
        tokenizer,
        max_length: int = DEFAULT_MAX_LENGTH,
        *,
        intra_op_num_threads: int = DEFAULT_ORT_INTRA_OP_THREADS,
        inter_op_num_threads: int = DEFAULT_ORT_INTER_OP_THREADS,
    ):
        import onnxruntime as ort

        path = Path(onnx_path)
        if not path.is_file():
            raise FileNotFoundError(f"ONNX model not found: {path}")
        if not isinstance(max_length, int) or isinstance(max_length, bool) or max_length < 2:
            raise ValueError("max_length must be an integer >= 2")
        for name, value in (
            ("intra_op_num_threads", intra_op_num_threads),
            ("inter_op_num_threads", inter_op_num_threads),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer (ORT's 0/default is not a fixed setting)")

        options = ort.SessionOptions()
        options.intra_op_num_threads = intra_op_num_threads
        options.inter_op_num_threads = inter_op_num_threads
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
        self.onnx_path = path
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.intra_op_num_threads = intra_op_num_threads
        self.inter_op_num_threads = inter_op_num_threads
        self.providers = tuple(self.session.get_providers())
        self.input_names = tuple(item.name for item in self.session.get_inputs())
        self.output_names = tuple(item.name for item in self.session.get_outputs())
        if set(self.input_names) != set(ONNX_INPUT_NAMES):
            raise ValueError(f"Expected ONNX inputs {ONNX_INPUT_NAMES}, found {self.input_names}")
        if ONNX_OUTPUT_NAME not in self.output_names:
            raise ValueError(f"Expected ONNX output {ONNX_OUTPUT_NAME!r}, found {self.output_names}")

    @property
    def thread_settings(self) -> dict[str, Any]:
        """Session settings to record in timing artifacts."""
        return {
            "intra_op_num_threads": self.intra_op_num_threads,
            "inter_op_num_threads": self.inter_op_num_threads,
            "execution_mode": "ORT_SEQUENTIAL",
            "graph_optimization_level": "ORT_ENABLE_ALL",
            "providers": list(self.providers),
        }

    def encode(self, texts: Sequence[str], batch_size: int = 32):
        """Encode ``texts`` in padded mini-batches, returning ``float32 [N, 384]``."""
        import numpy as np

        if isinstance(texts, (str, bytes)):
            raise TypeError("texts must be a sequence of strings, not a single string")
        items = list(texts)
        if not items:
            raise ValueError("texts must be non-empty")
        if any(not isinstance(text, str) for text in items):
            raise TypeError("every item in texts must be a str")
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")

        chunks = []
        for start in range(0, len(items), batch_size):
            batch = items[start:start + batch_size]
            encoded = self.tokenizer(
                batch, padding=True, truncation=True, max_length=self.max_length, return_tensors="np"
            )
            feeds = {
                "input_ids": np.asarray(encoded["input_ids"], dtype=np.int64),
                "attention_mask": np.asarray(encoded["attention_mask"], dtype=np.int64),
            }
            if feeds["input_ids"].ndim != 2 or feeds["input_ids"].shape != feeds["attention_mask"].shape:
                raise ValueError(f"Tokenizer returned invalid shapes: {[(k, v.shape) for k, v in feeds.items()]}")
            output = self.session.run([ONNX_OUTPUT_NAME], feeds)[0]
            embeddings = np.asarray(output, dtype=np.float32)
            if embeddings.ndim != 2 or embeddings.shape[0] != len(batch):
                raise RuntimeError(f"ONNX output has shape {embeddings.shape}, expected [{len(batch)}, hidden]")
            chunks.append(np.ascontiguousarray(embeddings))
        result = chunks[0] if len(chunks) == 1 else np.concatenate(chunks, axis=0)
        return np.ascontiguousarray(result, dtype=np.float32)


def quantized_model_path(fp32_onnx_path: str | Path) -> Path:
    """Default INT8 artifact name: append ``_int8`` before the suffix.

    ``minilm_seed42_encoder.onnx`` -> ``minilm_seed42_encoder_int8.onnx``, matching
    the checkpoint-3 CPU worker's expected filename.  The name is generic 8-bit
    even when the fallback unsigned ``QUInt8`` weights are used; record
    ``quantize_dynamic_int8(...)["weight_type"]`` in metadata.
    """
    path = Path(fp32_onnx_path)
    suffix = path.suffix or ".onnx"
    return path.with_name(f"{path.stem}_int8{suffix}")


_QUANTIZED_OP_TYPES = frozenset({
    "MatMulInteger", "DynamicQuantizeLinear", "ConvInteger",
    "QLinearMatMul", "QLinearConv", "QuantizeLinear", "DequantizeLinear",
})


def _inspect_quantized_onnx(path: Path) -> dict[str, Any]:
    """Checker + light provenance inspection so an FP32 copy is never mistaken for INT8."""
    import onnx

    model = onnx.load(str(path))
    onnx.checker.check_model(model)
    op_counts: dict[str, int] = {}
    for node in model.graph.node:
        if node.op_type in _QUANTIZED_OP_TYPES:
            op_counts[node.op_type] = op_counts.get(node.op_type, 0) + 1
    int8_initializers = sum(1 for init in model.graph.initializer if init.data_type == onnx.TensorProto.INT8)
    uint8_initializers = sum(1 for init in model.graph.initializer if init.data_type == onnx.TensorProto.UINT8)
    if not op_counts or (int8_initializers + uint8_initializers) == 0:
        raise RuntimeError("quantize_dynamic returned a graph with no quantized operators/8-bit initializers")
    return {
        "quantized_ops": op_counts,
        "int8_initializers": int8_initializers,
        "uint8_initializers": uint8_initializers,
    }


def quantize_dynamic_int8(
    fp32_onnx_path: str | Path,
    output_path: str | Path | None = None,
    *,
    weight_type: str = "auto",
    per_channel: bool = False,
    reduce_range: bool = False,
    extra_options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Dynamically quantize an exported FP32 ONNX model with ONNX Runtime (real artifact).

    This calls ``onnxruntime.quantization.quantize_dynamic``; nothing is simulated
    and no FP32 file is copied as a stand-in.  ``weight_type="auto"`` first tries
    signed ``QuantType.QInt8`` (ORT's signed 8-bit weights) and, only if that call
    raises, retries from the untouched FP32 model with unsigned ``QuantType.QUInt8``.
    Why the fallback exists:

    * Dynamic quantization quantizes weights ahead of time but inserts
      ``DynamicQuantizeLinear`` for activations at run time, so activations remain
      data-dependent and there is no calibration set.
    * ORT releases and operator paths differ in which weight type they accept for
      dynamic quantization.  A common failure is an error that ``quantize_dynamic``
      requires signed ``TensorProto.INT8`` weights (or, for other builds/options,
      rejects them in a per-channel/operator path); older ORT releases also
      default to or prefer ``QUInt8``.  Both choices are genuine 8-bit dynamic
      quantization; ``QDQ`` refers to a different layout.
    * If both dynamic attempts fail, or if dynamic INT8 accuracy is unacceptable,
      the next step is static QDQ quantization (``quantize_static`` with
      ``QuantFormat.QDQ`` and a ``CalibrationDataReader`` over representative fresh
      texts).  That needs calibration data and is intentionally not guessed here.

    INT8 embedding drift is expected: dynamic quantization rounds weights and
    activation scales, and L2 normalization keeps norms near 1 while directions
    can change.  Measure R@1/R@5/MRR on the fresh test set and latency in a fresh
    process with fixed threads; do not claim speedup without measuring.

    Parameters
    ----------
    fp32_onnx_path : exported FP32 ONNX file.
    output_path : default :func:`quantized_model_path` (``<stem>_int8.onnx``).
    weight_type : ``"auto"`` (QInt8 then QUInt8 on failure), ``"qint8"``, or ``"quint8"``.
    per_channel, reduce_range, extra_options : forwarded to ORT ``quantize_dynamic``.

    Returns a JSON-serializable dict with ``output_path``, chosen ``weight_type``
    (``"QInt8"`` or ``"QUInt8"``), ``size_bytes``, ``quantized_ops``, weight
    initializer counts, ``elapsed_seconds`` and per-attempt ``attempts``.
    """
    source = Path(fp32_onnx_path)
    if not source.is_file():
        raise FileNotFoundError(f"FP32 ONNX model not found: {source}")
    target = quantized_model_path(source) if output_path is None else Path(output_path)
    if target.exists() and target.is_dir():
        raise IsADirectoryError(f"Quantized output path is a directory: {target}")
    if target.resolve() == source.resolve():
        raise ValueError("output_path must differ from fp32_onnx_path; refusing to overwrite the FP32 model")

    if not isinstance(weight_type, str) and hasattr(weight_type, "name"):
        weight_type = weight_type.name
    requested = str(weight_type).strip().lower()
    if requested == "auto":
        candidates = ["QInt8", "QUInt8"]
    elif requested in ("qint8", "quint8"):
        candidates = [{"qint8": "QInt8", "quint8": "QUInt8"}[requested]]
    else:
        raise ValueError("weight_type must be 'auto', 'qint8' or 'quint8'")
    if not isinstance(per_channel, bool) or not isinstance(reduce_range, bool):
        raise TypeError("per_channel and reduce_range must be bool")

    from onnxruntime.quantization import QuantType, quantize_dynamic

    target.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    attempts: list[dict[str, Any]] = []
    target.unlink(missing_ok=True)  # never leave a stale artifact that could be mistaken for this run
    for name in candidates:
        quant_type = getattr(QuantType, name)
        attempt: dict[str, Any] = {"weight_type": name}
        try:
            quantize_dynamic(
                model_input=str(source),
                model_output=str(target),
                per_channel=per_channel,
                reduce_range=reduce_range,
                weight_type=quant_type,
                extra_options=dict(extra_options or {}),
            )
            if not target.is_file() or target.stat().st_size == 0:
                raise RuntimeError("quantize_dynamic returned without writing a non-empty model")
            inspection = _inspect_quantized_onnx(target)
        except Exception as exc:  # ORT raises different types/messages across releases; try next weight type
            target.unlink(missing_ok=True)
            attempts.append({**attempt, "ok": False, "error": f"{type(exc).__name__}: {exc}"})
            continue
        attempts.append({**attempt, "ok": True})
        return {
            "output_path": str(target),
            "weight_type": name,
            "requested_weight_type": requested,
            "per_channel": per_channel,
            "reduce_range": reduce_range,
            "input_size_bytes": source.stat().st_size,
            "size_bytes": target.stat().st_size,
            "elapsed_seconds": time.perf_counter() - started,
            **inspection,
            "attempts": attempts,
        }

    details = "; ".join(f"{item['weight_type']}: {item.get('error', 'failed')}" for item in attempts)
    raise RuntimeError(
        f"Dynamic quantization failed for {source}. Tried {details}. "
        "If QInt8/QUInt8 dynamic quantization is unsupported for this ORT build, use static QDQ quantization "
        "(onnxruntime.quantization.quantize_static with QuantFormat.QDQ and calibration data) instead."
    )


def _to_rows(matrix, name: str = "embeddings") -> list[list[float]]:
    """Convert a 2-D list/numpy array/torch tensor to finite float rows (no third-party imports)."""
    if hasattr(matrix, "detach") and callable(matrix.detach):
        matrix = matrix.detach().to("cpu").float().tolist()
    elif hasattr(matrix, "tolist") and callable(matrix.tolist):
        matrix = matrix.tolist()
    try:
        raw_rows = list(matrix)
    except TypeError as exc:
        raise ValueError(f"{name} must be a 2-D array-like of numbers") from exc
    if not raw_rows:
        raise ValueError(f"{name} must contain at least one row")
    rows: list[list[float]] = []
    for index, raw in enumerate(raw_rows):
        if isinstance(raw, (str, bytes)):
            raise ValueError(f"{name} must be 2-D; row {index} is not a numeric sequence")
        try:
            row = [float(value) for value in raw]
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be 2-D; row {index} is not a numeric sequence") from exc
        if not row:
            raise ValueError(f"{name} rows must be non-empty")
        if not all(math.isfinite(value) for value in row):
            raise ValueError(f"{name} contains NaN or infinite values at row {index}")
        rows.append(row)
    width = len(rows[0])
    for index, row in enumerate(rows):
        if len(row) != width:
            raise ValueError(f"{name} is ragged: row 0 has {width} values but row {index} has {len(row)}")
    return rows


def _normalize_rows(rows: list[list[float]], eps: float = 1e-12) -> tuple[list[list[float]], list[float]]:
    """Row-wise L2 normalization in float64-compatible Python floats; also returns raw |norm - 1|."""
    normalized: list[list[float]] = []
    deviations: list[float] = []
    for index, row in enumerate(rows):
        norm = math.sqrt(math.fsum(value * value for value in row))
        if norm <= eps:
            raise ValueError(f"cannot normalize row {index}: its L2 norm is {norm}")
        deviations.append(abs(norm - 1.0))
        inverse = 1.0 / norm
        normalized.append([value * inverse for value in row])
    return normalized, deviations


def embedding_parity_stats(
    reference: Any,
    candidate: Any,
    *,
    max_abs_tol: float | None = None,
    eps: float = 1e-12,
) -> dict[str, Any]:
    """Compare aligned embedding rows after L2-normalizing each row of both inputs.

    Inputs may be lists, numpy arrays or torch tensors of shape ``[N, D]``.
    Renormalizing makes the comparison directional and matches the notebook's
    parity definition (``max_abs_embedding_diff`` and ``mean_cosine``).  The norm
    deviations are still reported from the raw outputs so a missing normalization
    inside the exported graph is visible.

    Returns plain Python numbers (JSON-serializable): ``n``, ``dim``,
    ``max_abs_embedding_diff``, ``mean_abs_embedding_diff``, ``min_cosine``,
    ``mean_cosine``, ``max_cosine``, ``reference_max_norm_deviation``,
    ``candidate_max_norm_deviation``, ``max_abs_tol`` and ``within_max_abs_tol``
    (``None`` when no tolerance is supplied).
    """
    ref_rows = _to_rows(reference, "reference")
    cand_rows = _to_rows(candidate, "candidate")
    if len(ref_rows) != len(cand_rows):
        raise ValueError(f"row count mismatch: reference has {len(ref_rows)}, candidate has {len(cand_rows)}")
    if len(ref_rows[0]) != len(cand_rows[0]):
        raise ValueError(f"dimension mismatch: reference has {len(ref_rows[0])}, candidate has {len(cand_rows[0])}")
    if max_abs_tol is not None:
        if (
            isinstance(max_abs_tol, bool)
            or not isinstance(max_abs_tol, (int, float))
            or not math.isfinite(max_abs_tol)
            or max_abs_tol < 0
        ):
            raise ValueError("max_abs_tol must be a finite non-negative number or None")
        max_abs_tol = float(max_abs_tol)
    if isinstance(eps, bool) or not isinstance(eps, (int, float)) or eps < 0:
        raise ValueError("eps must be non-negative")

    ref_norm, ref_dev = _normalize_rows(ref_rows, eps=float(eps))
    cand_norm, cand_dev = _normalize_rows(cand_rows, eps=float(eps))
    max_abs = 0.0
    total_abs = 0.0
    total_values = 0
    cosines: list[float] = []
    for a_row, b_row in zip(ref_norm, cand_norm):
        row_abs = 0.0
        for a_value, b_value in zip(a_row, b_row):
            diff = abs(a_value - b_value)
            row_abs += diff
            if diff > max_abs:
                max_abs = diff
        total_abs += row_abs
        total_values += len(a_row)
        cosine = math.fsum(a_value * b_value for a_value, b_value in zip(a_row, b_row))
        cosines.append(max(-1.0, min(1.0, cosine)))
    return {
        "n": len(ref_rows),
        "dim": len(ref_rows[0]),
        "max_abs_embedding_diff": max_abs,
        "mean_abs_embedding_diff": total_abs / total_values,
        "min_cosine": min(cosines),
        "mean_cosine": math.fsum(cosines) / len(cosines),
        "max_cosine": max(cosines),
        "reference_max_norm_deviation": max(ref_dev),
        "candidate_max_norm_deviation": max(cand_dev),
        "max_abs_tol": max_abs_tol,
        "within_max_abs_tol": None if max_abs_tol is None else bool(max_abs <= max_abs_tol),
    }


def _ranking_consistency_python(
    ref_rows: list[list[float]], cand_rows: list[list[float]], doc_rows: list[list[float]], k: int
) -> dict[str, Any]:
    """Pure-stdlib ranking comparison on already L2-normalized rows."""
    def rank(query: list[float], docs: list[list[float]]) -> list[int]:
        scored = [(-math.fsum(a * b for a, b in zip(query, doc)), index) for index, doc in enumerate(docs)]
        scored.sort(key=lambda item: (item[0], item[1]))  # score descending, doc index ascending on ties
        return [index for _, index in scored[:k]]

    n_queries = len(ref_rows)
    top1 = overlap = set_match = ordered_match = ref_top1_in_cand = 0
    for ref_row, cand_row in zip(ref_rows, cand_rows):
        ref_top = rank(ref_row, doc_rows)
        cand_top = rank(cand_row, doc_rows)
        ref_set, cand_set = set(ref_top), set(cand_top)
        top1 += int(ref_top[0] == cand_top[0])
        overlap += len(ref_set & cand_set) / k
        set_match += int(ref_set == cand_set)
        ordered_match += int(ref_top == cand_top)
        ref_top1_in_cand += int(ref_top[0] in cand_set)
    return {
        "n_queries": n_queries,
        "n_docs": len(doc_rows),
        "k": k,
        "top1_agreement": top1 / n_queries,
        "topk_overlap": overlap / n_queries,
        "topk_exact_set_match": set_match / n_queries,
        "topk_ordered_match": ordered_match / n_queries,
        "reference_top1_in_candidate_topk": ref_top1_in_cand / n_queries,
    }


def ranking_consistency(
    reference_query_embeddings: Any,
    candidate_query_embeddings: Any,
    document_embeddings: Any,
    *,
    k: int = 5,
) -> dict[str, Any]:
    """Compare top-k document rankings of two aligned query-embedding matrices.

    Both query matrices have shape ``[Q, D]`` (row i is the same query encoded by
    the reference and candidate encoders); ``document_embeddings`` has shape
    ``[M, D]`` for the shared document pool.  Rows are L2-normalized, scored by
    inner product, and ranked descending with ties broken by ascending document
    index (stable sort).  ``k`` is clamped to ``M``.

    Returns ``n_queries``, ``n_docs``, ``k``, ``top1_agreement`` (same top-1 doc),
    ``topk_overlap`` (mean |ref top-k ∩ cand top-k| / k), ``topk_exact_set_match``
    (identical top-k sets), ``topk_ordered_match`` (identical ordered top-k lists)
    and ``reference_top1_in_candidate_topk`` (reference top-1 retained in the
    candidate's top-k).  Useful as a cheap pre-check before full R@1/R@5/MRR
    evaluation; it is not a replacement for quality metrics on the fresh test set.
    """
    ref = _to_rows(reference_query_embeddings, "reference_query_embeddings")
    cand = _to_rows(candidate_query_embeddings, "candidate_query_embeddings")
    docs = _to_rows(document_embeddings, "document_embeddings")
    if len(ref) != len(cand):
        raise ValueError(f"query row mismatch: reference has {len(ref)}, candidate has {len(cand)}")
    if len(ref[0]) != len(cand[0]) or len(ref[0]) != len(docs[0]):
        raise ValueError(
            f"dimension mismatch: reference {len(ref[0])}, candidate {len(cand[0])}, documents {len(docs[0])}"
        )
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError("k must be a positive integer")
    ref_norm, _ = _normalize_rows(ref)
    cand_norm, _ = _normalize_rows(cand)
    docs_norm, _ = _normalize_rows(docs)
    k_eff = min(k, len(docs_norm))

    try:
        import numpy as np
    except ImportError:
        return _ranking_consistency_python(ref_norm, cand_norm, docs_norm, k_eff)

    ref_matrix = np.asarray(ref_norm, dtype=np.float64)
    cand_matrix = np.asarray(cand_norm, dtype=np.float64)
    doc_matrix = np.asarray(docs_norm, dtype=np.float64)
    ref_order = np.argsort(-(ref_matrix @ doc_matrix.T), axis=1, kind="stable")[:, :k_eff]
    cand_order = np.argsort(-(cand_matrix @ doc_matrix.T), axis=1, kind="stable")[:, :k_eff]
    overlap_matrix = ref_order[:, :, None] == cand_order[:, None, :]
    overlaps = overlap_matrix.any(axis=2).sum(axis=1) / float(k_eff)
    set_matches = np.all(np.sort(ref_order, axis=1) == np.sort(cand_order, axis=1), axis=1)
    return {
        "n_queries": int(ref_order.shape[0]),
        "n_docs": len(docs_norm),
        "k": k_eff,
        "top1_agreement": float(np.mean(ref_order[:, 0] == cand_order[:, 0])),
        "topk_overlap": float(np.mean(overlaps)),
        "topk_exact_set_match": float(np.mean(set_matches)),
        "topk_ordered_match": float(np.mean(np.all(ref_order == cand_order, axis=1))),
        "reference_top1_in_candidate_topk": float(np.mean(np.any(cand_order == ref_order[:, :1], axis=1))),
    }
