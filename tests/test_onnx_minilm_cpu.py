"""Pure-stdlib unit tests for tools/onnx_minilm_cpu.py.

No torch, transformers, onnx, onnxruntime or numpy import is required by this file
(ranking_consistency uses numpy internally when it happens to be installed).  Run:

    .venv\\Scripts\\python.exe -m unittest discover -s tests -p "test_onnx_minilm_cpu.py" -v
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))
TMP_ROOT = ROOT / ".tmp"
TMP_ROOT.mkdir(exist_ok=True)


def _scratch_file(suffix: str = ".onnx") -> Path:
    """Create an empty scratch file directly in the existing workspace .tmp directory."""
    handle, name = tempfile.mkstemp(dir=TMP_ROOT, prefix="onnx_minilm_test_", suffix=suffix)
    os.close(handle)
    return Path(name)

import onnx_minilm_cpu as om


class QuantizedPathTests(unittest.TestCase):
    def test_appends_int8_before_suffix(self):
        self.assertEqual(
            om.quantized_model_path(Path("work") / "minilm_seed42_encoder.onnx"),
            Path("work") / "minilm_seed42_encoder_int8.onnx",
        )

    def test_missing_suffix_defaults_to_onnx(self):
        self.assertEqual(om.quantized_model_path(Path("model")), Path("model_int8.onnx"))

    def test_missing_source_raises_file_not_found(self):
        missing = TMP_ROOT / f"onnx_minilm_missing_{os.getpid()}.onnx"
        self.assertFalse(missing.exists())
        with self.assertRaises(FileNotFoundError):
            om.quantize_dynamic_int8(missing)

    def test_same_input_and_output_rejected_before_loading_ort(self):
        source = _scratch_file()
        try:
            source.write_bytes(b"placeholder")
            with self.assertRaises(ValueError):
                om.quantize_dynamic_int8(source, source)
            self.assertEqual(source.read_bytes(), b"placeholder")
        finally:
            source.unlink(missing_ok=True)

    def test_invalid_weight_type_rejected_before_loading_ort(self):
        source = _scratch_file()
        try:
            source.write_bytes(b"placeholder")
            with self.assertRaises(ValueError):
                om.quantize_dynamic_int8(source, weight_type="int4")
        finally:
            source.unlink(missing_ok=True)

    def test_lazy_class_is_advertised(self):
        self.assertIn("MinilmEncoder", dir(om))


class EmbeddingParityTests(unittest.TestCase):
    def test_scale_invariance_and_raw_norm_deviations(self):
        reference = [[3.0, 4.0], [0.0, 2.0]]
        candidate = [[6.0, 8.0], [0.0, 2.0]]
        stats = om.embedding_parity_stats(reference, candidate)
        self.assertEqual(stats["n"], 2)
        self.assertEqual(stats["dim"], 2)
        self.assertAlmostEqual(stats["max_abs_embedding_diff"], 0.0, places=12)
        self.assertAlmostEqual(stats["mean_abs_embedding_diff"], 0.0, places=12)
        self.assertAlmostEqual(stats["min_cosine"], 1.0, places=12)
        self.assertAlmostEqual(stats["mean_cosine"], 1.0, places=12)
        self.assertAlmostEqual(stats["max_cosine"], 1.0, places=12)
        self.assertAlmostEqual(stats["reference_max_norm_deviation"], 4.0, places=12)
        self.assertAlmostEqual(stats["candidate_max_norm_deviation"], 9.0, places=12)
        self.assertIsNone(stats["max_abs_tol"])
        self.assertIsNone(stats["within_max_abs_tol"])

    def test_known_perturbation_stats_and_tolerance(self):
        reference = [[1.0, 0.0], [0.0, 1.0]]
        candidate = [[0.8, 0.6], [0.0, 1.0]]
        stats = om.embedding_parity_stats(reference, candidate, max_abs_tol=0.7)
        self.assertAlmostEqual(stats["max_abs_embedding_diff"], 0.6, places=12)
        self.assertAlmostEqual(stats["mean_abs_embedding_diff"], 0.2, places=12)
        self.assertAlmostEqual(stats["min_cosine"], 0.8, places=12)
        self.assertAlmostEqual(stats["mean_cosine"], 0.9, places=12)
        self.assertAlmostEqual(stats["max_cosine"], 1.0, places=12)
        self.assertAlmostEqual(stats["candidate_max_norm_deviation"], 0.0, places=12)
        self.assertTrue(stats["within_max_abs_tol"])
        self.assertFalse(om.embedding_parity_stats(reference, candidate, max_abs_tol=0.5)["within_max_abs_tol"])

    def test_inputs_are_not_mutated_and_unnormalized_rows_are_accepted(self):
        reference = [[2.0, 0.0]]
        candidate = [[0.0, 5.0]]
        stats = om.embedding_parity_stats(reference, candidate)
        self.assertEqual(reference, [[2.0, 0.0]])
        self.assertEqual(candidate, [[0.0, 5.0]])
        self.assertAlmostEqual(stats["min_cosine"], 0.0, places=12)
        self.assertAlmostEqual(stats["max_abs_embedding_diff"], 1.0, places=12)

    def test_shape_and_value_errors(self):
        with self.assertRaises(ValueError):
            om.embedding_parity_stats([[1.0, 0.0]], [[1.0, 0.0], [0.0, 1.0]])
        with self.assertRaises(ValueError):
            om.embedding_parity_stats([[1.0, 0.0]], [[1.0, 0.0, 0.0]])
        with self.assertRaises(ValueError):
            om.embedding_parity_stats([[1.0, 0.0], [1.0]], [[1.0, 0.0], [1.0, 0.0]])
        with self.assertRaises(ValueError):
            om.embedding_parity_stats([1.0, 2.0], [1.0, 2.0])
        with self.assertRaises(ValueError):
            om.embedding_parity_stats([[1.0, float("nan")]], [[1.0, 0.0]])
        with self.assertRaises(ValueError):
            om.embedding_parity_stats([[0.0, 0.0]], [[1.0, 0.0]])
        with self.assertRaises(ValueError):
            om.embedding_parity_stats([[1.0, 0.0]], [[1.0, 0.0]], max_abs_tol=-1.0)


class RankingConsistencyTests(unittest.TestCase):
    DOCS = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
    REF_QUERIES = [list(row) for row in DOCS]
    # q0 and q3 are unchanged; q1 swaps its top-1 (doc1 -> doc2) but retains doc1 at rank 2;
    # q2 moves doc0 to rank 1 and doc3 to rank 2, pushing its reference top-1 (doc2) out of top-2.
    CAND_QUERIES = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.6, 0.8, 0.0],
        [0.8, 0.0, 0.0, 0.6],
        [0.0, 0.0, 0.0, 1.0],
    ]
    EXPECTED = {
        "n_queries": 4,
        "n_docs": 4,
        "k": 2,
        "top1_agreement": 0.5,
        "topk_overlap": 0.75,
        "topk_exact_set_match": 0.5,
        "topk_ordered_match": 0.5,
        "reference_top1_in_candidate_topk": 0.75,
    }

    def test_expected_metrics(self):
        result = om.ranking_consistency(self.REF_QUERIES, self.CAND_QUERIES, self.DOCS, k=2)
        self.assertEqual(set(result), set(self.EXPECTED))
        for key, expected in self.EXPECTED.items():
            if isinstance(expected, float):
                self.assertAlmostEqual(result[key], expected, places=12, msg=key)
            else:
                self.assertEqual(result[key], expected, msg=key)
        self.assertEqual(result, self.EXPECTED)

    def test_pure_python_fallback_matches(self):
        ref, _ = om._normalize_rows(om._to_rows(self.REF_QUERIES))
        cand, _ = om._normalize_rows(om._to_rows(self.CAND_QUERIES))
        docs, _ = om._normalize_rows(om._to_rows(self.DOCS))
        self.assertEqual(om._ranking_consistency_python(ref, cand, docs, 2), self.EXPECTED)

    def test_row_scaling_and_tied_reference_self_consistency(self):
        ref_scaled = [[0.25 * x for x in row] for row in self.REF_QUERIES]
        cand_scaled = [[5.0 * x for x in row] for row in self.CAND_QUERIES]
        docs_scaled = [[3.0 * x for x in row] for row in self.DOCS]
        result = om.ranking_consistency(ref_scaled, cand_scaled, docs_scaled, k=2)
        self.assertEqual(result, self.EXPECTED)
        self_consistent = om.ranking_consistency(self.DOCS, self.DOCS, self.DOCS, k=2)
        self.assertEqual(self_consistent["top1_agreement"], 1.0)
        self.assertEqual(self_consistent["topk_ordered_match"], 1.0)
        self.assertEqual(self_consistent["topk_overlap"], 1.0)

    def test_k_is_clamped_to_document_count(self):
        result = om.ranking_consistency(self.REF_QUERIES, self.CAND_QUERIES, self.DOCS, k=10)
        self.assertEqual(result["k"], 4)
        self.assertEqual(result["topk_overlap"], 1.0)
        self.assertEqual(result["topk_exact_set_match"], 1.0)
        self.assertEqual(result["reference_top1_in_candidate_topk"], 1.0)
        self.assertEqual(result["top1_agreement"], 0.5)
        self.assertEqual(result["topk_ordered_match"], 0.5)

    def test_errors(self):
        with self.assertRaises(ValueError):
            om.ranking_consistency(self.REF_QUERIES[:1], self.CAND_QUERIES, self.DOCS, k=2)
        with self.assertRaises(ValueError):
            om.ranking_consistency([[1.0, 0.0, 0.0]], [[1.0, 0.0, 0.0]], self.DOCS, k=2)
        with self.assertRaises(ValueError):
            om.ranking_consistency(self.REF_QUERIES, self.CAND_QUERIES, self.DOCS, k=0)
        with self.assertRaises(ValueError):
            om.ranking_consistency(self.REF_QUERIES, self.CAND_QUERIES, self.DOCS, k=True)
        with self.assertRaises(ValueError):
            om.ranking_consistency([[0.0, 0.0, 0.0, 0.0]], [[1.0, 0.0, 0.0, 0.0]], self.DOCS, k=2)


if __name__ == "__main__":
    unittest.main()
