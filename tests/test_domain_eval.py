"""Synthetic TEST_ONLY unit tests for tools/domain_eval.py.

No real collection, editorial or judgment records are present here. Run from
the repository root with either:

    python tests/test_domain_eval.py -v
    python -m unittest discover -s tests -p "test_domain_eval.py" -v
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import shutil
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import domain_eval as de

RATER_A = "TEST_ONLY_rater_a"
RATER_B = "TEST_ONLY_rater_b"
RUBRIC = "TEST_ONLY_v1"
EVIDENCE = {
    "answerable": "graded_hit",
    "verified_absent": "catalog_audit",
    "unresolved": "pool_only",
}


# ---------------------------------------------------------------------------
# TEST_ONLY record factories (schema-shaped, synthetic values only)
# ---------------------------------------------------------------------------


def judgment_row(
    query_id: str,
    asset_id: str,
    grade: int,
    *,
    stage: str = "final",
    rater_id: str = "TEST_ONLY_editor",
    rubric_version: str = RUBRIC,
) -> dict:
    return {
        "kind": "judgment",
        "query_id": query_id,
        "asset_id": asset_id,
        "rater_id": rater_id,
        "stage": stage,
        "grade": grade,
        "reason": "direct",
        "rubric_version": rubric_version,
    }


def coverage_row(query_id: str, status: str) -> dict:
    return {
        "kind": "coverage",
        "query_id": query_id,
        "reviewer_id": "TEST_ONLY_reviewer",
        "status": status,
        "evidence": EVIDENCE[status],
    }


def query_row(query_id: str) -> dict:
    suffix = query_id
    return {
        "kind": "query",
        "project_id": "TEST_ONLY_project",
        "split": "dev",
        "permission_id": "TEST_ONLY_permission",
        "redaction_checked": True,
        "language": "en",
        "query_id": query_id,
        "editor_id": "TEST_ONLY_editor",
        "session_id": f"TEST_ONLY_session_{suffix}",
        "task_id": f"TEST_ONLY_task_{suffix}",
        "source": "log",
        "text": f"TEST_ONLY query {query_id}",
        "intent": "TEST_ONLY intent",
        "must_have": [],
        "exclude": [],
        "category": "visual",
        "used_asset_ids": [],
    }


def asset_row(asset_id: str) -> dict:
    return {
        "kind": "asset",
        "project_id": "TEST_ONLY_project",
        "split": "dev",
        "permission_id": "TEST_ONLY_permission",
        "redaction_checked": True,
        "language": "en",
        "asset_id": asset_id,
        "source_id": f"TEST_ONLY_source_{asset_id}",
        "duplicate_family": f"TEST_ONLY_family_{asset_id}",
        "start_ms": 0,
        "end_ms": 1000,
        "description": f"TEST_ONLY asset {asset_id}",
        "description_source": "catalog",
        "tags": [],
        "transcript": "",
        "orientation": "landscape",
        "media_type": "video",
    }


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


@contextlib.contextmanager
def workspace_tmp(name: str):
    """A workspace-local fixture directory (never the system temp directory)."""
    base = Path(__file__).resolve().parent / "_domain_eval_tmp" / name
    shutil.rmtree(base, ignore_errors=True)
    base.mkdir(parents=True, exist_ok=True)
    try:
        yield base
    finally:
        shutil.rmtree(base, ignore_errors=True)
        try:
            base.parent.rmdir()  # remove the now-empty fixture root
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Agreement primitives
# ---------------------------------------------------------------------------


class WeightedAgreementTests(unittest.TestCase):
    def test_perfect_agreement_is_defined_and_passes(self):
        grades = [0, 1, 2, 3, 0, 2, 3, 1]
        report = de.agreement_report(grades, list(grades))
        self.assertAlmostEqual(report["weighted_kappa"], 1.0, places=12)
        self.assertEqual(report["binary_agreement"], 1.0)
        self.assertEqual(report["n_pairs"], len(grades))
        self.assertEqual(report["status"], "pass")

    def test_all_same_grade_kappa_is_undefined_and_inconclusive(self):
        for grade in range(4):
            with self.subTest(grade=grade):
                a = [grade] * 6
                b = [grade] * 6
                self.assertIsNone(de.linear_weighted_kappa(a, b))
                self.assertEqual(de.binary_agreement(a, b), 1.0)
                report = de.agreement_report(a, b)
                self.assertIsNone(report["weighted_kappa"])
                self.assertEqual(report["status"], "inconclusive")
        self.assertIsNone(de.linear_weighted_kappa([], []))
        self.assertIsNone(de.binary_agreement([], []))
        self.assertEqual(de.agreement_report([], [])["status"], "inconclusive")

    def test_weighted_kappa_known_small_example_is_24_over_29(self):
        # Five paired items:
        #   rater A: 0 1 2 2 3
        #   rater B: 0 1 1 2 3
        # Only one pair disagrees, by one grade:
        #   S_observed = sum |i-j| O_ij = 1, n = 5.
        # Marginals: A counts [1, 1, 2, 1] and B counts [1, 2, 1, 1]. Then
        #   S_expected = sum |i-j| r_i c_j = 29
        #   kappa = 1 - n * S_observed / S_expected = 1 - 5/29 = 24/29.
        # Equivalently, weighted observed disagreement is (1/3)/5 = 1/15
        # and weighted expected disagreement is 29/75, so 1 - (1/15)/(29/75).
        a = [0, 1, 2, 2, 3]
        b = [0, 1, 1, 2, 3]
        self.assertAlmostEqual(de.linear_weighted_kappa(a, b), 24 / 29, places=12)
        # Binary labels are A=[-, -, +, +, +], B=[-, -, -, +, +]: 4/5 agree.
        self.assertAlmostEqual(de.binary_agreement(a, b), 4 / 5, places=12)
        report = de.agreement_report(a, b)
        self.assertEqual(report["n_pairs"], 5)
        self.assertEqual(report["status"], "fail")  # binary 0.80 < 0.85
        self.assertEqual(report["thresholds"]["weighted_kappa_min"], 0.70)
        self.assertEqual(report["thresholds"]["binary_agreement_min"], 0.85)

    def test_binary_agreement_uses_grade_two_or_higher(self):
        # Numeric labels differ on every pair here, but both raters place the
        # same items on the same side of the grade >= 2 boundary.
        a = [0, 1, 2, 3, 1]
        b = [1, 1, 3, 2, 0]
        self.assertEqual(de.binary_agreement(a, b), 1.0)
        # Grade 1 is negative and grade 2 is positive, so these disagree.
        self.assertEqual(de.binary_agreement([1, 2], [2, 1]), 0.0)
        self.assertEqual(de.binary_agreement([2, 3], [2, 2]), 1.0)

    def test_bad_grade_inputs_raise(self):
        with self.assertRaises(ValueError):
            de.linear_weighted_kappa([0, 1], [0])
        for bad in (-1, 4, True, False, 1.0, "2"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                de.linear_weighted_kappa([bad], [0])


class AgreementFromJudgmentsTests(unittest.TestCase):
    def test_only_shared_blind_pairs_are_used(self):
        rows = [
            judgment_row("q1", "a1", 0, stage="blind", rater_id=RATER_A),
            judgment_row("q1", "a1", 0, stage="blind", rater_id=RATER_B),
            judgment_row("q1", "a2", 2, stage="blind", rater_id=RATER_A),
            judgment_row("q1", "a2", 2, stage="blind", rater_id=RATER_B),
            judgment_row("q2", "a3", 3, stage="blind", rater_id=RATER_A),
            judgment_row("q2", "a3", 3, stage="blind", rater_id=RATER_B),
            # One-sided pairs: must not enter kappa or binary agreement.
            judgment_row("q1", "a3", 1, stage="blind", rater_id=RATER_A),
            judgment_row("q2", "a1", 1, stage="blind", rater_id=RATER_B),
            # Final adjudication/rating rows: ignored by the default blind stage.
            judgment_row("q1", "a1", 1, stage="final", rater_id="TEST_ONLY_final"),
            judgment_row("q1", "a2", 3, stage="final", rater_id=RATER_A),
        ]
        a, b = de.paired_grades(rows, RATER_A, RATER_B)
        self.assertEqual(a, [0, 2, 3])
        self.assertEqual(b, [0, 2, 3])

        report = de.agreement_from_judgments(rows, RATER_A, RATER_B)
        self.assertEqual(report["n_pairs"], 3)
        self.assertEqual(report["n_only_a"], 1)
        self.assertEqual(report["n_only_b"], 1)
        self.assertAlmostEqual(report["weighted_kappa"], 1.0, places=12)
        self.assertEqual(report["binary_agreement"], 1.0)
        self.assertEqual(report["status"], "pass")
        self.assertEqual(report["stage"], "blind")
        self.assertEqual(report["rater_a"], RATER_A)
        self.assertEqual(report["rater_b"], RATER_B)

        with self.assertRaises(ValueError):
            de.agreement_from_judgments(rows, RATER_A, RATER_A)

    def test_duplicate_blind_rating_is_an_error(self):
        rows = [
            judgment_row("q1", "a1", 0, stage="blind", rater_id=RATER_A),
            judgment_row("q1", "a1", 0, stage="blind", rater_id=RATER_B),
            judgment_row("q1", "a1", 2, stage="blind", rater_id=RATER_A),
        ]
        with self.assertRaises(ValueError):
            de.agreement_from_judgments(rows, RATER_A, RATER_B)

    def test_rubric_version_filter_is_respected(self):
        rows = [
            judgment_row("q1", "a1", 0, stage="blind", rater_id=RATER_A),
            judgment_row("q1", "a1", 0, stage="blind", rater_id=RATER_B),
            judgment_row("q1", "a2", 2, stage="blind", rater_id=RATER_A),
            judgment_row("q1", "a2", 2, stage="blind", rater_id=RATER_B),
            judgment_row(
                "q1", "a3", 0, stage="blind", rater_id=RATER_A, rubric_version="TEST_ONLY_v2"
            ),
            judgment_row(
                "q1", "a3", 3, stage="blind", rater_id=RATER_B, rubric_version="TEST_ONLY_v2"
            ),
        ]
        v1 = de.agreement_from_judgments(rows, RATER_A, RATER_B, rubric_version=RUBRIC)
        self.assertEqual(v1["n_pairs"], 2)
        self.assertAlmostEqual(v1["weighted_kappa"], 1.0, places=12)
        self.assertEqual(v1["binary_agreement"], 1.0)
        self.assertEqual(v1["rubric_version"], RUBRIC)

        all_versions = de.agreement_from_judgments(rows, RATER_A, RATER_B)
        self.assertEqual(all_versions["n_pairs"], 3)
        self.assertLess(all_versions["weighted_kappa"], 1.0)
        self.assertLess(all_versions["binary_agreement"], 1.0)


class FinalQrelsTests(unittest.TestCase):
    def test_blind_rows_are_ignored_and_duplicate_final_rows_rejected(self):
        rows = [
            judgment_row("q1", "a1", 0, stage="blind", rater_id=RATER_A),
            judgment_row("q1", "a1", 3, stage="final"),
            judgment_row("q1", "a2", 0, stage="final"),
            judgment_row("q2", "a1", 2, stage="final"),
        ]
        self.assertEqual(de.final_qrels(rows), {"q1": {"a1": 3, "a2": 0}, "q2": {"a1": 2}})
        with self.assertRaises(ValueError):
            de.final_qrels(rows + [judgment_row("q1", "a1", 1, stage="final", rater_id="TEST_ONLY_f2")])


# ---------------------------------------------------------------------------
# Per-query metrics
# ---------------------------------------------------------------------------


class RetrievalMetricTests(unittest.TestCase):
    def test_success_at_k_threshold_and_short_ranking(self):
        grades = {"a": 1, "b": 2, "c": 0}
        self.assertEqual(de.success_at_k(["a", "c"], grades, 1), 0)
        # A short ranking is complete, not padded: all supplied items are
        # judged negatives, so Success@5 is a real zero.
        self.assertEqual(de.success_at_k(["a", "c"], grades, 5), 0)
        self.assertEqual(de.success_at_k([], grades, 5), 0)
        self.assertEqual(de.success_at_k(["a", "b"], grades, 1), 0)
        self.assertEqual(de.success_at_k(["a", "b"], grades, 2), 1)
        self.assertEqual(de.success_at_k(["a", "c", "b"], grades, 3), 1)
        # Grade 1 is not a hit; grade 2 is.
        self.assertEqual(de.success_at_k(["a"], {"a": 1}, 1), 0)
        self.assertEqual(de.success_at_k(["a"], {"a": 2}, 1), 1)
        self.assertEqual(de.success_at_k(["a"], {"a": 3}, 1), 1)

    def test_ndcg_at_5_hand_computed_gains_and_pooled_ideal(self):
        ranking = ["hit3", "neg0", "low1", "zero0", "two2"]
        grades = {
            "hit3": 3,  # gain 3 at rank 1
            "neg0": 0,  # gain 0
            "low1": 1,  # gain 0 (grade 1 is related but unusable)
            "zero0": 0,  # gain 0
            "two2": 2,  # gain 1 at rank 5
            "pool_only_three": 3,  # pooled judgment, not retrieved by this run
        }
        # Discounts: rank 1 -> log2(2)=1; rank 2 -> log2(3); rank 5 -> log2(6).
        dcg = 3.0 / 1.0 + 1.0 / math.log2(6)
        # Ideal gains are [3, 3, 1, 0, 0] from all final grades for the query,
        # including the grade-3 asset this run did not retrieve: ranks 1..3.
        idcg = 3.0 / 1.0 + 3.0 / math.log2(3) + 1.0 / math.log2(4)
        self.assertAlmostEqual(de.dcg_at_k(ranking, grades, 5), dcg, places=12)
        self.assertAlmostEqual(de.ideal_dcg_at_k(grades, 5), idcg, places=12)
        self.assertAlmostEqual(de.ndcg_at_k(ranking, grades, 5), dcg / idcg, places=12)

        best = ["pool_only_three", "hit3", "two2", "low1", "neg0"]
        self.assertAlmostEqual(de.ndcg_at_k(best, grades, 5), 1.0, places=12)
        # Gains by grade at ranks 1 and 2: grade 3 -> 3, grade 2 -> 1,
        # grades 1 and 0 -> 0.
        self.assertEqual(
            de.dcg_at_k(["g3", "g2", "g1", "g0"], {"g3": 3, "g2": 2, "g1": 1, "g0": 0}, 4),
            3.0 + 1.0 / math.log2(3),
        )
        self.assertEqual(de.dcg_at_k(["neg"], {"neg": 0}, 5), 0.0)
        # With no positive gain among supplied judgments the ideal is zero,
        # so nDCG is undefined rather than a made-up number.
        self.assertIsNone(de.ndcg_at_k(["neg"], {"neg": 0}, 5))

    def test_unjudged_is_unknown_not_a_negative(self):
        grades = {"a": 0, "b": 1, "p": 2}  # p establishes a positive ideal
        # Fully judged negatives are real zeroes.
        self.assertEqual(de.success_at_k(["a", "b"], grades, 5), 0)
        self.assertEqual(de.dcg_at_k(["a", "b"], grades, 5), 0.0)
        self.assertEqual(de.ndcg_at_k(["a", "b"], grades, 5), 0.0)
        # The same ranking with an unjudged item is unknown, not zero.
        self.assertIsNone(de.success_at_k(["a", "unjudged"], grades, 5))
        self.assertIsNone(de.dcg_at_k(["a", "unjudged"], grades, 5))
        self.assertIsNone(de.ndcg_at_k(["a", "unjudged"], grades, 5))
        self.assertIsNone(de.dcg_at_k(["a", "unjudged", "b"], grades, 5))
        # An observed grade-3 hit fixes Success@k even with another top-k
        # item unjudged, but nDCG is still undefined because the unjudged
        # item's gain could be anything.
        hit_grades = {"a": 3, "p": 2}
        self.assertEqual(de.success_at_k(["a", "unjudged"], hit_grades, 5), 1)
        self.assertIsNone(de.dcg_at_k(["a", "unjudged"], hit_grades, 5))
        self.assertIsNone(de.ndcg_at_k(["a", "unjudged"], hit_grades, 5))
        # Unjudged item outside the top k cannot block Success@k.
        self.assertEqual(de.success_at_k(["a", "unjudged"], hit_grades, 1), 1)
        self.assertIsNone(de.success_at_k(["unjudged", "a"], hit_grades, 1))
        self.assertEqual(de.success_at_k(["unjudged", "a"], hit_grades, 2), 1)

    def test_invalid_rankings_and_k_raise(self):
        with self.assertRaises(ValueError):
            de.success_at_k(["a", "a"], {"a": 0}, 5)
        for k in (0, -1, True):
            with self.subTest(k=k), self.assertRaises(ValueError):
                de.ndcg_at_k(["a"], {"a": 0}, k)
        with self.assertRaises(TypeError):
            de.success_at_k("abc", {"a": 0}, 5)


# ---------------------------------------------------------------------------
# Reports over coverage, judgments, queries/assets, runs
# ---------------------------------------------------------------------------


Q_A1 = "q_test_only_a1"
Q_A2 = "q_test_only_a2"
Q_ABS = "q_test_only_absent"
Q_UNRES = "q_test_only_unresolved"


def report_fixture():
    """Two answerable, one verified-absent and one unresolved request.

    Alpha puts a grade-3 hit at rank 1 for Q_A1 and finds the grade-2 item at
    rank 3 for Q_A2. Beta pushes the Q_A1 hit to rank 5 and misses Q_A2's
    positive entirely. Verified-absent and unresolved requests have only
    judged grades 0/1 and are excluded from macro quality metrics.
    """
    final_grades = {
        Q_A1: {"a1_g3": 3, "a1_g0": 0, "a1_g1": 1, "a1_g0b": 0, "a1_g2": 2},
        Q_A2: {"a2_g0": 0, "a2_g1": 1, "a2_g2": 2, "a2_g0b": 0, "a2_g1b": 1},
        Q_ABS: {"abs_g0": 0, "abs_g1": 1},
        Q_UNRES: {"unres_g0": 0, "unres_g1": 1},
    }
    judgments = [
        # A blind row is not ground truth and must not affect the report.
        judgment_row(Q_A1, "a1_g3", 0, stage="blind", rater_id=RATER_A),
    ]
    for query_id, per_query in final_grades.items():
        for asset_id, grade in per_query.items():
            judgments.append(judgment_row(query_id, asset_id, grade))

    coverage = [
        coverage_row(Q_UNRES, "unresolved"),
        coverage_row(Q_A1, "answerable"),
        coverage_row(Q_ABS, "verified_absent"),
        coverage_row(Q_A2, "answerable"),
    ]
    query_ids = [Q_A2, Q_UNRES, Q_A1, Q_ABS]
    queries = [{"query_id": query_id} for query_id in query_ids]
    all_assets = sorted(asset_id for per_query in final_grades.values() for asset_id in per_query)
    assets = [{"asset_id": asset_id} for asset_id in all_assets]
    systems = {
        "alpha": {
            Q_A1: ["a1_g3", "a1_g0", "a1_g1", "a1_g0b", "a1_g2"],
            Q_A2: ["a2_g0", "a2_g1", "a2_g2", "a2_g0b", "a2_g1b"],
            Q_ABS: ["abs_g0", "abs_g1"],
            Q_UNRES: ["unres_g0", "unres_g1"],
        },
        "beta": {
            Q_A1: ["a1_g0", "a1_g1", "a1_g0b", "a1_g2", "a1_g3"],
            # Beta omits the only positive (a2_g2); the four returned items
            # are all judged negatives, so this is a genuine miss.
            Q_A2: ["a2_g0", "a2_g1", "a2_g0b", "a2_g1b"],
            Q_ABS: ["abs_g0", "abs_g1"],
            Q_UNRES: ["unres_g0", "unres_g1"],
        },
    }
    return systems, judgments, coverage, queries, assets


class BuildReportTests(unittest.TestCase):
    def test_macro_success_and_pooled_ndcg_over_explicit_answerable_set(self):
        systems, judgments, coverage, queries, assets = report_fixture()
        report = de.build_report(systems, judgments, coverage, queries=queries, assets=assets)

        counts = report["coverage"]["counts"]
        self.assertEqual(
            counts,
            {
                "requests": 4,
                "answerable": 2,
                "verified_absent": 1,
                "unresolved": 1,
                "missing_coverage": 0,
            },
        )
        self.assertEqual(report["coverage"]["queries"]["answerable"], [Q_A1, Q_A2])
        self.assertEqual(report["coverage"]["queries"]["verified_absent"], [Q_ABS])
        self.assertEqual(report["coverage"]["queries"]["unresolved"], [Q_UNRES])
        self.assertEqual(report["coverage"]["queries"]["missing_coverage"], [])
        self.assertEqual(report["settings"]["ndcg_gains"], [0.0, 0.0, 1.0, 3.0])
        self.assertEqual(report["settings"]["k_values"], [1, 5])

        # Q_A1 pooled ideal: grades 3,2,1,0,0 -> gains [3,1,0,0,0] at ranks 1..3.
        idcg_a1 = 3.0 + 1.0 / math.log2(3)
        # Alpha Q_A1: grade 3 at rank 1, grade 2 at rank 5.
        ndcg_alpha_a1 = (3.0 + 1.0 / math.log2(6)) / idcg_a1
        # Alpha Q_A2: only gain 1 at rank 3, and ideal gain 1 at rank 1.
        ndcg_alpha_a2 = (1.0 / math.log2(4)) / 1.0
        # Beta Q_A1: grade 2 (gain 1) at rank 4 and grade 3 at rank 5.
        ndcg_beta_a1 = (1.0 / math.log2(5) + 3.0 / math.log2(6)) / idcg_a1

        alpha = report["systems"]["alpha"]
        self.assertEqual(alpha["status"], "ok")
        self.assertEqual(alpha["answerable_queries"], 2)
        self.assertAlmostEqual(alpha["metrics"]["success@1"], 0.5, places=12)  # 1 of 2
        self.assertAlmostEqual(alpha["metrics"]["success@5"], 1.0, places=12)  # 2 of 2
        self.assertAlmostEqual(
            alpha["metrics"]["ndcg@5"], (ndcg_alpha_a1 + ndcg_alpha_a2) / 2, places=12
        )
        self.assertEqual(
            alpha["metric_query_counts"], {"success@1": 2, "success@5": 2, "ndcg@5": 2}
        )
        self.assertEqual(alpha["incomplete_answerable_queries"], [])
        self.assertEqual(alpha["unjudged_top_items"], [])

        beta = report["systems"]["beta"]
        self.assertEqual(beta["status"], "ok")
        self.assertAlmostEqual(beta["metrics"]["success@1"], 0.0, places=12)
        self.assertAlmostEqual(beta["metrics"]["success@5"], 0.5, places=12)  # 1 of 2
        self.assertAlmostEqual(
            beta["metrics"]["ndcg@5"], (ndcg_beta_a1 + 0.0) / 2, places=12
        )
        self.assertEqual(
            beta["metric_query_counts"], {"success@1": 2, "success@5": 2, "ndcg@5": 2}
        )

        # Macro denominators are the 2 answerable queries, not all 4 requests:
        # alpha Success@1 0.5 (not 0.25), Success@5 1.0 (not 0.5).
        # Raw hit counts are still reported over all 4 requests.
        self.assertEqual(
            alpha["raw_hits"]["success@1"], {"hits": 1, "requests": 4, "unknown": 0}
        )
        self.assertEqual(
            alpha["raw_hits"]["success@5"], {"hits": 2, "requests": 4, "unknown": 0}
        )
        self.assertEqual(
            beta["raw_hits"]["success@1"], {"hits": 0, "requests": 4, "unknown": 0}
        )
        self.assertEqual(
            beta["raw_hits"]["success@5"], {"hits": 1, "requests": 4, "unknown": 0}
        )

        # Excluded requests are not given quality values, even for beta, whose
        # absent/unresolved rankings contain no graded hits either.
        for name in ("alpha", "beta"):
            per_query = report["systems"][name]["per_query"]
            self.assertTrue(per_query[Q_A1]["included_in_answerable_macro"])
            self.assertTrue(per_query[Q_A2]["included_in_answerable_macro"])
            for query_id, status in ((Q_ABS, "verified_absent"), (Q_UNRES, "unresolved")):
                entry = per_query[query_id]
                self.assertFalse(entry["included_in_answerable_macro"])
                self.assertEqual(entry["coverage_status"], status)
                self.assertIsNone(entry["success@1"])
                self.assertIsNone(entry["success@5"])
                self.assertIsNone(entry["ndcg@5"])
        beta_per_query = beta["per_query"]
        self.assertEqual(beta_per_query[Q_A1]["success@1"], 0)
        self.assertEqual(beta_per_query[Q_A2]["success@5"], 0)
        self.assertEqual(beta_per_query[Q_A2]["ndcg@5"], 0.0)

    def test_unjudged_is_unknown_in_report_not_a_negative(self):
        query_id = "q_test_only_unjudged"
        judgments = [
            judgment_row(query_id, "u0", 0),
            judgment_row(query_id, "u1", 1),
            judgment_row(query_id, "uhit", 3),
            judgment_row(query_id, "upool", 2),
            judgment_row(query_id, "u0b", 0),
        ]
        coverage = [coverage_row(query_id, "answerable")]
        systems = {
            # Top-5: judged hit at rank 4, but rank 2 is unjudged.
            "hit_with_unknown": {
                query_id: ["u0", "unseen", "u1", "uhit", "upool"]
            },
            # Top-5: no judged hit, with an unjudged item at rank 2.
            "no_observed_hit_with_unknown": {
                query_id: ["u0", "unseen", "u1"]
            },
            # Every retrieved item is judged (a short list); all are negatives.
            "fully_judged_short_miss": {
                query_id: ["u0", "u1"]
            },
            # The unjudged item is at rank 6, outside the evaluated top 5.
            "unjudged_at_rank_6": {
                query_id: ["uhit", "u0", "u1", "upool", "u0b", "unseen"]
            },
        }
        report = de.build_report(
            systems,
            judgments,
            coverage,
            queries=[{"query_id": query_id}],
        )
        systems_report = report["systems"]

        hit_unknown = systems_report["hit_with_unknown"]
        self.assertEqual(hit_unknown["status"], "incomplete_judgments")
        self.assertEqual(hit_unknown["incomplete_answerable_queries"], [query_id])
        self.assertEqual(
            hit_unknown["unjudged_top_items"],
            [{"query_id": query_id, "asset_id": "unseen", "rank": 2}],
        )
        # Success@1 uses only rank 1 (judged grade 0): a real zero. Success@5
        # is fixed by the observed grade-3 hit. nDCG@5 is unknown, not the
        # number one would get by scoring the unjudged rank-2 item as gain 0.
        self.assertEqual(hit_unknown["metrics"]["success@1"], 0.0)
        self.assertEqual(hit_unknown["metrics"]["success@5"], 1.0)
        self.assertIsNone(hit_unknown["metrics"]["ndcg@5"])
        self.assertEqual(
            hit_unknown["metric_query_counts"], {"success@1": 1, "success@5": 1, "ndcg@5": 0}
        )
        self.assertEqual(
            hit_unknown["raw_hits"]["success@5"], {"hits": 1, "requests": 1, "unknown": 0}
        )
        entry = hit_unknown["per_query"][query_id]
        self.assertEqual(entry["success@1"], 0)
        self.assertEqual(entry["success@5"], 1)
        self.assertIsNone(entry["ndcg@5"])
        self.assertEqual(entry["unjudged_in_top_n"], [{"asset_id": "unseen", "rank": 2}])

        miss_unknown = systems_report["no_observed_hit_with_unknown"]
        self.assertEqual(miss_unknown["status"], "incomplete_judgments")
        # Success@1 only looks at rank 1, which is judged 0. Success@5 has no
        # judged hit and an unjudged candidate, so it is unknown.
        self.assertEqual(miss_unknown["metrics"]["success@1"], 0.0)
        self.assertIsNone(miss_unknown["metrics"]["success@5"])
        self.assertIsNone(miss_unknown["metrics"]["ndcg@5"])
        self.assertEqual(
            miss_unknown["metric_query_counts"], {"success@1": 1, "success@5": 0, "ndcg@5": 0}
        )
        self.assertEqual(miss_unknown["per_query"][query_id]["success@5"], None)
        self.assertEqual(
            miss_unknown["raw_hits"]["success@1"], {"hits": 0, "requests": 1, "unknown": 0}
        )
        # No observed hit and an unjudged item in the top 5: raw hits are a
        # lower bound and the uncertainty is explicit.
        self.assertEqual(
            miss_unknown["raw_hits"]["success@5"], {"hits": 0, "requests": 1, "unknown": 1}
        )

        short_miss = systems_report["fully_judged_short_miss"]
        self.assertEqual(short_miss["status"], "ok")
        self.assertEqual(short_miss["incomplete_answerable_queries"], [])
        self.assertEqual(short_miss["metric_query_counts"], {"success@1": 1, "success@5": 1, "ndcg@5": 1})
        self.assertEqual(short_miss["metrics"]["success@1"], 0.0)
        self.assertEqual(short_miss["metrics"]["success@5"], 0.0)
        # Judged negatives are genuine zeros: DCG 0 / pooled ideal > 0.
        self.assertEqual(short_miss["metrics"]["ndcg@5"], 0.0)
        self.assertEqual(short_miss["per_query"][query_id]["unjudged_in_top_n"], [])
        self.assertEqual(
            short_miss["raw_hits"]["success@5"], {"hits": 0, "requests": 1, "unknown": 0}
        )

        rank_six = systems_report["unjudged_at_rank_6"]
        self.assertEqual(rank_six["status"], "ok")
        self.assertEqual(rank_six["incomplete_answerable_queries"], [])
        self.assertEqual(rank_six["per_query"][query_id]["unjudged_in_top_n"], [])
        # rank 1 uhit(3), rank 4 upool(2); ideal gains [3,1] at ranks 1..2.
        expected_ndcg = (3.0 + 1.0 / math.log2(5)) / (3.0 + 1.0 / math.log2(3))
        self.assertAlmostEqual(rank_six["metrics"]["ndcg@5"], expected_ndcg, places=12)
        self.assertEqual(rank_six["metrics"]["success@1"], 1.0)
        self.assertEqual(rank_six["metrics"]["success@5"], 1.0)

    def test_missing_coverage_is_reported_separately(self):
        query_id = "q_test_only_missing"
        report = de.build_report(
            {"only": {query_id: ["a0"]}},
            [judgment_row(query_id, "a0", 0)],
            [],
            queries=[{"query_id": query_id}],
        )
        self.assertEqual(
            report["coverage"]["counts"],
            {
                "requests": 1,
                "answerable": 0,
                "verified_absent": 0,
                "unresolved": 0,
                "missing_coverage": 1,
            },
        )
        self.assertEqual(report["coverage"]["queries"]["missing_coverage"], [query_id])
        self.assertEqual(report["coverage"]["queries"]["unresolved"], [])
        system = report["systems"]["only"]
        self.assertEqual(system["status"], "no_answerable_queries")
        self.assertEqual(system["answerable_queries"], 0)
        # No answerable queries: macro values are undefined, not zero.
        self.assertEqual(
            system["metrics"], {"success@1": None, "success@5": None, "ndcg@5": None}
        )
        self.assertEqual(
            system["metric_query_counts"], {"success@1": 0, "success@5": 0, "ndcg@5": 0}
        )
        self.assertEqual(
            system["raw_hits"]["success@5"], {"hits": 0, "requests": 1, "unknown": 0}
        )
        entry = system["per_query"][query_id]
        self.assertFalse(entry["included_in_answerable_macro"])
        self.assertEqual(entry["coverage_status"], "missing_coverage")
        self.assertIsNone(entry["ndcg@5"])

    def test_coverage_must_agree_with_final_graded_hits(self):
        query_id = "q_test_only_conflict"
        systems = {"s": {query_id: ["a0"]}}
        queries = [{"query_id": query_id}]

        # Marked answerable, but no final grade >= 2 exists anywhere.
        with self.assertRaises(ValueError):
            de.build_report(
                systems,
                [judgment_row(query_id, "a0", 0)],
                [coverage_row(query_id, "answerable")],
                queries=queries,
            )
        # A graded hit exists, so unresolved/verified_absent are inconsistent,
        # even though this particular run retrieved only a judged negative.
        for status in ("verified_absent", "unresolved"):
            with self.subTest(status=status), self.assertRaises(ValueError):
                de.build_report(
                    systems,
                    [judgment_row(query_id, "a0", 0), judgment_row(query_id, "hit", 2)],
                    [coverage_row(query_id, status)],
                    queries=queries,
                )
        # Evidence must match status even before hit consistency is checked.
        bad_evidence = coverage_row(query_id, "answerable")
        bad_evidence["evidence"] = "pool_only"
        with self.assertRaises(ValueError):
            de.build_report(
                systems,
                [judgment_row(query_id, "hit2", 2)],
                [bad_evidence],
                queries=queries,
            )
        # Missing coverage with a graded hit is an error, not silent exclusion.
        with self.assertRaises(ValueError):
            de.build_report(
                systems,
                [judgment_row(query_id, "hit3", 3)],
                [],
                queries=queries,
            )

    def test_system_query_sets_and_ranking_ids_are_validated(self):
        query_id = "q_test_only_scope"
        coverage = [coverage_row(query_id, "answerable")]
        judgments = [judgment_row(query_id, "a1", 2)]
        with self.assertRaises(ValueError):
            de.build_report(
                {"a": {query_id: ["a1"]}, "b": {}},
                judgments,
                coverage,
                queries=[{"query_id": query_id}],
            )
        with self.assertRaises(ValueError):
            de.build_report(
                {"a": {query_id: ["a1", "a1"]}},
                judgments,
                coverage,
                queries=[{"query_id": query_id}],
            )
        with self.assertRaises(ValueError):
            de.build_report(
                {"a": {query_id: ["not_in_assets"]}},
                judgments,
                coverage,
                queries=[{"query_id": query_id}],
                assets=[{"asset_id": "a1"}],
            )


# ---------------------------------------------------------------------------
# JSONL/JSON loaders and the CLI
# ---------------------------------------------------------------------------


class LoaderAndCliTests(unittest.TestCase):
    def test_loaders_and_report_cli_round_trip(self):
        # Workspace-local fixture directory only (TEST_ONLY records); this
        # avoids Windows sandbox chmod/cleanup restrictions on system temp.
        with workspace_tmp("report_cli") as base:
            records_dir = base / "records"
            records_dir.mkdir()

            queries = [query_row("q1")]
            assets = [asset_row("a1"), asset_row("a0")]
            judgments = [
                judgment_row("q1", "a1", 3),
                judgment_row("q1", "a0", 0),
            ]
            coverage = [coverage_row("q1", "answerable")]
            for name, rows in (
                ("queries", queries),
                ("assets", assets),
                ("judgments", judgments),
                ("coverage", coverage),
            ):
                write_jsonl(records_dir / f"{name}.jsonl", rows)

            loaded = de.load_records(records_dir)
            self.assertEqual(loaded["queries"], queries)
            self.assertEqual(loaded["assets"], assets)
            self.assertEqual(loaded["judgments"], judgments)
            self.assertEqual(loaded["coverage"], coverage)
            self.assertEqual(de.load_jsonl(records_dir / "queries.jsonl"), queries)

            systems = {"alpha": {"q1": ["a1", "a0"]}}
            runs_path = base / "runs.json"
            runs_path.write_text(json.dumps(systems), encoding="utf-8")
            self.assertEqual(de.load_runs(runs_path), systems)

            direct = de.build_report(
                systems, judgments, coverage, queries=queries, assets=assets
            )
            self.assertEqual(direct["coverage"]["counts"]["answerable"], 1)
            self.assertEqual(direct["systems"]["alpha"]["metrics"]["success@1"], 1.0)
            self.assertEqual(direct["systems"]["alpha"]["metrics"]["success@5"], 1.0)
            self.assertEqual(direct["systems"]["alpha"]["metrics"]["ndcg@5"], 1.0)

            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                exit_code = de.main(
                    [
                        "report",
                        "--records",
                        str(records_dir),
                        "--runs",
                        str(runs_path),
                    ]
                )
            self.assertEqual(exit_code, 0)
            self.assertEqual(json.loads(stdout.getvalue()), json.loads(json.dumps(direct)))

    def test_agreement_cli_reads_blind_judgments(self):
        with workspace_tmp("agreement_cli") as base:
            path = base / "judgments.jsonl"
            rows = []
            for index, (grade_a, grade_b) in enumerate(((0, 0), (2, 2), (3, 3)), 1):
                rows.append(judgment_row("q1", f"a{index}", grade_a, stage="blind", rater_id=RATER_A))
                rows.append(judgment_row("q1", f"a{index}", grade_b, stage="blind", rater_id=RATER_B))
            write_jsonl(path, rows)

            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                exit_code = de.main(
                    [
                        "agreement",
                        "--judgments",
                        str(path),
                        "--rater-a",
                        RATER_A,
                        "--rater-b",
                        RATER_B,
                    ]
                )
            self.assertEqual(exit_code, 0)
            result = json.loads(stdout.getvalue())
            self.assertEqual(result["n_pairs"], 3)
            self.assertAlmostEqual(result["weighted_kappa"], 1.0, places=12)
            self.assertEqual(result["binary_agreement"], 1.0)
            self.assertEqual(result["status"], "pass")
            self.assertEqual(result["stage"], "blind")


if __name__ == "__main__":
    unittest.main()
