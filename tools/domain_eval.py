"""Domain-retrieval evaluation metrics for the PlixMedia retrieval sprint.

Pure standard-library Python 3.10+. Implements the definitions in
``retrieval-sprint/kit/README.md`` ("Reviewing results" and "Decisions to
freeze before running"):

* linear-weighted Cohen's kappa for grades 0, 1, 2, 3 with disagreement
  weights ``|i - j| / 3``, and binary agreement at grade >= 2;
* per-query Success@k and pooled nDCG@k with gains ``[0, 0, 1, 3]`` and
  ``log2(rank + 1)`` discount (ranks start at 1);
* a report that separates ``answerable``, ``verified_absent`` and
  ``unresolved`` requests, includes raw hit counts over *all* requests, and
  never turns an unjudged pair into a grade-0 negative.

Inputs
------
Record dictionaries follow ``retrieval-sprint/kit/records.schema.json``.
JSONL tables are expected to have passed the kit's ``validate.py`` (which
needs the third-party ``jsonschema`` package); the loaders here only parse
them, and ``build_report`` re-checks the invariants that affect the metrics.
They do not verify consent, permissions, redaction, splits or independence.

``judgments``: iterable of judgment records. Only ``stage == "final"`` rows
are ground truth for retrieval metrics; blind ratings are used only by the
agreement helpers (default ``stage="blind"``). There may be at most one final
row per ``(query_id, asset_id)``. A final grade >= 2 is a graded hit.

``coverage``: iterable of coverage records, one per query. ``status`` and
``evidence`` must match: ``answerable``/``graded_hit``,
``verified_absent``/``catalog_audit``, ``unresolved``/``pool_only``.
``build_report`` also requires the coverage status to agree with the final
judgments: a query is ``answerable`` exactly when at least one final grade
>= 2 exists for it. A request without a coverage row is reported as
``missing_coverage``; it is not folded into ``unresolved``.

``queries`` / ``assets`` (optional): iterables of query / asset records. Only
``query_id`` and ``asset_id`` are read; they define the request universe and
let the report reject unknown IDs / duplicate records. All inputs must
describe the same evaluated scope (for example a single split); filter the
tables before calling.

``systems``: mapping ``{system_name: {query_id: [asset_id, ...]}}``. Each
list is the complete supplied ranking for that query, best first (index 0 is
rank 1). A list shorter than k means the system returned fewer items; it is
not padded with unjudged items. Duplicate asset IDs and unequal query key
sets across systems are errors. When the query table is supplied, every
system must rank exactly its query IDs.

Unjudged pairs
--------------
A pair absent from the final judgments is unknown, not grade 0:

* ``success_at_k`` is 1 as soon as a judged grade >= 2 occurs in the top k,
  0 only when every top-k item is judged and none is relevant, and ``None``
  when no judged hit exists but an unjudged item is in the top k.
* ``dcg_at_k`` / ``ndcg_at_k`` return ``None`` if any top-k item is unjudged.
* ``build_report`` averages a metric over the full answerable set only when
  that metric is defined for every answerable query; otherwise the aggregate
  is ``None`` and the query is listed under ``incomplete_answerable_queries``.
  ``metric_query_counts`` says how many answerable queries had a defined
  value. It also lists the unjudged top items.
* Raw hit counts (``hits``, ``requests``, ``unknown``) are observational:
  ``unknown`` counts requests whose top k has at least one unjudged item and
  no observed graded hit.

The ideal DCG uses the gains of all final judgments supplied for that query,
including judged assets the system did not retrieve (the pooled qrels).
Macro metrics are proportions in [0, 1] over the explicit answerable set.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

GRADES: tuple[int, ...] = (0, 1, 2, 3)
NDCG_GAINS: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 3.0)
RELEVANCE_THRESHOLD = 2
COVERAGE_STATUSES: tuple[str, ...] = ("answerable", "verified_absent", "unresolved")
COVERAGE_EVIDENCE: dict[str, str] = {
    "answerable": "graded_hit",
    "verified_absent": "catalog_audit",
    "unresolved": "pool_only",
}
MISSING_COVERAGE = "missing_coverage"
DEFAULT_MIN_WEIGHTED_KAPPA = 0.70
DEFAULT_MIN_BINARY_AGREEMENT = 0.85
TABLE_NAMES: tuple[str, ...] = ("queries", "assets", "judgments", "coverage")


# ---------------------------------------------------------------------------
# Agreement
# ---------------------------------------------------------------------------


def _check_grade(value: Any, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{where}: grade must be an integer in {{0,1,2,3}}, got {value!r}")
    if value < 0 or value > 3:
        raise ValueError(f"{where}: grade {value!r} is outside 0..3")
    return value


def _paired_grades(
    rater_a: Iterable[int], rater_b: Iterable[int]
) -> tuple[list[int], list[int]]:
    """Materialise and validate two grade sequences of equal length."""
    try:
        a = list(rater_a)
        b = list(rater_b)
    except TypeError as exc:  # non-iterable input
        raise TypeError("rater ratings must be iterable sequences of grades") from exc
    if len(a) != len(b):
        raise ValueError(
            f"raters must have the same number of grades: {len(a)} != {len(b)}"
        )
    for index, (x, y) in enumerate(zip(a, b)):
        a[index] = _check_grade(x, f"rater_a[{index}]")
        b[index] = _check_grade(y, f"rater_b[{index}]")
    return a, b


def linear_weighted_kappa(
    rater_a: Sequence[int], rater_b: Sequence[int]
) -> float | None:
    """Linear-weighted Cohen's kappa for grades 0, 1, 2, 3.

    Inputs are two equally long sequences of integer grades, paired by index.
    Disagreement weights are ``w(i, j) = |i - j| / 3`` and

        kappa = 1 - sum_ij w_ij * O_ij / sum_ij w_ij * E_ij

    where ``O`` is the 4x4 observed confusion matrix and ``E_ij`` its
    chance-expected count ``row_i * col_j / n``. With these weights the
    expression simplifies to ``1 - n * sum(|i-j| O_ij) / sum(|i-j| r_i c_j)``.

    Returns ``None`` when kappa is undefined: no pairs, or zero expected
    weighted disagreement (both raters used only one common grade, so
    agreement is perfect but chance agreement cannot be estimated). Callers
    must treat ``None`` as inconclusive rather than as 0 or 1.
    """
    a, b = _paired_grades(rater_a, rater_b)
    n = len(a)
    if n == 0:
        return None

    observed = 0
    row_counts = [0, 0, 0, 0]
    col_counts = [0, 0, 0, 0]
    for x, y in zip(a, b):
        observed += abs(x - y)
        row_counts[x] += 1
        col_counts[y] += 1

    expected = sum(
        abs(i - j) * row_counts[i] * col_counts[j] for i in range(4) for j in range(4)
    )
    if expected == 0:
        return None
    return 1.0 - (n * observed) / expected


def binary_agreement(rater_a: Sequence[int], rater_b: Sequence[int]) -> float | None:
    """Proportion of pairs agreeing after binarising at grade >= 2.

    Inputs are two equally long sequences of integer grades in 0..3, paired
    by index. Returns a proportion in [0, 1], or ``None`` for zero pairs.
    A grade of 1 is negative; a grade of 2 is positive.
    """
    a, b = _paired_grades(rater_a, rater_b)
    if not a:
        return None
    agreed = sum((x >= RELEVANCE_THRESHOLD) == (y >= RELEVANCE_THRESHOLD) for x, y in zip(a, b))
    return agreed / len(a)


def agreement_report(
    rater_a: Sequence[int],
    rater_b: Sequence[int],
    *,
    min_weighted_kappa: float = DEFAULT_MIN_WEIGHTED_KAPPA,
    min_binary_agreement: float = DEFAULT_MIN_BINARY_AGREEMENT,
) -> dict[str, Any]:
    """Return kappa, binary agreement and an agreement-gate status.

    ``status`` is ``"inconclusive"`` when weighted kappa (or binary
    agreement) is undefined, otherwise ``"pass"`` when weighted kappa is at
    least ``min_weighted_kappa`` and binary agreement is at least
    ``min_binary_agreement``, and ``"fail"`` otherwise. The defaults are the
    protocol gates 0.70 and 0.85; thresholds are reported in the result.
    """
    a, b = _paired_grades(rater_a, rater_b)
    kappa = linear_weighted_kappa(a, b)
    binary = binary_agreement(a, b)
    if kappa is None or binary is None:
        status = "inconclusive"
    elif kappa >= min_weighted_kappa and binary >= min_binary_agreement:
        status = "pass"
    else:
        status = "fail"
    return {
        "n_pairs": len(a),
        "weighted_kappa": kappa,
        "binary_agreement": binary,
        "status": status,
        "thresholds": {
            "weighted_kappa_min": min_weighted_kappa,
            "binary_agreement_min": min_binary_agreement,
        },
    }


def _record_id(row: Mapping[str, Any], field: str, where: str) -> str:
    value = row.get(field)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{where}: {field} must be a non-empty string")
    return value


def _paired_from_judgments(
    judgments: Iterable[Mapping[str, Any]],
    rater_a: str,
    rater_b: str,
    *,
    stage: str,
    rubric_version: str | None,
) -> tuple[list[int], list[int], int, int]:
    """Select shared (query_id, asset_id) pairs for two raters.

    Returns ``(grades_a, grades_b, n_only_a, n_only_b)``. The grade lists are
    aligned over the intersection of pairs, sorted by (query_id, asset_id).
    """
    if stage not in ("blind", "final"):
        raise ValueError("stage must be 'blind' or 'final'")
    if rater_a == rater_b:
        raise ValueError("rater_a and rater_b must identify two different raters")

    ratings: dict[str, dict[tuple[str, str], int]] = {rater_a: {}, rater_b: {}}
    for index, row in enumerate(judgments, 1):
        if not isinstance(row, Mapping):
            raise ValueError(f"judgment row {index}: expected a mapping, got {type(row).__name__}")
        if row.get("stage") != stage:
            continue
        rater = row.get("rater_id")
        if rater not in ratings:
            continue
        if rubric_version is not None and row.get("rubric_version") != rubric_version:
            continue
        where = f"judgment row {index}"
        query_id = _record_id(row, "query_id", where)
        asset_id = _record_id(row, "asset_id", where)
        grade = _check_grade(row.get("grade"), where)
        key = (query_id, asset_id)
        if key in ratings[rater]:
            raise ValueError(
                f"duplicate {stage} rating by rater {rater!r} for "
                f"query_id={query_id!r}, asset_id={asset_id!r}"
            )
        ratings[rater][key] = grade

    keys_a = set(ratings[rater_a])
    keys_b = set(ratings[rater_b])
    common = sorted(keys_a & keys_b)
    return (
        [ratings[rater_a][key] for key in common],
        [ratings[rater_b][key] for key in common],
        len(keys_a - keys_b),
        len(keys_b - keys_a),
    )


def paired_grades(
    judgments: Iterable[Mapping[str, Any]],
    rater_a: str,
    rater_b: str,
    *,
    stage: str = "blind",
    rubric_version: str | None = None,
) -> tuple[list[int], list[int]]:
    """Return aligned grade lists for two raters on their shared pairs.

    ``judgments`` is an iterable of judgment records. Only rows with the
    requested ``stage`` (default ``"blind"``, i.e. before adjudication) and
    the given ``rubric_version`` (when not ``None``) are considered. Pair keys
    are ``(query_id, asset_id)`` and are sorted for determinism; pairs rated
    by only one rater are excluded. Duplicate ratings by the same rater for a
    pair are an error.
    """
    a, b, _, _ = _paired_from_judgments(
        judgments, rater_a, rater_b, stage=stage, rubric_version=rubric_version
    )
    return a, b


def agreement_from_judgments(
    judgments: Iterable[Mapping[str, Any]],
    rater_a: str,
    rater_b: str,
    *,
    stage: str = "blind",
    rubric_version: str | None = None,
    min_weighted_kappa: float = DEFAULT_MIN_WEIGHTED_KAPPA,
    min_binary_agreement: float = DEFAULT_MIN_BINARY_AGREEMENT,
) -> dict[str, Any]:
    """Compute an :func:`agreement_report` from judgment records.

    Adds the rater IDs, stage, rubric filter and the counts of pairs rated
    only by rater A or only by rater B. Use the default ``stage="blind"`` and
    compute this before adjudication, as required by the protocol.
    """
    a, b, only_a, only_b = _paired_from_judgments(
        judgments, rater_a, rater_b, stage=stage, rubric_version=rubric_version
    )
    report = agreement_report(
        a,
        b,
        min_weighted_kappa=min_weighted_kappa,
        min_binary_agreement=min_binary_agreement,
    )
    report.update(
        {
            "rater_a": rater_a,
            "rater_b": rater_b,
            "stage": stage,
            "rubric_version": rubric_version,
            "n_only_a": only_a,
            "n_only_b": only_b,
        }
    )
    return report


# ---------------------------------------------------------------------------
# Final qrels and per-query retrieval metrics
# ---------------------------------------------------------------------------


def final_qrels(
    judgments: Iterable[Mapping[str, Any]],
) -> dict[str, dict[str, int]]:
    """Index final grades as ``{query_id: {asset_id: grade}}``.

    ``judgments`` is an iterable of judgment records (validated JSONL rows or
    equivalent dictionaries). Rows with ``stage == "blind"`` are ignored.
    Every row's ``stage`` must be ``"blind"`` or ``"final"``; final grades
    must be integers in 0..3. Multiple final rows for one
    ``(query_id, asset_id)`` pair, or malformed rows, raise ``ValueError``.
    """
    qrels: dict[str, dict[str, int]] = {}
    for index, row in enumerate(judgments, 1):
        if not isinstance(row, Mapping):
            raise ValueError(f"judgment row {index}: expected a mapping, got {type(row).__name__}")
        stage = row.get("stage")
        if stage not in ("blind", "final"):
            raise ValueError(f"judgment row {index}: stage must be 'blind' or 'final'")
        if stage != "final":
            continue
        where = f"judgment row {index}"
        query_id = _record_id(row, "query_id", where)
        asset_id = _record_id(row, "asset_id", where)
        grade = _check_grade(row.get("grade"), where)
        per_query = qrels.setdefault(query_id, {})
        if asset_id in per_query:
            raise ValueError(
                f"multiple final judgments for query_id={query_id!r}, asset_id={asset_id!r}"
            )
        per_query[asset_id] = grade
    return qrels


def _validate_k(k: Any, name: str = "k") -> int:
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError(f"{name} must be a positive integer, got {k!r}")
    return k


def _validated_ranking(ranked_ids: Any, where: str = "ranked_ids") -> list[str]:
    """Return the ranking as a list of unique, non-empty asset-ID strings."""
    if isinstance(ranked_ids, (str, bytes)):
        raise TypeError(f"{where}: expected a ranked sequence of asset IDs, not a single string")
    try:
        ids = list(ranked_ids)
    except TypeError as exc:
        raise TypeError(f"{where}: expected a ranked sequence of asset IDs") from exc
    seen: set[str] = set()
    for rank, asset_id in enumerate(ids, 1):
        if not isinstance(asset_id, str) or not asset_id:
            raise ValueError(f"{where}: asset IDs must be non-empty strings, got {asset_id!r} at rank {rank}")
        if asset_id in seen:
            raise ValueError(f"{where}: duplicate asset_id {asset_id!r} at rank {rank}")
        seen.add(asset_id)
    return ids


def success_at_k(
    ranked_ids: Sequence[str], grades: Mapping[str, int], k: int = 5
) -> int | None:
    """Return per-query Success@k: 1 for a graded hit in the top k, else 0.

    ``ranked_ids`` is one query's ranking, best first; ``grades`` maps the
    asset IDs judged for that query to final grades 0..3. A hit is a grade
    >= 2. A list shorter than k is treated as ending, not padded.

    Returns ``None`` (unknown) when no judged hit occurs in the top k but at
    least one top-k item is unjudged. An unjudged item is never treated as a
    negative. If a judged hit is present, returns 1 even if other top-k items
    are unjudged. Returns 0 only when every top-k item is judged and none is
    a hit (including when the ranking is empty).
    """
    k = _validate_k(k)
    ids = _validated_ranking(ranked_ids)
    missing = False
    for asset_id in ids[:k]:
        if asset_id not in grades:
            missing = True
            continue
        grade = _check_grade(grades[asset_id], f"grades[{asset_id!r}]")
        if grade >= RELEVANCE_THRESHOLD:
            return 1
    return None if missing else 0


def dcg_at_k(
    ranked_ids: Sequence[str], grades: Mapping[str, int], k: int = 5
) -> float | None:
    """Discounted cumulative gain at k for a single query.

    Gains are ``NDCG_GAINS = (0, 0, 1, 3)`` for grades 0..3; the discount at
    1-based rank r is ``log2(r + 1)``. ``grades`` maps asset IDs judged for
    this query to final grades. Returns ``None`` if any of the top-k retrieved
    items is unjudged (missing is not a grade of 0); a ranking shorter than k
    simply contributes fewer positions. All-negative judged rankings return
    0.0.
    """
    k = _validate_k(k)
    ids = _validated_ranking(ranked_ids)
    total = 0.0
    for rank, asset_id in enumerate(ids[:k], 1):
        if asset_id not in grades:
            return None
        grade = _check_grade(grades[asset_id], f"grades[{asset_id!r}]")
        total += NDCG_GAINS[grade] / math.log2(rank + 1)
    return total


def ideal_dcg_at_k(grades: Mapping[str, int], k: int = 5) -> float:
    """Ideal DCG@k over all judged assets for one query.

    The gains of every grade in ``grades`` are sorted descending and the best
    k are discounted by ``log2(rank + 1)``. This is the pooled-qrels ideal:
    it includes relevant assets the system did not retrieve. Returns 0.0 if
    there are no positive-gain judgments.
    """
    k = _validate_k(k)
    gains = sorted(
        (NDCG_GAINS[_check_grade(grade, f"grades[{asset_id!r}]")] for asset_id, grade in grades.items()),
        reverse=True,
    )[:k]
    return sum(gain / math.log2(rank + 1) for rank, gain in enumerate(gains, 1))


def ndcg_at_k(
    ranked_ids: Sequence[str], grades: Mapping[str, int], k: int = 5
) -> float | None:
    """Pooled nDCG@k for a single query: ``dcg_at_k / ideal_dcg_at_k``.

    ``grades`` must contain the query's final judgments (pooled qrels), not
    merely grades for retrieved items, so the ideal ranking is the best k
    gains among all judged assets. Returns ``None`` if any top-k item is
    unjudged, or if the ideal DCG is zero (score undefined; e.g. no positive
    gain among the supplied judgments). Judged negatives contribute gain 0.
    """
    k = _validate_k(k)
    dcg = dcg_at_k(ranked_ids, grades, k)
    if dcg is None:
        return None
    ideal = ideal_dcg_at_k(grades, k)
    if ideal == 0.0:
        return None
    return dcg / ideal


# ---------------------------------------------------------------------------
# Report over the four kit tables and one or more system runs
# ---------------------------------------------------------------------------


def _normalise_k_values(k_values: Iterable[int]) -> tuple[int, ...]:
    if isinstance(k_values, (str, bytes)):
        raise TypeError("k_values must be an iterable of positive integers")
    try:
        values = [_validate_k(k, "k_values entry") for k in k_values]
    except TypeError as exc:
        raise TypeError("k_values must be an iterable of positive integers") from exc
    if not values:
        raise ValueError("k_values must not be empty")
    return tuple(sorted(set(values)))


def _coverage_index(coverage: Iterable[Mapping[str, Any]]) -> dict[str, str]:
    """Validate coverage rows and return ``{query_id: status}``."""
    if isinstance(coverage, Mapping):
        raise TypeError("coverage must be an iterable of coverage record dictionaries")
    result: dict[str, str] = {}
    for index, row in enumerate(coverage, 1):
        where = f"coverage row {index}"
        if not isinstance(row, Mapping):
            raise ValueError(f"{where}: expected a mapping, got {type(row).__name__}")
        query_id = _record_id(row, "query_id", where)
        if query_id in result:
            raise ValueError(f"coverage: duplicate query_id {query_id!r}")
        status = row.get("status")
        if status not in COVERAGE_EVIDENCE:
            raise ValueError(
                f"{where}: status must be one of {list(COVERAGE_STATUSES)}, got {status!r}"
            )
        expected_evidence = COVERAGE_EVIDENCE[status]
        if row.get("evidence") != expected_evidence:
            raise ValueError(
                f"{where}: evidence must be {expected_evidence!r} when status is {status!r}, "
                f"got {row.get('evidence')!r}"
            )
        result[query_id] = status
    return result


def _table_ids(
    rows: Iterable[Mapping[str, Any]], field: str, table: str
) -> set[str]:
    """Read the unique IDs from a query or asset table."""
    if isinstance(rows, Mapping):
        raise TypeError(f"{table} must be an iterable of record dictionaries, not a single mapping")
    ids: set[str] = set()
    for index, row in enumerate(rows, 1):
        if not isinstance(row, Mapping):
            raise ValueError(f"{table} row {index}: expected a mapping, got {type(row).__name__}")
        value = _record_id(row, field, f"{table} row {index}")
        if value in ids:
            raise ValueError(f"{table}: duplicate {field} {value!r}")
        ids.add(value)
    return ids


def build_report(
    systems: Mapping[str, Mapping[str, Sequence[str]]],
    judgments: Iterable[Mapping[str, Any]],
    coverage: Iterable[Mapping[str, Any]],
    queries: Iterable[Mapping[str, Any]] | None = None,
    assets: Iterable[Mapping[str, Any]] | None = None,
    *,
    k_values: Iterable[int] = (1, 5),
    ndcg_k: int = 5,
) -> dict[str, Any]:
    """Evaluate one or more systems over an explicit answerable set.

    Parameters
    ----------
    systems:
        ``{system_name: {query_id: [asset_id, ...]}}``; see the module
        docstring for ranking rules. All systems must rank the same query IDs.
    judgments, coverage, queries, assets:
        Validated record dictionaries (or ``None`` for the optional query and
        asset tables). The same scope must be supplied to all four tables.
    k_values:
        Positive Success@k cutoffs; default ``(1, 5)``.
    ndcg_k:
        nDCG cutoff; default 5.

    The answerable set comes from coverage (and is validated against final
    graded hits); it is identical for every system. ``verified_absent``,
    ``unresolved`` and ``missing_coverage`` requests are excluded from macro
    quality metrics. If ``queries`` is omitted, the request universe is the
    common ranking-key set. If supplied, each system must rank exactly the
    query IDs in the table.

    Returns a JSON-serialisable report:

    ``settings``
        ``k_values``, ``ndcg_k``, ``relevance_threshold``, ``ndcg_gains``.
    ``coverage.counts``
        ``requests``, ``answerable``, ``verified_absent``, ``unresolved``,
        ``missing_coverage``.
    ``coverage.queries``
        Sorted query-ID lists for each of those classifications (the five
        keys, including ``missing_coverage``).
    ``systems[name].metrics``
        ``success@k`` for each k and ``ndcg@<ndcg_k>``: macro means over the
        full answerable set, or ``None`` when no query is answerable or when
        the metric is not defined for every answerable query.
    ``systems[name].metric_query_counts``
        Number of answerable queries that had a defined value for each
        metric. A metric equals the mean of exactly these values.
    ``systems[name].raw_hits["success@k"]``
        ``{"hits", "requests", "unknown"}`` over all requests: observed
        graded hits in the top k, the denominator, and requests with no
        observed hit but an unjudged top-k item. Independently of coverage
        status and without treating unjudged as negative.
    ``systems[name].incomplete_answerable_queries`` / ``unjudged_top_items``
        Answerable queries with an unjudged item in the first
        ``max(k_values, ndcg_k)`` positions, and those items
        (``{"query_id", "asset_id", "rank"}``).
    ``systems[name].per_query[qid]``
        ``coverage_status``, ``included_in_answerable_macro``, the individual
        metric values (``None`` for excluded queries or when undefined),
        and ``unjudged_in_top_n`` (``[{"rank", "asset_id"}, ...]`` within the
        same first ``max(k_values, ndcg_k)`` positions).
    ``systems[name].status``
        ``"ok"``, ``"incomplete_judgments"`` (some answerable query has an
        unjudged item in the evaluated top range) or
        ``"no_answerable_queries"``.

    Raises ``ValueError`` for malformed grades/rows, duplicate IDs or final
    judgments, unequal system query sets, coverage/evidence mismatches,
    final-judgment hits that coverage does not mark answerable, answerable
    coverage without a final graded hit, or unknown IDs when query/asset
    tables are supplied. When an answerable query is missing coverage and
    has a final graded hit, the hit/coverage conflict is an error.
    """
    ks = _normalise_k_values(k_values)
    ndcg_k = _validate_k(ndcg_k, "ndcg_k")

    if not isinstance(systems, Mapping):
        raise TypeError("systems must be a mapping {system_name: {query_id: [asset_id, ...]}}")
    system_items = list(systems.items())
    if not system_items:
        raise ValueError("systems must contain at least one named ranking")

    qrels = final_qrels(judgments)
    cover = _coverage_index(coverage)
    query_ids = _table_ids(queries, "query_id", "queries") if queries is not None else None
    asset_ids = _table_ids(assets, "asset_id", "assets") if assets is not None else None

    normalized: dict[str, dict[str, list[str]]] = {}
    for name, runs in system_items:
        if not isinstance(name, str) or not name:
            raise ValueError("system names must be non-empty strings")
        if not isinstance(runs, Mapping):
            raise TypeError(
                f"system {name!r}: runs must be a mapping {{query_id: [asset_id, ...]}}"
            )
        normalized_runs: dict[str, list[str]] = {}
        for query_id, ranked in runs.items():
            if not isinstance(query_id, str) or not query_id:
                raise ValueError(f"system {name!r}: query_id keys must be non-empty strings")
            normalized_runs[query_id] = _validated_ranking(
                ranked, f"system {name!r}, query_id {query_id!r}"
            )
        normalized[name] = normalized_runs

    first_name = next(iter(normalized))
    run_ids = set(normalized[first_name])
    for name, runs in normalized.items():
        ids = set(runs)
        if ids != run_ids:
            raise ValueError(
                "all systems must rank the same query_ids; "
                f"system {name!r} differs (missing={sorted(run_ids - ids)!r}, "
                f"extra={sorted(ids - run_ids)!r})"
            )

    if query_ids is not None:
        for name, runs in normalized.items():
            ids = set(runs)
            if ids != query_ids:
                raise ValueError(
                    f"system {name!r} rankings must cover exactly the queries table "
                    f"(missing={sorted(query_ids - ids)!r}, "
                    f"unknown={sorted(ids - query_ids)!r})"
                )
        request_ids = query_ids
    else:
        request_ids = run_ids

    extra_coverage = sorted(set(cover) - request_ids)
    if extra_coverage:
        raise ValueError(
            f"coverage rows reference query_ids outside the request universe: {extra_coverage!r}"
        )
    extra_qrels = sorted(set(qrels) - request_ids)
    if extra_qrels:
        raise ValueError(
            f"final judgments reference query_ids outside the request universe: {extra_qrels!r}"
        )

    if asset_ids is not None:
        for query_id, per_query in qrels.items():
            unknown = sorted(asset_id for asset_id in per_query if asset_id not in asset_ids)
            if unknown:
                raise ValueError(
                    f"final judgments for query_id {query_id!r} reference asset_ids "
                    f"absent from the assets table: {unknown!r}"
                )
        for name, runs in normalized.items():
            for query_id, ranked in runs.items():
                unknown = [asset_id for asset_id in ranked if asset_id not in asset_ids]
                if unknown:
                    raise ValueError(
                        f"system {name!r}, query_id {query_id!r}: ranked asset_ids absent "
                        f"from the assets table: {unknown!r}"
                    )

    request_sorted = sorted(request_ids)
    graded_hit = {
        query_id: any(grade >= RELEVANCE_THRESHOLD for grade in qrels.get(query_id, {}).values())
        for query_id in request_sorted
    }
    for query_id in request_sorted:
        hit = graded_hit[query_id]
        status = cover.get(query_id)
        if status == "answerable":
            if not hit:
                raise ValueError(
                    f"coverage says answerable for query_id {query_id!r}, but no final "
                    "judgment with grade >= 2 establishes a graded hit"
                )
        elif hit:
            if status is None:
                raise ValueError(
                    f"query_id {query_id!r} has a final grade >= 2 graded hit, so coverage "
                    "must record answerable with evidence 'graded_hit' (coverage row is missing)"
                )
            raise ValueError(
                f"query_id {query_id!r} has a final grade >= 2 graded hit, so coverage "
                f"status must be 'answerable' with evidence 'graded_hit', not {status!r}"
            )

    buckets: dict[str, list[str]] = {
        status: [] for status in (*COVERAGE_STATUSES, MISSING_COVERAGE)
    }
    for query_id in request_sorted:
        buckets[cover.get(query_id, MISSING_COVERAGE)].append(query_id)
    counts: dict[str, int] = {"requests": len(request_sorted)}
    for status in (*COVERAGE_STATUSES, MISSING_COVERAGE):
        counts[status] = len(buckets[status])

    answerable_ids = buckets["answerable"]
    n_answerable = len(answerable_ids)
    top_n = max((*ks, ndcg_k))
    success_keys = [f"success@{k}" for k in ks]
    ndcg_key = f"ndcg@{ndcg_k}"
    metric_keys = [*success_keys, ndcg_key]
    systems_report: dict[str, Any] = {}

    for name, runs in normalized.items():
        metric_values: dict[str, list[Any]] = {key: [] for key in metric_keys}
        raw_counts = {k: {"hits": 0, "unknown": 0} for k in ks}
        per_query: dict[str, Any] = {}
        incomplete: list[str] = []
        unjudged_top: list[dict[str, Any]] = []

        for query_id in request_sorted:
            ranked = runs[query_id]
            grades = qrels.get(query_id, {})
            observed = {k: success_at_k(ranked, grades, k) for k in ks}
            for k in ks:
                if observed[k] == 1:
                    raw_counts[k]["hits"] += 1
                elif observed[k] is None:
                    raw_counts[k]["unknown"] += 1

            missing_top = [
                {"asset_id": asset_id, "rank": rank}
                for rank, asset_id in enumerate(ranked[:top_n], 1)
                if asset_id not in grades
            ]
            status = cover.get(query_id)
            if status == "answerable":
                entry: dict[str, Any] = {
                    "coverage_status": status,
                    "included_in_answerable_macro": True,
                }
                for k, key in zip(ks, success_keys):
                    value = observed[k]
                    metric_values[key].append(value)
                    entry[key] = value
                value = ndcg_at_k(ranked, grades, ndcg_k)
                metric_values[ndcg_key].append(value)
                entry[ndcg_key] = value
                if missing_top:
                    incomplete.append(query_id)
                    unjudged_top.extend(
                        {"query_id": query_id, "asset_id": item["asset_id"], "rank": item["rank"]}
                        for item in missing_top
                    )
            else:
                entry = {
                    "coverage_status": status if status is not None else MISSING_COVERAGE,
                    "included_in_answerable_macro": False,
                }
                for key in metric_keys:
                    entry[key] = None
            entry["unjudged_in_top_n"] = missing_top
            per_query[query_id] = entry

        metrics: dict[str, float | None] = {}
        metric_query_counts: dict[str, int] = {}
        for key in metric_keys:
            values = metric_values[key]
            defined = sum(value is not None for value in values)
            metric_query_counts[key] = defined
            if n_answerable > 0 and defined == n_answerable:
                metrics[key] = sum(values) / n_answerable
            else:
                metrics[key] = None

        if n_answerable == 0:
            system_status = "no_answerable_queries"
        elif incomplete:
            system_status = "incomplete_judgments"
        else:
            system_status = "ok"

        systems_report[name] = {
            "status": system_status,
            "answerable_queries": n_answerable,
            "metrics": metrics,
            "metric_query_counts": metric_query_counts,
            "raw_hits": {
                f"success@{k}": {
                    "hits": raw_counts[k]["hits"],
                    "requests": len(request_sorted),
                    "unknown": raw_counts[k]["unknown"],
                }
                for k in ks
            },
            "incomplete_answerable_queries": incomplete,
            "unjudged_top_items": unjudged_top,
            "per_query": per_query,
        }

    return {
        "settings": {
            "k_values": list(ks),
            "ndcg_k": ndcg_k,
            "relevance_threshold": RELEVANCE_THRESHOLD,
            "ndcg_gains": list(NDCG_GAINS),
        },
        "coverage": {"counts": counts, "queries": buckets},
        "systems": systems_report,
    }


# ---------------------------------------------------------------------------
# JSONL / JSON loaders and CLI
# ---------------------------------------------------------------------------


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read one JSON object per UTF-8 line from ``path`` (blank lines skipped).

    Parses only; it does not run JSON Schema validation. Raises ``ValueError``
    with the line number for invalid JSON or a non-object line.
    """
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON ({exc.msg})") from None
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: each JSONL line must be a JSON object")
            rows.append(row)
    return rows


def load_records(directory: str | Path) -> dict[str, list[dict[str, Any]]]:
    """Load ``queries.jsonl``, ``assets.jsonl``, ``judgments.jsonl`` and
    ``coverage.jsonl`` from ``directory``.

    Returns ``{table_name: [row_dict, ...]}`` with the fixed kit filenames.
    These files are expected to be validated already (see the module
    docstring); this function only parses them and does not check consent,
    permissions or redaction.
    """
    base = Path(directory)
    return {name: load_jsonl(base / f"{name}.jsonl") for name in TABLE_NAMES}


def load_runs(path: str | Path) -> dict[str, Any]:
    """Load a runs JSON file for :func:`build_report`.

    The file must be a JSON object ``{system_name: {query_id: [asset_id, ...]}}``
    where each list is ranked best first. Structure is validated by
    ``build_report``.
    """
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: invalid JSON ({exc.msg})") from None
    if not isinstance(data, dict):
        raise ValueError(
            f"{path}: runs JSON must be an object mapping system names to query rankings"
        )
    return data


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "PlixMedia domain evaluation: agreement, Success@k and pooled nDCG@5 "
            "(pure standard library)."
        )
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    agreement_parser = subparsers.add_parser(
        "agreement", help="weighted kappa and binary agreement from judgments.jsonl"
    )
    agreement_parser.add_argument("--judgments", required=True, type=Path, help="judgments JSONL path")
    agreement_parser.add_argument("--rater-a", required=True, help="first rater_id")
    agreement_parser.add_argument("--rater-b", required=True, help="second rater_id")
    agreement_parser.add_argument(
        "--stage", choices=("blind", "final"), default="blind", help="rating stage (default: blind)"
    )
    agreement_parser.add_argument(
        "--rubric-version", default=None, help="only compare rows with this rubric_version"
    )

    report_parser = subparsers.add_parser(
        "report", help="coverage report and per-system metrics from kit tables plus runs"
    )
    report_parser.add_argument(
        "--records",
        required=True,
        type=Path,
        help="directory with queries.jsonl, assets.jsonl, judgments.jsonl and coverage.jsonl",
    )
    report_parser.add_argument(
        "--runs",
        required=True,
        type=Path,
        help='runs JSON: {"system": {"query_id": ["asset_id", ...]}} (best first)',
    )
    report_parser.add_argument(
        "--k", dest="k_values", nargs="+", type=int, default=[1, 5], help="Success@k cutoffs (default: 1 5)"
    )
    report_parser.add_argument("--ndcg-k", type=int, default=5, help="nDCG cutoff (default: 5)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point. Prints a JSON report to stdout and returns 0."""
    args = _build_parser().parse_args(argv)
    if args.command == "agreement":
        result = agreement_from_judgments(
            load_jsonl(args.judgments),
            args.rater_a,
            args.rater_b,
            stage=args.stage,
            rubric_version=args.rubric_version,
        )
    else:
        records = load_records(args.records)
        result = build_report(
            load_runs(args.runs),
            records["judgments"],
            records["coverage"],
            records["queries"],
            records["assets"],
            k_values=args.k_values,
            ndcg_k=args.ndcg_k,
        )
    print(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError) as exc:
        print(f"domain_eval: error: {exc}", file=sys.stderr)
        raise SystemExit(2)
