"""Structured claims extracted from sources, and their falsification.

A claim is metadata or a constraint declared by a structured source: a unit, a
role, a declared range, a target, or a relation.  It is not prose and it is not
a truth.  ``test_claim`` turns a claim into a testable hypothesis and returns
``supported``, ``refuted``, ``untestable`` or ``declared``.  A refuted claim is
a schema/source conflict, not a scientific discovery by itself.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

from ..data.sources import RemoteSource


@dataclass(frozen=True)
class Claim:
    id: str
    kind: str
    subject: str
    predicate: str
    object: Any
    unit: str = ""
    source: str = ""
    citation: str = ""
    license: str = ""
    sha256: str = ""
    confidence: float = 1.0
    details: dict[str, Any] = field(default_factory=dict)

    VALID_KINDS = frozenset({
        "unit", "range", "role", "target", "relation", "record",
    })

    def __post_init__(self) -> None:
        if not self.id or not self.subject or not self.predicate:
            raise ValueError("claim id, subject and predicate must not be empty")
        if self.kind not in self.VALID_KINDS:
            raise ValueError(f"unknown claim kind {self.kind!r}")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("claim confidence must lie in [0, 1]")

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "subject": self.subject,
            "predicate": self.predicate,
            "object": self.object,
            "unit": self.unit,
            "source": self.source,
            "citation": self.citation,
            "license": self.license,
            "sha256": self.sha256,
            "confidence": self.confidence,
            "details": dict(self.details),
        }

    @staticmethod
    def from_dict(payload: Mapping[str, Any]) -> "Claim":
        return Claim(
            id=str(payload["id"]), kind=str(payload["kind"]),
            subject=str(payload["subject"]),
            predicate=str(payload["predicate"]),
            object=payload.get("object"),
            unit=str(payload.get("unit", "")),
            source=str(payload.get("source", "")),
            citation=str(payload.get("citation", "")),
            license=str(payload.get("license", "")),
            sha256=str(payload.get("sha256", "")),
            confidence=float(payload.get("confidence", 1.0)),
            details=dict(payload.get("details", {})))


@dataclass(frozen=True)
class ClaimTestResult:
    claim_id: str
    status: str
    checked_rows: int = 0
    violations: int = 0
    note: str = ""

    VALID_STATUSES = frozenset({
        "supported", "refuted", "untestable", "declared",
    })

    def __post_init__(self) -> None:
        if self.status not in self.VALID_STATUSES:
            raise ValueError(f"unknown claim status {self.status!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "claim_id": self.claim_id,
            "status": self.status,
            "checked_rows": self.checked_rows,
            "violations": self.violations,
            "note": self.note,
        }


@dataclass
class ClaimHypothesis:
    claim: Claim
    status: str = "untested"
    results: list[ClaimTestResult] = field(default_factory=list)

    def evaluate(self, data: Mapping[str, np.ndarray]) -> ClaimTestResult:
        result = check_claim(self.claim, data)
        self.results.append(result)
        self.status = result.status
        return result

    def to_dict(self) -> dict[str, Any]:
        return {
            "claim": self.claim.to_dict(),
            "status": self.status,
            "results": [result.to_dict() for result in self.results],
        }


@dataclass
class ClaimReport:
    hypotheses: list[ClaimHypothesis] = field(default_factory=list)

    def counts(self) -> dict[str, int]:
        counts = {status: 0 for status in ClaimTestResult.VALID_STATUSES}
        for hypothesis in self.hypotheses:
            counts[hypothesis.status] = counts.get(hypothesis.status, 0) + 1
        return counts

    def to_dict(self) -> dict[str, Any]:
        return {
            "counts": self.counts(),
            "hypotheses": [hypothesis.to_dict()
                           for hypothesis in self.hypotheses],
        }


class ClaimExtractor:
    @staticmethod
    def from_source(source: RemoteSource,
                    sha256: str = "") -> list[Claim]:
        claims: list[Claim] = []
        for column in source.schema.columns:
            if column.unit:
                claims.append(Claim(
                    id=f"claim:{source.name}:{column.name}:unit",
                    kind="unit", subject=column.name,
                    predicate="has_unit", object=column.unit,
                    unit=column.unit, confidence=1.0,
                    source=source.name, citation=source.citation,
                    license=source.license, sha256=sha256))
            if column.minimum is not None and column.maximum is not None:
                claims.append(Claim(
                    id=f"claim:{source.name}:{column.name}:range",
                    kind="range", subject=column.name,
                    predicate="within", object=(column.minimum, column.maximum),
                    unit=column.unit, confidence=0.8,
                    details={"low": column.minimum, "high": column.maximum},
                    source=source.name, citation=source.citation,
                    license=source.license, sha256=sha256))
            claims.append(Claim(
                id=f"claim:{source.name}:{column.name}:role",
                kind="role", subject=column.name,
                predicate="role", object=column.role,
                unit=column.unit, confidence=0.5,
                details={"note": "schema role is not causal identification"},
                source=source.name, citation=source.citation,
                license=source.license, sha256=sha256))
        claims.append(Claim(
            id=f"claim:{source.name}:{source.schema.target}:target",
            kind="target", subject=source.schema.target,
            predicate="is_target", object=True, confidence=1.0,
            source=source.name, citation=source.citation,
            license=source.license, sha256=sha256))
        return claims


def _range_bounds(claim: Claim) -> tuple[float | None, float | None]:
    low = claim.details.get("low")
    high = claim.details.get("high")
    if low is None and isinstance(claim.object, (tuple, list)) \
            and len(claim.object) == 2:
        low, high = claim.object
    return (None if low is None else float(low),
            None if high is None else float(high))


def check_claim(claim: Claim,
               data: Mapping[str, np.ndarray]) -> ClaimTestResult:
    if claim.kind in {"unit", "role", "target", "record"}:
        return ClaimTestResult(
            claim.id, "declared",
            note="metadata claim; it is declared by the schema, not tested "
                 "against numeric data")
    if claim.kind == "range":
        if claim.subject not in data:
            return ClaimTestResult(
                claim.id, "untestable",
                note=f"data has no column {claim.subject!r}")
        low, high = _range_bounds(claim)
        if low is None and high is None:
            return ClaimTestResult(
                claim.id, "untestable", note="range claim has no bounds")
        values = np.asarray(data[claim.subject], dtype=float)
        violations = 0
        if low is not None:
            violations += int(np.sum(values < low))
        if high is not None:
            violations += int(np.sum(values > high))
        status = "supported" if violations == 0 else "refuted"
        return ClaimTestResult(
            claim.id, status, checked_rows=int(values.size),
            violations=violations,
            note=(f"{violations} value(s) outside [{low}, {high}]"
                  if violations else f"all values within [{low}, {high}]"))
    if claim.kind == "relation":
        if claim.subject not in data or not isinstance(claim.object, str) \
                or claim.object not in data:
            return ClaimTestResult(
                claim.id, "untestable",
                note="relation endpoints are not both in the data")
        left = np.asarray(data[claim.subject], dtype=float)
        right = np.asarray(data[claim.object], dtype=float)
        if left.size < 3 or np.std(left) <= 0.0 or np.std(right) <= 0.0:
            return ClaimTestResult(
                claim.id, "untestable",
                note="not enough variance to test the relation")
        correlation = float(np.corrcoef(left, right)[0, 1])
        expected = claim.details.get("expected_sign")
        if expected not in {"+", "-"}:
            return ClaimTestResult(
                claim.id, "untestable", checked_rows=int(left.size),
                note=f"correlation {correlation:.3g}; no expected sign declared")
        observed = "+" if correlation > 0.0 else "-"
        status = "supported" if observed == expected else "refuted"
        return ClaimTestResult(
            claim.id, status, checked_rows=int(left.size),
            note=f"correlation {correlation:.3g}, expected {expected}")
    raise ValueError(f"unsupported claim kind {claim.kind!r}")


def evaluate_claims(claims: list[Claim],
                    data: Mapping[str, np.ndarray]) -> ClaimReport:
    hypotheses = [ClaimHypothesis(claim) for claim in claims]
    for hypothesis in hypotheses:
        hypothesis.evaluate(data)
    return ClaimReport(hypotheses)
