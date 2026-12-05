"""Grounded observation broker.

The broker answers a concrete need ("target T from inputs X, Y") by ranking
allowlisted structured sources, fetching only the best few, reducing them to
bounded evidence, building a concept graph from the declared schema, and
extracting testable claims.  It never browses, scrapes HTML or stores raw data.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..data.sources import RemoteSource, SourceRegistry, retarget_source
from .claims import (
    Claim, ClaimExtractor, ClaimHypothesis, ClaimReport, evaluate_claims,
)
from .concepts import ConceptGraph, ConceptMapper
from .pipeline import ObservationPipeline, ObservationReport, ObservationSource


@dataclass(frozen=True)
class ObservationNeed:
    domain: str
    target: str
    inputs: tuple[str, ...]
    min_rows: int = 20
    question: str = ""
    units: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.domain or not self.target:
            raise ValueError("observation need must declare domain and target")
        if not self.inputs:
            raise ValueError("observation need must declare at least one input")
        if len(set(self.inputs)) != len(self.inputs):
            raise ValueError("observation need inputs must be unique")
        if self.target in self.inputs:
            raise ValueError("target cannot also be an input")
        if self.min_rows < 2:
            raise ValueError("min_rows must be at least 2")

    def to_dict(self) -> dict[str, Any]:
        return {
            "domain": self.domain,
            "target": self.target,
            "inputs": list(self.inputs),
            "min_rows": self.min_rows,
            "question": self.question,
            "units": dict(self.units),
        }


@dataclass
class SourceMatch:
    source_name: str
    effective_name: str
    score: float
    covered_inputs: list[str]
    missing_inputs: list[str]
    target_exact: bool
    retargeted: bool
    reason: str
    effective_source: RemoteSource = field(repr=False, compare=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_name": self.source_name,
            "effective_name": self.effective_name,
            "score": self.score,
            "covered_inputs": list(self.covered_inputs),
            "missing_inputs": list(self.missing_inputs),
            "target_exact": self.target_exact,
            "retargeted": self.retargeted,
            "reason": self.reason,
        }


@dataclass
class BrokerResult:
    need: ObservationNeed
    matches: list[SourceMatch] = field(default_factory=list)
    reports: list[ObservationReport] = field(default_factory=list)
    concept_graph: ConceptGraph = field(default_factory=ConceptGraph)
    claims: list[Claim] = field(default_factory=list)
    claim_report: ClaimReport = field(default_factory=ClaimReport)
    errors: list[dict[str, str]] = field(default_factory=list)
    questions: list[Any] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "need": self.need.to_dict(),
            "matches": [match.to_dict() for match in self.matches],
            "reports": [report.to_dict() for report in self.reports],
            "concept_graph": self.concept_graph.to_dict(),
            "claims": [claim.to_dict() for claim in self.claims],
            "claim_report": self.claim_report.to_dict(),
            "errors": list(self.errors),
            "questions": [
                question.to_dict() if hasattr(question, "to_dict") else question
                for question in self.questions
            ],
        }


class ObservationBroker:
    def __init__(
        self,
        registry: SourceRegistry,
        pipeline: ObservationPipeline,
        *,
        max_sources: int = 3,
        min_coverage: float = 0.5,
        transport: Any | None = None,
        memory: Any | None = None,
    ) -> None:
        if max_sources < 1:
            raise ValueError("max_sources must be positive")
        if not 0.0 <= min_coverage <= 1.0:
            raise ValueError("min_coverage must lie in [0, 1]")
        self.registry = registry
        self.pipeline = pipeline
        self.max_sources = max_sources
        self.min_coverage = min_coverage
        self.transport = transport
        self.memory = memory

    def rank_sources(self, need: ObservationNeed) -> list[SourceMatch]:
        matches: list[SourceMatch] = []
        wanted = set(need.inputs)
        for name in self.registry.names():
            source = self.registry.source(name)
            measured = {
                column.name for column in source.schema.columns
                if column.role in {"input", "target"}
            }
            if need.target not in measured:
                continue
            covered = sorted(wanted & measured)
            coverage = len(covered) / len(wanted)
            if coverage < self.min_coverage:
                continue
            missing = sorted(wanted - measured)
            target_exact = source.schema.target == need.target
            unit_score = 1.0
            if need.units and covered:
                matched = sum(
                    1 for input_name in covered
                    if need.units.get(input_name) ==
                    source.schema.column(input_name).unit)
                unit_score = matched / len(covered)
            score = (
                0.45 * coverage
                + 0.45 * (1.0 if target_exact else 0.8)
                + 0.10 * unit_score
            )
            effective = (source if target_exact
                         else retarget_source(source, need.target))
            reason = (
                f"target {'exact' if target_exact else 'retargeted'}; "
                f"covers {len(covered)}/{len(wanted)} input(s)"
                + (f"; missing {missing}" if missing else ""))
            matches.append(SourceMatch(
                source_name=source.name,
                effective_name=effective.name,
                score=float(score),
                covered_inputs=covered,
                missing_inputs=missing,
                target_exact=target_exact,
                retargeted=not target_exact,
                reason=reason,
                effective_source=effective))
        matches.sort(key=lambda match: (-match.score, match.source_name))
        return matches

    def _store_grounding(self, source_name: str,
                         graph: ConceptGraph,
                         report: ClaimReport,
                         sha256: str) -> None:
        if self.memory is None:
            return
        provenance = f"observation:{source_name}:{sha256}"
        self.memory.put(
            f"concept_graph:{source_name}", 2, "concept_graph",
            source_name, graph.to_dict(), provenance=provenance)
        self.memory.put(
            f"claims:{source_name}", 3, "claim_report",
            source_name, report.to_dict(), provenance=provenance)

    def _claim_questions(self, need: ObservationNeed,
                         report: ClaimReport) -> list[Any]:
        from ..research.agenda import ResearchQuestion

        if need.target not in self.pipeline.network:
            return []
        questions: list[Any] = []
        seen: set[str] = set()
        for hypothesis in report.hypotheses:
            if hypothesis.status != "refuted" or hypothesis.claim.id in seen:
                continue
            seen.add(hypothesis.claim.id)
            questions.append(ResearchQuestion(
                "gather_evidence", need.target, 0.8,
                f"source claim {hypothesis.claim.id!r} was refuted by the "
                f"observed data; collect fresh evidence for {need.target!r}",
                {"claim_id": hypothesis.claim.id,
                 "source": hypothesis.claim.source}))
        return questions

    def observe(self, need: ObservationNeed,
                transport: Any | None = None) -> BrokerResult:
        matches = self.rank_sources(need)[:self.max_sources]
        result = BrokerResult(need=need, matches=matches)
        if not matches:
            result.errors.append({
                "source": "",
                "error": "no allowlisted source covers the target and inputs",
            })
            return result
        hypotheses: list[ClaimHypothesis] = []
        graph = ConceptGraph()
        transport = transport if transport is not None else self.transport
        for match in matches:
            try:
                source_registry = SourceRegistry([match.effective_source])
                remote = source_registry.fetch(
                    match.effective_name, transport=transport)
                observation_source = ObservationSource.from_remote(
                    match.effective_source, remote.snapshot)
                report = self.pipeline.observe_dataset(
                    remote.dataset, observation_source)
                source_graph = ConceptMapper.from_source(match.effective_source)
                graph.merge(source_graph)
                source_claims = ClaimExtractor.from_source(
                    match.effective_source, sha256=observation_source.sha256)
                source_report = evaluate_claims(
                    source_claims, remote.dataset.data)
                hypotheses.extend(source_report.hypotheses)
                result.claims.extend(source_claims)
                result.reports.append(report)
                self._store_grounding(
                    match.effective_name, source_graph, source_report,
                    observation_source.sha256)
            except Exception as exc:
                result.errors.append({
                    "source": match.effective_name,
                    "error": f"{type(exc).__name__}: {exc}",
                })
        result.concept_graph = graph
        result.claim_report = ClaimReport(hypotheses)
        result.questions = self._claim_questions(need, result.claim_report)
        return result
