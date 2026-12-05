"""Bounded observation: external data as evidence and questions, not knowledge.

Observation never stores a raw dataset.  Each accepted observation is reduced
to a bounded evidence item (at most ``max_rows`` rows plus full summary
statistics) and immediately used to test existing mechanisms or to induce and
falsify one new mechanism.  If neither is possible, the phenomenon is recorded
as an explicit metacognitive gap, never silently archived.

Only allowlisted structured sources are read, through
:class:`~nia.data.sources.SourceRegistry` and
:class:`~nia.data.remote.RemotePolicy`; there is no browser, crawler or HTML
path.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Sequence

import numpy as np

from ..core.mechanism import Mechanism
from ..discovery.qualitative import (
    falsify_qualitative_against_data, induce_qualitative_mechanism,
)
from ..core.network import MechanismNetwork
from ..data.dataset import Dataset
from ..data.pipeline import DataResearchPipeline
from ..data.remote import HttpTransport, RemoteSnapshot
from ..data.sources import RemoteSource, SourceRegistry
from ..memory.store import MemoryStore
from ..metacognition.coverage import novelty_coverage
from ..research.agenda import ResearchQuestion
from ..research.falsification import falsify_against_data


@dataclass(frozen=True)
class ObservationSource:
    """Provenance of one observation: who, where, under which licence."""

    name: str
    license: str
    citation: str
    sha256: str
    fetched_at: str
    content_type: str
    url: str = ""

    def __post_init__(self) -> None:
        for label in ("name", "license", "citation", "sha256", "fetched_at"):
            if not str(getattr(self, label)):
                raise ValueError(f"observation source must declare {label}")
        if len(self.sha256) != 64 or any(
                character not in "0123456789abcdef" for character in self.sha256):
            raise ValueError("observation sha256 must be 64 lowercase hex characters")

    @classmethod
    def from_remote(cls, source: RemoteSource,
                    snapshot: RemoteSnapshot) -> "ObservationSource":
        return cls(
            name=source.name,
            license=source.license,
            citation=source.citation,
            sha256=snapshot.sha256,
            fetched_at=snapshot.fetched_at,
            content_type=snapshot.content_type,
            url=snapshot.url,
        )

    @classmethod
    def from_dataset(cls, dataset: Dataset, *, name: str, license: str,
                     citation: str, url: str = "") -> "ObservationSource":
        digest = hashlib.sha256()
        for column in sorted(dataset.data):
            digest.update(column.encode("utf-8"))
            digest.update(np.asarray(dataset.data[column], dtype=float).tobytes())
        return cls(
            name=name,
            license=license,
            citation=citation,
            sha256=digest.hexdigest(),
            fetched_at=datetime.now(timezone.utc).isoformat(),
            content_type="application/vnd.nia.dataset",
            url=url,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "license": self.license,
            "citation": self.citation,
            "sha256": self.sha256,
            "fetched_at": self.fetched_at,
            "content_type": self.content_type,
            "url": self.url,
        }


@dataclass(frozen=True)
class ObservationFinding:
    source: str
    kind: str
    summary: str
    mechanism_id: str | None = None
    output: str | None = None
    evidence_id: str | None = None
    question: ResearchQuestion | None = None
    details: dict[str, Any] = field(default_factory=dict)

    VALID_KINDS = frozenset({
        "supports", "contradicts", "novel_region", "new_mechanism",
        "unexplained", "insufficient_rows",
    })

    def __post_init__(self) -> None:
        if self.kind not in self.VALID_KINDS:
            raise ValueError(f"unknown observation finding kind {self.kind!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "kind": self.kind,
            "summary": self.summary,
            "mechanism_id": self.mechanism_id,
            "output": self.output,
            "evidence_id": self.evidence_id,
            "question": None if self.question is None else self.question.to_dict(),
            "details": dict(self.details),
        }


@dataclass
class ObservationReport:
    source: ObservationSource
    rows_observed: int
    rows_archived: int
    findings: list[ObservationFinding] = field(default_factory=list)
    evidence_ids: list[str] = field(default_factory=list)

    @property
    def questions(self) -> list[ResearchQuestion]:
        return [finding.question for finding in self.findings
                if finding.question is not None]

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source.to_dict(),
            "rows_observed": self.rows_observed,
            "rows_archived": self.rows_archived,
            "findings": [finding.to_dict() for finding in self.findings],
            "evidence_ids": list(self.evidence_ids),
            "questions": [question.to_dict() for question in self.questions],
        }


@dataclass
class ObservationBatch:
    reports: list[ObservationReport] = field(default_factory=list)
    errors: list[dict[str, str]] = field(default_factory=list)

    @property
    def questions(self) -> list[ResearchQuestion]:
        return [question for report in self.reports for question in report.questions]

    @property
    def findings(self) -> list[ObservationFinding]:
        return [finding for report in self.reports for finding in report.findings]

    def to_dict(self) -> dict[str, Any]:
        return {
            "reports": [report.to_dict() for report in self.reports],
            "errors": list(self.errors),
            "questions": [question.to_dict() for question in self.questions],
        }


class ObservationPipeline:
    """Turn allowlisted observations into evidence, mechanisms and questions."""

    def __init__(
        self,
        network: MechanismNetwork,
        memory: MemoryStore,
        *,
        rng: np.random.Generator | None = None,
        max_rows: int = 32,
        tolerance: float = 0.5,
        min_rows: int = 20,
        max_nodes: int = 3,
        cap: int = 400,
        correlation_threshold: float = 0.999,
    ) -> None:
        if max_rows < 1:
            raise ValueError("max_rows must be positive")
        if tolerance <= 0.0:
            raise ValueError("tolerance must be positive")
        if min_rows < 1:
            raise ValueError("min_rows must be positive")
        if max_nodes < 1 or cap < 1:
            raise ValueError("max_nodes and cap must be positive")
        if not 0.0 < correlation_threshold <= 1.0:
            raise ValueError("correlation_threshold must lie in (0, 1]")
        self.network = network
        self.memory = memory
        self.rng = rng or np.random.default_rng(0)
        self.max_rows = max_rows
        self.tolerance = tolerance
        self.min_rows = min_rows
        self.max_nodes = max_nodes
        self.cap = cap
        self.correlation_threshold = correlation_threshold
        self._counter = 0

    def _next_evidence_id(self, source_name: str) -> str:
        safe = "".join(character if character.isalnum() else "_"
                       for character in source_name)[:40]
        while True:
            self._counter += 1
            candidate = f"observation_{self._counter:04d}_{safe}"
            try:
                self.memory.get(candidate)
            except KeyError:
                return candidate

    def _persist_mechanism(self, mechanism: Mechanism) -> None:
        try:
            item = self.memory.get(mechanism.id)
        except KeyError:
            self.memory.put_mechanism(mechanism, tier=3, salience=1.0,
                                      provenance=mechanism.domain)
            return
        if item.kind != "mechanism":
            raise TypeError(
                f"memory item {mechanism.id!r} is {item.kind!r}, not a mechanism")
        self.memory.put(mechanism.id, item.tier, item.kind, item.name,
                        mechanism.to_dict(), item.salience, item.provenance)

    def _install(self, mechanism: Mechanism) -> None:
        try:
            self.network.get(mechanism.id)
        except KeyError:
            self.network.add(mechanism)
        else:
            self.network.replace(
                mechanism.id, mechanism,
                reason="re-induced from a new observation")
        self._persist_mechanism(mechanism)

    def _store_gap(self, dataset: Dataset, source: ObservationSource,
                   reason: str, rows_archived: int) -> None:
        self.memory.put(
            f"observation_gap:{source.name}", 3, "observation_gap", source.name,
            {"source": source.to_dict(), "reason": reason,
             "rows_observed": dataset.n_rows, "rows_archived": rows_archived},
            salience=1.0, provenance=f"observation:{source.name}")

    def _matching_targets(
            self, dataset: Dataset) -> list[tuple[Mechanism, str]]:
        columns = set(dataset.data)
        matches: list[tuple[Mechanism, str]] = []
        for mechanism in self.network.active():
            if not set(mechanism.external_inputs()) <= columns:
                continue
            for output in sorted(mechanism.algebraic_outputs() & columns):
                matches.append((mechanism, output))
        return matches

    def _matching_qualitative(self, dataset: Dataset) -> list[Mechanism]:
        columns = set(dataset.data)
        matches: list[Mechanism] = []
        for mechanism in self.network.active():
            if mechanism.algebraic_outputs() or not mechanism.qualitative_relations:
                continue
            sources = {relation.source
                       for relation in mechanism.qualitative_relations}
            targets = {relation.target
                       for relation in mechanism.qualitative_relations}
            if sources <= columns and targets <= columns:
                matches.append(mechanism)
        return matches

    def observe_source(self, registry: SourceRegistry, name: str,
                       transport: HttpTransport | None = None) -> ObservationReport:
        remote = registry.fetch(name, transport=transport)
        source = ObservationSource.from_remote(registry.source(name), remote.snapshot)
        return self.observe_dataset(remote.dataset, source)

    def observe_registry(
        self,
        registry: SourceRegistry,
        names: Sequence[str] | None = None,
        transport: HttpTransport | None = None,
    ) -> ObservationBatch:
        batch = ObservationBatch()
        selected = list(names) if names is not None else registry.names()
        for name in selected:
            try:
                batch.reports.append(self.observe_source(registry, name, transport))
            except Exception as exc:  # one source must not stop the others
                batch.errors.append({
                    "source": name,
                    "error": f"{type(exc).__name__}: {exc}",
                })
        return batch

    def observe_dataset(self, dataset: Dataset,
                        source: ObservationSource) -> ObservationReport:
        """Reduce one dataset to bounded evidence and test or induce a mechanism."""
        evidence_id = self._next_evidence_id(source.name)
        evidence = dataset.to_evidence(
            evidence_id,
            description=f"observation from {source.name}",
            max_rows=self.max_rows)
        evidence.source = f"observation:{source.name}"
        evidence.context["source"] = f"observation:{source.name}"
        evidence.context["observation"] = source.to_dict()
        self.memory.put_evidence(evidence)
        rows_archived = evidence.n_observations
        if rows_archived > self.max_rows:
            raise RuntimeError(
                f"observation evidence {evidence_id!r} exceeded max_rows")
        report = ObservationReport(
            source=source, rows_observed=dataset.n_rows,
            rows_archived=rows_archived, evidence_ids=[evidence_id])
        matches = self._matching_targets(dataset)
        qualitative = self._matching_qualitative(dataset)
        if matches or qualitative:
            self._test_mechanisms(dataset, source, evidence_id, matches, report)
            self._test_qualitative_mechanisms(
                dataset, source, evidence_id, qualitative, report)
            return report
        if dataset.n_rows < self.min_rows:
            reason = (f"only {dataset.n_rows} row(s); induction needs at least "
                      f"{self.min_rows}")
            self._store_gap(dataset, source, reason, rows_archived)
            report.findings.append(ObservationFinding(
                source=source.name, kind="insufficient_rows",
                summary=reason, evidence_id=evidence_id,
                details={"rows": dataset.n_rows}))
            return report
        self._induce(dataset, source, evidence_id, report)
        return report

    @staticmethod
    def _add_observation_limitation(mechanism: Mechanism, text: str,
                                    max_items: int = 50) -> None:
        marker = "[observation] "
        entry = marker + text
        if entry in mechanism.limitations:
            return
        mechanism.limitations.append(entry)
        indices = [index for index, limitation
                   in enumerate(mechanism.limitations)
                   if limitation.startswith(marker)]
        if len(indices) > max_items:
            for index in reversed(indices[:len(indices) - max_items]):
                del mechanism.limitations[index]

    def _test_mechanisms(
        self,
        dataset: Dataset,
        source: ObservationSource,
        evidence_id: str,
        matches: list[tuple[Mechanism, str]],
        report: ObservationReport,
    ) -> None:
        for mechanism, output in matches:
            target = np.asarray(dataset.column(output), dtype=float)
            scale = float(np.std(target))
            if scale <= 0.0:
                reason = f"target {output!r} has zero variance; falsification is undefined"
                self._store_gap(dataset, source, reason, report.rows_archived)
                report.findings.append(ObservationFinding(
                    source=source.name, kind="unexplained",
                    summary=reason, mechanism_id=mechanism.id, output=output,
                    evidence_id=evidence_id))
                continue
            falsification = falsify_against_data(
                mechanism, dataset.data, output,
                threshold=self.tolerance, error_scale=scale)
            coverage = novelty_coverage(
                mechanism, dataset.data, min_rows=min(3, dataset.n_rows))
            details = {
                "falsification": falsification.to_dict(),
                "coverage": coverage.to_dict(),
                "rows": dataset.n_rows,
            }
            if falsification.passed:
                if evidence_id not in mechanism.evidence_ids:
                    mechanism.evidence_ids.append(evidence_id)
                self._add_observation_limitation(
                    mechanism,
                    f"observed on {source.name} ({dataset.n_rows} rows); "
                    f"normalized max error {falsification.max_relative_error:.3g}")
                self._persist_mechanism(mechanism)
                report.findings.append(ObservationFinding(
                    source=source.name, kind="supports",
                    summary=(f"{mechanism.id} passed observation on {source.name} "
                             f"(normalized max error "
                             f"{falsification.max_relative_error:.3g})"),
                    mechanism_id=mechanism.id, output=output,
                    evidence_id=evidence_id, details=details))
            else:
                if evidence_id not in mechanism.counter_evidence:
                    mechanism.counter_evidence.append(evidence_id)
                self._add_observation_limitation(
                    mechanism,
                    f"observation on {source.name} contradicts {output!r}: "
                    f"normalized max error "
                    f"{falsification.max_relative_error:.3g}")
                self._persist_mechanism(mechanism)
                question = ResearchQuestion(
                    "repair", mechanism.id, 1.0,
                    f"observation on {source.name} contradicts {mechanism.id!r} "
                    f"for {output!r}",
                    {"source": source.name, "output": output,
                     "max_relative_error": falsification.max_relative_error})
                report.findings.append(ObservationFinding(
                    source=source.name, kind="contradicts",
                    summary=(f"observation on {source.name} contradicts "
                             f"{mechanism.id} for {output!r}"),
                    mechanism_id=mechanism.id, output=output,
                    evidence_id=evidence_id, question=question, details=details))
            if coverage.measured and coverage.unknown_fraction > 0.5:
                question = ResearchQuestion(
                    "gather_evidence", mechanism.id, 0.75,
                    f"observation on {source.name} covers only "
                    f"{1.0 - coverage.unknown_fraction:.0%} of the declared "
                    f"validity region of {mechanism.id!r}",
                    {"source": source.name,
                     "unknown_fraction": coverage.unknown_fraction})
                report.findings.append(ObservationFinding(
                    source=source.name, kind="novel_region",
                    summary=(f"observation on {source.name} leaves most of "
                             f"{mechanism.id!r}'s validity region uncovered"),
                    mechanism_id=mechanism.id, output=output,
                    evidence_id=evidence_id, question=question,
                    details={"coverage": coverage.to_dict()}))

    def _test_qualitative_mechanisms(
        self,
        dataset: Dataset,
        source: ObservationSource,
        evidence_id: str,
        mechanisms: list[Mechanism],
        report: ObservationReport,
    ) -> None:
        for mechanism in mechanisms:
            result = falsify_qualitative_against_data(
                mechanism, dataset.data, threshold=0.8,
                min_samples=min(5, dataset.n_rows))
            details = {"qualitative": result.to_dict(),
                       "rows": dataset.n_rows}
            if not result.checked:
                report.findings.append(ObservationFinding(
                    source=source.name, kind="insufficient_rows",
                    summary=result.explanation, mechanism_id=mechanism.id,
                    evidence_id=evidence_id, details=details))
                continue
            question = ResearchQuestion(
                "quantify_mechanism", mechanism.id, 0.9,
                f"qualitative mechanism {mechanism.id!r} must be quantified "
                f"from fresh observations after {source.name}",
                {"source": source.name})
            if result.passed:
                if evidence_id not in mechanism.evidence_ids:
                    mechanism.evidence_ids.append(evidence_id)
                self._add_observation_limitation(
                    mechanism,
                    f"qualitative signs held on {source.name} "
                    f"({dataset.n_rows} rows)")
                self._persist_mechanism(mechanism)
                report.findings.append(ObservationFinding(
                    source=source.name, kind="supports",
                    summary=(f"{mechanism.id} qualitative signs held on "
                             f"{source.name}"),
                    mechanism_id=mechanism.id, evidence_id=evidence_id,
                    question=question, details=details))
            else:
                if evidence_id not in mechanism.counter_evidence:
                    mechanism.counter_evidence.append(evidence_id)
                self._add_observation_limitation(
                    mechanism,
                    f"qualitative sign contradiction on {source.name}: "
                    f"{result.explanation}")
                self._persist_mechanism(mechanism)
                report.findings.append(ObservationFinding(
                    source=source.name, kind="contradicts",
                    summary=(f"{mechanism.id} qualitative signs failed on "
                             f"{source.name}"),
                    mechanism_id=mechanism.id, evidence_id=evidence_id,
                    question=question, details=details))

    def _induce(self, dataset: Dataset, source: ObservationSource,
                evidence_id: str, report: ObservationReport) -> None:
        stratify = dataset.schema.metadata.get("stratify_by")
        pipeline = DataResearchPipeline(
            dataset, rng=self.rng, memory=self.memory,
            stratify_by=None if stratify is None else str(stratify),
            max_nodes=self.max_nodes, cap=self.cap,
            falsification_threshold=self.tolerance,
            correlation_threshold=self.correlation_threshold,
            max_rows=self.max_rows)
        reason = ""
        try:
            result = pipeline.run()
        except Exception as exc:
            reason = f"quantitative induction failed: {type(exc).__name__}: {exc}"
            result = None
        mechanism = None if result is None else result.mechanism
        if mechanism is not None:
            for induced_evidence in mechanism.evidence_ids:
                if induced_evidence not in report.evidence_ids:
                    report.evidence_ids.append(induced_evidence)
                try:
                    item = self.memory.get_evidence(induced_evidence)
                except (KeyError, TypeError):
                    continue
                if item.n_observations > self.max_rows:
                    raise RuntimeError(
                        f"induction evidence {induced_evidence!r} exceeded max_rows")
        if mechanism is not None and result is not None and result.falsification.get("passed", False):
            try:
                self._install(mechanism)
            except (ValueError, KeyError, TypeError) as exc:
                reason = f"induced mechanism could not be installed: {exc}"
            else:
                expression = (result.hypotheses[0]["expression"]
                              if result.hypotheses else str(mechanism.laws[0].description))
                question = ResearchQuestion(
                    "derive_predictions", mechanism.id, 0.8,
                    f"new mechanism {mechanism.id!r} was induced from {source.name} "
                    "and needs falsifiable predictions",
                    {"source": source.name})
                report.findings.append(ObservationFinding(
                    source=source.name, kind="new_mechanism",
                    summary=f"induced {mechanism.id} from {source.name}: {expression}",
                    mechanism_id=mechanism.id, evidence_id=evidence_id,
                    question=question,
                    details={"hypotheses": result.hypotheses,
                             "falsification": result.falsification,
                             "terms": result.terms}))
                return
        if mechanism is not None and result is not None and not reason:
            reason = (
                "quantitative induction failed holdout falsification: "
                f"normalized max error "
                f"{result.falsification.get('max_relative_error')}")
        qualitative, qualitative_reason = self._try_qualitative(
            dataset, source)
        if qualitative is not None:
            if evidence_id not in qualitative.evidence_ids:
                qualitative.evidence_ids.append(evidence_id)
            try:
                self._install(qualitative)
            except (ValueError, KeyError, TypeError) as exc:
                reason = f"qualitative mechanism could not be installed: {exc}"
            else:
                question = ResearchQuestion(
                    "quantify_mechanism", qualitative.id, 0.9,
                    f"qualitative mechanism {qualitative.id!r} was induced from "
                    f"{source.name}; quantify it from fresh observations",
                    {"source": source.name})
                report.findings.append(ObservationFinding(
                    source=source.name, kind="new_mechanism",
                    summary=(f"induced qualitative mechanism {qualitative.id} "
                             f"from {source.name}"),
                    mechanism_id=qualitative.id, evidence_id=evidence_id,
                    question=question,
                    details={
                        "qualitative": True,
                        "relations": [relation.to_dict()
                                      for relation in qualitative.qualitative_relations],
                        "falsification": qualitative_reason,
                    }))
                return
        combined = reason or "no quantitative or qualitative mechanism"
        if qualitative_reason:
            combined = f"{combined}; qualitative fallback: {qualitative_reason}"
        self._store_gap(dataset, source, combined, report.rows_archived)
        report.findings.append(ObservationFinding(
            source=source.name, kind="unexplained", summary=combined,
            evidence_id=evidence_id,
            details={"rows": dataset.n_rows,
                     "qualitative_reason": qualitative_reason}))

    def _try_qualitative(
        self, dataset: Dataset, source: ObservationSource,
    ) -> tuple[Mechanism | None, str]:
        stratify = dataset.schema.metadata.get("stratify_by")
        try:
            if stratify is not None:
                train_idx, validation_idx, test_idx = dataset.stratified_indices(
                    str(stratify))
            else:
                train_idx, validation_idx, test_idx = dataset.split_indices(
                    0.2, 0.2, self.rng)
        except ValueError as exc:
            return None, f"no qualitative holdout split: {exc}"
        train_indices = np.concatenate([train_idx, validation_idx])
        train_data = {name: values[train_indices]
                      for name, values in dataset.data.items()}
        test_data = {name: values[test_idx]
                     for name, values in dataset.data.items()}
        target = dataset.schema.target
        mechanism = induce_qualitative_mechanism(
            train_data, dataset.inputs(), target,
            mechanism_id=f"qualitative_{dataset.name}",
            domain=f"dataset:{dataset.name}",
            min_samples=max(3, min(10, train_indices.size)))
        if mechanism is None:
            return None, "no stable monotone sign in the training rows"
        report = falsify_qualitative_against_data(
            mechanism, test_data, threshold=0.8,
            min_samples=min(5, test_idx.size))
        if not report.passed:
            return None, report.explanation
        return mechanism, report.explanation
