"""Execute the next research question against an observation source.

The agenda names a question; this module performs the smallest honest action
that can answer it.  Prediction tests and evidence gathering require an
experiment adapter.  Prediction derivation uses the mechanism's own parameter
uncertainty.  Questions that need a new candidate model or a conflict
resolution are returned as blocked with an explicit reason, never faked.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol

import numpy as np

from ..core.evidence import Evidence
from ..core.mechanism import (
    Entity, FalsifyingPlan, Law, Mechanism, Prediction, ValidityCondition,
)
from ..core.network import MechanismNetwork
from ..evolution import (
    EvolutionArchive, EvolutionConfig, EvolutionEngine, MechanismGenome,
    EvolutionEvaluation, MechanismVariator, VariationConfig,
    evaluate_mechanism,
)
from ..experiment import (
    discriminate, search_validity_boundary, shared_input_bounds,
)
from ..memory.store import MemoryStore
from ..metacognition.coverage import novelty_coverage
from ..metacognition.representation import (
    RepresentationAttempt, build_derived_data, diagnose_representation,
    representation_profile, rewrite_to_original,
)
from .agenda import ResearchQuestion
from .falsification import FalsificationSearch


class ExperimentAdapter(Protocol):
    """Structural interface for an observation source.

    These ellipsis bodies are Protocol declarations, not executable stubs;
    concrete adapters live in :mod:`nia.data.adapters`.
    """

    @property
    def can_intervene(self) -> bool: ...

    @property
    def is_external(self) -> bool: ...

    def run(self, point: Mapping[str, float]) -> dict[str, float]: ...

    def observe(self, n: int,
                rng: np.random.Generator | None = None) -> dict[str, np.ndarray]: ...


class AdapterResolver(Protocol):
    """Choose the observation source that matches a mechanism.

    A resolver returns ``None`` when no allowlisted source covers the
    mechanism's inputs and output.  The executor then blocks honestly instead
    of gathering evidence from an unrelated source.
    """

    def resolve(self, question: ResearchQuestion,
                mechanism: Mechanism) -> ExperimentAdapter | None: ...


@dataclass
class ResearchOutcome:
    question: ResearchQuestion
    status: str  # "completed" | "supported" | "refuted" | "inconclusive" | "blocked"
    summary: str
    evidence_id: str | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"question": self.question.to_dict(), "status": self.status,
                "summary": self.summary, "evidence_id": self.evidence_id,
                "details": self.details}


class ResearchExecutor:
    def __init__(self, network: MechanismNetwork, memory: MemoryStore,
                 adapter: ExperimentAdapter | None = None,
                 rng: np.random.Generator | None = None,
                 resolver: AdapterResolver | None = None) -> None:
        self.network = network
        self.memory = memory
        self.adapter = adapter
        self.rng = rng or np.random.default_rng(0)
        self.resolver = resolver
        self._counter = 0

    def adapter_for(self, question: ResearchQuestion) -> ExperimentAdapter | None:
        """Return the source selected for this question, if any."""
        if self.resolver is None:
            return self.adapter
        try:
            mechanism = self.network.get(question.target)
        except KeyError:
            return self.adapter
        return self.resolver.resolve(question, mechanism)

    def execute(self, question: ResearchQuestion) -> ResearchOutcome:
        handlers = {
            "test_prediction": self._test_prediction,
            "gather_evidence": self._gather_evidence,
            "derive_predictions": self._derive_predictions,
            "investigate_shared_structure": self._investigate_shared_structure,
            "repair": self._repair,
            "reduce_uncertainty": self._reduce_uncertainty,
            "falsify_aggressively": self._falsify_aggressively,
            "aggressively_falsify": self._falsify_aggressively,
            "deepen_mechanism": self._deepen_mechanism,
            "seek_deeper_principle": self._seek_deeper_principle,
            "cross_domain_unification": self._cross_domain_unification,
            "metacognitive_gap": self._metacognitive_gap,
            "quantify_mechanism": self._quantify_mechanism,
            "discriminate_mechanisms": self._discriminate_mechanisms,
            "change_representation": self._change_representation,
            "compress_for_understanding": self._compress_for_understanding,
            "cross_level_consistency": self._cross_level_consistency,
            "evolve_mechanisms": self._evolve_mechanisms,
            "probe_validity_boundary": self._probe_validity_boundary,
            "resolve_level_conflict": self._resolve_level_conflict,
            "merge_mechanisms": self._merge_mechanisms,
            "audit_reasoning": self._audit_reasoning,
        }
        handler = handlers.get(question.kind)
        if handler is None:
            return ResearchOutcome(
                question, "blocked",
                f"{question.kind!r} needs a new candidate model or a conflict "
                "resolution that this executor cannot fabricate")
        return handler(question)

    def _next_evidence_id(self, target: str) -> str:
        safe = "".join(char if char.isalnum() else "_" for char in target)[:40]
        while True:
            self._counter += 1
            candidate = f"exec_{self._counter:04d}_{safe}"
            try:
                self.memory.get(candidate)
            except KeyError:
                return candidate

    def _persist_mechanism(self, mechanism: Mechanism) -> None:
        """Keep the memory copy in sync with mutations made by the executor.

        The network holds live objects; the store holds serialised payloads.
        Without this write-back, evidence, predictions and repairs performed
        by an executor disappear on the next process start.
        """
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

    def _record_evidence(self, mechanism: Mechanism, description: str,
                         data: dict[str, float], context: dict[str, Any]) -> str:
        evidence_id = self._next_evidence_id(mechanism.id)
        evidence = Evidence(
            id=evidence_id, source="research_executor", description=description,
            data={name: np.array([value], dtype=float) for name, value in data.items()},
            context=context)
        self.memory.put_evidence(evidence)
        mechanism.evidence_ids.append(evidence_id)
        return evidence_id

    def _record_context_evidence(self, mechanism: Mechanism, description: str,
                                 context: dict[str, Any],
                                 suffix: str = "") -> str:
        """Store an audit record that has no tabular sample of its own."""
        evidence_id = self._next_evidence_id(
            mechanism.id if not suffix else f"{mechanism.id}_{suffix}")
        evidence = Evidence(
            id=evidence_id, source="research_executor",
            description=description, data={}, context=context)
        self.memory.put_evidence(evidence)
        mechanism.evidence_ids.append(evidence_id)
        return evidence_id

    def _novelty_coverage(self, mechanism: Mechanism,
                          observed: Mapping[str, np.ndarray]) -> dict[str, Any]:
        """Measure whether new evidence covers the mechanism's validity box."""
        return novelty_coverage(mechanism, observed).to_dict()

    def _structural_audit(self, mechanism: Mechanism) -> tuple[
            FalsifyingPlan, list[Any], list[Any], list[Any]]:
        plan = mechanism.generate_falsifying_conditions()
        outcomes = plan.evaluate(mechanism)
        structural = [outcome for outcome in outcomes
                      if outcome.falsified
                      and outcome.condition.kind in {"inactive_causal_edge",
                                                     "outside_validity",
                                                     "boundary",
                                                     "qualitative_violation"}]
        unstable = [outcome for outcome in outcomes
                    if outcome.falsified
                    and outcome.condition.kind == "parameter_instability"]
        return plan, outcomes, structural, unstable

    def _install_deeper_parents(self, mechanism: Mechanism,
                                source_ids: list[str]) -> int:
        parents = sorted(set(source_ids))
        levels = [self.network.get(parent).abstraction_level for parent in parents]
        mechanism.derived_from = sorted(set(mechanism.derived_from) | set(parents))
        mechanism.abstraction_level = max(
            mechanism.abstraction_level, max(levels) + 1)
        return mechanism.abstraction_level

    def _observational_observation(
            self, prediction: Prediction) -> tuple[dict[str, float] | None, str]:
        """Find the nearest observed row to the prediction point.

        A historical or remote source cannot execute ``do()``, but it can
        supply a fresh observation near the requested point.  The distance is
        standardized by each input's spread; more than two standard deviations
        is reported as inconclusive instead of pretending to test the point.
        """
        adapter = self.adapter
        if adapter is None:
            return None, "no observation source"
        try:
            batch = adapter.observe(300, self.rng)
        except Exception as exc:
            return None, f"observational lookup failed: {exc}"
        if not batch:
            return None, "adapter returned no observations"
        outputs = list(prediction.interval)
        if not outputs:
            return None, "prediction has no output interval"
        output = outputs[0]
        missing = [name for name in prediction.inputs if name not in batch]
        if missing or output not in batch:
            return None, f"adapter does not provide {missing or [output]}"
        n = len(next(iter(batch.values())))
        if n == 0:
            return None, "adapter returned zero rows"
        if not prediction.inputs:
            return None, "prediction has no inputs"
        z = np.empty((n, len(prediction.inputs)), dtype=float)
        for column, (name, value) in enumerate(prediction.inputs.items()):
            values = np.asarray(batch[name], dtype=float)
            scale = float(np.std(values))
            if scale <= 0.0:
                scale = 1.0
            z[:, column] = (values - float(value)) / scale
        distances = np.max(np.abs(z), axis=1)
        index = int(np.argmin(distances))
        if distances[index] > 2.0:
            return None, (
                f"no observation within 2 standard deviations of "
                f"{prediction.inputs}; nearest maximum standardized distance "
                f"{distances[index]:.2f}")
        return ({output: float(np.asarray(batch[output], dtype=float)[index])},
                f"nearest observation at maximum standardized distance "
                f"{distances[index]:.2f}")

    def _test_prediction(self, question: ResearchQuestion) -> ResearchOutcome:
        mechanism = self.network.get(question.target)
        untested = [prediction for prediction in mechanism.predictions
                    if prediction.status == "untested"]
        if not untested:
            return ResearchOutcome(question, "blocked",
                                   "mechanism has no untested prediction")
        if self.adapter is None:
            return ResearchOutcome(
                question, "blocked",
                "testing a prediction requires an observation source")
        prediction = untested[0]
        if self.adapter.can_intervene:
            try:
                observed = self.adapter.run(prediction.inputs)
            except Exception as exc:  # adapter failure is a real blocked outcome
                return ResearchOutcome(question, "blocked",
                                       f"experiment adapter failed: {exc}")
            observation_source = "intervention"
        else:
            observation, note = self._observational_observation(prediction)
            if observation is None:
                prediction.status = "inconclusive"
                mechanism.limitations.append(
                    f"prediction {prediction.statement} is inconclusive: {note}")
                self._persist_mechanism(mechanism)
                return ResearchOutcome(question, "inconclusive", note)
            observed = observation
            observation_source = note
        if not set(observed) & set(prediction.interval):
            return ResearchOutcome(question, "inconclusive",
                                   "observed output does not match prediction interval keys")
        supported = prediction.check(observed)
        evidence_id = self._record_evidence(
            mechanism, f"tested prediction {prediction.statement}",
            {**prediction.inputs, **observed},
            {"prediction": prediction.to_dict(), "observed": observed,
             "source": observation_source, "supported": supported})
        if supported:
            prediction.supporting_evidence.append(evidence_id)
            status = "supported"
            summary = f"prediction supported: {prediction.statement}"
        else:
            mechanism.add_counter_evidence(evidence_id)
            mechanism.add_limitation(
                f"prediction refuted at {prediction.inputs}: {prediction.statement}")
            status = "refuted"
            summary = f"prediction refuted: {prediction.statement}"
        self._persist_mechanism(mechanism)
        self.network.propagate_confidence(
            mechanism.id, self.memory, evidence_id, supports=supported,
            amount=0.05)
        return ResearchOutcome(question, status, summary, evidence_id,
                               {"observed": observed,
                                "interval": prediction.interval,
                                "source": observation_source,
                                "prediction_status": prediction.status})

    def _falsify_aggressively(self,
                              question: ResearchQuestion) -> ResearchOutcome:
        mechanism = self.network.get(question.target)
        marker = "aggressive falsification"
        plan, outcomes, structural, unstable = self._structural_audit(mechanism)
        audit_context = {
            "source": "structural_falsification",
            "plan": plan.to_dict(),
            "outcomes": [outcome.to_dict() for outcome in outcomes],
        }
        if structural:
            evidence_id = self._record_context_evidence(
                mechanism, f"{marker}: structural defects found",
                audit_context, suffix="structural")
            mechanism.add_counter_evidence(evidence_id)
            mechanism.add_limitation(
                f"{marker} found {len(structural)} structural defect(s): "
                + "; ".join(outcome.detail for outcome in structural))
            affected = self.network.invalidate(
                mechanism.id, f"{marker}: structural defect")
            for affected_id in affected:
                try:
                    self._persist_mechanism(self.network.get(affected_id))
                except KeyError:
                    continue
            self.network.propagate_confidence(
                mechanism.id, self.memory, evidence_id, supports=False,
                amount=0.05)
            details = dict(audit_context)
            details["invalidated_dependents"] = affected
            return ResearchOutcome(
                question, "refuted",
                f"{marker} found {len(structural)} structural defect(s) and "
                "invalidated the mechanism",
                evidence_id, details)
        if unstable:
            mechanism.add_limitation(
                f"{marker} found {len(unstable)} parameter-instability probe(s); "
                "point predictions must widen their intervals")
        audit_id = self._record_context_evidence(
            mechanism, f"{marker}: structural audit", audit_context,
            suffix="audit")
        if self.adapter is None:
            mechanism.add_limitation(
                f"{marker} blocked: no observation source for an empirical probe")
            self._persist_mechanism(mechanism)
            return ResearchOutcome(
                question, "blocked",
                "structural audit completed but no observation source is available",
                audit_id, audit_context)
        result = FalsificationSearch(rng=self.rng).search(
            mechanism, self.adapter)
        details = result.to_dict()
        details["structural_audit"] = audit_context
        if result.best is None:
            mechanism.add_limitation(
                f"{marker} inconclusive: {result.reason}")
            self._persist_mechanism(mechanism)
            return ResearchOutcome(
                question, "inconclusive", result.reason, audit_id, details)
        observed = ({result.output: result.observed}
                    if result.output is not None
                    and result.observed is not None else {})
        evidence_id = self._record_evidence(
            mechanism, f"{marker} at {result.best}",
            {**result.best, **observed},
            {"source": "falsification_search",
             "search": result.to_dict(),
             "structural_audit": audit_context})
        if result.refuted:
            mechanism.add_counter_evidence(evidence_id)
            mechanism.add_limitation(
                f"{marker} refuted at {result.best}: relative error "
                f"{result.relative_error:.3g}")
            if result.output is not None and result.predicted is not None:
                mechanism.predictions.append(Prediction(
                    statement=f"{marker} at {result.best}",
                    inputs=dict(result.best),
                    expected={result.output: result.predicted},
                    interval={result.output: (
                        result.predicted, result.predicted)},
                    status="refuted",
                    supporting_evidence=[evidence_id]))
            self._persist_mechanism(mechanism)
            self.network.propagate_confidence(
                mechanism.id, self.memory, evidence_id, supports=False,
                amount=0.05)
            return ResearchOutcome(
                question, "refuted",
                f"{marker} found a counterexample at {result.best}",
                evidence_id, details)
        mechanism.add_limitation(
            f"{marker} found no counterexample at {result.best}")
        self._persist_mechanism(mechanism)
        return ResearchOutcome(
            question, "inconclusive",
            f"{marker} found no counterexample in {result.tried} candidates",
            evidence_id, details)

    def _deepen_mechanism(self,
                          question: ResearchQuestion) -> ResearchOutcome:
        """Test structural claims and try to derive the law from deeper mechanisms."""
        mechanism = self.network.get(question.target)
        if mechanism.status != "active":
            return ResearchOutcome(
                question, "blocked", "only an active mechanism can be deepened")
        from ..core.compression import design_points

        if not mechanism.algebraic_outputs():
            plan, outcomes, structural, unstable = self._structural_audit(mechanism)
            audit = {
                "source": "structural_falsification",
                "plan": plan.to_dict(),
                "outcomes": [outcome.to_dict() for outcome in outcomes],
            }
            evidence_id = self._record_context_evidence(
                mechanism, "deepening audit of a qualitative mechanism", audit,
                suffix="qualitative")
            mechanism.limitations.append(
                "deepening found no algebraic law; the mechanism must be "
                "quantified before a deeper derivation is possible")
            self._persist_mechanism(mechanism)
            return ResearchOutcome(
                question, "blocked",
                "qualitative mechanism has no algebraic law to deepen; "
                "quantify it first",
                evidence_id, audit)

        plan, outcomes, structural, unstable = self._structural_audit(mechanism)
        audit = {
            "source": "structural_falsification",
            "plan": plan.to_dict(),
            "outcomes": [outcome.to_dict() for outcome in outcomes],
        }
        if structural:
            evidence_id = self._record_context_evidence(
                mechanism, "deepening found structural defects", audit,
                suffix="structural")
            mechanism.counter_evidence.append(evidence_id)
            mechanism.limitations.append(
                "deepening found structural defect(s): "
                + "; ".join(outcome.detail for outcome in structural))
            self._persist_mechanism(mechanism)
            return ResearchOutcome(
                question, "refuted",
                f"structural audit found {len(structural)} defect(s)",
                evidence_id, audit)
        if unstable:
            mechanism.limitations.append(
                f"deepening found {len(unstable)} parameter-instability probe(s)")
        points = design_points(mechanism)
        if not points:
            evidence_id = self._record_context_evidence(
                mechanism, "deepening audit without a design grid", audit,
                suffix="audit")
            mechanism.limitations.append(
                "deepening could not verify a deeper derivation: no design "
                "point from the validity conditions")
            self._persist_mechanism(mechanism)
            return ResearchOutcome(
                question, "blocked",
                "no design point could be derived from the validity conditions",
                evidence_id, audit)
        explanations = [self.network.explain_from_deeper_principles(
            mechanism.id, point) for point in points]
        agreeing = [explanation for explanation in explanations if explanation.agreed]
        details = {
            "structural_audit": audit,
            "explanations": [explanation.to_dict() for explanation in explanations],
        }
        if agreeing:
            details["source"] = "deeper_explanation"
            source_ids = sorted({source for explanation in agreeing
                                 for source in explanation.source_ids})
            level = self._install_deeper_parents(mechanism, source_ids)
            mechanism.limitations.append(
                f"deepened to abstraction level {level} from {source_ids}")
            evidence_id = self._record_context_evidence(
                mechanism, f"deeper explanation from {source_ids}", details,
                suffix="deeper")
            self._persist_mechanism(mechanism)
            return ResearchOutcome(
                question, "completed",
                f"derived {mechanism.id} from deeper mechanisms {source_ids}",
                evidence_id, details)
        reasons = sorted({explanation.reason for explanation in explanations})
        if all("no active mechanism below" in reason for reason in reasons):
            details["source"] = "structural_audit"
            evidence_id = self._record_context_evidence(
                mechanism, "deepening audit: no deeper mechanism exists",
                details, suffix="audit")
            mechanism.limitations.append(
                "deepening found no deeper mechanism; structural audit recorded")
            self._persist_mechanism(mechanism)
            return ResearchOutcome(
                question, "blocked",
                "no active mechanism at a lower abstraction level produces "
                "these outputs; structural audit recorded",
                evidence_id, details)
        details["source"] = "deeper_disagreement"
        evidence_id = self._record_context_evidence(
            mechanism, "deepening found level disagreement", details,
            suffix="levels")
        mechanism.counter_evidence.append(evidence_id)
        mechanism.limitations.append(
            "deeper mechanisms disagree with the child prediction: "
            + "; ".join(reasons))
        self._persist_mechanism(mechanism)
        return ResearchOutcome(
            question, "refuted",
            "deeper mechanisms disagree with the child prediction",
            evidence_id, details)

    def _seek_deeper_principle(self,
                               question: ResearchQuestion) -> ResearchOutcome:
        """Search cross-domain partners for an exactly aligned role principle."""
        mechanism = self.network.get(question.target)
        partners: list[tuple[float, str]] = []
        for other in self.network.active():
            if other.id == mechanism.id or other.domain == mechanism.domain:
                continue
            shared = self.network.find_shared_structure(mechanism.id, other.id)
            if shared.score >= 0.2:
                partners.append((shared.score, other.id))
        if not partners:
            return ResearchOutcome(
                question, "blocked",
                "no cross-domain partner has shared structure above 0.2")
        partners.sort(reverse=True)
        for score, partner_id in partners:
            principle = self.network.unify(mechanism.id, partner_id)
            if principle is None:
                continue
            self.network.register_principle(principle)
            context = {
                "source": "principle",
                "principle": principle.to_dict(),
                "score": score,
            }
            evidence_id = self._next_evidence_id(
                f"{mechanism.id}_{partner_id}_principle")
            evidence = Evidence(
                id=evidence_id, source="research_executor",
                description=f"shared principle {principle.id}",
                data={}, context=context)
            self.memory.put_evidence(evidence)
            for mechanism_id in (mechanism.id, partner_id):
                member = self.network.get(mechanism_id)
                member.evidence_ids.append(evidence_id)
                member.limitations.append(
                    f"participates in shared principle {principle.id}")
                self._persist_mechanism(member)
            return ResearchOutcome(
                question, "completed",
                f"registered shared principle {principle.id}",
                evidence_id, context)
        return ResearchOutcome(
            question, "inconclusive",
            f"no exact role alignment with {len(partners)} partner(s)",
            details={"partners": [{"id": partner_id, "score": score}
                                  for score, partner_id in partners[:5]]})

    def _cross_domain_unification(self,
                                  question: ResearchQuestion) -> ResearchOutcome:
        parts = question.target.split("|")
        if len(parts) != 2:
            return ResearchOutcome(
                question, "blocked",
                "cross-domain target must be 'a|b'")
        first, second = parts
        principle = self.network.unify(first, second)
        if principle is None:
            return ResearchOutcome(
                question, "inconclusive",
                f"no exact role alignment between {first} and {second}")
        self.network.register_principle(principle)
        context: dict[str, Any] = {
            "source": "cross_domain_unification",
            "principle": principle.to_dict(),
        }
        if self.adapter is not None:
            try:
                batch = self.adapter.observe(400, self.rng)
            except Exception as exc:
                batch = {}
                context["transfer_note"] = f"observation failed: {exc}"
            train, holdout = self._transfer_data(principle, batch)
            specialized_id: str | None = None
            if train is not None and holdout is not None:
                transfer = self._transfer_principle(principle, train, holdout)
                context["transfer"] = (transfer.to_dict()
                                       if hasattr(transfer, "to_dict")
                                       else dict(transfer))
                if getattr(transfer, "transferred", False):
                    context["source"] = "transfer"
                    try:
                        specialization = self.network.specialize(
                            principle, train, holdout, tolerance=0.05,
                            transfer_result=transfer)
                    except (ValueError, KeyError, TypeError) as exc:
                        context["specialization_note"] = (
                            f"specialization failed: {exc}")
                    else:
                        context["specialization"] = specialization.to_dict()
                        if specialization.installed and specialization.mechanism:
                            specialized_id = specialization.mechanism.id
        evidence_id = self._next_evidence_id(f"{first}_{second}_unification")
        evidence = Evidence(
            id=evidence_id, source="research_executor",
            description=f"cross-domain unification {principle.id}",
            data={}, context=context)
        self.memory.put_evidence(evidence)
        for mechanism_id in (first, second):
            member = self.network.get(mechanism_id)
            member.evidence_ids.append(evidence_id)
            member.limitations.append(
                f"unified with the other domain under principle {principle.id}")
            self._persist_mechanism(member)
        if specialized_id is not None:
            specialized = self.network.get(specialized_id)
            if evidence_id not in specialized.evidence_ids:
                specialized.evidence_ids.append(evidence_id)
            specialized.limitations.append(
                f"specialized from shared principle {principle.id}")
            self._persist_mechanism(specialized)
        transfer = context.get("transfer")
        summary = f"registered shared principle {principle.id}"
        if isinstance(transfer, dict) and transfer.get("transferred"):
            summary += " and the principle transferred"
        if specialized_id is not None:
            summary += f"; installed specialized mechanism {specialized_id}"
        return ResearchOutcome(
            question, "completed", summary, evidence_id, context)

    def _transfer_data(
        self, principle: Any, batch: Mapping[str, np.ndarray],
    ) -> tuple[dict[str, np.ndarray] | None, dict[str, np.ndarray] | None]:
        required = {principle.target_name(role)
                    for role in [principle.output_role,
                                 *principle.input_roles]}
        if not required <= set(batch):
            return None, None
        lengths = {len(np.asarray(batch[name])) for name in required}
        if len(lengths) != 1 or lengths.pop() < 20:
            return None, None
        n = len(np.asarray(batch[principle.target_name(principle.output_role)]))
        split = max(10, n // 2)
        train = {name: np.asarray(batch[name], dtype=float)[:split]
                 for name in required}
        holdout = {name: np.asarray(batch[name], dtype=float)[split:]
                   for name in required}
        return train, holdout

    def _transfer_principle(self, principle: Any,
                            train: dict[str, np.ndarray],
                            holdout: dict[str, np.ndarray]) -> Any:
        try:
            return principle.transfer(train, holdout, tolerance=0.05)
        except (KeyError, ValueError, RuntimeError) as exc:
            return {"transferred": False, "note": f"transfer failed: {exc}"}

    def _metacognitive_gap(self,
                           question: ResearchQuestion) -> ResearchOutcome:
        gap = question.details.get("gap")
        if not isinstance(gap, dict):
            return ResearchOutcome(
                question, "blocked", "metacognitive gap payload is missing")
        kind = str(gap.get("kind", ""))
        target = gap.get("target")
        if not isinstance(target, str) or target not in self.network:
            return ResearchOutcome(
                question, "blocked",
                f"gap target {target!r} is not an active mechanism")
        if kind == "no_validity":
            return self._fill_validity_ranges(question)
        if kind == "prediction_only":
            return self._deepen_mechanism(question)
        if kind == "no_predictions":
            return self._derive_predictions(question)
        if kind == "no_evidence":
            return self._gather_evidence(question)
        if kind == "untested_mechanism":
            return self._test_prediction(question)
        if kind in {"refuted_prediction", "failed_prediction"}:
            return self._repair(question)
        return ResearchOutcome(
            question, "blocked",
            f"no automatic remedy exists for metacognitive gap {kind!r}")

    def _fill_validity_ranges(self,
                              question: ResearchQuestion) -> ResearchOutcome:
        mechanism = self.network.get(question.target)
        if self.adapter is None:
            return ResearchOutcome(
                question, "blocked",
                "deriving validity ranges requires an observation source")
        batch = self.adapter.observe(300, self.rng)
        if not batch:
            return ResearchOutcome(
                question, "blocked", "adapter returned no observations")
        inputs = mechanism.external_inputs()
        missing = [name for name in inputs if name not in batch]
        if missing:
            return ResearchOutcome(
                question, "blocked",
                f"observations lack input columns {missing}")
        added: list[dict[str, Any]] = []
        for name in inputs:
            if mechanism._input_condition(name) is not None:
                continue
            values = np.asarray(batch[name], dtype=float)
            if values.size == 0:
                continue
            low = float(np.min(values))
            high = float(np.max(values))
            if high <= low:
                continue
            mechanism.validity_conditions.append(
                ValidityCondition.in_range(
                    name, low, high,
                    f"{name} observed in [{low:g}, {high:g}]"))
            added.append({"variable": name, "low": low, "high": high})
        if not added:
            return ResearchOutcome(
                question, "inconclusive",
                "no input needed a derived validity range")
        evidence = Evidence.summarized(
            evidence_id=self._next_evidence_id(mechanism.id),
            source="research_executor",
            description=f"validity ranges derived for {mechanism.id}",
            data={name: np.asarray(batch[name], dtype=float) for name in inputs},
            context={"mechanism": mechanism.id,
                     "ranges": added,
                     "source": "validity_derivation"})
        self.memory.put_evidence(evidence)
        mechanism.evidence_ids.append(evidence.id)
        mechanism.limitations.append(
            f"validity ranges derived from observation: {added}")
        self._persist_mechanism(mechanism)
        return ResearchOutcome(
            question, "completed",
            f"derived {len(added)} validity range(s) for {mechanism.id}",
            evidence.id, {"ranges": added})

    def _gather_evidence(self, question: ResearchQuestion) -> ResearchOutcome:
        mechanism = self.network.get(question.target)
        if self.adapter is None:
            return ResearchOutcome(question, "blocked",
                                   "gathering evidence requires an experiment adapter")
        observed = self.adapter.observe(50, self.rng)
        if not observed:
            return ResearchOutcome(question, "blocked",
                                   "adapter returned no observations")
        evidence_id = self._next_evidence_id(mechanism.id)
        coverage = self._novelty_coverage(mechanism, observed)
        evidence = Evidence.summarized(
            evidence_id=evidence_id, source="research_executor",
            description=f"evidence gathered for {mechanism.id}",
            data={name: np.asarray(values, dtype=float)
                  for name, values in observed.items()},
            context={"mechanism": mechanism.id,
                     "rows": len(next(iter(observed.values()))),
                     "novelty_coverage": coverage})
        self.memory.put_evidence(evidence)
        mechanism.evidence_ids.append(evidence_id)
        if coverage.get("measured") and coverage.get("unknown_fraction", 0.0) > 0.5:
            mechanism.limitations.append(
                "new evidence covers less than half of the declared validity "
                "region; most design points are out of distribution")
        self._persist_mechanism(mechanism)
        return ResearchOutcome(
            question, "completed",
            f"gathered {len(next(iter(observed.values())))} observations for {mechanism.id}",
            evidence_id, {"rows": len(next(iter(observed.values()))),
                          "novelty_coverage": coverage})

    def _derive_predictions(self, question: ResearchQuestion) -> ResearchOutcome:
        mechanism = self.network.get(question.target)
        produced = {output for law in mechanism.laws for output in law.outputs}
        external = sorted({name for law in mechanism.laws for name in law.inputs
                           if name not in produced})
        observed_mean: dict[str, float] = {}
        if self.adapter is not None:
            try:
                batch = self.adapter.observe(200, self.rng)
                for name in external:
                    if name in batch and len(batch[name]):
                        observed_mean[name] = float(
                            np.mean(np.asarray(batch[name], dtype=float)))
            except Exception:
                observed_mean = {}
        inputs: dict[str, float] = {}
        for name in external:
            condition = next((condition for condition in mechanism.validity_conditions
                              if condition.variable == name
                              and condition.kind in {"range", "positive"}), None)
            if condition is None:
                return ResearchOutcome(
                    question, "blocked",
                    f"cannot derive a prediction: no validity range for input {name!r}")
            if name in observed_mean:
                inputs[name] = observed_mean[name]
            elif (condition.kind == "range"
                  and condition.low is not None
                  and condition.high is not None):
                inputs[name] = 0.5 * (condition.low + condition.high)
            else:
                inputs[name] = 1.0
        generated: list[Prediction] = []
        noise_sd = float(getattr(mechanism, "residual_sd", 0.0))
        for law in mechanism.laws:
            if law.kind != "algebraic":
                continue
            samples: dict[str, list[float]] = {output: [] for output in law.outputs}
            parameter_samples = {
                name: distribution.sample(200, self.rng).reshape(-1)
                for name, distribution in law.params.items()
            }
            count = max((values.size for values in parameter_samples.values()), default=1)
            for index in range(count):
                overrides = {
                    (law.name, name): float(values[min(index, values.size - 1)])
                    for name, values in parameter_samples.items()
                }
                available, _ = mechanism._run_laws(inputs, overrides)
                for output in law.outputs:
                    if output in available:
                        value = float(available[output])
                        if noise_sd > 0.0:
                            value += float(self.rng.normal(0.0, noise_sd))
                        samples[output].append(value)
            for output, values in samples.items():
                if not values:
                    continue
                array = np.asarray(values, dtype=float)
                expected = float(np.mean(array))
                low = float(np.percentile(array, 5.0))
                high = float(np.percentile(array, 95.0))
                generated.append(Prediction(
                    statement=f"{output} at {inputs}",
                    inputs=dict(inputs), expected={output: expected},
                    interval={output: (low, high)}))
        if not generated:
            return ResearchOutcome(question, "blocked",
                                   "mechanism produced no algebraic predictions")
        mechanism.predictions.extend(generated)
        self._persist_mechanism(mechanism)
        return ResearchOutcome(
            question, "completed",
            f"derived {len(generated)} falsifiable predictions for {mechanism.id}",
            details={"predictions": [prediction.to_dict() for prediction in generated]})

    def _reduce_uncertainty(self, question: ResearchQuestion) -> ResearchOutcome:
        """Reduce parameter uncertainty by refitting from fresh observations.

        Merely collecting more rows does not change a stored parameter
        posterior.  A refit from new measurements does, and it keeps the same
        honest revision semantics as a repair.
        """
        return self._repair(question)

    def _repair(self, question: ResearchQuestion) -> ResearchOutcome:
        """Refit a mechanism from fresh observations and replace its revision."""
        mechanism = self.network.get(question.target)
        if self.adapter is None or not self.adapter.can_intervene:
            return ResearchOutcome(
                question, "blocked",
                "repair requires an adapter that can generate new experiments")
        observed = self.adapter.observe(300, self.rng)
        if not observed:
            return ResearchOutcome(question, "blocked",
                                   "adapter returned no observations for repair")
        outputs = [output for law in mechanism.laws for output in law.outputs]
        produced = set(outputs)
        external = sorted({name for law in mechanism.laws for name in law.inputs
                           if name not in produced})
        missing = [name for name in external + outputs if name not in observed]
        if missing:
            return ResearchOutcome(
                question, "blocked",
                f"repair observations lack {missing}")
        from ..discovery.parametric import parametric_regression
        from ..discovery.symbolic import classify_form

        laws_by_output: dict[str, Law] = {}
        for law in mechanism.laws:
            for output in law.outputs:
                laws_by_output[output] = law

        ordered_outputs: list[str] = []
        available = set(external)
        pending = list(mechanism.laws)
        while pending:
            progressed = False
            for law in list(pending):
                if all(name in available for name in law.inputs):
                    for output in law.outputs:
                        ordered_outputs.append(output)
                        available.add(output)
                    pending.remove(law)
                    progressed = True
            if not progressed:
                return ResearchOutcome(
                    question, "blocked",
                    f"repair cannot order laws with unresolved inputs: "
                    f"{sorted({name for law in pending for name in law.inputs} - available)}")

        laws: list[Law] = []
        fitted: dict[str, float] = {}
        parameters: dict[str, Any] = {}
        hypotheses: list[dict[str, Any]] = []
        rejected: list[dict[str, Any]] = []
        for output in ordered_outputs:
            source_law = laws_by_output[output]
            predictors = list(dict.fromkeys(source_law.inputs))
            missing_predictors = [name for name in predictors if name not in observed]
            if missing_predictors:
                return ResearchOutcome(
                    question, "blocked",
                    f"repair observations lack {missing_predictors}")
            variables = {name: np.asarray(observed[name], dtype=float)
                         for name in predictors}
            target = np.asarray(observed[output], dtype=float)
            try:
                ranked = parametric_regression(variables, target, max_params=3)
            except Exception as exc:
                return ResearchOutcome(
                    question, "blocked",
                    f"repair could not fit {output!r}: {exc}")
            if not ranked:
                return ResearchOutcome(
                    question, "blocked",
                    f"repair found no parametric model for {output!r}")
            model = ranked[0]
            for index, candidate in enumerate(ranked[:5]):
                entry = {
                    "output": output,
                    "expression": str(candidate.expr),
                    "r2": candidate.r2,
                    "bic": candidate.bic,
                    "selected": index == 0,
                }
                hypotheses.append(entry)
                if index > 0:
                    rejected.append({
                        **entry,
                        "reason": (
                            f"BIC {candidate.bic:.6g} is not better than the "
                            f"selected BIC {model.bic:.6g}"),
                    })
            used = [name for name in predictors if name in model.expr.variables()]
            law = model.to_law(
                f"{mechanism.id}_{output}_repair", used, output,
                form=classify_form(model.expr))
            laws.append(law)
            fitted[output] = model.r2
            parameters.update(model.params)
        old_params = sorted({name for law in mechanism.laws for name in law.params})
        new_params = sorted({name for law in laws for name in law.params})
        surviving = set(external) | set(outputs) | set(new_params)
        unit_map = {name: unit for name, unit in mechanism.unit_map.items()
                    if name in surviving}
        if len(old_params) == 1 and len(new_params) == 1:
            old_unit = mechanism.unit_map.get(old_params[0])
            if old_unit is not None:
                unit_map[new_params[0]] = old_unit
        causal_edges = [(name, output) for law in laws for output in law.outputs
                        for name in law.inputs]
        entity_names = set(external) | set(outputs)
        relations = [relation for relation in mechanism.relations
                     if relation.source in entity_names and relation.target in entity_names]
        initial_conditions = {name: value for name, value in mechanism.initial_conditions.items()
                              if name in entity_names}
        boundary_conditions = {name: value for name, value in mechanism.boundary_conditions.items()
                               if name in entity_names}
        validity = [condition for condition in mechanism.validity_conditions
                    if condition.variable is None or condition.variable in surviving]
        repaired = Mechanism(
            id=mechanism.id,
            name=mechanism.name,
            domain=mechanism.domain,
            description=f"Repaired {mechanism.id} from 300 fresh observations",
            entities=[Entity(name) for name in dict.fromkeys(external + outputs)],
            relations=relations,
            laws=laws,
            causal_edges=causal_edges,
            qualitative_relations=[
                relation for relation in mechanism.qualitative_relations
                if relation.source in entity_names and relation.target in entity_names],
            math_description="; ".join(law.description for law in laws),
            initial_conditions=initial_conditions,
            boundary_conditions=boundary_conditions,
            validity_conditions=validity,
            predictions=[],
            evidence_ids=list(mechanism.evidence_ids),
            limitations=list(mechanism.limitations) + [
                "repaired by refitting from fresh evidence; previous predictions retired"],
            counter_evidence=list(mechanism.counter_evidence),
            unit_map=unit_map,
            abstraction_level=mechanism.abstraction_level,
            derived_from=list(mechanism.derived_from),
        )
        problems = repaired.validate()
        if problems:
            return ResearchOutcome(question, "blocked",
                                   f"repaired mechanism is malformed: {problems}")
        compression = repaired.compressed()
        if compression.accepted:
            repaired = compression.mechanism
        problems = repaired.validate()
        if problems:
            return ResearchOutcome(question, "blocked",
                                   f"compressed repaired mechanism is malformed: {problems}")
        evidence_id = self._next_evidence_id(mechanism.id)
        evidence = Evidence.summarized(
            evidence_id=evidence_id, source="research_executor",
            description=f"repair evidence for {mechanism.id}",
            data={name: np.asarray(values, dtype=float)
                  for name, values in observed.items()},
            context={"mechanism": mechanism.id, "rows": 300,
                     "fitted_r2": fitted, "parameters": parameters,
                     "hypotheses": hypotheses, "rejected": rejected})
        self.memory.put_evidence(evidence)
        repaired.evidence_ids.append(evidence_id)
        affected = self.network.replace(
            mechanism.id, repaired, reason="refit from fresh evidence")
        self._persist_mechanism(repaired)
        self.network.propagate_confidence(
            repaired.id, self.memory, evidence_id, supports=True,
            amount=0.1)
        return ResearchOutcome(
            question, "completed",
            f"repaired {mechanism.id} to revision {repaired.revision}",
            evidence_id,
            {"revision": repaired.revision, "fitted_r2": fitted,
             "parameters": parameters, "compression": compression.to_dict(),
             "invalidated_dependents": affected,
             "hypotheses": hypotheses, "rejected": rejected})

    def _quantify_mechanism(self,
                            question: ResearchQuestion) -> ResearchOutcome:
        """Turn a qualitative mechanism into a quantitative law from fresh data."""
        mechanism = self.network.get(question.target)
        if not mechanism.qualitative_relations:
            return ResearchOutcome(
                question, "blocked",
                "mechanism has no qualitative relations to quantify")
        if mechanism.algebraic_outputs():
            return ResearchOutcome(
                question, "blocked",
                "mechanism already has an algebraic law")
        if self.adapter is None:
            return ResearchOutcome(
                question, "blocked",
                "quantification requires an observation source")
        targets = sorted({relation.target
                          for relation in mechanism.qualitative_relations})
        if len(targets) != 1:
            return ResearchOutcome(
                question, "blocked",
                f"qualitative mechanism has multiple targets {targets}; "
                "quantify them one at a time")
        target = targets[0]
        inputs = sorted({relation.source
                         for relation in mechanism.qualitative_relations})
        observed = self.adapter.observe(300, self.rng)
        if not observed:
            return ResearchOutcome(
                question, "blocked", "adapter returned no observations")
        missing = [name for name in [*inputs, target] if name not in observed]
        if missing:
            return ResearchOutcome(
                question, "blocked",
                f"observations lack {missing}")
        from ..discovery.parametric import parametric_regression
        from ..discovery.symbolic import classify_form

        variables = {name: np.asarray(observed[name], dtype=float)
                     for name in inputs}
        target_values = np.asarray(observed[target], dtype=float)
        try:
            ranked = parametric_regression(variables, target_values, max_params=3)
        except Exception as exc:
            return ResearchOutcome(
                question, "blocked",
                f"quantification could not fit {target!r}: {exc}")
        if not ranked:
            return ResearchOutcome(
                question, "blocked",
                f"quantification found no parametric model for {target!r}")
        model = ranked[0]
        if model.r2 < 0.5:
            return ResearchOutcome(
                question, "blocked",
                f"quantification fit is too weak (R2={model.r2:.3g}); "
                "a qualitative hypothesis is not a law")
        used = [name for name in inputs if name in model.expr.variables()]
        if not used:
            return ResearchOutcome(
                question, "blocked",
                "quantification found only a constant model")
        law = model.to_law(
            f"{mechanism.id}_{target}_quantified", used, target,
            form=classify_form(model.expr))
        validity: list[ValidityCondition] = []
        for name in used:
            values = variables[name]
            low = float(np.min(values))
            high = float(np.max(values))
            if high > low:
                validity.append(ValidityCondition.in_range(name, low, high))
        retained_relations = [
            relation for relation in mechanism.qualitative_relations
            if relation.source in used and relation.target == target]
        hypotheses = [
            {"expression": str(candidate.expr), "r2": candidate.r2,
             "bic": candidate.bic, "selected": index == 0}
            for index, candidate in enumerate(ranked[:5])]
        rejected = [
            {**entry, "reason": f"BIC {entry['bic']:.6g} is not better than "
                                f"the selected BIC {model.bic:.6g}"}
            for entry in hypotheses[1:]]
        quantified = Mechanism(
            id=mechanism.id,
            name=mechanism.name,
            domain=mechanism.domain,
            description=f"Quantified qualitative mechanism: {model.expr}",
            entities=[Entity(name) for name in dict.fromkeys([*used, target])],
            laws=[law],
            causal_edges=[(name, target) for name in used],
            qualitative_relations=retained_relations,
            validity_conditions=validity,
            predictions=[],
            evidence_ids=list(mechanism.evidence_ids),
            limitations=list(mechanism.limitations) + [
                f"quantified from {len(target_values)} fresh observations with "
                f"R2={model.r2:.3f}; independent falsification is still required",
                "qualitative signs were retained only where the quantitative "
                "law still supports them"],
            counter_evidence=list(mechanism.counter_evidence),
            unit_map={name: unit for name, unit in mechanism.unit_map.items()
                      if name in set(used) | {target}},
            abstraction_level=mechanism.abstraction_level,
            derived_from=list(mechanism.derived_from),
        )
        problems = quantified.validate()
        if problems:
            return ResearchOutcome(
                question, "blocked",
                f"quantified mechanism is malformed: {problems}")
        evidence_id = self._next_evidence_id(mechanism.id)
        evidence = Evidence.summarized(
            evidence_id=evidence_id, source="research_executor",
            description=f"quantification evidence for {mechanism.id}",
            data={name: np.asarray(values, dtype=float)
                  for name, values in observed.items()},
            context={"mechanism": mechanism.id, "rows": 300,
                     "target": target, "hypotheses": hypotheses,
                     "rejected": rejected})
        self.memory.put_evidence(evidence)
        quantified.evidence_ids.append(evidence_id)
        affected = self.network.replace(
            mechanism.id, quantified,
            reason="quantified from fresh observations")
        self._persist_mechanism(quantified)
        return ResearchOutcome(
            question, "completed",
            f"quantified {mechanism.id} to {model.expr}",
            evidence_id,
            {"target": target, "expression": str(model.expr),
             "hypotheses": hypotheses, "rejected": rejected,
             "invalidated_dependents": affected})

    def _discriminate_mechanisms(
            self, question: ResearchQuestion) -> ResearchOutcome:
        parts = question.target.split("|")
        if len(parts) != 2:
            return ResearchOutcome(
                question, "blocked",
                "discrimination target must be 'a|b'")
        first_id, second_id = parts
        if first_id not in self.network or second_id not in self.network:
            return ResearchOutcome(
                question, "blocked", "both mechanisms must be in the network")
        first = self.network.get(first_id)
        second = self.network.get(second_id)
        common_outputs = first.algebraic_outputs() & second.algebraic_outputs()
        if not common_outputs:
            return ResearchOutcome(
                question, "blocked",
                "mechanisms do not share an algebraic output")
        output = str(question.details.get("output")
                     or sorted(common_outputs)[0])
        if output not in common_outputs:
            return ResearchOutcome(
                question, "blocked",
                f"output {output!r} is not produced by both mechanisms")
        if set(first.external_inputs()) != set(second.external_inputs()):
            return ResearchOutcome(
                question, "blocked",
                "mechanisms require different external inputs")
        bounds = shared_input_bounds(
            [first, second], sorted(first.external_inputs()))
        if bounds is None:
            return ResearchOutcome(
                question, "blocked",
                "no shared explicit range validity box for the inputs")
        if self.adapter is None:
            return ResearchOutcome(
                question, "blocked",
                "discrimination requires an observation source")
        result = discriminate(
            [first, second], self.adapter, bounds, output,
            max_experiments=6, target_posterior=0.95, rng=self.rng)
        if not result.experiments:
            return ResearchOutcome(
                question, "blocked",
                f"no discriminating observation was available "
                f"({result.stopped_because})", details=result.to_dict())
        evidence_id = self._next_evidence_id(
            f"{first.id}_{second.id}_discrimination")
        inputs = sorted(first.external_inputs())
        data: dict[str, np.ndarray] = {
            name: np.asarray([experiment.point[name]
                              for experiment in result.experiments], dtype=float)
            for name in inputs
        }
        data[output] = np.asarray(
            [experiment.observed for experiment in result.experiments], dtype=float)
        winner = self.network.get(result.winner_id) if result.winner_id else None
        loser = self.network.get(
            second.id if winner is not None and winner.id == first.id else first.id)
        evidence = Evidence.summarized(
            evidence_id=evidence_id, source="research_executor",
            description=f"structural discrimination between {first.id} and {second.id}",
            data=data,
            context={"source": "discrimination",
                     "output": output,
                     "winner_id": result.winner_id,
                     "posterior": result.posterior,
                     "stopped_because": result.stopped_because,
                     "result": result.to_dict()})
        self.memory.put_evidence(evidence)
        if winner is not None:
            if evidence_id not in winner.evidence_ids:
                winner.evidence_ids.append(evidence_id)
            winner.limitations.append(
                f"discriminated against {loser.id}: posterior "
                f"{result.posterior.get(winner.id, 0.0):.3g}")
            self._persist_mechanism(winner)
        if evidence_id not in loser.counter_evidence:
            loser.counter_evidence.append(evidence_id)
        loser.limitations.append(
            f"discriminated against by {winner.id if winner else 'experiment'}: "
            f"posterior {result.posterior.get(loser.id, 0.0):.3g}")
        self._persist_mechanism(loser)
        status = ("completed" if result.stopped_because == "posterior_reached"
                  else "inconclusive")
        summary = (
            f"discrimination posterior reached; winner {result.winner_id}"
            if status == "completed" else
            f"discrimination ended at {result.stopped_because}; "
            f"posterior {result.posterior}")
        return ResearchOutcome(
            question, status, summary, evidence_id, result.to_dict())

    @staticmethod
    def _representation_attempts(
        mechanism: Mechanism,
        observed: Mapping[str, np.ndarray],
        output: str,
    ) -> list[RepresentationAttempt]:
        attempts: list[RepresentationAttempt] = []
        target = np.asarray(observed[output], dtype=float)
        ss_tot = float(np.sum((target - target.mean()) ** 2))
        for law in mechanism.laws:
            if output not in law.outputs:
                continue
            env: dict[str, Any] = {}
            usable = True
            for name in law.inputs:
                if name not in observed:
                    usable = False
                    break
                env[name] = np.asarray(observed[name], dtype=float)
            if not usable:
                continue
            try:
                values = np.asarray(
                    law.expressions[output].evaluate(
                        {**env, **law.param_means()}), dtype=float)
            except Exception:
                continue
            if values.ndim == 0:
                values = np.full(target.size, float(values))
            residuals = target - values
            ss_res = float(np.sum(residuals ** 2))
            quality = (max(0.0, min(1.0, 1.0 - ss_res / ss_tot))
                       if ss_tot > 0.0 else 0.0)
            attempts.append(RepresentationAttempt(
                operator=law.form or law.name,
                success=quality >= 0.9,
                quality=quality,
                form=law.form,
                residual_std=float(np.sqrt(np.mean(residuals ** 2)))))
        return attempts

    def _record_representation_gap(
        self, mechanism: Mechanism, diagnosis: Any, reason: str,
    ) -> None:
        payload = {
            "kind": "representation_gap",
            "target": mechanism.id,
            "reason": reason,
            "diagnosis": diagnosis.to_dict(),
        }
        self.memory.put(
            f"representation_gap:{mechanism.id}", 3, "representation_gap",
            mechanism.id, payload,
            provenance=f"mechanism:{mechanism.id}")
        mechanism.limitations.append(f"representation gap: {reason}")
        self._persist_mechanism(mechanism)

    def _change_representation(
        self, question: ResearchQuestion) -> ResearchOutcome:
        mechanism = self.network.get(question.target)
        if self.adapter is None:
            return ResearchOutcome(
                question, "blocked",
                "changing representation requires an observation source")
        outputs = sorted(mechanism.algebraic_outputs())
        if len(outputs) != 1:
            return ResearchOutcome(
                question, "blocked",
                "representation change needs exactly one algebraic output")
        output = outputs[0]
        inputs = mechanism.external_inputs()
        if not inputs:
            return ResearchOutcome(
                question, "blocked", "mechanism has no external inputs")
        observed = self.adapter.observe(300, self.rng)
        if not observed:
            return ResearchOutcome(
                question, "blocked", "adapter returned no observations")
        missing = [name for name in [*inputs, output] if name not in observed]
        if missing:
            return ResearchOutcome(
                question, "blocked", f"observations lack {missing}")
        attempts = self._representation_attempts(mechanism, observed, output)
        diagnosis = diagnose_representation(
            observed, output, inputs=inputs, attempts=attempts)
        if diagnosis.status == "adequate":
            return ResearchOutcome(
                question, "inconclusive",
                "current representation is adequate; no change is justified",
                details=diagnosis.to_dict())
        profile = representation_profile(diagnosis.changes)
        variables, derived = build_derived_data(
            observed, output, inputs, diagnosis.changes)
        from ..discovery.parametric import parametric_regression
        from ..discovery.symbolic import classify_form

        target = np.asarray(observed[output], dtype=float)
        try:
            ranked = parametric_regression(
                variables, target, max_params=profile["max_params"],
                include_trig=profile["include_trig"])
        except Exception as exc:
            reason = f"representation regression failed: {exc}"
            self._record_representation_gap(mechanism, diagnosis, reason)
            return ResearchOutcome(
                question, "blocked", reason, details=diagnosis.to_dict())
        current_quality = max(
            (attempt.quality for attempt in attempts), default=0.0)
        if not ranked or ranked[0].r2 <= current_quality + 0.05:
            reason = (
                f"no representation beats current quality "
                f"{current_quality:.3g}")
            self._record_representation_gap(mechanism, diagnosis, reason)
            return ResearchOutcome(
                question, "blocked", reason, details=diagnosis.to_dict())
        model = ranked[0]
        expression = rewrite_to_original(model.expr, derived)
        used = sorted(expression.variables())
        if not used or not set(used) <= set(inputs):
            reason = "expanded representation cannot be rewritten to the original inputs"
            self._record_representation_gap(mechanism, diagnosis, reason)
            return ResearchOutcome(
                question, "blocked", reason, details=diagnosis.to_dict())
        representation_params: dict[str, Any] = dict(
            model.parameter_distributions())
        law = Law(
            f"{mechanism.id}_{output}_representation", used, [output],
            {output: expression}, representation_params,
            form=classify_form(expression),
            description=f"representation change: {expression}")
        validity: list[ValidityCondition] = []
        for name in used:
            values = np.asarray(observed[name], dtype=float)
            low = float(np.min(values))
            high = float(np.max(values))
            if high > low:
                validity.append(ValidityCondition.in_range(name, low, high))
        used_set = set(used) | {output}
        unit_map = {name: unit for name, unit in mechanism.unit_map.items()
                    if name in used_set}
        if mechanism.unit_map and set(unit_map) != used_set:
            unit_map = {}
        invariants = [invariant for invariant in mechanism.invariants
                      if invariant.variables <= used_set]
        symmetries = [symmetry for symmetry in mechanism.symmetries
                      if symmetry.left in used_set and symmetry.right in used_set]
        relations = [relation for relation in mechanism.qualitative_relations
                     if relation.source in used and relation.target == output]
        changed = Mechanism(
            id=mechanism.id,
            name=mechanism.name,
            domain=mechanism.domain,
            description=(
                f"{mechanism.description} [representation change: "
                f"{expression}]"),
            entities=[Entity(name) for name in dict.fromkeys([*used, output])],
            laws=[law],
            causal_edges=[(name, output) for name in used],
            qualitative_relations=relations,
            invariants=invariants,
            symmetries=symmetries,
            validity_conditions=validity,
            predictions=[],
            evidence_ids=list(mechanism.evidence_ids),
            limitations=list(mechanism.limitations) + [
                "representation changed after a diagnosed competence gap"],
            counter_evidence=list(mechanism.counter_evidence),
            unit_map=unit_map,
            abstraction_level=mechanism.abstraction_level,
            derived_from=list(mechanism.derived_from),
            residual_sd=float(np.sqrt(max(1.0 - model.r2, 0.0))
                              * float(np.std(target))),
        )
        problems = changed.validate()
        if problems:
            reason = f"changed mechanism is malformed: {problems}"
            self._record_representation_gap(mechanism, diagnosis, reason)
            return ResearchOutcome(
                question, "blocked", reason, details=diagnosis.to_dict())
        evidence_id = self._next_evidence_id(mechanism.id)
        evidence = Evidence.summarized(
            evidence_id=evidence_id, source="research_executor",
            description=f"representation change for {mechanism.id}",
            data={name: np.asarray(values, dtype=float)
                  for name, values in observed.items()},
            context={"mechanism": mechanism.id,
                     "source": "representation_change",
                     "expression": str(expression),
                     "quality_before": current_quality,
                     "quality_after": model.r2,
                     "diagnosis": diagnosis.to_dict(),
                     "changes": [change.to_dict()
                                 for change in diagnosis.changes]})
        self.memory.put_evidence(evidence)
        changed.evidence_ids.append(evidence_id)
        self.network.replace(
            mechanism.id, changed,
            reason="representation change after competence diagnosis")
        self._persist_mechanism(changed)
        return ResearchOutcome(
            question, "completed",
            f"changed representation of {mechanism.id} to {expression}",
            evidence_id,
            {"expression": str(expression),
             "quality_before": current_quality,
             "quality_after": model.r2,
             "diagnosis": diagnosis.to_dict()})

    def _compress_for_understanding(
            self, question: ResearchQuestion) -> ResearchOutcome:
        mechanism = self.network.get(question.target)
        if mechanism.status != "active":
            return ResearchOutcome(
                question, "blocked", "only an active mechanism can be compressed")
        try:
            result = self.network.compress_for_understanding(mechanism.id)
        except (ValueError, KeyError) as exc:
            return ResearchOutcome(question, "blocked", str(exc))
        if not result.accepted:
            return ResearchOutcome(
                question, "inconclusive",
                "explanatory compression was not accepted: "
                + "; ".join(result.notes or ["no complexity reduction"]),
                details=result.to_dict())
        compressed = self.network.get(mechanism.id)
        evidence_id = self._next_evidence_id(mechanism.id)
        evidence = Evidence(
            id=evidence_id, source="research_executor",
            description=f"explanatory compression of {mechanism.id}",
            data={}, context={"source": "understanding_compression",
                              "mechanism": mechanism.id,
                              "result": result.to_dict()})
        self.memory.put_evidence(evidence)
        if evidence_id not in compressed.evidence_ids:
            compressed.evidence_ids.append(evidence_id)
        compressed.limitations.append(
            "compressed for understanding; predictions preserved on the design grid")
        self._persist_mechanism(compressed)
        return ResearchOutcome(
            question, "completed",
            f"compressed {mechanism.id}: complexity "
            f"{result.original.complexity()} -> {result.mechanism.complexity()}",
            evidence_id, result.to_dict())

    def _cross_level_consistency(
            self, question: ResearchQuestion) -> ResearchOutcome:
        mechanism = self.network.get(question.target)
        try:
            hierarchy = self.network.build_hierarchy()
            report = self.network.detect_inconsistencies_across_levels()
        except (ValueError, KeyError) as exc:
            return ResearchOutcome(question, "blocked", str(exc))
        evidence_id = self._next_evidence_id(mechanism.id)
        evidence = Evidence(
            id=evidence_id, source="research_executor",
            description=f"cross-level consistency audit for {mechanism.id}",
            data={}, context={"source": "cross_level_consistency",
                              "mechanism": mechanism.id,
                              "hierarchy": hierarchy.to_dict(),
                              "report": report.to_dict()})
        self.memory.put_evidence(evidence)
        if evidence_id not in mechanism.evidence_ids:
            mechanism.evidence_ids.append(evidence_id)
        if report.inconsistencies:
            for inconsistency in report.inconsistencies:
                mechanism.add_limitation(
                    f"cross-level inconsistency: {inconsistency.child_id} <- "
                    f"{inconsistency.parent_id} on {inconsistency.output}: "
                    f"relative error {inconsistency.relative_error:.3g}")
            self._persist_mechanism(mechanism)
            return ResearchOutcome(
                question, "refuted",
                f"{len(report.inconsistencies)} cross-level inconsistency "
                f"found", evidence_id, report.to_dict())
        if report.checked_outputs == 0:
            self._persist_mechanism(mechanism)
            return ResearchOutcome(
                question, "inconclusive",
                "no comparable cross-level output was available",
                evidence_id, report.to_dict())
        mechanism.add_limitation(
            f"cross-level consistency checked at {report.checked_points} point(s)")
        self._persist_mechanism(mechanism)
        return ResearchOutcome(
            question, "completed",
            f"cross-level consistency holds at {report.checked_points} point(s)",
            evidence_id, report.to_dict())

    def _probe_validity_boundary(
            self, question: ResearchQuestion) -> ResearchOutcome:
        mechanism = self.network.get(question.target)
        if mechanism.status != "active":
            return ResearchOutcome(
                question, "blocked",
                "only an active mechanism can be probed")
        adapter = self.adapter_for(question)
        if adapter is None:
            return ResearchOutcome(
                question, "blocked",
                "validity boundary search requires an observation source")
        try:
            variable = str(question.details["variable"])
            output = str(question.details["output"])
            raw_bounds = question.details["bounds"]
            bounds = {
                str(name): (float(pair[0]), float(pair[1]))
                for name, pair in raw_bounds.items()
            }
        except (KeyError, TypeError, ValueError, IndexError):
            return ResearchOutcome(
                question, "blocked",
                "question lacks an explicit variable, output and bounds")
        if variable not in bounds:
            return ResearchOutcome(
                question, "blocked",
                f"no bounds supplied for variable {variable!r}")
        try:
            boundary = search_validity_boundary(
                mechanism, adapter, variable, output, bounds, rng=self.rng)
        except (ValueError, KeyError) as exc:
            return ResearchOutcome(question, "blocked", str(exc))
        evidence_id = self._record_context_evidence(
            mechanism, f"validity boundary probe for {mechanism.id}",
            {"source": "validity_boundary", "variable": variable,
             "output": output, "boundary": boundary.to_dict()},
            suffix="validity")
        mechanism.add_limitation(
            f"validity boundary probed on {variable!r}")
        narrowed = False
        if (boundary.low_valid is not None
                and boundary.high_valid is not None
                and boundary.high_valid > boundary.low_valid):
            declared_low, declared_high = bounds[variable]
            if (boundary.low_valid > declared_low
                    or boundary.high_valid < declared_high):
                mechanism.validity_conditions = [
                    condition for condition in mechanism.validity_conditions
                    if condition.variable != variable
                ] + [ValidityCondition.in_range(
                    variable, boundary.low_valid, boundary.high_valid,
                    "empirically probed validity boundary")]
                narrowed = True
        self._persist_mechanism(mechanism)
        if boundary.low_valid is None or boundary.high_valid is None:
            return ResearchOutcome(
                question, "inconclusive",
                f"no observed point near {variable!r} was inside the declared "
                "box and within tolerance",
                evidence_id, boundary.to_dict())
        summary = (
            f"observed {variable!r} validity interval "
            f"[{boundary.low_valid:g}, {boundary.high_valid:g}]")
        if narrowed:
            summary += "; the declared validity condition was narrowed"
        return ResearchOutcome(
            question, "completed", summary, evidence_id, boundary.to_dict())

    def _resolve_level_conflict(
            self, question: ResearchQuestion) -> ResearchOutcome:
        mechanism = self.network.get(question.target)
        try:
            report = self.network.detect_inconsistencies_across_levels()
        except (ValueError, KeyError) as exc:
            return ResearchOutcome(question, "blocked", str(exc))
        parent = question.details.get("parent")
        output = question.details.get("output")
        matches = [
            inconsistency for inconsistency in report.inconsistencies
            if inconsistency.child_id == mechanism.id
            and (parent is None or inconsistency.parent_id == str(parent))
            and (output is None or inconsistency.output == str(output))
        ]
        if not matches:
            return ResearchOutcome(
                question, "inconclusive",
                "the level conflict is no longer present",
                details=report.to_dict())
        evidence_id = self._record_context_evidence(
            mechanism, f"cross-level conflict for {mechanism.id}",
            {"source": "cross_level_conflict",
             "conflicts": [match.to_dict() for match in matches]},
            suffix="level_conflict")
        for match in matches:
            mechanism.add_counter_evidence(
                f"cross-level conflict: {match.child_id} vs "
                f"{match.parent_id} on {match.output} "
                f"(relative error {match.relative_error:.3g})")
            mechanism.add_limitation(
                f"cross-level conflict with {match.parent_id} on "
                f"{match.output}: relative error {match.relative_error:.3g}")
        self._persist_mechanism(mechanism)
        self.network.propagate_confidence(
            mechanism.id, self.memory, evidence_id, supports=False,
            amount=0.05)
        return ResearchOutcome(
            question, "refuted",
            f"{len(matches)} cross-level conflict(s) recorded as "
            "counter-evidence; a repair question now has a concrete target",
            evidence_id,
            {"conflicts": [match.to_dict() for match in matches]})

    def _audit_reasoning(
            self, question: ResearchQuestion) -> ResearchOutcome:
        mechanism = self.network.get(question.target)
        try:
            plan = mechanism.generate_falsifying_conditions()
            failure_conditions = [condition.to_dict()
                                  for condition in plan.conditions]
        except (ValueError, KeyError):
            failure_conditions = []
        steps = [
            {"step": "structure",
             "detail": (
                 f"{len(mechanism.laws)} law(s), "
                 f"{len(mechanism.entities)} entity/entities, "
                 f"{len(mechanism.causal_edges)} causal edge(s), "
                 f"{len(mechanism.qualitative_relations)} qualitative "
                 "relation(s)")},
            {"step": "validity",
             "detail": [condition.description
                        for condition in mechanism.validity_conditions]},
            {"step": "evidence", "detail": list(mechanism.evidence_ids)},
            {"step": "predictions",
             "detail": [prediction.to_dict()
                        for prediction in mechanism.predictions]},
            {"step": "limitations", "detail": list(mechanism.limitations)},
            {"step": "counter_evidence",
             "detail": list(mechanism.counter_evidence)},
        ]
        audit = {
            "source": "reasoning_trace",
            "mechanism": mechanism.id,
            "revision": mechanism.revision,
            "steps": steps,
            "assumptions": [
                "the mechanism structure is the current best explanation, "
                "not a proven truth",
                "causal edges are structural hypotheses unless intervention "
                "evidence exists",
                "validity conditions bound the claim",
            ],
            "failure_conditions": failure_conditions,
            "decision": (
                "the mechanism is audited, not automatically understood; the "
                "eight-step gate still decides"),
        }
        evidence_id = self._record_context_evidence(
            mechanism, f"reasoning audit for {mechanism.id}", audit,
            suffix="reasoning")
        mechanism.add_limitation("reasoning trace recorded")
        self._persist_mechanism(mechanism)
        return ResearchOutcome(
            question, "completed",
            f"recorded a reasoning trace for {mechanism.id}",
            evidence_id, audit)

    def _merge_mechanisms(
            self, question: ResearchQuestion) -> ResearchOutcome:
        first_id = question.details.get("first")
        second_id = question.details.get("second")
        if not isinstance(first_id, str) or not isinstance(second_id, str):
            return ResearchOutcome(
                question, "blocked",
                "merge question lacks two mechanism ids")
        try:
            first = self.network.get(first_id)
            second = self.network.get(second_id)
            merged = self.network.merge_mechanisms(first_id, second_id)
        except (ValueError, KeyError) as exc:
            return ResearchOutcome(question, "blocked", str(exc))
        evidence_id = self._next_evidence_id(merged.id)
        evidence = Evidence(
            id=evidence_id, source="research_executor",
            description=f"merged {first_id} and {second_id}",
            data={},
            context={"source": "mechanism_merge",
                     "first": first_id, "second": second_id,
                     "merged": merged.id,
                     "first_diff": first.diff(merged).to_dict(),
                     "second_diff": second.diff(merged).to_dict()})
        self.memory.put_evidence(evidence)
        if evidence_id not in merged.evidence_ids:
            merged.evidence_ids.append(evidence_id)
        self.memory.put_mechanism(merged, tier=3)
        return ResearchOutcome(
            question, "completed",
            f"merged {first_id!r} and {second_id!r} into {merged.id!r}",
            evidence_id,
            {"merged": merged.id, "laws": [law.name for law in merged.laws],
             "entities": sorted(merged.entity_names())})

    def _evolve_mechanisms(
            self, question: ResearchQuestion) -> ResearchOutcome:
        mechanism = self.network.get(question.target)
        if self.adapter is None:
            return ResearchOutcome(
                question, "blocked",
                "evolution requires an observation source")
        outputs = sorted(mechanism.algebraic_outputs())
        if len(outputs) != 1:
            return ResearchOutcome(
                question, "blocked",
                "evolution needs exactly one algebraic output")
        output = outputs[0]
        inputs = mechanism.external_inputs()
        if not inputs:
            return ResearchOutcome(
                question, "blocked", "mechanism has no external inputs")
        observed = self.adapter.observe(300, self.rng)
        if not observed:
            return ResearchOutcome(
                question, "blocked", "adapter returned no observations")
        missing = [name for name in [*inputs, output] if name not in observed]
        if missing:
            return ResearchOutcome(
                question, "blocked", f"observations lack {missing}")
        seed = MechanismGenome.from_mechanism(mechanism, mechanism.id)
        archive = EvolutionArchive(10)

        def evaluator(genome: MechanismGenome) -> EvolutionEvaluation:
            return evaluate_mechanism(
                genome, observed, output, input_names=inputs,
                seed=0, archive=archive)

        variator = MechanismVariator(
            VariationConfig(), rng=np.random.default_rng(0),
            data=observed, target=output)
        engine = EvolutionEngine(
            [seed], evaluator, variator,
            config=EvolutionConfig(
                population_size=4, generations=3,
                offspring_per_generation=3, max_evaluations=20,
                archive_size=10, seed=0),
            archive=archive)
        report = engine.run()
        if report.best is None or report.best_evaluation is None:
            mechanism.limitations.append("evolution attempted; no candidate")
            self._persist_mechanism(mechanism)
            return ResearchOutcome(
                question, "inconclusive",
                "evolution produced no candidate", details=report.to_dict())
        seed_eval = evaluate_mechanism(
            seed, observed, output, input_names=inputs, archive=None)
        best_eval = evaluate_mechanism(
            report.best, observed, output, input_names=inputs, archive=None)
        if best_eval.terms.total >= seed_eval.terms.total - 1e-9:
            mechanism.limitations.append(
                "evolution attempted; no improvement over the seed")
            self._persist_mechanism(mechanism)
            return ResearchOutcome(
                question, "inconclusive",
                f"evolution found no improvement (seed "
                f"{seed_eval.terms.total:.6g}, best "
                f"{best_eval.terms.total:.6g})",
                details=report.to_dict())
        candidate = Mechanism.from_dict(report.best.mechanism.to_dict())
        candidate.id = mechanism.id
        candidate.name = mechanism.name
        candidate.domain = mechanism.domain
        candidate.description = (
            f"{mechanism.description} [evolved from "
            f"{report.best.genome_id}]")
        candidate.evidence_ids = list(mechanism.evidence_ids)
        candidate.limitations = list(mechanism.limitations) + [
            f"evolution attempted; improved total from "
            f"{seed_eval.terms.total:.6g} to {best_eval.terms.total:.6g}"]
        candidate.counter_evidence = list(mechanism.counter_evidence)
        candidate.abstraction_level = mechanism.abstraction_level
        candidate.derived_from = list(mechanism.derived_from)
        problems = candidate.validate()
        if problems:
            mechanism.limitations.append(
                f"evolution candidate malformed: {problems}")
            self._persist_mechanism(mechanism)
            return ResearchOutcome(
                question, "blocked",
                f"evolution candidate is malformed: {problems}",
                details=report.to_dict())
        evidence_id = self._next_evidence_id(mechanism.id)
        evidence = Evidence.summarized(
            evidence_id=evidence_id, source="research_executor",
            description=f"evolutionary improvement of {mechanism.id}",
            data={name: np.asarray(values, dtype=float)
                  for name, values in observed.items()},
            context={"source": "evolution",
                     "mechanism": mechanism.id,
                     "seed_total": seed_eval.terms.total,
                     "best_total": best_eval.terms.total,
                     "best_genome": report.best.genome_id,
                     "archive": report.archive,
                     "lineage": report.lineage})
        self.memory.put_evidence(evidence)
        candidate.evidence_ids.append(evidence_id)
        self.network.replace(
            mechanism.id, candidate,
            reason="evolutionary improvement")
        self._persist_mechanism(candidate)
        return ResearchOutcome(
            question, "completed",
            f"evolved {mechanism.id}: total "
            f"{seed_eval.terms.total:.6g} -> {best_eval.terms.total:.6g}",
            evidence_id, report.to_dict())

    def _investigate_shared_structure(self, question: ResearchQuestion) -> ResearchOutcome:
        parts = question.target.split("|")
        if len(parts) != 2:
            return ResearchOutcome(question, "blocked",
                                   "shared-structure target must be 'a|b'")
        first, second = parts
        shared = self.network.find_shared_structure(first, second)
        if shared.score < 0.5:
            return ResearchOutcome(
                question, "inconclusive",
                f"shared-structure score {shared.score:.3f} is below 0.5",
                details={"score": shared.score})
        evidence_id = self._next_evidence_id(f"{first}_{second}")
        evidence = Evidence(
            id=evidence_id, source="research_executor",
            description=f"shared structure between {first} and {second}",
            data={"score": np.array([shared.score], dtype=float)},
            context={"forms": sorted(shared.common_law_forms),
                     "shapes": sorted(shared.common_expression_shapes),
                     "dimensionless": sorted(map(str, shared.common_dimensionless_signatures)),
                     "explanation": shared.explanation})
        self.memory.put_evidence(evidence)
        for mechanism_id in (first, second):
            if mechanism_id in self.network:
                mechanism = self.network.get(mechanism_id)
                mechanism.evidence_ids.append(evidence_id)
                self._persist_mechanism(mechanism)
        return ResearchOutcome(
            question, "completed",
            f"shared structure confirmed between {first} and {second}",
            evidence_id, {"score": shared.score,
                          "explanation": shared.explanation})
