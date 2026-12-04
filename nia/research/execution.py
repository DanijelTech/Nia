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
from ..core.mechanism import Entity, Law, Mechanism, Prediction
from ..core.network import MechanismNetwork
from ..memory.store import MemoryStore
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
            mechanism.counter_evidence.append(evidence_id)
            mechanism.limitations.append(
                f"prediction refuted at {prediction.inputs}: {prediction.statement}")
            status = "refuted"
            summary = f"prediction refuted: {prediction.statement}"
        self._persist_mechanism(mechanism)
        return ResearchOutcome(question, status, summary, evidence_id,
                               {"observed": observed,
                                "interval": prediction.interval,
                                "source": observation_source,
                                "prediction_status": prediction.status})

    def _falsify_aggressively(self,
                              question: ResearchQuestion) -> ResearchOutcome:
        mechanism = self.network.get(question.target)
        if self.adapter is None:
            mechanism.limitations.append(
                "aggressive falsification blocked: no observation source")
            self._persist_mechanism(mechanism)
            return ResearchOutcome(
                question, "blocked",
                "aggressive falsification requires an observation source")
        result = FalsificationSearch(rng=self.rng).search(
            mechanism, self.adapter)
        marker = "aggressive falsification"
        if result.best is None:
            mechanism.limitations.append(
                f"{marker} inconclusive: {result.reason}")
            self._persist_mechanism(mechanism)
            return ResearchOutcome(
                question, "inconclusive", result.reason, None,
                result.to_dict())
        observed = ({result.output: result.observed}
                    if result.output is not None
                    and result.observed is not None else {})
        evidence_id = self._record_evidence(
            mechanism, f"{marker} at {result.best}",
            {**result.best, **observed},
            {"source": "falsification_search",
             "search": result.to_dict()})
        if result.refuted:
            mechanism.counter_evidence.append(evidence_id)
            mechanism.limitations.append(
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
            return ResearchOutcome(
                question, "refuted",
                f"{marker} found a counterexample at {result.best}",
                evidence_id, result.to_dict())
        mechanism.limitations.append(
            f"{marker} found no counterexample at {result.best}")
        self._persist_mechanism(mechanism)
        return ResearchOutcome(
            question, "inconclusive",
            f"{marker} found no counterexample in {result.tried} candidates",
            evidence_id, result.to_dict())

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
        evidence = Evidence.summarized(
            evidence_id=evidence_id, source="research_executor",
            description=f"evidence gathered for {mechanism.id}",
            data={name: np.asarray(values, dtype=float)
                  for name, values in observed.items()},
            context={"mechanism": mechanism.id,
                     "rows": len(next(iter(observed.values())))})
        self.memory.put_evidence(evidence)
        mechanism.evidence_ids.append(evidence_id)
        self._persist_mechanism(mechanism)
        return ResearchOutcome(
            question, "completed",
            f"gathered {len(next(iter(observed.values())))} observations for {mechanism.id}",
            evidence_id, {"rows": len(next(iter(observed.values())))})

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
        from ..discovery.parametric import select_parametric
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
                model = select_parametric(variables, target, max_params=3)
            except Exception as exc:
                return ResearchOutcome(
                    question, "blocked",
                    f"repair could not fit {output!r}: {exc}")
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
                     "fitted_r2": fitted, "parameters": parameters})
        self.memory.put_evidence(evidence)
        repaired.evidence_ids.append(evidence_id)
        affected = self.network.replace(
            mechanism.id, repaired, reason="refit from fresh evidence")
        self._persist_mechanism(repaired)
        return ResearchOutcome(
            question, "completed",
            f"repaired {mechanism.id} to revision {repaired.revision}",
            evidence_id,
            {"revision": repaired.revision, "fitted_r2": fitted,
             "parameters": parameters, "compression": compression.to_dict(),
             "invalidated_dependents": affected})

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
