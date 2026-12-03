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


class ExperimentAdapter(Protocol):
    @property
    def can_intervene(self) -> bool: ...

    def run(self, point: Mapping[str, float]) -> dict[str, float]: ...

    def observe(self, n: int,
                rng: np.random.Generator | None = None) -> dict[str, np.ndarray]: ...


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
                 rng: np.random.Generator | None = None) -> None:
        self.network = network
        self.memory = memory
        self.adapter = adapter
        self.rng = rng or np.random.default_rng(0)
        self._counter = 0

    def execute(self, question: ResearchQuestion) -> ResearchOutcome:
        handlers = {
            "test_prediction": self._test_prediction,
            "gather_evidence": self._gather_evidence,
            "derive_predictions": self._derive_predictions,
            "investigate_shared_structure": self._investigate_shared_structure,
            "repair": self._repair,
        }
        handler = handlers.get(question.kind)
        if handler is None:
            return ResearchOutcome(
                question, "blocked",
                f"{question.kind!r} needs a new candidate model or a conflict "
                "resolution that this executor cannot fabricate")
        return handler(question)

    def _next_evidence_id(self, target: str) -> str:
        self._counter += 1
        safe = "".join(char if char.isalnum() else "_" for char in target)[:40]
        return f"exec_{self._counter:04d}_{safe}"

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

    def _test_prediction(self, question: ResearchQuestion) -> ResearchOutcome:
        mechanism = self.network.get(question.target)
        untested = [prediction for prediction in mechanism.predictions
                    if prediction.status == "untested"]
        if not untested:
            return ResearchOutcome(question, "blocked",
                                   "mechanism has no untested prediction")
        if self.adapter is None or not self.adapter.can_intervene:
            return ResearchOutcome(
                question, "blocked",
                "testing a prediction requires an adapter that can intervene")
        prediction = untested[0]
        try:
            observed = self.adapter.run(prediction.inputs)
        except Exception as exc:  # adapter failure is a real blocked outcome
            return ResearchOutcome(question, "blocked",
                                   f"experiment adapter failed: {exc}")
        if not set(observed) & set(prediction.interval):
            return ResearchOutcome(question, "inconclusive",
                                   "observed output does not match prediction interval keys")
        supported = prediction.check(observed)
        evidence_id = self._record_evidence(
            mechanism, f"tested prediction {prediction.statement}",
            {**prediction.inputs, **observed},
            {"prediction": prediction.to_dict(), "observed": observed,
             "supported": supported})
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
        return ResearchOutcome(question, status, summary, evidence_id,
                               {"observed": observed,
                                "interval": prediction.interval,
                                "prediction_status": prediction.status})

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
        evidence = Evidence(
            id=evidence_id, source="research_executor",
            description=f"evidence gathered for {mechanism.id}",
            data={name: np.asarray(values, dtype=float)
                  for name, values in observed.items()},
            context={"mechanism": mechanism.id, "rows": len(next(iter(observed.values())))})
        self.memory.put_evidence(evidence)
        mechanism.evidence_ids.append(evidence_id)
        return ResearchOutcome(
            question, "completed",
            f"gathered {len(next(iter(observed.values())))} observations for {mechanism.id}",
            evidence_id, {"rows": len(next(iter(observed.values())))})

    def _derive_predictions(self, question: ResearchQuestion) -> ResearchOutcome:
        mechanism = self.network.get(question.target)
        produced = {output for law in mechanism.laws for output in law.outputs}
        external = sorted({name for law in mechanism.laws for name in law.inputs
                           if name not in produced})
        inputs: dict[str, float] = {}
        for name in external:
            condition = next((condition for condition in mechanism.validity_conditions
                              if condition.variable == name
                              and condition.kind in {"range", "positive"}), None)
            if condition is None:
                return ResearchOutcome(
                    question, "blocked",
                    f"cannot derive a prediction: no validity range for input {name!r}")
            if condition.kind == "range" and condition.low is not None and condition.high is not None:
                inputs[name] = 0.5 * (condition.low + condition.high)
            else:
                inputs[name] = 1.0
        generated: list[Prediction] = []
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
                        samples[output].append(float(available[output]))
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
        return ResearchOutcome(
            question, "completed",
            f"derived {len(generated)} falsifiable predictions for {mechanism.id}",
            details={"predictions": [prediction.to_dict() for prediction in generated]})

    def _repair(self, question: ResearchQuestion) -> ResearchOutcome:
        """Refit a mechanism from fresh observations and replace its revision."""
        mechanism = self.network.get(question.target)
        if self.adapter is None:
            return ResearchOutcome(question, "blocked",
                                   "repair requires an experiment adapter")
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

        laws: list[Law] = []
        fitted: dict[str, float] = {}
        parameters: dict[str, Any] = {}
        for output in outputs:
            variables = {name: np.asarray(observed[name], dtype=float)
                         for name in external}
            target = np.asarray(observed[output], dtype=float)
            try:
                model = select_parametric(variables, target, max_params=3)
            except Exception as exc:
                return ResearchOutcome(
                    question, "blocked",
                    f"repair could not fit {output!r}: {exc}")
            law = model.to_law(
                f"{mechanism.id}_{output}_repair", external, output,
                form=classify_form(model.expr))
            laws.append(law)
            fitted[output] = model.r2
            parameters.update(model.params)
        old_params = sorted({name for law in mechanism.laws for name in law.params})
        new_params = sorted({name for law in laws for name in law.params})
        unit_map = {name: unit for name, unit in mechanism.unit_map.items()
                    if name in set(external) | set(outputs)}
        if len(old_params) == 1 and len(new_params) == 1:
            old_unit = mechanism.unit_map.get(old_params[0])
            if old_unit is not None:
                unit_map[new_params[0]] = old_unit
        repaired = Mechanism(
            id=mechanism.id,
            name=mechanism.name,
            domain=mechanism.domain,
            description=f"Repaired {mechanism.id} from 300 fresh observations",
            entities=[Entity(name) for name in dict.fromkeys(external + outputs)],
            laws=laws,
            causal_edges=[(name, output) for output in outputs for name in external],
            validity_conditions=list(mechanism.validity_conditions),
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
        evidence_id = self._next_evidence_id(mechanism.id)
        evidence = Evidence(
            id=evidence_id, source="research_executor",
            description=f"repair evidence for {mechanism.id}",
            data={name: np.asarray(values, dtype=float)
                  for name, values in observed.items()},
            context={"mechanism": mechanism.id, "rows": 300,
                     "fitted_r2": fitted, "parameters": parameters})
        self.memory.put_evidence(evidence)
        repaired.evidence_ids.append(evidence_id)
        affected = self.network.replace(
            mechanism.id, repaired, reason="refit from fresh evidence")
        return ResearchOutcome(
            question, "completed",
            f"repaired {mechanism.id} to revision {repaired.revision}",
            evidence_id,
            {"revision": repaired.revision, "fitted_r2": fitted,
             "parameters": parameters, "invalidated_dependents": affected})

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
                self.network.get(mechanism_id).evidence_ids.append(evidence_id)
        return ResearchOutcome(
            question, "completed",
            f"shared structure confirmed between {first} and {second}",
            evidence_id, {"score": shared.score,
                          "explanation": shared.explanation})
