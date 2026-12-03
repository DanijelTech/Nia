"""The mechanism: NIA's atomic unit of knowledge.

A mechanism carries entities, relations, executable laws, causal edges, the
mathematical description, boundary conditions, validity conditions,
falsifiable predictions, evidence, parameter uncertainty and limitations.
Everything is serialisable so a mechanism can move between memory tiers and
stay executable after reload.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from ..expression import Expr
from ..serialization import dist_from_dict as _dist_from_dict
from ..serialization import dist_to_dict as _dist_to_dict
from ..uncertainty import Distribution

if TYPE_CHECKING:
    from .compression import CompressionResult


@dataclass
class Property:
    name: str
    unit: str = ""
    distribution: Distribution | None = None


@dataclass
class Entity:
    name: str
    properties: dict[str, Property] = field(default_factory=dict)


@dataclass
class Relation:
    source: str
    target: str
    kind: str
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class ValidityCondition:
    """A machine-checkable precondition for a mechanism's validity."""

    kind: str  # "range" | "positive" | "context_equals" | "context_in"
    description: str
    variable: str | None = None
    low: float | None = None
    high: float | None = None
    context_key: str | None = None
    context_value: Any = None

    def check(self, context: dict[str, Any]) -> bool:
        if self.kind == "range":
            if self.variable not in context:
                return False
            v = context[self.variable]
            return (self.low is None or v >= self.low) and (self.high is None or v <= self.high)
        if self.kind == "positive":
            return self.variable in context and context[self.variable] > 0
        if self.kind == "context_equals":
            return self.context_key in context and context[self.context_key] == self.context_value
        if self.kind == "context_in":
            return self.context_key in context and context[self.context_key] in self.context_value
        raise ValueError(f"unknown validity kind {self.kind!r}")

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "description": self.description,
                "variable": self.variable, "low": self.low, "high": self.high,
                "context_key": self.context_key, "context_value": self.context_value}

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "ValidityCondition":
        return ValidityCondition(**d)

    @staticmethod
    def in_range(variable: str, low: float, high: float, description: str = "") -> "ValidityCondition":
        return ValidityCondition("range", description or f"{variable} in [{low}, {high}]",
                                 variable, low, high)

    @staticmethod
    def positive(variable: str, description: str = "") -> "ValidityCondition":
        return ValidityCondition("positive", description or f"{variable} > 0", variable)


@dataclass
class Prediction:
    """A falsifiable forecast produced by a mechanism."""

    statement: str
    inputs: dict[str, float]
    expected: dict[str, float]
    interval: dict[str, tuple[float, float]]
    status: str = "untested"  # "untested" | "supported" | "refuted" | "inconclusive"
    supporting_evidence: list[str] = field(default_factory=list)

    def check(self, observed: dict[str, float]) -> bool:
        checked = 0
        ok = True
        for k, (lo, hi) in self.interval.items():
            if k in observed:
                checked += 1
                if not (lo <= observed[k] <= hi):
                    ok = False
        if checked == 0:
            self.status = "untested"
            return False
        self.status = "supported" if ok else "refuted"
        return ok

    def to_dict(self) -> dict[str, Any]:
        return {"statement": self.statement, "inputs": dict(self.inputs),
                "expected": dict(self.expected),
                "interval": {k: list(v) for k, v in self.interval.items()},
                "status": self.status, "supporting_evidence": list(self.supporting_evidence)}

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "Prediction":
        return Prediction(statement=d["statement"], inputs=dict(d["inputs"]),
                          expected=dict(d["expected"]),
                          interval={k: tuple(v) for k, v in d["interval"].items()},
                          status=d.get("status", "untested"),
                          supporting_evidence=list(d.get("supporting_evidence", [])))


@dataclass
class Law:
    """An executable law; ``expressions`` maps each output to an expression."""

    name: str
    inputs: list[str]
    outputs: list[str]
    expressions: dict[str, Expr]
    params: dict[str, Distribution] = field(default_factory=dict)
    form: str = "generic"
    kind: str = "algebraic"  # "algebraic" | "differential"
    description: str = ""

    def __post_init__(self) -> None:
        if set(self.expressions) != set(self.outputs):
            raise ValueError(
                f"law {self.name!r} expressions {sorted(self.expressions)} "
                f"do not match outputs {sorted(self.outputs)}")
        for out in self.outputs:
            if out not in self.expressions:
                raise ValueError(f"law {self.name!r} missing expression for output {out!r}")
        for name, distribution in self.params.items():
            if np.atleast_1d(distribution.mean()).size != 1:
                raise ValueError(
                    f"law {self.name!r} parameter {name!r} must be scalar")

    def param_means(self) -> dict[str, float]:
        return {k: float(np.atleast_1d(v.mean())[0]) for k, v in self.params.items()}

    def evaluate(self, inputs: dict[str, float],
                 params: dict[str, float] | None = None) -> dict[str, float]:
        env: dict[str, Any] = dict(inputs)
        env.update(self.param_means() if params is None else params)
        return {out: float(np.asarray(self.expressions[out].evaluate(env))) for out in self.outputs}

    def complexity(self) -> int:
        return sum(e.complexity() for e in self.expressions.values()) + len(self.params)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "inputs": list(self.inputs), "outputs": list(self.outputs),
                "expressions": {k: v.to_dict() for k, v in self.expressions.items()},
                "params": {k: _dist_to_dict(v) for k, v in self.params.items()},
                "form": self.form, "kind": self.kind, "description": self.description}

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "Law":
        params: dict[str, Distribution] = {}
        for name, raw in d.get("params", {}).items():
            dist = _dist_from_dict(raw)
            if dist is not None:
                params[name] = dist
        return Law(name=d["name"], inputs=list(d["inputs"]), outputs=list(d["outputs"]),
                   expressions={k: Expr.from_dict(v) for k, v in d["expressions"].items()},
                   params=params,
                   form=d.get("form", "generic"), kind=d.get("kind", "algebraic"),
                   description=d.get("description", ""))


@dataclass
class PredictionResult:
    values: dict[str, float]
    valid: bool
    violations: list[str]
    law_order: list[str]


@dataclass
class Mechanism:
    id: str
    name: str
    domain: str
    description: str = ""
    entities: list[Entity] = field(default_factory=list)
    relations: list[Relation] = field(default_factory=list)
    laws: list[Law] = field(default_factory=list)
    causal_edges: list[tuple[str, str]] = field(default_factory=list)
    math_description: str = ""
    initial_conditions: dict[str, float] = field(default_factory=dict)
    boundary_conditions: dict[str, float] = field(default_factory=dict)
    validity_conditions: list[ValidityCondition] = field(default_factory=list)
    predictions: list[Prediction] = field(default_factory=list)
    evidence_ids: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    counter_evidence: list[str] = field(default_factory=list)
    revision: int = 1
    status: str = "active"  # "active" | "invalidated" | "superseded"
    supersedes: str | None = None
    invalidated_by: str | None = None
    unit_map: dict[str, str] = field(default_factory=dict)
    residual_sd: float = 0.0

    def entity_names(self) -> set[str]:
        return {e.name for e in self.entities}

    def validate(self) -> list[str]:
        """Return structural problems (empty means well-formed)."""
        problems: list[str] = []
        entity_list = [entity.name for entity in self.entities]
        duplicates = sorted({name for name in entity_list if entity_list.count(name) > 1})
        if duplicates:
            problems.append(f"duplicate entity names: {duplicates}")
        names = self.entity_names()
        for rel in self.relations:
            if rel.source not in names:
                problems.append(f"relation source {rel.source!r} is not an entity")
            if rel.target not in names:
                problems.append(f"relation target {rel.target!r} is not an entity")
        for a, b in self.causal_edges:
            if a not in names:
                problems.append(f"causal edge source {a!r} is not an entity")
            if b not in names:
                problems.append(f"causal edge target {b!r} is not an entity")
        produced: set[str] = set()
        for law in self.laws:
            for out in law.outputs:
                if out in produced:
                    problems.append(f"output {out!r} produced by more than one law")
                produced.add(out)
        for law in self.laws:
            for inp in law.inputs:
                if inp not in names and inp not in produced:
                    problems.append(
                        f"law {law.name!r} input {inp!r} is neither an entity nor a law output")
            declared_inputs = set(law.inputs)
            declared_params = set(law.params)
            for output, expression in law.expressions.items():
                undeclared = sorted(expression.variables() - declared_inputs)
                if undeclared:
                    problems.append(
                        f"law {law.name!r} output {output!r} uses undeclared inputs {undeclared}")
                unbound = sorted(expression.parameters() - declared_params)
                if unbound:
                    problems.append(
                        f"law {law.name!r} output {output!r} uses unbound parameters {unbound}")
            used_params = set().union(*(expr.parameters() for expr in law.expressions.values()))
            unused_params = sorted(declared_params - used_params)
            if unused_params:
                problems.append(
                    f"law {law.name!r} declares unused parameters {unused_params}")
        if self.revision < 1:
            problems.append("revision must be at least 1")
        if self.status not in {"active", "invalidated", "superseded"}:
            problems.append(f"unknown mechanism status {self.status!r}")
        known_units = set(names) | produced
        for law in self.laws:
            known_units |= set(law.params)
        for name in self.unit_map:
            if name not in known_units:
                problems.append(f"unit declared for unknown quantity {name!r}")
        return problems

    def predict(self, inputs: dict[str, float], context: dict[str, Any] | None = None,
                strict: bool = False) -> PredictionResult:
        """Evaluate algebraic laws in dependency order, checking validity."""
        context = dict(context or {})
        check_ctx = {**inputs, **context}
        violations = [c.description for c in self.validity_conditions if not c.check(check_ctx)]
        if violations and strict:
            raise ValueError("mechanism used outside its validity conditions: " + "; ".join(violations))
        available, order = self._run_laws(inputs)
        values = {k: v for k, v in available.items() if k not in inputs}
        return PredictionResult(values=values, valid=not violations,
                                violations=violations, law_order=order)

    def _run_laws(
        self,
        inputs: dict[str, float],
        overrides: dict[tuple[str, str], float] | None = None,
    ) -> tuple[dict[str, float], list[str]]:
        """Evaluate algebraic laws in dependency order, with optional overrides.

        ``overrides`` maps ``(law_name, parameter_name)`` to a temporary value;
        this is used for finite-difference sensitivity without mutating the
        mechanism.
        """
        overrides = overrides or {}
        available: dict[str, float] = dict(inputs)
        pending = [law for law in self.laws if law.kind == "algebraic"]
        order: list[str] = []
        while pending:
            progressed = False
            for law in list(pending):
                if all(inp in available for inp in law.inputs):
                    params = law.param_means()
                    for (law_name, pname), value in overrides.items():
                        if law_name == law.name:
                            params[pname] = value
                    available.update(law.evaluate(available, params))
                    order.append(law.name)
                    pending.remove(law)
                    progressed = True
            if not progressed:
                missing = sorted({i for law in pending for i in law.inputs if i not in available})
                raise ValueError(f"cannot evaluate laws; unresolved inputs {missing}")
        return available, order

    def derive_predictions(self, design: list[dict[str, float]],
                           level: float = 0.95) -> list[Prediction]:
        """Turn point predictions into falsifiable interval predictions.

        Interval half-widths use first-order propagation of parameter standard
        deviations through finite differences.  This is a local approximation;
        callers that need exactness must say so in ``limitations``.
        """
        preds: list[Prediction] = []
        z = _z_for(level)
        for point in design:
            base = self.predict(point)
            interval: dict[str, tuple[float, float]] = {}
            for out, val in base.values.items():
                sd = self._output_sensitivity_sd(point, out)
                interval[out] = (val - z * sd, val + z * sd)
            preds.append(Prediction(statement=f"{self.name} at {point}", inputs=dict(point),
                                    expected=dict(base.values), interval=interval))
        return preds

    def _output_sensitivity_sd(self, point: dict[str, float], output: str) -> float:
        base = self.predict(point).values.get(output)
        if base is None:
            return 0.0
        var = 0.0
        for law in self.laws:
            for pname, dist in law.params.items():
                mu = float(np.atleast_1d(dist.mean())[0])
                sd = float(np.atleast_1d(dist.std())[0])
                if sd == 0.0:
                    continue
                step = max(abs(mu) * 1e-4, 1e-6)
                up, _ = self._run_laws(point, {(law.name, pname): mu + step})
                down, _ = self._run_laws(point, {(law.name, pname): mu - step})
                grad = (up[output] - down[output]) / (2 * step)
                var += (grad * sd) ** 2
        return float(np.sqrt(var))

    def complexity(self) -> int:
        """Description length: laws + parameters + relations + conditions."""
        return (sum(law.complexity() for law in self.laws) + len(self.relations)
                + len(self.validity_conditions) + len(self.entities))

    def parameter_distributions(self) -> dict[str, Distribution]:
        out: dict[str, Distribution] = {}
        for law in self.laws:
            for k, v in law.params.items():
                out[f"{law.name}.{k}"] = v
        return out

    def compressed(self, design: list[dict[str, float]] | None = None,
                   rtol: float = 1e-2,
                   atol: float = 1e-9) -> "CompressionResult":
        """Return a smaller mechanism if neutral parameters can be removed safely."""
        from .compression import compress_mechanism

        return compress_mechanism(self, design, rtol, atol)

    def causal_parents(self, node: str) -> list[str]:
        return [a for a, b in self.causal_edges if b == node]

    def causal_children(self, node: str) -> list[str]:
        return [b for a, b in self.causal_edges if a == node]

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id, "name": self.name, "domain": self.domain,
            "description": self.description,
            "entities": [{"name": e.name,
                          "properties": {p.name: {"unit": p.unit,
                                                  "distribution": _dist_to_dict(p.distribution)}
                                         for p in e.properties.values()}}
                         for e in self.entities],
            "relations": [{"source": r.source, "target": r.target, "kind": r.kind,
                           "params": r.params} for r in self.relations],
            "laws": [law.to_dict() for law in self.laws],
            "causal_edges": [list(e) for e in self.causal_edges],
            "math_description": self.math_description,
            "initial_conditions": dict(self.initial_conditions),
            "boundary_conditions": dict(self.boundary_conditions),
            "validity_conditions": [c.to_dict() for c in self.validity_conditions],
            "predictions": [p.to_dict() for p in self.predictions],
            "evidence_ids": list(self.evidence_ids),
            "limitations": list(self.limitations),
            "counter_evidence": list(self.counter_evidence),
            "revision": self.revision,
            "status": self.status,
            "supersedes": self.supersedes,
            "invalidated_by": self.invalidated_by,
            "unit_map": dict(self.unit_map),
            "residual_sd": self.residual_sd,
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "Mechanism":
        return Mechanism(
            id=d["id"], name=d["name"], domain=d["domain"],
            description=d.get("description", ""),
            entities=[Entity(name=e["name"],
                             properties={k: Property(k, v.get("unit", ""),
                                                     _dist_from_dict(v.get("distribution")))
                                         for k, v in e.get("properties", {}).items()})
                      for e in d.get("entities", [])],
            relations=[Relation(**r) for r in d.get("relations", [])],
            laws=[Law.from_dict(l) for l in d.get("laws", [])],
            causal_edges=[tuple(e) for e in d.get("causal_edges", [])],
            math_description=d.get("math_description", ""),
            initial_conditions=dict(d.get("initial_conditions", {})),
            boundary_conditions=dict(d.get("boundary_conditions", {})),
            validity_conditions=[ValidityCondition.from_dict(c)
                                 for c in d.get("validity_conditions", [])],
            predictions=[Prediction.from_dict(p) for p in d.get("predictions", [])],
            evidence_ids=list(d.get("evidence_ids", [])),
            limitations=list(d.get("limitations", [])),
            counter_evidence=list(d.get("counter_evidence", [])),
            revision=int(d.get("revision", 1)),
            status=str(d.get("status", "active")),
            supersedes=d.get("supersedes"),
            invalidated_by=d.get("invalidated_by"),
            unit_map=dict(d.get("unit_map", {})),
            residual_sd=float(d.get("residual_sd", 0.0)),
        )


def _z_for(level: float) -> float:
    from scipy.stats import norm
    return float(norm.ppf(0.5 + level / 2.0))
