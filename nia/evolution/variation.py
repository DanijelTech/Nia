"""Variation operators over mechanism genomes.

Every operator returns a validated mechanism or ``None``.  The operators never
generate or execute code: they mutate expression trees, parameters, validity
conditions, causal edges and compositions, then let ``Mechanism.validate``
reject malformed children.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Mapping, Sequence

import numpy as np

from ..core.mechanism import Law, Mechanism, ValidityCondition
from ..core.network import MechanismNetwork
from ..discovery.parametric import parametric_regression
from ..discovery.symbolic import classify_form
from ..uncertainty import Gaussian
from .genome import MechanismGenome


@dataclass(frozen=True)
class VariationConfig:
    parameter_scale: float = 0.25
    validity_scale: float = 0.25
    max_attempts: int = 12

    def __post_init__(self) -> None:
        if self.parameter_scale <= 0.0:
            raise ValueError("parameter_scale must be positive")
        if self.validity_scale <= 0.0:
            raise ValueError("validity_scale must be positive")
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be positive")


class MechanismVariator:
    def __init__(
        self,
        config: VariationConfig | None = None,
        *,
        rng: np.random.Generator | None = None,
        data: Mapping[str, np.ndarray] | None = None,
        target: str | None = None,
    ) -> None:
        self.config = config or VariationConfig()
        self.rng = rng or np.random.default_rng(0)
        self.data = {name: np.asarray(values, dtype=float)
                     for name, values in (data or {}).items()}
        if target is not None and target not in self.data:
            raise ValueError(f"target {target!r} is not in the variation data")
        self.target = target
        self._counter = 0

    def _next_id(self, parent: MechanismGenome, operator: str) -> str:
        self._counter += 1
        return f"{parent.genome_id}.{operator}.{self._counter}"

    def _child(self, parent: MechanismGenome, mechanism: Mechanism,
               operator: str, description: str) -> MechanismGenome | None:
        if mechanism.validate():
            return None
        if mechanism.to_dict() == parent.mechanism.to_dict():
            return None
        return MechanismGenome(
            genome_id=self._next_id(parent, operator),
            mechanism=mechanism,
            generation=parent.generation + 1,
            parents=(parent.genome_id,),
            origin=operator,
            mutation_log=(*parent.mutation_log, description),
        )

    def mutate_parameters(self, parent: MechanismGenome) -> MechanismGenome | None:
        laws = parent.mechanism.laws
        if not laws:
            return None
        law = laws[int(self.rng.integers(len(laws)))]
        if not law.params:
            return None
        name = list(law.params)[int(self.rng.integers(len(law.params)))]
        distribution = law.params[name]
        mean = float(np.atleast_1d(distribution.mean())[0])
        std = float(np.atleast_1d(distribution.std())[0])
        scale = max(abs(mean), std, 1e-6)
        new_mean = mean + float(self.rng.normal(0.0, self.config.parameter_scale * scale))
        new_params = dict(law.params)
        new_params[name] = Gaussian([new_mean], [[max(std, 1e-12) ** 2]])
        new_law = Law(
            law.name, list(law.inputs), list(law.outputs),
            dict(law.expressions), new_params, form=law.form,
            kind=law.kind, description=law.description)
        new_laws = [new_law if item.name == law.name else item for item in laws]
        return self._child(
            parent, replace(parent.mechanism, laws=new_laws),
            "parameter", f"perturbed {law.name}.{name} to {new_mean:.6g}")

    def mutate_validity(self, parent: MechanismGenome) -> MechanismGenome | None:
        conditions = parent.mechanism.validity_conditions
        indices = [index for index, condition in enumerate(conditions)
                   if condition.kind == "range"
                   and condition.low is not None and condition.high is not None]
        if not indices:
            return None
        index = indices[int(self.rng.integers(len(indices)))]
        condition = conditions[index]
        low = float(condition.low)  # type: ignore[arg-type]
        high = float(condition.high)  # type: ignore[arg-type]
        span = high - low
        if span <= 0.0:
            return None
        new_low = low + float(self.rng.normal(
            0.0, self.config.validity_scale * span))
        new_high = high + float(self.rng.normal(
            0.0, self.config.validity_scale * span))
        if new_low >= new_high:
            return None
        new_conditions = list(conditions)
        new_conditions[index] = ValidityCondition.in_range(
            str(condition.variable), new_low, new_high,
            f"{condition.variable} in [{new_low:g}, {new_high:g}]")
        return self._child(
            parent, replace(parent.mechanism, validity_conditions=new_conditions),
            "validity", f"adjusted {condition.variable} to [{new_low:g}, {new_high:g}]")

    def toggle_edge(self, parent: MechanismGenome) -> MechanismGenome | None:
        names = sorted(parent.mechanism.entity_names())
        if len(names) < 2:
            return None
        source = names[int(self.rng.integers(len(names)))]
        target = names[int(self.rng.integers(len(names)))]
        if source == target:
            return None
        edges = list(parent.mechanism.causal_edges)
        pair = (source, target)
        if pair in edges:
            if any(relation.source == source and relation.target == target
                   and relation.sign in {"+", "-", "0"}
                   for relation in parent.mechanism.qualitative_relations):
                return None
            edges.remove(pair)
            description = f"removed causal edge {source}->{target}"
        else:
            if pair in edges:
                return None
            edges.append(pair)
            description = f"added causal edge {source}->{target}"
        return self._child(
            parent, replace(parent.mechanism, causal_edges=edges),
            "edge", description)

    def mutate_law(self, parent: MechanismGenome) -> MechanismGenome | None:
        if not self.data or self.target is None:
            return None
        mechanism = parent.mechanism
        candidates = [law for law in mechanism.laws
                      if len(law.outputs) == 1 and law.outputs[0] in self.data]
        if not candidates:
            return None
        law = candidates[int(self.rng.integers(len(candidates)))]
        output = law.outputs[0]
        inputs = [name for name in law.inputs if name in self.data]
        if not inputs:
            return None
        variables = {name: self.data[name] for name in inputs}
        target_values = self.data[output]
        try:
            ranked = parametric_regression(variables, target_values, max_params=3)
        except Exception:
            return None
        if not ranked:
            return None
        model = ranked[0]
        used = [name for name in inputs if name in model.expr.variables()]
        if not used:
            return None
        current = law.expressions[output]
        if str(current) == str(model.expr):
            return None
        new_law = model.to_law(
            f"{law.name}_mutated", used, output,
            form=classify_form(model.expr))
        new_laws = [new_law if item.name == law.name else item for item in mechanism.laws]
        edges = [(source, target) for source, target in mechanism.causal_edges
                 if target != output]
        edges.extend((name, output) for name in used)
        relations = [relation for relation in mechanism.qualitative_relations
                     if not (relation.target == output
                             and relation.source not in used)]
        all_inputs = {name for item in new_laws for name in item.inputs}
        conditions = self._validity_for(mechanism, sorted(all_inputs))
        child = replace(
            mechanism, laws=new_laws, causal_edges=edges,
            qualitative_relations=relations, validity_conditions=conditions)
        return self._child(
            parent, child, "law",
            f"replaced {law.name} with {model.expr}")

    def _validity_for(self, mechanism: Mechanism,
                      inputs: Sequence[str]) -> list[ValidityCondition]:
        kept = [condition for condition in mechanism.validity_conditions
                if condition.variable is None or condition.variable in inputs]
        covered = {condition.variable for condition in kept}
        for name in inputs:
            if name in covered or name not in self.data:
                continue
            values = self.data[name]
            low = float(np.min(values))
            high = float(np.max(values))
            if high > low:
                kept.append(ValidityCondition.in_range(name, low, high))
        return kept

    def crossover(self, left: MechanismGenome,
                  right: MechanismGenome) -> MechanismGenome | None:
        common = (left.mechanism.algebraic_outputs()
                  & right.mechanism.algebraic_outputs())
        if not common:
            return None
        output = sorted(common)[int(self.rng.integers(len(common)))]
        right_law = next((law for law in right.mechanism.laws
                          if output in law.outputs), None)
        if right_law is None:
            return None
        laws = [law for law in left.mechanism.laws if output not in law.outputs]
        laws.append(right_law)
        entities = {entity.name: entity for entity in left.mechanism.entities}
        for entity in right.mechanism.entities:
            entities.setdefault(entity.name, entity)
        edges = [(source, target) for source, target in left.mechanism.causal_edges
                 if target != output]
        edges.extend((name, output) for name in right_law.inputs)
        relations = [relation for relation in left.mechanism.qualitative_relations
                     if relation.target != output]
        relations.extend(relation for relation in right.mechanism.qualitative_relations
                         if relation.target == output)
        unit_map = dict(left.mechanism.unit_map)
        for name, unit in right.mechanism.unit_map.items():
            unit_map.setdefault(name, unit)
        conditions = list(left.mechanism.validity_conditions)
        known = {condition.variable for condition in conditions}
        conditions.extend(condition for condition in right.mechanism.validity_conditions
                          if condition.variable not in known)
        child = replace(
            left.mechanism,
            entities=list(entities.values()),
            laws=laws,
            causal_edges=edges,
            qualitative_relations=relations,
            validity_conditions=conditions,
            unit_map=unit_map,
        )
        return self._child(
            parent=left, mechanism=child, operator="crossover",
            description=f"took law for {output} from {right.genome_id}")

    def compose(self, left: MechanismGenome,
                right: MechanismGenome) -> MechanismGenome | None:
        if left.mechanism.id == right.mechanism.id:
            return None
        network = MechanismNetwork()
        try:
            network.add(left.mechanism)
            network.add(right.mechanism)
            composite = network.compose(
                f"{left.genome_id}__{right.genome_id}",
                f"{left.mechanism.name} + {right.mechanism.name}",
                [left.mechanism.id, right.mechanism.id],
                description="evolutionary composition")
        except (ValueError, KeyError):
            return None
        return self._child(
            left, composite, "compose",
            f"composed {left.genome_id} with {right.genome_id}")

    def abstract(self, parent: MechanismGenome) -> MechanismGenome | None:
        mechanism = parent.mechanism
        if len(mechanism.laws) < 2:
            return None
        produced = mechanism.algebraic_outputs()
        used_inputs = {name for law in mechanism.laws for name in law.inputs}
        terminal = sorted(produced - used_inputs)
        if not terminal:
            return None
        external = mechanism.external_inputs()
        if not external:
            return None
        network = MechanismNetwork()
        try:
            network.add(mechanism)
            abstracted = network.abstract(
                mechanism.id, external, terminal,
                new_id=f"{mechanism.id}_abstracted")
        except (ValueError, KeyError):
            return None
        return self._child(
            parent, abstracted, "abstract",
            f"abstracted {mechanism.id} to inputs {external} and outputs {terminal}")

    def propose(self, parent: MechanismGenome,
                partner: MechanismGenome | None = None) -> MechanismGenome | None:
        if partner is not None and self.target is not None:
            composed = self.compose(parent, partner)
            if composed is None:
                composed = self.compose(partner, parent)
            if composed is not None:
                return composed
        operators = ["parameter", "validity", "edge", "abstract"]
        if self.data and self.target is not None:
            operators.append("law")
        if partner is not None:
            operators.extend(["crossover", "compose"])
        for _ in range(self.config.max_attempts):
            operator = operators[int(self.rng.integers(len(operators)))]
            if operator == "parameter":
                child = self.mutate_parameters(parent)
            elif operator == "validity":
                child = self.mutate_validity(parent)
            elif operator == "edge":
                child = self.toggle_edge(parent)
            elif operator == "law":
                child = self.mutate_law(parent)
            elif operator == "crossover" and partner is not None:
                child = self.crossover(parent, partner)
            elif operator == "compose" and partner is not None:
                child = self.compose(parent, partner)
            elif operator == "abstract":
                child = self.abstract(parent)
            else:
                child = None
            if child is not None:
                return child
        return None
