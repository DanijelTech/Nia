"""Contrastive, counterfactual and pathway explanations for mechanisms.

These are mechanism-level explanations: they use the declared laws and causal
edges, not an identified SCM.  A counterfactual explanation therefore states
what the mechanism would predict under a changed input; it does not claim that
the change is physically realisable.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from .mechanism import Mechanism


@dataclass(frozen=True)
class Contribution:
    variable: str
    factual: float
    counterfactual: float
    delta: float
    contribution: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "variable": self.variable,
            "factual": self.factual,
            "counterfactual": self.counterfactual,
            "delta": self.delta,
            "contribution": self.contribution,
        }


@dataclass
class Explanation:
    kind: str
    target: str
    output: str
    text: str
    factual: dict[str, float] = field(default_factory=dict)
    counterfactual: dict[str, float] = field(default_factory=dict)
    contributions: list[Contribution] = field(default_factory=list)
    pathways: list[list[str]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "target": self.target,
            "output": self.output,
            "text": self.text,
            "factual": dict(self.factual),
            "counterfactual": dict(self.counterfactual),
            "contributions": [item.to_dict() for item in self.contributions],
            "pathways": [list(path) for path in self.pathways],
            "notes": list(self.notes),
        }


def _predict(mechanism: Mechanism, point: Mapping[str, float],
             output: str) -> tuple[float | None, list[str]]:
    try:
        result = mechanism.predict(dict(point))
    except ValueError as exc:
        return None, [str(exc)]
    if output not in result.values:
        return None, [f"mechanism does not produce {output!r}"]
    notes = [] if result.valid else list(result.violations)
    return float(result.values[output]), notes


def explain_contrastive(
    mechanism: Mechanism,
    factual: Mapping[str, float],
    counterfactual: Mapping[str, float],
    output: str,
) -> Explanation:
    """Explain the output difference by one-at-a-time input contributions."""
    factual_point = {name: float(value) for name, value in factual.items()}
    counterfactual_point = {name: float(value)
                            for name, value in counterfactual.items()}
    base, notes = _predict(mechanism, factual_point, output)
    changed, changed_notes = _predict(mechanism, counterfactual_point, output)
    notes.extend(changed_notes)
    if base is None or changed is None:
        return Explanation(
            "contrastive", mechanism.id, output,
            "cannot explain: the mechanism does not produce the output at one "
            "of the two points", factual_point, counterfactual_point,
            notes=notes)
    contributions: list[Contribution] = []
    for name in sorted(set(factual_point) | set(counterfactual_point)):
        before = factual_point.get(name)
        after = counterfactual_point.get(name)
        if before is None or after is None or before == after:
            continue
        probe = dict(factual_point)
        probe[name] = after
        value, probe_notes = _predict(mechanism, probe, output)
        notes.extend(probe_notes)
        if value is None:
            continue
        contributions.append(Contribution(
            variable=name, factual=before, counterfactual=after,
            delta=after - before, contribution=value - base))
    contributions.sort(key=lambda item: abs(item.contribution), reverse=True)
    parts = [
        f"{item.variable} changes from {item.factual:g} to "
        f"{item.counterfactual:g} (contribution {item.contribution:+.6g})"
        for item in contributions
    ]
    text = (
        f"{mechanism.name} predicts {output}={base:.6g}; at the contrastive "
        f"point it predicts {changed:.6g} (difference {changed - base:+.6g}). "
        + ("; ".join(parts) if parts else "No input changed."))
    if contributions and abs(sum(item.contribution for item in contributions)
                             - (changed - base)) > 1e-9:
        notes.append(
            "one-at-a-time contributions do not sum to the total change; "
            "the mechanism has interaction terms")
    return Explanation(
        "contrastive", mechanism.id, output, text, factual_point,
        counterfactual_point, contributions, notes=notes)


def explain_counterfactual(
    mechanism: Mechanism,
    factual: Mapping[str, float],
    intervention: Mapping[str, float],
    output: str,
) -> Explanation:
    """Explain a mechanism-level counterfactual ``do(input = value)``."""
    counterfactual = {name: float(value) for name, value in factual.items()}
    for name, value in intervention.items():
        counterfactual[name] = float(value)
    explanation = explain_contrastive(
        mechanism, factual, counterfactual, output)
    explanation.kind = "counterfactual"
    explanation.text = (
        "Mechanism-level counterfactual (not an identified SCM): "
        + explanation.text)
    return explanation


def causal_pathways(mechanism: Mechanism, source: str, target: str,
                    max_paths: int = 10) -> list[list[str]]:
    if max_paths < 1:
        raise ValueError("max_paths must be positive")
    if source == target:
        return [[source]]
    paths: list[list[str]] = []
    stack: list[tuple[str, list[str]]] = [(source, [source])]
    while stack and len(paths) < max_paths:
        node, path = stack.pop()
        for child in mechanism.causal_children(node):
            if child in path:
                continue
            new_path = [*path, child]
            if child == target:
                paths.append(new_path)
                if len(paths) >= max_paths:
                    break
            else:
                stack.append((child, new_path))
    return paths


def explain_pathway(mechanism: Mechanism, source: str, target: str,
                    output: str | None = None) -> Explanation:
    pathways = causal_pathways(mechanism, source, target)
    chosen = output or (sorted(mechanism.algebraic_outputs())[0]
                        if mechanism.algebraic_outputs() else target)
    if not pathways:
        text = (
            f"No causal path from {source!r} to {target!r} is declared in "
            f"{mechanism.name}.")
    else:
        rendered = [" -> ".join(path) for path in pathways]
        text = (
            f"{mechanism.name} connects {source!r} to {target!r} through "
            f"{len(pathways)} declared causal path(s): "
            + "; ".join(rendered) + ".")
    return Explanation(
        "pathway", mechanism.id, chosen, text, pathways=pathways)
