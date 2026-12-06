"""Match numeric tables against a small library of known scientific laws.

Generic symbolic regression can prefer an uninterpretable composition that
fits slightly better.  This matcher adds a semantic prior: if a table has
columns whose names and units match a known law, the known structure is tried
first.  A match is still a web-derived candidate, not an identified causal
model.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

import numpy as np

from ..core.evidence import Evidence
from ..core.mechanism import Entity, Mechanism, ValidityCondition
from ..discovery.parametric import (
    Template, constant_bic, fit_parametric_model,
)
from ..expression import (
    Binary, Const, Expr, Param, Unary, Var, substitute,
)
from ..memory.store import MemoryStore
from .inducer import DomainTable


@dataclass(frozen=True)
class KnownLaw:
    name: str
    form: str
    output_aliases: tuple[str, ...]
    input_aliases: tuple[tuple[str, ...], ...]
    template: Expr
    description: str


def _normalise(name: str) -> str:
    text = re.sub(r"\([^)]*\)", " ", name.lower())
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


def _find_column(table: DomainTable, aliases: tuple[str, ...]) -> str | None:
    normalised = {column: _normalise(column) for column in table.data}
    for alias in aliases:
        target = _normalise(alias)
        for column, text in normalised.items():
            if text == target:
                return column
            if target and target in text.split():
                return column
    return None


def _power(placeholder: str, exponent: float) -> Expr:
    return Binary("pow", Var(placeholder), Const(exponent))


def _known_laws() -> tuple[KnownLaw, ...]:
    return (
        KnownLaw(
            "ideal_gas", "ratio_law", ("p", "pressure"),
            (("t", "temperature"), ("v", "volume")),
            Binary("mul", Param("k"),
                   Binary("div", Var("in_0"), Var("in_1"))),
            "P = k T / V"),
        KnownLaw(
            "ohm", "ratio_law", ("i", "current"),
            (("v", "voltage"), ("r", "resistance")),
            Binary("mul", Param("a"),
                   Binary("div", Var("in_0"), Var("in_1"))),
            "I = a V / R"),
        KnownLaw(
            "kepler", "power_law", ("period", "orbital_period"),
            (("a", "semi_major_axis", "distance"),),
            Binary("mul", Param("k"), _power("in_0", 1.5)),
            "T = k a^(3/2)"),
        KnownLaw(
            "exponential_decay", "exponential_law",
            ("y", "value", "amount", "concentration"),
            (("t", "time", "year", "date"),),
            Binary(
                "mul", Param("y0"),
                Unary("exp", Unary(
                    "neg", Binary("mul", Param("k"), Var("in_0"))))),
            "y = y0 exp(-k t)"),
        KnownLaw(
            "mass_action", "product_law", ("rate", "reaction_rate"),
            (("a", "concentration_a", "reactant_a"),
             ("b", "concentration_b", "reactant_b")),
            Binary("mul", Param("k"),
                   Binary("mul", Var("in_0"), Var("in_1"))),
            "rate = k A B"),
        KnownLaw(
            "darcy", "product_law", ("flow", "q", "discharge"),
            (("area", "a"), ("gradient", "i", "hydraulic_gradient")),
            Binary("mul", Param("K"),
                   Binary("mul", Var("in_0"), Var("in_1"))),
            "Q = K A i"),
    )


class KnownLawMatcher:
    def __init__(self, min_r2: float = 0.9,
                 memory: MemoryStore | None = None) -> None:
        if not 0.0 < min_r2 <= 1.0:
            raise ValueError("min_r2 must lie in (0, 1]")
        self.min_r2 = min_r2
        self.memory = memory
        self.laws = _known_laws()

    def _evidence(self, table: DomainTable, mechanism_id: str,
                  law_name: str) -> str | None:
        if self.memory is None:
            return None
        evidence = Evidence.summarized(
            evidence_id=f"known_law:{mechanism_id}:{law_name}",
            source=f"web:{table.source_url}",
            description=f"known-law match on {table.name}",
            data=table.data,
            context={
                "table": table.name,
                "source_url": table.source_url,
                "sha256": table.sha256,
                "units": dict(table.unit_map),
                "known_law": law_name,
            })
        self.memory.put_evidence(evidence)
        return evidence.id

    def match_table(self, table: DomainTable,
                    domain: str) -> list[Mechanism]:
        mechanisms: list[Mechanism] = []
        for known in self.laws:
            output = _find_column(table, known.output_aliases)
            if output is None:
                continue
            inputs = [_find_column(table, aliases)
                      for aliases in known.input_aliases]
            if any(name is None for name in inputs):
                continue
            resolved_inputs = [str(name) for name in inputs]
            if len(set(resolved_inputs)) != len(resolved_inputs):
                continue
            variables = {name: table.data[name] for name in resolved_inputs}
            target = table.data[output]
            expression = substitute(
                known.template,
                {f"in_{index}": Var(name)
                 for index, name in enumerate(resolved_inputs)})
            template = Template(
                expression,
                {name: 1.0 for name in expression.parameters()})
            try:
                model = fit_parametric_model(template, variables, target)
            except (ValueError, np.linalg.LinAlgError):
                continue
            if model.r2 < self.min_r2:
                continue
            if model.bic >= constant_bic(target):
                continue
            identifier = re.sub(
                r"[^a-z0-9_]+", "_",
                f"known_{domain}_{known.name}_{output}".lower()).strip("_")
            law = model.to_law(
                f"{identifier}_law", resolved_inputs, output,
                form=known.form)
            validity = []
            for name in resolved_inputs:
                values = variables[name]
                low = float(np.min(values))
                high = float(np.max(values))
                if high > low:
                    validity.append(ValidityCondition.in_range(name, low, high))
            unit_map = {
                name: table.unit_map[name]
                for name in [*resolved_inputs, output]
                if name in table.unit_map
            }
            mechanism = Mechanism(
                id=identifier,
                name=f"{known.name} match for {output}",
                domain=domain,
                description=(
                    f"{known.description} matched from {table.source_url} "
                    f"({table.sha256[:16]})"),
                entities=[Entity(name) for name in
                          dict.fromkeys([*resolved_inputs, output])],
                laws=[law],
                causal_edges=[],
                validity_conditions=validity,
                unit_map=unit_map,
                limitations=[
                    "known-law match from column names and units; web-derived "
                    "candidate, not an identified causal effect",
                    "requires independent source or measurement and aggressive "
                    "falsification",
                ],
                residual_sd=float(np.sqrt(max(1.0 - model.r2, 0.0))
                                  * float(np.std(target))),
            )
            evidence_id = self._evidence(table, identifier, known.name)
            if evidence_id is not None:
                mechanism.evidence_ids.append(evidence_id)
            finite, _ = mechanism.finite_on_validity_grid()
            if not finite or mechanism.validate():
                continue
            from ..core.compression import design_points
            points = design_points(mechanism)
            if not points:
                continue
            mechanism.predictions = mechanism.derive_predictions(points[:3])
            mechanisms.append(mechanism)
        return mechanisms

    def match_tables(self, tables: Iterable[DomainTable],
                     domain: str) -> list[Mechanism]:
        mechanisms: list[Mechanism] = []
        seen: set[tuple[str, str]] = set()
        for table in tables:
            for mechanism in self.match_table(table, domain):
                key = (mechanism.id, mechanism.description)
                if key in seen:
                    continue
                seen.add(key)
                mechanisms.append(mechanism)
        return mechanisms
