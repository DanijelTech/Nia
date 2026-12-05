"""Coarse-graining: derive a macro mechanism from micro mechanisms.

Micro columns are grouped into macro variables and aggregated (sum, mean or
first).  A macro law is then fitted on the aggregated data and installed as a
higher-level mechanism with ``derived_from`` pointing at the micro mechanisms.
The result is a fitted macro law, not a proof that the macro behaviour is
emergent; the limitation is recorded explicitly.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from .mechanism import Entity, Mechanism, ValidityCondition


@dataclass(frozen=True)
class CoarseGraining:
    groups: dict[str, tuple[str, ...]]
    aggregation: str = "sum"
    units: dict[str, str] = field(default_factory=dict)

    VALID_AGGREGATIONS = frozenset({"sum", "mean", "first"})

    def __post_init__(self) -> None:
        if not self.groups:
            raise ValueError("coarse-graining needs at least one group")
        if self.aggregation not in self.VALID_AGGREGATIONS:
            raise ValueError(f"unknown aggregation {self.aggregation!r}")
        seen: set[str] = set()
        for macro, micros in self.groups.items():
            if not macro or not micros:
                raise ValueError("each macro group needs a name and at least one column")
            for name in micros:
                if name in seen:
                    raise ValueError(f"micro column {name!r} appears in more than one group")
                seen.add(name)
        unknown_units = set(self.units) - set(self.groups)
        if unknown_units:
            raise ValueError(f"units declared for unknown macro variables {sorted(unknown_units)}")


@dataclass
class CoarseGrainingResult:
    mechanism: Mechanism | None
    model: Any | None
    groups: dict[str, tuple[str, ...]]
    aggregation: str
    rows: int
    accepted: bool
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "mechanism": None if self.mechanism is None else self.mechanism.to_dict(),
            "model": None if self.model is None else {
                "expression": str(self.model.expr),
                "r2": self.model.r2,
                "bic": self.model.bic,
            },
            "groups": {name: list(micros) for name, micros in self.groups.items()},
            "aggregation": self.aggregation,
            "rows": self.rows,
            "notes": list(self.notes),
        }


def _normalized_groups(
    groups: Mapping[str, Sequence[str]],
) -> dict[str, tuple[str, ...]]:
    return {name: tuple(micros) for name, micros in groups.items()}


def aggregate_columns(
    data: Mapping[str, np.ndarray],
    groups: Mapping[str, Sequence[str]],
    aggregation: str = "sum",
) -> dict[str, np.ndarray]:
    if aggregation not in CoarseGraining.VALID_AGGREGATIONS:
        raise ValueError(f"unknown aggregation {aggregation!r}")
    lengths: set[int] = set()
    for macro, micros in groups.items():
        if not micros:
            raise ValueError(f"group {macro!r} is empty")
        missing = [name for name in micros if name not in data]
        if missing:
            raise KeyError(f"data lacks micro columns {missing}")
        lengths.update(len(np.asarray(data[name])) for name in micros)
    if len(lengths) != 1:
        raise ValueError("all micro columns must have equal length")
    result: dict[str, np.ndarray] = {}
    for macro, micros in groups.items():
        matrix = np.column_stack([
            np.asarray(data[name], dtype=float) for name in micros
        ])
        if aggregation == "sum":
            result[macro] = matrix.sum(axis=1)
        elif aggregation == "mean":
            result[macro] = matrix.mean(axis=1)
        else:
            result[macro] = matrix[:, 0].copy()
    return result


def _macro_unit(
    macro: str,
    groups: Mapping[str, Sequence[str]],
    micro_mechanisms: Sequence[Mechanism],
    explicit: Mapping[str, str],
) -> str | None:
    if macro in explicit:
        return explicit[macro]
    units: set[str] = set()
    for mechanism in micro_mechanisms:
        for name in groups[macro]:
            unit = mechanism.unit_map.get(name)
            if unit:
                units.add(unit)
    return next(iter(units)) if len(units) == 1 else None


def coarse_grain_mechanisms(
    micro_mechanisms: Sequence[Mechanism],
    data: Mapping[str, np.ndarray],
    target_macro: str,
    input_macros: Sequence[str],
    groups: Mapping[str, Sequence[str]],
    *,
    aggregation: str = "sum",
    units: Mapping[str, str] | None = None,
    max_params: int = 3,
    min_rows: int = 20,
    mechanism_id: str | None = None,
    domain: str | None = None,
) -> CoarseGrainingResult:
    from ..discovery.parametric import parametric_regression
    from ..discovery.symbolic import classify_form

    if not micro_mechanisms:
        raise ValueError("coarse-graining needs at least one micro mechanism")
    if target_macro not in groups:
        raise KeyError(f"target macro {target_macro!r} has no group")
    missing_inputs = [name for name in input_macros if name not in groups]
    if missing_inputs:
        raise KeyError(f"input macros have no group: {missing_inputs}")
    if target_macro in input_macros:
        raise ValueError("the target macro cannot also be an input")
    if min_rows < 2:
        raise ValueError("min_rows must be at least 2")
    macro_data = aggregate_columns(data, groups, aggregation)
    rows = len(macro_data[target_macro])
    notes: list[str] = []
    if rows < min_rows:
        return CoarseGrainingResult(
            None, None, _normalized_groups(groups), aggregation, rows, False,
            [f"only {rows} aggregated rows; min_rows={min_rows}"])
    variables = {name: macro_data[name] for name in input_macros}
    target = macro_data[target_macro]
    try:
        ranked = parametric_regression(variables, target, max_params=max_params)
    except Exception as exc:
        return CoarseGrainingResult(
            None, None, _normalized_groups(groups), aggregation, rows, False,
            [f"macro regression failed: {exc}"])
    if not ranked:
        return CoarseGrainingResult(
            None, None, _normalized_groups(groups), aggregation, rows, False,
            ["macro regression found no parametric model"])
    model = ranked[0]
    used = [name for name in input_macros if name in model.expr.variables()]
    if not used:
        return CoarseGrainingResult(
            None, model, _normalized_groups(groups), aggregation, rows, False,
            ["macro regression found only a constant model"])
    law = model.to_law(
        f"{mechanism_id or 'coarse_' + target_macro}_law",
        used, target_macro, form=classify_form(model.expr))
    validity: list[ValidityCondition] = []
    for name in used:
        values = variables[name]
        low = float(np.min(values))
        high = float(np.max(values))
        if high > low:
            validity.append(ValidityCondition.in_range(name, low, high))
    unit_map: dict[str, str] = {}
    for name in [*used, target_macro]:
        unit = _macro_unit(name, groups, micro_mechanisms,
                           dict(units or {}))
        if unit is None:
            notes.append(
                f"macro unit for {name!r} is not uniquely defined; unit_map left empty")
            unit_map = {}
            break
        unit_map[name] = unit
    level = max((mechanism.abstraction_level
                 for mechanism in micro_mechanisms), default=0) + 1
    mechanism = Mechanism(
        id=mechanism_id or f"coarse_{target_macro}",
        name=f"Coarse-grained {target_macro}",
        domain=domain or micro_mechanisms[0].domain,
        description=(
            f"Coarse-grained {target_macro} from "
            f"{[mechanism.id for mechanism in micro_mechanisms]} "
            f"with {aggregation} aggregation: {model.expr}"),
        entities=[Entity(name) for name in dict.fromkeys([*used, target_macro])],
        laws=[law],
        causal_edges=[(name, target_macro) for name in used],
        validity_conditions=validity,
        limitations=[
            "coarse-grained from micro mechanisms; the macro law is fitted on "
            "aggregated data and is not a proof of emergence",
        ],
        unit_map=unit_map,
        abstraction_level=level,
        derived_from=[mechanism.id for mechanism in micro_mechanisms],
        residual_sd=float(np.sqrt(max(1.0 - model.r2, 0.0)) * float(np.std(target))),
    )
    problems = mechanism.validate()
    if problems:
        return CoarseGrainingResult(
            None, model, _normalized_groups(groups), aggregation, rows, False,
            [f"coarse-grained mechanism is malformed: {problems}"])
    return CoarseGrainingResult(
        mechanism, model, _normalized_groups(groups), aggregation, rows, True,
        notes + [f"macro model R2={model.r2:.4g}, BIC={model.bic:.6g}"])
