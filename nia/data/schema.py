"""Dataset schema, units and validation.

A real dataset enters NIA only through an explicit schema.  The schema names
every column, its unit, its role and any hard physical bounds.  Validation is
mandatory: a dataset with missing columns, non-finite values or out-of-range
measurements is rejected instead of being silently cleaned.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

_ROLES = {"input", "target", "context", "time"}


@dataclass(frozen=True)
class ColumnSpec:
    """One measured column with a unit, role and optional hard bounds."""

    name: str
    unit: str
    role: str = "input"
    minimum: float | None = None
    maximum: float | None = None
    allow_nonfinite: bool = False

    def __post_init__(self) -> None:
        if self.role not in _ROLES:
            raise ValueError(f"unknown column role {self.role!r}")
        if self.minimum is not None and self.maximum is not None:
            if self.minimum > self.maximum:
                raise ValueError(f"column {self.name!r} has minimum > maximum")

    def validate(self, values: np.ndarray) -> list[str]:
        problems: list[str] = []
        if not self.allow_nonfinite and not np.all(np.isfinite(values)):
            problems.append(f"column {self.name!r} contains non-finite values")
        if self.minimum is not None and np.any(values < self.minimum):
            problems.append(
                f"column {self.name!r} has values below minimum {self.minimum:g}")
        if self.maximum is not None and np.any(values > self.maximum):
            problems.append(
                f"column {self.name!r} has values above maximum {self.maximum:g}")
        return problems

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "unit": self.unit,
            "role": self.role,
            "minimum": self.minimum,
            "maximum": self.maximum,
            "allow_nonfinite": self.allow_nonfinite,
        }

    @staticmethod
    def from_dict(d: Mapping[str, Any]) -> "ColumnSpec":
        return ColumnSpec(
            name=str(d["name"]),
            unit=str(d["unit"]),
            role=str(d.get("role", "input")),
            minimum=None if d.get("minimum") is None else float(d["minimum"]),
            maximum=None if d.get("maximum") is None else float(d["maximum"]),
            allow_nonfinite=bool(d.get("allow_nonfinite", False)),
        )


@dataclass
class DatasetSchema:
    """The complete description of a tabular dataset."""

    name: str
    columns: list[ColumnSpec]
    target: str
    description: str = ""
    source: str = ""
    license: str = ""
    citation: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.columns:
            raise ValueError("schema needs at least one column")
        names = [c.name for c in self.columns]
        if len(set(names)) != len(names):
            raise ValueError("schema column names must be unique")
        by_name = {c.name: c for c in self.columns}
        if self.target not in by_name:
            raise ValueError(f"target {self.target!r} is not a schema column")
        if by_name[self.target].role != "target":
            raise ValueError(f"target {self.target!r} must have role 'target'")
        targets = [c.name for c in self.columns if c.role == "target"]
        if len(targets) != 1:
            raise ValueError("schema must have exactly one target column")
        if sum(c.role == "time" for c in self.columns) > 1:
            raise ValueError("schema may have at most one time column")

    def column(self, name: str) -> ColumnSpec:
        for spec in self.columns:
            if spec.name == name:
                return spec
        raise KeyError(f"schema {self.name!r} has no column {name!r}")

    def inputs(self) -> list[str]:
        return [c.name for c in self.columns if c.role == "input"]

    def context_columns(self) -> list[str]:
        return [c.name for c in self.columns if c.role == "context"]

    def time_column(self) -> str | None:
        for spec in self.columns:
            if spec.role == "time":
                return spec.name
        return None

    def bounds(self) -> dict[str, tuple[float, float]]:
        """Finite input bounds declared by the schema, where both exist."""
        out: dict[str, tuple[float, float]] = {}
        for spec in self.columns:
            if spec.role == "input" and spec.minimum is not None and spec.maximum is not None:
                out[spec.name] = (float(spec.minimum), float(spec.maximum))
        return out

    def validate_data(self, data: Mapping[str, np.ndarray]) -> list[str]:
        problems: list[str] = []
        expected = {c.name for c in self.columns}
        missing = sorted(expected - set(data))
        extra = sorted(set(data) - expected)
        if missing:
            problems.append(f"missing columns: {missing}")
        if extra:
            problems.append(f"unexpected columns: {extra}")
        lengths = {np.asarray(values).size for values in data.values()}
        if len(lengths) > 1:
            problems.append("columns have inconsistent lengths")
        for spec in self.columns:
            if spec.name in data:
                problems.extend(spec.validate(np.asarray(data[spec.name], dtype=float)))
        return problems

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "columns": [c.to_dict() for c in self.columns],
            "target": self.target,
            "description": self.description,
            "source": self.source,
            "license": self.license,
            "citation": self.citation,
            "metadata": dict(self.metadata),
        }

    @staticmethod
    def from_dict(d: Mapping[str, Any]) -> "DatasetSchema":
        return DatasetSchema(
            name=str(d["name"]),
            columns=[ColumnSpec.from_dict(c) for c in d["columns"]],
            target=str(d["target"]),
            description=str(d.get("description", "")),
            source=str(d.get("source", "")),
            license=str(d.get("license", "")),
            citation=str(d.get("citation", "")),
            metadata=dict(d.get("metadata", {})),
        )
