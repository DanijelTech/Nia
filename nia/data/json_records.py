"""JSON record extraction with an explicit path and field map.

General JSON APIs do not share a tabular shape.  NIA therefore refuses to
guess: a source must declare where its record list lives and how each record
field maps to the schema.  Nested objects are addressed with dot paths and
list indices, e.g. ``results`` or ``PropertyTable.Properties`` or ``1``.
"""
from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .dataset import Dataset
from .schema import DatasetSchema


@dataclass(frozen=True)
class JsonRecordsLayout:
    """Where the records are and how their fields map to schema columns."""

    record_path: str = ""
    field_map: Mapping[str, str] = field(default_factory=dict)
    missing_values: frozenset[str] = frozenset()
    skip_missing_rows: bool = False

    def __post_init__(self) -> None:
        if not self.field_map:
            raise ValueError("field_map must not be empty")
        for name, path in self.field_map.items():
            if not name or not path:
                raise ValueError("field_map names and paths must not be empty")


def _resolve(value: Any, path: str) -> Any:
    current = value
    if path == "":
        return current
    for part in path.split("."):
        if part == "":
            continue
        if isinstance(current, list):
            try:
                index = int(part)
            except ValueError as exc:
                raise ValueError(
                    f"JSON path {path!r} needs an integer index at {part!r}") from exc
            try:
                current = current[index]
            except IndexError:
                return None
        elif isinstance(current, Mapping):
            if part not in current:
                return None
            current = current[part]
        else:
            return None
    return current


def _records(payload: Any, layout: JsonRecordsLayout) -> list[Any]:
    selected = _resolve(payload, layout.record_path)
    if not isinstance(selected, list):
        raise ValueError(
            f"JSON record_path {layout.record_path!r} did not yield a list")
    return selected


def _number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def read_json_records_bytes(body: bytes, schema: DatasetSchema,
                            layout: JsonRecordsLayout,
                            provenance: str = "") -> Dataset:
    try:
        payload = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid JSON payload: {exc}") from exc
    records = _records(payload, layout)
    names = [column.name for column in schema.columns]
    columns: dict[str, list[float]] = {name: [] for name in names}
    dropped = 0
    for index, record in enumerate(records, start=1):
        if not isinstance(record, Mapping):
            raise ValueError(f"JSON record {index} is not an object")
        values: dict[str, float] = {}
        missing_column: str | None = None
        for column in schema.columns:
            path = layout.field_map.get(column.name, column.name)
            raw = _resolve(record, path)
            if raw is None or str(raw).strip() in layout.missing_values:
                missing_column = column.name
                break
            number = _number(raw)
            if number is None:
                missing_column = column.name
                break
            values[column.name] = number
        if missing_column is not None:
            if layout.skip_missing_rows:
                dropped += 1
                continue
            raise ValueError(
                f"JSON record {index} has no numeric value for {missing_column!r}")
        for name in names:
            columns[name].append(values[name])
    if not columns[names[0]]:
        raise ValueError("no valid JSON records remain")
    data = {name: np.asarray(values, dtype=float)
            for name, values in columns.items()}
    metadata = ({"dropped_rows": dropped,
                 "total_rows": dropped + len(columns[names[0]])}
                if dropped else {})
    return Dataset(name=schema.name, schema=schema, data=data,
                   provenance=provenance, metadata=metadata)


def read_json_records(path: str | Path, schema: DatasetSchema,
                      layout: JsonRecordsLayout,
                      provenance: str = "") -> Dataset:
    return read_json_records_bytes(
        Path(path).read_bytes(), schema, layout, provenance)
