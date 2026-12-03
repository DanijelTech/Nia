"""Dataset readers for CSV, whitespace tables, Parquet and Arrow.

Parquet and Arrow support is optional: the reader imports ``pyarrow`` at call
time and raises a precise error when it is not installed.  CSV and whitespace
tables use only the Python standard library.
"""
from __future__ import annotations

import csv
import importlib
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .dataset import Dataset
from .schema import DatasetSchema


def _parse_float(value: str, row: int, column: str, path: Path) -> float:
    try:
        return float(value)
    except ValueError as exc:
        raise ValueError(
            f"{path}: row {row}, column {column!r}: cannot parse {value!r} as a number"
        ) from exc


def _dataset_from_rows(
    path: Path,
    schema: DatasetSchema,
    rows: Iterable[Sequence[str]],
    provenance: str,
) -> Dataset:
    names = [c.name for c in schema.columns]
    columns: dict[str, list[float]] = {name: [] for name in names}
    for row_index, row in enumerate(rows, start=1):
        if len(row) != len(names):
            raise ValueError(
                f"{path}: row {row_index} has {len(row)} fields, expected {len(names)}")
        for name, value in zip(names, row):
            columns[name].append(_parse_float(value, row_index, name, path))
    data = {name: np.asarray(values, dtype=float) for name, values in columns.items()}
    return Dataset(name=schema.name, schema=schema, data=data, provenance=provenance)


def read_csv(
    path: str | Path,
    schema: DatasetSchema,
    delimiter: str = ",",
    has_header: bool = True,
    encoding: str = "utf-8",
    provenance: str = "",
) -> Dataset:
    """Read a delimited text file into a validated dataset."""
    file_path = Path(path)
    expected = [c.name for c in schema.columns]
    with file_path.open("r", encoding=encoding, newline="") as handle:
        if has_header:
            dict_reader = csv.DictReader(handle, delimiter=delimiter)
            if dict_reader.fieldnames is None:
                raise ValueError(f"{file_path}: missing header")
            if list(dict_reader.fieldnames) != expected:
                raise ValueError(
                    f"{file_path}: header {list(dict_reader.fieldnames)} "
                    f"does not match schema {expected}")
            rows = ([row[name] for name in expected] for row in dict_reader)
            return _dataset_from_rows(file_path, schema, rows, provenance)
        plain_reader = csv.reader(handle, delimiter=delimiter)
        return _dataset_from_rows(file_path, schema, plain_reader, provenance)


def read_whitespace(
    path: str | Path,
    schema: DatasetSchema,
    provenance: str = "",
) -> Dataset:
    """Read a whitespace-separated table with no header."""
    file_path = Path(path)
    with file_path.open("r", encoding="utf-8") as handle:
        rows = [line.split() for line in handle if line.strip()]
    return _dataset_from_rows(file_path, schema, rows, provenance)


def _require_pyarrow() -> tuple[Any, Any, Any]:
    try:
        pa = importlib.import_module("pyarrow")
        pq = importlib.import_module("pyarrow.parquet")
        feather = importlib.import_module("pyarrow.feather")
    except ImportError as exc:
        raise ImportError(
            "Parquet/Arrow support requires the optional 'data' dependency: "
            "pip install -e '.[data]'"
        ) from exc
    return pa, pq, feather


def _dataset_from_table(path: Path, schema: DatasetSchema, table: Any,
                        provenance: str) -> Dataset:
    names = [c.name for c in schema.columns]
    if list(table.column_names) != names:
        raise ValueError(
            f"{path}: columns {list(table.column_names)} do not match schema {names}")
    raw = table.to_pydict()
    data = {name: np.asarray(raw[name], dtype=float) for name in names}
    return Dataset(name=schema.name, schema=schema, data=data, provenance=provenance)


def read_parquet(path: str | Path, schema: DatasetSchema, provenance: str = "") -> Dataset:
    """Read a Parquet table through the optional pyarrow dependency."""
    _, pq, _ = _require_pyarrow()
    file_path = Path(path)
    table = pq.read_table(file_path)
    return _dataset_from_table(file_path, schema, table, provenance)


def read_arrow(path: str | Path, schema: DatasetSchema, provenance: str = "") -> Dataset:
    """Read an Arrow IPC file or a Feather file through pyarrow."""
    pa, _, feather = _require_pyarrow()
    file_path = Path(path)
    if file_path.suffix.lower() == ".feather":
        table = feather.read_table(file_path)
    else:
        with pa.memory_map(str(file_path), "r") as source:
            table = pa.ipc.open_file(source).read_all()
    return _dataset_from_table(file_path, schema, table, provenance)


def read_dataset(path: str | Path, schema: DatasetSchema,
                 provenance: str = "") -> Dataset:
    """Dispatch on the file suffix; ``.dat``/``.txt`` are whitespace tables."""
    file_path = Path(path)
    suffix = file_path.suffix.lower()
    if suffix == ".csv":
        return read_csv(file_path, schema, provenance=provenance)
    if suffix in {".dat", ".txt", ".tsv"}:
        if suffix == ".tsv":
            return read_csv(file_path, schema, delimiter="\t", provenance=provenance)
        return read_whitespace(file_path, schema, provenance=provenance)
    if suffix == ".parquet":
        return read_parquet(file_path, schema, provenance=provenance)
    if suffix in {".arrow", ".ipc", ".feather"}:
        return read_arrow(file_path, schema, provenance=provenance)
    raise ValueError(f"unsupported dataset format {suffix!r} for {file_path}")
