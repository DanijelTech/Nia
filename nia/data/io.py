"""Dataset readers for CSV, whitespace tables, Parquet and Arrow.

Parquet and Arrow support is optional: the reader imports ``pyarrow`` at call
time and raises a precise error when it is not installed.  CSV and whitespace
tables use only the Python standard library.
"""
from __future__ import annotations

import csv
import importlib
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .dataset import Dataset
from .schema import DatasetSchema


@dataclass(frozen=True)
class CsvLayout:
    """How a delimited text source is laid out on disk.

    Real scientific sources often put a metadata preamble before the table
    (NASA POWER) or prefix comment lines (USGS RDB).  ``header_marker`` names
    the last preamble line; everything after it is the table.  ``missing_values``
    lists literal sentinels that must be rejected rather than parsed as numbers.
    """

    delimiter: str = ","
    has_header: bool = True
    header_marker: str | None = None
    comment_prefix: str | None = None
    missing_values: frozenset[str] = frozenset()
    encoding: str = "utf-8"

    def __post_init__(self) -> None:
        if not self.delimiter:
            raise ValueError("delimiter must not be empty")
        if self.header_marker == "":
            raise ValueError("header_marker must not be empty")
        if self.comment_prefix == "":
            raise ValueError("comment_prefix must not be empty")


def _parse_float(value: str, row: int, column: str, path: Path,
                 missing_values: frozenset[str]) -> float:
    stripped = value.strip()
    if stripped in missing_values:
        raise ValueError(
            f"{path}: row {row}, column {column!r}: missing value {value!r}")
    try:
        return float(stripped)
    except ValueError as exc:
        raise ValueError(
            f"{path}: row {row}, column {column!r}: cannot parse {value!r} as a number"
        ) from exc


def _dataset_from_rows(
    path: Path,
    schema: DatasetSchema,
    rows: Iterable[Sequence[str]],
    provenance: str,
    missing_values: frozenset[str] = frozenset(),
) -> Dataset:
    names = [c.name for c in schema.columns]
    columns: dict[str, list[float]] = {name: [] for name in names}
    for row_index, row in enumerate(rows, start=1):
        if len(row) != len(names):
            raise ValueError(
                f"{path}: row {row_index} has {len(row)} fields, expected {len(names)}")
        for name, value in zip(names, row):
            columns[name].append(
                _parse_float(value, row_index, name, path, missing_values))
    data = {name: np.asarray(values, dtype=float) for name, values in columns.items()}
    return Dataset(name=schema.name, schema=schema, data=data, provenance=provenance)


def _layout_lines(path: Path, layout: CsvLayout) -> list[str]:
    with path.open("r", encoding=layout.encoding, newline="") as handle:
        lines = [line.rstrip("\r\n") for line in handle]
    if layout.comment_prefix is not None:
        lines = [line for line in lines
                 if not line.lstrip().startswith(layout.comment_prefix)]
    if layout.header_marker is not None:
        for index, line in enumerate(lines):
            if line.strip() == layout.header_marker:
                return lines[index + 1:]
        raise ValueError(
            f"{path}: header marker {layout.header_marker!r} not found")
    return lines


def read_delimited(
    path: str | Path,
    schema: DatasetSchema,
    layout: CsvLayout,
    provenance: str = "",
) -> Dataset:
    """Read a delimited text file with an explicit :class:`CsvLayout`."""
    file_path = Path(path)
    expected = [c.name for c in schema.columns]
    reader = csv.reader(_layout_lines(file_path, layout),
                        delimiter=layout.delimiter)
    if layout.has_header:
        try:
            header = [cell.strip() for cell in next(reader)]
        except StopIteration as exc:
            raise ValueError(f"{file_path}: missing header") from exc
        if header != expected:
            raise ValueError(
                f"{file_path}: header {header} does not match schema {expected}")
    return _dataset_from_rows(file_path, schema, reader, provenance,
                              layout.missing_values)


def read_csv(
    path: str | Path,
    schema: DatasetSchema,
    delimiter: str = ",",
    has_header: bool = True,
    encoding: str = "utf-8",
    provenance: str = "",
) -> Dataset:
    """Read a delimited text file into a validated dataset."""
    return read_delimited(
        path, schema,
        CsvLayout(delimiter=delimiter, has_header=has_header, encoding=encoding),
        provenance)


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
                 provenance: str = "", layout: CsvLayout | None = None) -> Dataset:
    """Dispatch on the file suffix; ``.dat``/``.txt`` are whitespace tables."""
    file_path = Path(path)
    suffix = file_path.suffix.lower()
    if suffix == ".csv":
        return read_delimited(file_path, schema, layout or CsvLayout(), provenance)
    if suffix in {".dat", ".txt", ".tsv"}:
        if suffix == ".tsv":
            return read_delimited(
                file_path, schema, layout or CsvLayout(delimiter="\t"),
                provenance)
        return read_whitespace(file_path, schema, provenance=provenance)
    if suffix == ".parquet":
        return read_parquet(file_path, schema, provenance=provenance)
    if suffix in {".arrow", ".ipc", ".feather"}:
        return read_arrow(file_path, schema, provenance=provenance)
    raise ValueError(f"unsupported dataset format {suffix!r} for {file_path}")
