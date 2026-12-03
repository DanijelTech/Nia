"""Dataset readers for CSV, whitespace tables, Parquet and Arrow.

Parquet and Arrow support is optional: the reader imports ``pyarrow`` at call
time and raises a precise error when it is not installed.  CSV and whitespace
tables use only the Python standard library.
"""
from __future__ import annotations

import csv
import importlib
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .dataset import Dataset
from .schema import DatasetSchema


@dataclass(frozen=True)
class CsvLayout:
    """How a delimited text source is laid out on disk.

    Real scientific sources often put a metadata preamble before the table
    (NASA POWER), prefix comment lines (USGS RDB) or annotate units in the
    header (Open-Meteo).  ``header_marker`` names the last preamble line;
    ``header_prefix`` finds the header itself by prefix.  ``header_renames``
    and ``column_patterns`` map raw names to schema names, ``keep_columns``
    selects and orders the columns that survive, and ``missing_values`` lists
    literal sentinels that must be rejected rather than parsed as numbers.
    """

    delimiter: str = ","
    has_header: bool = True
    header_marker: str | None = None
    header_prefix: str | None = None
    comment_prefix: str | None = None
    header_renames: Mapping[str, str] = field(default_factory=dict)
    column_patterns: tuple[tuple[str, str], ...] = ()
    keep_columns: tuple[str, ...] | None = None
    strip_header_units: bool = False
    skip_rows: int = 0
    skip_blank_lines: bool = True
    skip_missing_rows: bool = False
    missing_values: frozenset[str] = frozenset()
    encoding: str = "utf-8"

    def __post_init__(self) -> None:
        if not self.delimiter:
            raise ValueError("delimiter must not be empty")
        if self.header_marker == "":
            raise ValueError("header_marker must not be empty")
        if self.header_prefix == "":
            raise ValueError("header_prefix must not be empty")
        if self.header_marker is not None and self.header_prefix is not None:
            raise ValueError(
                "header_marker and header_prefix are mutually exclusive")
        if self.comment_prefix == "":
            raise ValueError("comment_prefix must not be empty")
        if self.skip_rows < 0:
            raise ValueError("skip_rows must be non-negative")
        if not self.has_header:
            if self.header_prefix is not None:
                raise ValueError("header_prefix requires has_header=True")
            if self.header_renames or self.column_patterns:
                raise ValueError("header renames require has_header=True")
            if self.keep_columns is not None:
                raise ValueError("keep_columns requires has_header=True")
            if self.strip_header_units:
                raise ValueError("strip_header_units requires has_header=True")
        for pattern, _ in self.column_patterns:
            try:
                re.compile(pattern)
            except re.error as exc:
                raise ValueError(
                    f"invalid column pattern {pattern!r}: {exc}") from exc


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
    skip_missing_rows: bool = False,
) -> Dataset:
    names = [c.name for c in schema.columns]
    columns: dict[str, list[float]] = {name: [] for name in names}
    dropped = 0
    for row_index, row in enumerate(rows, start=1):
        if len(row) != len(names):
            raise ValueError(
                f"{path}: row {row_index} has {len(row)} fields, expected {len(names)}")
        if skip_missing_rows and any(
                value.strip() in missing_values for value in row):
            dropped += 1
            continue
        for name, value in zip(names, row):
            columns[name].append(
                _parse_float(value, row_index, name, path, missing_values))
    if not columns[names[0]]:
        raise ValueError(f"{path}: no valid rows remain after dropping missing values")
    data = {name: np.asarray(values, dtype=float) for name, values in columns.items()}
    metadata = ({"dropped_rows": dropped,
                 "total_rows": dropped + len(columns[names[0]])}
                if dropped else {})
    return Dataset(name=schema.name, schema=schema, data=data,
                   provenance=provenance, metadata=metadata)


def _layout_lines(path: Path, layout: CsvLayout) -> tuple[list[str], str | None]:
    with path.open("r", encoding=layout.encoding, newline="") as handle:
        lines = [line.rstrip("\r\n") for line in handle]
    if layout.comment_prefix is not None:
        lines = [line for line in lines
                 if not line.lstrip().startswith(layout.comment_prefix)]
    if layout.header_prefix is not None:
        for index, line in enumerate(lines):
            if line.startswith(layout.header_prefix):
                return lines[index + 1:], line
        raise ValueError(
            f"{path}: header prefix {layout.header_prefix!r} not found")
    if layout.header_marker is not None:
        for index, line in enumerate(lines):
            if line.strip() == layout.header_marker:
                return lines[index + 1:], None
        raise ValueError(
            f"{path}: header marker {layout.header_marker!r} not found")
    return lines, None


def _prepare_header(raw: Sequence[str], layout: CsvLayout) -> list[str]:
    cells = [cell.strip() for cell in raw]
    if layout.strip_header_units:
        cells = [cell.split(" (", 1)[0].strip() for cell in cells]
    prepared: list[str] = []
    for cell in cells:
        name = layout.header_renames.get(cell, cell)
        for pattern, replacement in layout.column_patterns:
            if re.fullmatch(pattern, name):
                name = replacement
                break
        prepared.append(name)
    return prepared


def _checked_rows(reader: Iterable[Sequence[str]], width: int,
                  path: Path) -> Iterable[list[str]]:
    for row in reader:
        if len(row) != width:
            raise ValueError(
                f"{path}: row has {len(row)} fields, expected {width}")
        yield list(row)


def _drop_blank_rows(rows: Iterable[Sequence[str]]) -> Iterable[Sequence[str]]:
    return (row for row in rows if any(cell.strip() for cell in row))


def read_delimited(
    path: str | Path,
    schema: DatasetSchema,
    layout: CsvLayout,
    provenance: str = "",
) -> Dataset:
    """Read a delimited text file with an explicit :class:`CsvLayout`."""
    file_path = Path(path)
    expected = [c.name for c in schema.columns]
    lines, prefixed_header = _layout_lines(file_path, layout)
    reader = csv.reader(lines, delimiter=layout.delimiter)
    if layout.has_header:
        if prefixed_header is not None:
            raw_header = prefixed_header.split(layout.delimiter)
        else:
            try:
                raw_header = next(reader)
            except StopIteration as exc:
                raise ValueError(f"{file_path}: missing header") from exc
        header = _prepare_header(raw_header, layout)
        width = len(header)
        rows: Iterable[Sequence[str]] = _checked_rows(reader, width, file_path)
        if layout.keep_columns is not None:
            indices: list[int] = []
            for name in layout.keep_columns:
                if name not in header:
                    raise ValueError(
                        f"{file_path}: keep column {name!r} is not in header {header}")
                indices.append(header.index(name))
            header = [header[index] for index in indices]
            rows = ([row[index] for index in indices] for row in rows)
        iterator = iter(rows)
        for _ in range(layout.skip_rows):
            next(iterator, None)
        rows = iterator
        if layout.skip_blank_lines:
            rows = _drop_blank_rows(rows)
        if header != expected:
            raise ValueError(
                f"{file_path}: header {header} does not match schema {expected}")
    else:
        iterator = iter(reader)
        for _ in range(layout.skip_rows):
            next(iterator, None)
        rows = iterator
        if layout.skip_blank_lines:
            rows = _drop_blank_rows(rows)
    return _dataset_from_rows(file_path, schema, rows, provenance,
                              layout.missing_values, layout.skip_missing_rows)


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
    if suffix in {".dat", ".txt", ".tsv", ".rdb"}:
        if suffix in {".tsv", ".rdb"}:
            return read_delimited(
                file_path, schema, layout or CsvLayout(delimiter="\t"),
                provenance)
        return read_whitespace(file_path, schema, provenance=provenance)
    if suffix == ".parquet":
        return read_parquet(file_path, schema, provenance=provenance)
    if suffix in {".arrow", ".ipc", ".feather"}:
        return read_arrow(file_path, schema, provenance=provenance)
    raise ValueError(f"unsupported dataset format {suffix!r} for {file_path}")
