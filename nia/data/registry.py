"""Persistent dataset registry with schema and provenance metadata."""
from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .dataset import Dataset
from .schema import DatasetSchema


@dataclass
class DatasetRecord:
    name: str
    schema: DatasetSchema
    path: str = ""
    provenance: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    created: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "schema": self.schema.to_dict(),
            "path": self.path,
            "provenance": self.provenance,
            "metadata": dict(self.metadata),
            "created": self.created,
        }


class DatasetRegistry:
    """A small SQLite registry for dataset metadata.

    The registry stores descriptions and provenance, not the measured rows.
    Rows live in the dataset file or in a separate evidence archive.
    """

    def __init__(self, path: str | Path = ":memory:") -> None:
        self._conn = sqlite3.connect(str(path))
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS datasets (
                name TEXT PRIMARY KEY,
                schema_json TEXT NOT NULL,
                path TEXT NOT NULL DEFAULT '',
                provenance TEXT NOT NULL DEFAULT '',
                metadata_json TEXT NOT NULL,
                created REAL NOT NULL
            );
            """
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def register(self, dataset: Dataset | DatasetRecord,
                 path: str | Path | None = None) -> DatasetRecord:
        if isinstance(dataset, Dataset):
            record = DatasetRecord(
                name=dataset.name,
                schema=dataset.schema,
                path="" if path is None else str(path),
                provenance=dataset.provenance,
                metadata=dict(dataset.metadata),
            )
        else:
            record = dataset
            if path is not None:
                record.path = str(path)
        created = record.created or time.time()
        self._conn.execute(
            """INSERT INTO datasets
               (name, schema_json, path, provenance, metadata_json, created)
               VALUES (?, ?, ?, ?, ?, ?)
               ON CONFLICT(name) DO UPDATE SET
                 schema_json=excluded.schema_json, path=excluded.path,
                 provenance=excluded.provenance,
                 metadata_json=excluded.metadata_json, created=excluded.created""",
            (record.name, json.dumps(record.schema.to_dict(), sort_keys=True),
             record.path, record.provenance,
             json.dumps(record.metadata, sort_keys=True), created),
        )
        self._conn.commit()
        return self.get(record.name)

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> DatasetRecord:
        return DatasetRecord(
            name=row["name"],
            schema=DatasetSchema.from_dict(json.loads(row["schema_json"])),
            path=row["path"],
            provenance=row["provenance"],
            metadata=json.loads(row["metadata_json"]),
            created=float(row["created"]),
        )

    def get(self, name: str) -> DatasetRecord:
        row = self._conn.execute(
            "SELECT * FROM datasets WHERE name = ?", (name,)).fetchone()
        if row is None:
            raise KeyError(name)
        return self._row_to_record(row)

    def list(self) -> list[DatasetRecord]:
        rows = self._conn.execute("SELECT * FROM datasets ORDER BY name")
        return [self._row_to_record(row) for row in rows]

    def remove(self, name: str) -> bool:
        cursor = self._conn.execute("DELETE FROM datasets WHERE name = ?", (name,))
        self._conn.commit()
        return cursor.rowcount > 0

    def stats(self) -> dict[str, Any]:
        total = self._conn.execute("SELECT COUNT(*) AS n FROM datasets").fetchone()["n"]
        return {"datasets": int(total)}

    def __enter__(self) -> "DatasetRegistry":
        return self

    def __exit__(self, exc_type: type[BaseException] | None,
                 exc: BaseException | None, tb: Any) -> None:
        self.close()
