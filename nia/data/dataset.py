"""A validated, in-memory tabular dataset with provenance."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..core.evidence import Evidence
from .schema import DatasetSchema


@dataclass
class Dataset:
    """A schema-validated tabular dataset.

    ``data`` maps every schema column to a one-dimensional float array.  The
    constructor rejects missing/extra columns, inconsistent lengths,
    non-finite values and out-of-range measurements.
    """

    name: str
    schema: DatasetSchema
    data: dict[str, np.ndarray]
    provenance: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        problems = self.schema.validate_data(self.data)
        if problems:
            raise ValueError(f"dataset {self.name!r} failed validation: {problems}")
        converted: dict[str, np.ndarray] = {}
        for key, values in self.data.items():
            array = np.asarray(values, dtype=float)
            if array.ndim != 1:
                raise ValueError(
                    f"dataset {self.name!r} column {key!r} must be one-dimensional")
            converted[key] = array
        if not converted:
            raise ValueError("dataset has no columns")
        self.data = converted
        if self.n_rows == 0:
            raise ValueError("dataset has no rows")

    @property
    def n_rows(self) -> int:
        return next(iter(self.data.values())).size

    def column(self, name: str) -> np.ndarray:
        if name not in self.data:
            raise KeyError(f"dataset {self.name!r} has no column {name!r}")
        return self.data[name]

    def inputs(self) -> list[str]:
        return self.schema.inputs()

    def target(self) -> np.ndarray:
        return self.column(self.schema.target)

    def feature_matrix(self, columns: list[str] | None = None) -> np.ndarray:
        names = self.schema.inputs() if columns is None else list(columns)
        return np.column_stack([self.column(name) for name in names])

    def subset(self, indices: np.ndarray | list[int]) -> "Dataset":
        index = np.asarray(indices, dtype=int)
        if index.ndim != 1:
            raise ValueError("indices must be one-dimensional")
        if index.size == 0:
            raise ValueError("subset cannot be empty")
        if np.any(index < 0) or np.any(index >= self.n_rows):
            raise IndexError("subset index out of range")
        metadata = dict(self.metadata)
        metadata["subset_rows"] = int(index.size)
        return Dataset(
            name=self.name,
            schema=self.schema,
            data={key: values[index] for key, values in self.data.items()},
            provenance=self.provenance,
            metadata=metadata,
        )

    def split_indices(
        self,
        test_fraction: float = 0.2,
        validation_fraction: float = 0.2,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return disjoint train/validation/test index arrays."""
        if not 0.0 < test_fraction < 1.0:
            raise ValueError("test_fraction must lie in (0, 1)")
        if not 0.0 < validation_fraction < 1.0:
            raise ValueError("validation_fraction must lie in (0, 1)")
        if test_fraction + validation_fraction >= 1.0:
            raise ValueError("test and validation fractions must sum to less than 1")
        rng = rng or np.random.default_rng(0)
        permutation = rng.permutation(self.n_rows)
        n_test = max(1, int(round(self.n_rows * test_fraction)))
        n_validation = max(1, int(round(self.n_rows * validation_fraction)))
        n_train = self.n_rows - n_test - n_validation
        if n_train < 1:
            raise ValueError("dataset is too small for the requested split")
        return (permutation[:n_train],
                permutation[n_train:n_train + n_validation],
                permutation[n_train + n_validation:])

    def split(
        self,
        test_fraction: float = 0.2,
        validation_fraction: float = 0.2,
        rng: np.random.Generator | None = None,
    ) -> tuple["Dataset", "Dataset", "Dataset"]:
        """Return a deterministic train/validation/test split without overlap."""
        train_idx, validation_idx, test_idx = self.split_indices(
            test_fraction, validation_fraction, rng)
        return (self.subset(train_idx), self.subset(validation_idx), self.subset(test_idx))


    def stratified_indices(self, column: str,
                           folds: int = 5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Interleaved split after sorting by ``column``.

        Fold 0 becomes the test set, fold 1 the validation set and the
        remaining folds the training set.  Because folds are assigned in
        round-robin order over the sorted column, each split spans the full
        range instead of taking a contiguous block.
        """
        if folds < 3:
            raise ValueError("stratified split needs at least 3 folds")
        if column not in self.data:
            raise KeyError(f"dataset has no stratification column {column!r}")
        order = np.argsort(self.column(column), kind="stable")
        fold_of_position = np.arange(self.n_rows) % folds
        test_idx = order[fold_of_position == 0]
        validation_idx = order[fold_of_position == 1]
        train_idx = order[fold_of_position >= 2]
        return train_idx, validation_idx, test_idx

    def stratified_split(self, column: str,
                         folds: int = 5) -> tuple["Dataset", "Dataset", "Dataset"]:
        train_idx, validation_idx, test_idx = self.stratified_indices(column, folds)
        return (self.subset(train_idx), self.subset(validation_idx), self.subset(test_idx))

    def to_evidence(self, evidence_id: str, description: str = "",
                    max_rows: int = 32) -> Evidence:
        return Evidence.summarized(
            evidence_id=evidence_id,
            source=self.provenance or self.schema.source,
            description=description or f"dataset {self.name}",
            data=self.data,
            max_rows=max_rows,
            context={
                "dataset": self.name,
                "rows": self.n_rows,
                "target": self.schema.target,
                "units": {c.name: c.unit for c in self.schema.columns},
                "metadata": dict(self.metadata),
            },
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "schema": self.schema.to_dict(),
            "data": {key: values.tolist() for key, values in self.data.items()},
            "provenance": self.provenance,
            "metadata": dict(self.metadata),
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "Dataset":
        return Dataset(
            name=str(d["name"]),
            schema=DatasetSchema.from_dict(d["schema"]),
            data={key: np.asarray(values, dtype=float)
                  for key, values in d["data"].items()},
            provenance=str(d.get("provenance", "")),
            metadata=dict(d.get("metadata", {})),
        )
