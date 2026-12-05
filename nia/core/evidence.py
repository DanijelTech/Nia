"""Evidence: the observable grounding of every mechanism."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np


UNDERSTANDING_SOURCE_CATEGORIES = frozenset({
    "intervention", "simulation", "transfer", "deeper_explanation",
    "principle", "cross_domain_unification",
})


def evidence_source_categories(source: str) -> frozenset[str]:
    """Map a free-form evidence source name to explicit support categories."""
    categories: set[str] = set()
    if source == "intervention" or source.startswith("intervention:"):
        categories.add("intervention")
    if source == "simulation" or source.startswith("synthetic:"):
        categories.add("simulation")
    if (source in {"transfer", "crosscheck"}
            or source.startswith("transfer:")):
        categories.add("transfer")
    if source in {"deeper_explanation", "principle",
                  "cross_domain_unification"}:
        categories.add(source)
    return frozenset(categories)


def is_understanding_support_source(source: str) -> bool:
    return bool(evidence_source_categories(source)
                & UNDERSTANDING_SOURCE_CATEGORIES)


def summarize_data(
    data: Mapping[str, np.ndarray], max_rows: int = 32
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Return a bounded evidence sample plus full-column summary statistics.

    The archive is an audit trail, not a data lake.  The sample keeps the first
    and last row, per-column extremes and an evenly spaced fill; the context
    keeps the full row count and per-column moments so the sample is
    interpretable without pretending to be the whole dataset.
    """
    if max_rows < 1:
        raise ValueError("max_rows must be at least 1")
    if not data:
        return {}, {"n_rows": 0, "sampled": False, "summary": {}}
    lengths = {np.asarray(values).size for values in data.values()}
    if len(lengths) != 1:
        raise ValueError("all evidence columns must have equal length")
    n_rows = lengths.pop()
    arrays = {name: np.asarray(values, dtype=float) for name, values in data.items()}
    for name, values in arrays.items():
        if values.ndim != 1:
            raise ValueError(f"evidence column {name!r} must be one-dimensional")
    summary: dict[str, Any] = {
        "n_rows": int(n_rows),
        "sampled": bool(n_rows > max_rows),
        "summary": {
            name: {
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
                "min": float(np.min(values)),
                "max": float(np.max(values)),
            }
            for name, values in arrays.items()
        },
    }
    if n_rows <= max_rows:
        return {name: values.copy() for name, values in arrays.items()}, summary
    ordered: list[int] = [0, n_rows - 1]
    for values in arrays.values():
        ordered.extend([int(np.argmin(values)), int(np.argmax(values))])
    unique: list[int] = []
    for index in ordered:
        if index not in unique:
            unique.append(index)
    for candidate in np.linspace(0, n_rows - 1, max_rows * 2):
        if len(unique) >= max_rows:
            break
        index = int(round(float(candidate)))
        if index not in unique:
            unique.append(index)
    selected = sorted(unique[:max_rows])
    summary["sample_rows"] = len(selected)
    summary["selection"] = "first+last+extreme+even"
    return {name: values[selected].copy() for name, values in arrays.items()}, summary


@dataclass
class Evidence:
    id: str
    source: str
    description: str
    data: dict[str, np.ndarray]
    context: dict[str, Any] = field(default_factory=dict)
    reliability: float = 1.0
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def __post_init__(self) -> None:
        if not 0.0 <= self.reliability <= 1.0:
            raise ValueError("reliability must lie in [0, 1]")
        lengths = {np.asarray(v).size for v in self.data.values()}
        if len(lengths) > 1:
            raise ValueError("all evidence columns must have equal length")
        converted: dict[str, np.ndarray] = {}
        for key, values in self.data.items():
            array = np.asarray(values, dtype=float)
            if array.ndim != 1:
                raise ValueError(f"evidence column {key!r} must be one-dimensional")
            converted[key] = array
        self.data = converted

    @staticmethod
    def summarized(
        evidence_id: str, source: str, description: str,
        data: Mapping[str, np.ndarray], max_rows: int = 32,
        context: Mapping[str, Any] | None = None,
        reliability: float = 1.0,
    ) -> "Evidence":
        """Build an evidence item with a bounded sample and full summary."""
        sample, summary = summarize_data(data, max_rows)
        merged = dict(context or {})
        merged.update(summary)
        return Evidence(
            id=evidence_id, source=source, description=description,
            data=sample, context=merged, reliability=reliability)

    @property
    def n_observations(self) -> int:
        return next(iter(self.data.values())).size if self.data else 0

    def variables(self) -> list[str]:
        return list(self.data)

    def column(self, name: str) -> np.ndarray:
        if name not in self.data:
            raise KeyError(f"evidence {self.id!r} has no column {name!r}")
        return self.data[name]

    def summary(self) -> dict[str, dict[str, float]]:
        out = {}
        for k, v in self.data.items():
            out[k] = {"mean": float(np.mean(v)), "std": float(np.std(v)),
                      "min": float(np.min(v)), "max": float(np.max(v))}
        return out

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "source": self.source, "description": self.description,
                "data": {k: v.tolist() for k, v in self.data.items()},
                "context": dict(self.context), "reliability": self.reliability,
                "timestamp": self.timestamp}

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "Evidence":
        return Evidence(id=d["id"], source=d["source"], description=d["description"],
                        data={k: np.asarray(v, dtype=float) for k, v in d["data"].items()},
                        context=dict(d.get("context", {})),
                        reliability=float(d.get("reliability", 1.0)),
                        timestamp=d.get("timestamp", ""))
