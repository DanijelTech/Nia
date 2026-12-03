"""Evidence: the observable grounding of every mechanism."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np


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
