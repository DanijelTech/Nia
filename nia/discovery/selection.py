"""Model-class selection across algebraic, ODE and SCM candidates."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

_CLASSES = {"algebraic", "ode", "scm"}


@dataclass(frozen=True)
class ModelClassCandidate:
    name: str
    model_class: str
    bic: float
    details: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.model_class not in _CLASSES:
            raise ValueError(f"unknown model class {self.model_class!r}")
        if not isinstance(self.bic, (int, float)):
            raise TypeError("bic must be numeric")


def select_model_class(candidates: list[ModelClassCandidate]) -> ModelClassCandidate:
    """Return the candidate with the lowest BIC, rejecting empty input."""
    if not candidates:
        raise ValueError("need at least one model-class candidate")
    return min(candidates, key=lambda candidate: candidate.bic)
