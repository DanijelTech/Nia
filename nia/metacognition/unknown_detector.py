"""Classify points as known, uncertain, or unknown with explicit reasons."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .novelty import NoveltyDetector


@dataclass(frozen=True)
class UnknownRegion:
    index: int
    status: str
    p_value: float | None
    epistemic_sd: float
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "status": self.status,
            "p_value": self.p_value,
            "epistemic_sd": self.epistemic_sd,
            "reason": self.reason,
        }


class UnknownDetector:
    """Combine novelty and epistemic spread into known/uncertain/unknown."""

    def __init__(self, alpha: float = 0.01,
                 epistemic_threshold: float = 1.0) -> None:
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must lie in (0, 1)")
        if epistemic_threshold < 0.0:
            raise ValueError("epistemic_threshold must be non-negative")
        self.alpha = alpha
        self.epistemic_threshold = epistemic_threshold
        self._novelty = NoveltyDetector(alpha)

    def fit(self, train_matrix: np.ndarray) -> "UnknownDetector":
        self._novelty.fit(train_matrix)
        return self

    def detect(self, test_matrix: np.ndarray,
               predictive_sd: np.ndarray | None = None) -> list[UnknownRegion]:
        x = np.atleast_2d(np.asarray(test_matrix, dtype=float))
        if predictive_sd is None:
            sd = np.zeros(x.shape[0], dtype=float)
        else:
            sd = np.asarray(predictive_sd, dtype=float).reshape(-1)
            if sd.size != x.shape[0]:
                raise ValueError("predictive_sd must match the number of rows")
        pvalues = np.asarray(self._novelty.p_value(x), dtype=float)
        regions: list[UnknownRegion] = []
        for index, (pvalue, spread) in enumerate(zip(pvalues, sd)):
            if pvalue < self.alpha:
                status = "unknown"
                reason = (f"input is out of distribution "
                          f"(Mahalanobis p={pvalue:.3g})")
            elif spread > self.epistemic_threshold:
                status = "uncertain"
                reason = (f"in-distribution but epistemic sd {spread:.3g} "
                          f"exceeds {self.epistemic_threshold:.3g}")
            else:
                status = "known"
                reason = "in-distribution with acceptable epistemic spread"
            regions.append(UnknownRegion(
                index=index, status=status, p_value=float(pvalue),
                epistemic_sd=float(spread), reason=reason))
        return regions
