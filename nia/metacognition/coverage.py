"""Measure how much of a mechanism's validity region new evidence covers."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from ..core.compression import design_points
from ..core.mechanism import Mechanism
from .unknown_detector import UnknownDetector


@dataclass(frozen=True)
class CoverageReport:
    measured: bool
    design_points: int
    status_counts: dict[str, int]
    unknown_fraction: float
    uncertain_fraction: float
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "measured": self.measured,
            "design_points": self.design_points,
            "status_counts": dict(self.status_counts),
            "unknown_fraction": self.unknown_fraction,
            "uncertain_fraction": self.uncertain_fraction,
            "reason": self.reason,
        }


def novelty_coverage(
    mechanism: Mechanism,
    observed: Mapping[str, np.ndarray],
    *,
    min_rows: int = 10,
    alpha: float = 0.01,
    epistemic_threshold: float = 1.0,
) -> CoverageReport:
    """Classify a validity design grid against the observed input distribution.

    The detector is fitted on the observed inputs and asked to classify points
    from the mechanism's declared validity conditions.  A gap is reported, not
    hidden: it says the evidence does not cover the mechanism's own claims.
    """
    if min_rows < 1:
        raise ValueError("min_rows must be positive")
    inputs = [name for name in mechanism.external_inputs() if name in observed]
    if not inputs:
        return CoverageReport(
            False, 0, {}, 0.0, 0.0,
            "no external input column is present in the evidence")
    rows = min(len(np.asarray(observed[name])) for name in inputs)
    if rows < min_rows:
        return CoverageReport(
            False, 0, {}, 0.0, 0.0,
            f"only {rows} observation(s) are available")
    points = design_points(mechanism)
    if not points:
        return CoverageReport(
            False, 0, {}, 0.0, 0.0,
            "no design point from the validity conditions")
    train = np.column_stack(
        [np.asarray(observed[name], dtype=float) for name in inputs])
    design = np.array([[float(point[name]) for name in inputs]
                       for point in points], dtype=float)
    try:
        detector = UnknownDetector(
            alpha=alpha, epistemic_threshold=epistemic_threshold).fit(train)
        regions = detector.detect(design)
    except (ValueError, np.linalg.LinAlgError) as exc:
        return CoverageReport(
            False, 0, {}, 0.0, 0.0, f"novelty fit failed: {exc}")
    counts = Counter(region.status for region in regions)
    total = max(len(regions), 1)
    return CoverageReport(
        measured=True,
        design_points=len(regions),
        status_counts=dict(counts),
        unknown_fraction=counts.get("unknown", 0) / total,
        uncertain_fraction=counts.get("uncertain", 0) / total,
        reason="",
    )
