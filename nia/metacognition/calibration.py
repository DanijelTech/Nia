"""Calibration and distribution-free uncertainty quantification.

NIA must not claim more confidence than its evidence supports.  This module
measures whether stated intervals actually cover outcomes, and provides split
conformal prediction, which gives finite-sample marginal coverage without
assuming Gaussian errors.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.stats import norm


@dataclass
class CalibrationReport:
    levels: list[float]
    empirical_coverage: list[float]
    mean_interval_width: list[float]
    ece: float
    n: int

    def to_dict(self) -> dict[str, Any]:
        return {"levels": self.levels, "empirical_coverage": self.empirical_coverage,
                "mean_interval_width": self.mean_interval_width, "ece": self.ece, "n": self.n}


def gaussian_calibration_report(
    y_true: np.ndarray, y_pred: np.ndarray, y_std: np.ndarray,
    levels: tuple[float, ...] = (0.5, 0.8, 0.9, 0.95),
) -> CalibrationReport:
    """Empirical coverage of Gaussian predictive intervals at several levels."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    y_std = np.asarray(y_std, dtype=float)
    cov, width = [], []
    for level in levels:
        z = norm.ppf(0.5 + level / 2.0)
        lo, hi = y_pred - z * y_std, y_pred + z * y_std
        cov.append(float(np.mean((y_true >= lo) & (y_true <= hi))))
        width.append(float(np.mean(hi - lo)))
    ece = float(np.mean(np.abs(np.array(cov) - np.array(levels))))
    return CalibrationReport(list(levels), cov, width, ece, int(y_true.size))


def expected_calibration_error(
    confidences: np.ndarray, correct: np.ndarray, n_bins: int = 10
) -> float:
    """Standard ECE for binary correctness with confidence scores."""
    confidences = np.asarray(confidences, dtype=float)
    correct = np.asarray(correct, dtype=float)
    if confidences.shape != correct.shape:
        raise ValueError("confidences and correct must have the same shape")
    if confidences.size == 0:
        raise ValueError("need at least one prediction")
    if np.any(confidences < 0.0) or np.any(confidences > 1.0):
        raise ValueError("confidences must lie in [0, 1]")
    if n_bins < 1:
        raise ValueError("n_bins must be at least 1")
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for index, (lo, hi) in enumerate(zip(bins[:-1], bins[1:])):
        # The first bin is closed on the left so a confidence of exactly 0.0
        # is counted; later bins are left-open to avoid double counting.
        mask = ((confidences >= lo) if index == 0 else (confidences > lo)) & (confidences <= hi)
        if not np.any(mask):
            continue
        acc = float(np.mean(correct[mask]))
        conf = float(np.mean(confidences[mask]))
        ece += mask.mean() * abs(acc - conf)
    return float(ece)


@dataclass
class SplitConformal:
    """Split-conformal regressor with a distribution-free coverage guarantee."""

    residuals: np.ndarray = field(default_factory=lambda: np.array([]))

    def calibrate(self, y_true: np.ndarray, y_pred: np.ndarray) -> "SplitConformal":
        self.residuals = np.abs(np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float))
        if self.residuals.size == 0:
            raise ValueError("calibration set is empty")
        return self

    def quantile(self, level: float) -> float:
        if not 0.0 < level < 1.0:
            raise ValueError("level must lie in (0, 1)")
        if self.residuals.size == 0:
            raise ValueError("calibrate() must be called before quantile()")
        n = self.residuals.size
        q = min(1.0, np.ceil((n + 1) * level) / n)
        return float(np.quantile(self.residuals, q, method="higher"))

    def interval(self, y_pred: np.ndarray, level: float = 0.9) -> tuple[np.ndarray, np.ndarray]:
        if self.residuals.size == 0:
            raise ValueError("calibrate() must be called before interval()")
        q = self.quantile(level)
        y_pred = np.asarray(y_pred, dtype=float)
        return y_pred - q, y_pred + q

    def empirical_coverage(self, y_true: np.ndarray, y_pred: np.ndarray,
                           level: float = 0.9) -> float:
        lo, hi = self.interval(y_pred, level)
        y_true = np.asarray(y_true, dtype=float)
        return float(np.mean((y_true >= lo) & (y_true <= hi)))
