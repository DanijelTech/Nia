"""Novelty detection and metacognitive status assessment.

Knowing the limits of one's own knowledge is an architectural requirement.
This module separates three situations that are often conflated: a confident
in-distribution prediction, an in-distribution but data-poor prediction
(epistemic uncertainty), and an out-of-distribution input that the model has
no basis to judge (unknown).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import chi2

from ..models.bayesian import BayesianLinearRegression
from ..numerics import nearest_psd, safe_inv


class NoveltyDetector:
    """Mahalanobis-distance novelty detector with a chi-square threshold."""

    def __init__(self, alpha: float = 0.01):
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must lie in (0, 1)")
        self.alpha = alpha
        self._mean: np.ndarray | None = None
        self._cov: np.ndarray | None = None
        self._inv: np.ndarray | None = None

    def fit(self, x: np.ndarray) -> "NoveltyDetector":
        x = np.atleast_2d(np.asarray(x, dtype=float))
        if x.shape[0] < 2:
            raise ValueError("need at least two reference points")
        self._mean = x.mean(axis=0)
        self._cov = nearest_psd(np.atleast_2d(np.cov(x, rowvar=False)))
        self._inv = safe_inv(self._cov)
        return self

    def score(self, x: np.ndarray) -> np.ndarray:
        if self._mean is None or self._inv is None:
            raise ValueError("fit() must be called before score()")
        x = np.atleast_2d(np.asarray(x, dtype=float))
        diff = x - self._mean
        return np.asarray(np.einsum("ij,jk,ik->i", diff, self._inv, diff), dtype=float)

    def p_value(self, x: np.ndarray) -> np.ndarray:
        if self._mean is None:
            raise ValueError("fit() must be called before p_value()")
        d = self._mean.size
        return np.asarray(chi2.sf(self.score(x), d), dtype=float)

    def is_novel(self, x: np.ndarray, alpha: float | None = None) -> np.ndarray:
        a = self.alpha if alpha is None else alpha
        return self.p_value(x) < a


@dataclass
class MetacognitiveAssessment:
    status: str  # "known" | "uncertain" | "unknown"
    epistemic_variance: float
    aleatoric_variance: float
    novelty_score: float | None
    novelty_pvalue: float | None
    explanation: str

    def to_dict(self) -> dict[str, Any]:
        return {"status": self.status, "epistemic_variance": self.epistemic_variance,
                "aleatoric_variance": self.aleatoric_variance,
                "novelty_score": self.novelty_score, "novelty_pvalue": self.novelty_pvalue,
                "explanation": self.explanation}


def assess(
    model: BayesianLinearRegression,
    x: np.ndarray,
    detector: NoveltyDetector | None = None,
    epistemic_threshold: float = 1.0,
    novelty_alpha: float = 0.01,
) -> MetacognitiveAssessment:
    """Classify a prediction as known, uncertain, or unknown with a reason."""
    aleatoric, epistemic = model.predictive_components(x)
    ep = float(np.max(epistemic))
    al = float(np.max(aleatoric))
    if detector is not None:
        score = float(np.max(detector.score(x)))
        pval = float(np.min(detector.p_value(x)))
        if pval < novelty_alpha:
            return MetacognitiveAssessment(
                "unknown", ep, al, score, pval,
                f"input is out of distribution (Mahalanobis={score:.2f}, p={pval:.2g}); "
                "the model has no evidence to justify an answer")
    else:
        score, pval = None, None
    if ep > epistemic_threshold:
        return MetacognitiveAssessment(
            "uncertain", ep, al, score, pval,
            f"epistemic variance {ep:.3g} exceeds threshold {epistemic_threshold:g}; "
            "more data or a new experiment is needed")
    return MetacognitiveAssessment(
        "known", ep, al, score, pval,
        "prediction is in-distribution with epistemic variance below threshold")
