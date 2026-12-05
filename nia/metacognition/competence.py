"""Competence self-model: which operators work in which data regimes.

The model records outcomes of discovery/repair operators, describes the regime
in which they were attempted, and predicts success for a new regime by
similarity-weighted Beta-Bernoulli updating.  It is a decision aid, not a
proof: a low-confidence prediction asks for exploration rather than claiming
competence.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class Regime:
    domain: str
    target: str
    n_rows: int
    n_inputs: int
    linearity: float
    positivity: float
    target_variation: float
    max_abs_correlation: float
    missing_fraction: float

    def __post_init__(self) -> None:
        if self.n_rows < 1:
            raise ValueError("n_rows must be positive")
        if self.n_inputs < 1:
            raise ValueError("n_inputs must be positive")
        for name in ("linearity", "positivity", "target_variation",
                     "max_abs_correlation", "missing_fraction"):
            value = float(getattr(self, name))
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must lie in [0, 1]")

    @classmethod
    def from_data(cls, data: Mapping[str, np.ndarray], target: str,
                  *, domain: str = "", inputs: Sequence[str] | None = None) -> "Regime":
        if target not in data:
            raise KeyError(f"data has no target {target!r}")
        names = list(inputs) if inputs is not None else [
            name for name in data if name != target]
        if not names:
            raise ValueError("regime needs at least one input")
        lengths = {len(np.asarray(data[name])) for name in [*names, target]}
        if len(lengths) != 1:
            raise ValueError("all regime columns must have equal length")
        y = np.asarray(data[target], dtype=float)
        x = np.column_stack([np.asarray(data[name], dtype=float)
                             for name in names])
        missing_fraction = float(np.mean(
            ~np.isfinite(np.column_stack([x, y]))))
        finite = np.isfinite(y) & np.all(np.isfinite(x), axis=1)
        if finite.sum() < 2:
            raise ValueError("regime needs at least two finite rows")
        y = y[finite]
        x = x[finite]
        design = np.column_stack([np.ones(x.shape[0]), x])
        try:
            coefficients, *_ = np.linalg.lstsq(design, y, rcond=None)
            predicted = design @ coefficients
            ss_res = float(np.sum((y - predicted) ** 2))
            ss_tot = float(np.sum((y - np.mean(y)) ** 2))
            linearity = max(0.0, min(1.0, 1.0 - ss_res / ss_tot)) \
                if ss_tot > 0.0 else 0.0
        except np.linalg.LinAlgError:
            linearity = 0.0
        positivity = float(np.mean(y > 0.0))
        mean = float(np.mean(y))
        variation = float(np.std(y) / (abs(mean) + 1e-12))
        variation = min(variation, 1.0)
        correlations: list[float] = []
        for index in range(x.shape[1]):
            column = x[:, index]
            if np.std(column) <= 0.0 or np.std(y) <= 0.0:
                continue
            correlations.append(abs(float(np.corrcoef(column, y)[0, 1])))
        max_correlation = max(correlations, default=0.0)
        return cls(
            domain=domain, target=target, n_rows=int(finite.sum()),
            n_inputs=len(names), linearity=linearity, positivity=positivity,
            target_variation=variation,
            max_abs_correlation=max_correlation,
            missing_fraction=missing_fraction)

    def to_dict(self) -> dict[str, Any]:
        return {
            "domain": self.domain,
            "target": self.target,
            "n_rows": self.n_rows,
            "n_inputs": self.n_inputs,
            "linearity": self.linearity,
            "positivity": self.positivity,
            "target_variation": self.target_variation,
            "max_abs_correlation": self.max_abs_correlation,
            "missing_fraction": self.missing_fraction,
        }

    @staticmethod
    def from_dict(payload: Mapping[str, Any]) -> "Regime":
        return Regime(
            domain=str(payload.get("domain", "")),
            target=str(payload.get("target", "")),
            n_rows=int(payload["n_rows"]),
            n_inputs=int(payload["n_inputs"]),
            linearity=float(payload["linearity"]),
            positivity=float(payload["positivity"]),
            target_variation=float(payload["target_variation"]),
            max_abs_correlation=float(payload["max_abs_correlation"]),
            missing_fraction=float(payload["missing_fraction"]))


@dataclass(frozen=True)
class CompetenceOutcome:
    operator: str
    regime: Regime
    success: bool
    quality: float
    details: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.operator:
            raise ValueError("operator must not be empty")
        if not 0.0 <= self.quality <= 1.0:
            raise ValueError("quality must lie in [0, 1]")

    def to_dict(self) -> dict[str, Any]:
        return {
            "operator": self.operator,
            "regime": self.regime.to_dict(),
            "success": self.success,
            "quality": self.quality,
            "details": dict(self.details),
        }

    @staticmethod
    def from_dict(payload: Mapping[str, Any]) -> "CompetenceOutcome":
        return CompetenceOutcome(
            operator=str(payload["operator"]),
            regime=Regime.from_dict(payload["regime"]),
            success=bool(payload["success"]),
            quality=float(payload["quality"]),
            details=dict(payload.get("details", {})))


@dataclass(frozen=True)
class CompetencePrediction:
    operator: str
    probability: float
    expected_quality: float
    effective_samples: float
    confidence: float
    recommendation: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "operator": self.operator,
            "probability": self.probability,
            "expected_quality": self.expected_quality,
            "effective_samples": self.effective_samples,
            "confidence": self.confidence,
            "recommendation": self.recommendation,
        }


def _similarity(left: Regime, right: Regime) -> float:
    scores = [
        math.exp(-abs(math.log1p(left.n_rows) - math.log1p(right.n_rows))),
        math.exp(-abs(math.log1p(left.n_inputs) - math.log1p(right.n_inputs))),
        math.exp(-4.0 * abs(left.linearity - right.linearity)),
        math.exp(-4.0 * abs(left.positivity - right.positivity)),
        math.exp(-4.0 * abs(left.target_variation - right.target_variation)),
        math.exp(-4.0 * abs(left.max_abs_correlation - right.max_abs_correlation)),
        math.exp(-4.0 * abs(left.missing_fraction - right.missing_fraction)),
    ]
    domain = 1.0 if left.domain == right.domain else 0.5
    target = 1.0 if left.target == right.target else 0.8
    return float(np.prod(scores + [domain, target]))


class CompetenceModel:
    def __init__(self, max_records: int = 500) -> None:
        if max_records < 1:
            raise ValueError("max_records must be positive")
        self.max_records = max_records
        self.records: list[CompetenceOutcome] = []

    def record(self, operator: str, regime: Regime, success: bool,
               quality: float, details: Mapping[str, Any] | None = None) -> None:
        self.records.append(CompetenceOutcome(
            operator=operator, regime=regime, success=bool(success),
            quality=float(quality), details=dict(details or {})))
        if len(self.records) > self.max_records:
            del self.records[: len(self.records) - self.max_records]

    def operators(self) -> list[str]:
        return sorted({record.operator for record in self.records})

    def predict(self, operator: str, regime: Regime) -> CompetencePrediction:
        relevant = [record for record in self.records
                    if record.operator == operator]
        if not relevant:
            return CompetencePrediction(
                operator, 0.5, 0.5, 0.0, 0.0, "explore")
        weights = [_similarity(record.regime, regime) for record in relevant]
        alpha = 1.0 + sum(weight * (1.0 if record.success else 0.0)
                          for weight, record in zip(weights, relevant))
        beta = 1.0 + sum(weight * (0.0 if record.success else 1.0)
                         for weight, record in zip(weights, relevant))
        probability = alpha / (alpha + beta)
        effective = sum(weights)
        quality = (sum(weight * record.quality
                       for weight, record in zip(weights, relevant))
                   / max(effective, 1e-12))
        confidence = effective / (effective + 2.0)
        if effective < 2.0 or probability < 0.5:
            recommendation = "explore"
        elif probability >= 0.65 and confidence >= 0.3:
            recommendation = "exploit"
        else:
            recommendation = "uncertain"
        return CompetencePrediction(
            operator=operator, probability=float(probability),
            expected_quality=float(quality),
            effective_samples=float(effective),
            confidence=float(confidence),
            recommendation=recommendation)

    def rank(self, regime: Regime,
             operators: Sequence[str] | None = None) -> list[CompetencePrediction]:
        names = list(operators) if operators is not None else self.operators()
        predictions = [self.predict(name, regime) for name in names]
        predictions.sort(key=lambda item: (
            -item.probability, -item.expected_quality, item.operator))
        return predictions

    def report(self, regime: Regime,
               operators: Sequence[str] | None = None) -> dict[str, Any]:
        predictions = self.rank(regime, operators)
        best = predictions[0] if predictions else None
        return {
            "regime": regime.to_dict(),
            "predictions": [prediction.to_dict()
                            for prediction in predictions],
            "best": None if best is None else best.to_dict(),
            "explore": [prediction.operator for prediction in predictions
                        if prediction.recommendation == "explore"],
            "exploit": [prediction.operator for prediction in predictions
                        if prediction.recommendation == "exploit"],
        }

    def summary(self) -> dict[str, dict[str, Any]]:
        result: dict[str, dict[str, Any]] = {}
        for operator in self.operators():
            records = [record for record in self.records
                       if record.operator == operator]
            successes = sum(1 for record in records if record.success)
            result[operator] = {
                "attempts": len(records),
                "successes": successes,
                "success_rate": successes / len(records),
                "mean_quality": float(np.mean([record.quality
                                               for record in records])),
            }
        return result

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_records": self.max_records,
            "records": [record.to_dict() for record in self.records],
            "summary": self.summary(),
        }

    @staticmethod
    def from_dict(payload: Mapping[str, Any]) -> "CompetenceModel":
        model = CompetenceModel(int(payload.get("max_records", 500)))
        for record in payload.get("records", []):
            model.records.append(CompetenceOutcome.from_dict(record))
        return model
